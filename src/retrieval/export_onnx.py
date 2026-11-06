"""Export the retrieval models to ONNX bundles and check each against PyTorch.

Two embedders and a reranker, each pinned to a Hugging Face revision. An embedder's graph returns the L2-normalized
CLS state, the pooling both model cards name, so the bundle owns the pooling and no caller repeats it. The reranker's
graph returns the cross-encoder's one logit per (query, posting) pair. gte-modernbert-base reads up to 8,192 tokens and
is cut at 1,536, the encoder's length, since a posting's text runs about 1,500 tokens. Every model loads in float32,
since transformers loads a checkpoint in its stored dtype and gte-modernbert-base is stored in float16, which exported
a float16 graph and ran the PyTorch reference at float16 on CPU.

A bundle under models/retrieval/<name> has model.onnx, tokenizer.json, and model.json, which names the model by the
first 16 hex characters of model.onnx's SHA-256 and carries an embedder's query prefix, the one its model card names
for a search query, so the bundle owns the query format. A re-export writes different bytes and so a new id, and
--config-only rewrites model.json alone beside an existing model.onnx.

The check scores temporal test postings two ways, through transformers' tokenizer and PyTorch on CPU, and through the
tokenizers library and ONNX Runtime on CPU, the serving path. It compares the token ids, the outputs, and the rankings
they produce, each posting's nearest neighbor for an embedder and each query's top posting for the reranker, counting a
tie in the reference apart, since the check rows include exact duplicates and output noise breaks a tie either way. It
times ONNX Runtime at batch 1 on two threads, the way the service runs.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from evaluate.report import split_rows
from retrieval.text import posting_text, serving_tokenizer
from serve.bundle import model_id

__all__ = ["main", "export", "check", "write_bundle", "write_config", "ranking_changes", "Spec", "MODELS", "EMBEDDER",
           "RERANKER"]

EMBEDDER = "embedder"
RERANKER = "reranker"
CHECK_ROWS = 200
CHECK_BATCH = 8
RERANK_QUERIES = 20
RERANK_GROUP = 10
THREADS = 2
# a reference top that beats its runner-up by no more than this is a tie, which output noise can break either way
TIE = 1e-5


@dataclass(frozen=True)
class Spec:
    checkpoint: str
    revision: str
    kind: str
    max_length: int
    query_prefix: str = ""


MODELS = {
    "bge-small-en-v1.5": Spec("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", EMBEDDER, 512,
                              "Represent this sentence for searching relevant passages: "),
    "gte-modernbert-base": Spec("Alibaba-NLP/gte-modernbert-base", "e7f32e3c00f91d699e8c43b53106206bcc72bb22",
                                EMBEDDER, 1536),
    "ms-marco-minilm-l6-v2": Spec("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a",
                                  RERANKER, 512),
}


class Embeddings(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        cls = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls, dim=-1)


class Scores(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: torch.Tensor) -> torch.Tensor:
        logits = self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits
        return logits[:, 0]


def load(model_dir: Path, kind: str) -> torch.nn.Module:
    if kind == EMBEDDER:
        return Embeddings(AutoModel.from_pretrained(model_dir, dtype=torch.float32)).eval()
    return Scores(AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32)).eval()


def export(model_dir: Path, kind: str, out: Path, max_length: int) -> None:
    wrapper = load(model_dir, kind)
    batch = torch.export.Dim("batch", min=1)
    sequence = torch.export.Dim("sequence", min=2, max=max_length)
    names = ["input_ids", "attention_mask"]
    if kind == RERANKER:
        names.append("token_type_ids")
    sample = tuple(torch.ones((2, 16), dtype=torch.long) for _ in names)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        sample,
        str(out),
        input_names=names,
        output_names=["embeddings" if kind == EMBEDDER else "scores"],
        dynamic_shapes={name: {0: batch, 1: sequence} for name in names},
        dynamo=True,
        external_data=False,
    )


def feed(encodings: list, kind: str) -> dict[str, np.ndarray]:
    inputs = {
        "input_ids": np.array([encoding.ids for encoding in encodings], dtype=np.int64),
        "attention_mask": np.array([encoding.attention_mask for encoding in encodings], dtype=np.int64),
    }
    if kind == RERANKER:
        inputs["token_type_ids"] = np.array([encoding.type_ids for encoding in encodings], dtype=np.int64)
    return inputs


def check(spec: Spec, bundle: Path, model_dir: Path, rows: list[dict]) -> dict:
    """Score the rows through PyTorch and through the bundle, and compare the ids, the outputs, and the rankings."""
    config = json.loads((bundle / "model.json").read_text())
    reference_tokenizer = AutoTokenizer.from_pretrained(model_dir)
    wrapper = load(model_dir, spec.kind)
    tokenizer = serving_tokenizer(bundle / "tokenizer.json", spec.max_length, config["pad_token"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    session = ort.InferenceSession(str(bundle / "model.onnx"), options, providers=["CPUExecutionProvider"])
    output = session.get_outputs()[0].name

    texts = [posting_text(row) for row in rows]
    if spec.kind == EMBEDDER:
        firsts: list[str] = texts[:CHECK_ROWS]
        seconds: list[str] | None = None
    else:
        queries = texts[:RERANK_QUERIES]
        passages = texts[RERANK_QUERIES:RERANK_QUERIES + RERANK_QUERIES * RERANK_GROUP]
        firsts = [query for query in queries for _ in range(RERANK_GROUP)]
        seconds = passages

    id_mismatches = 0
    torch_outputs: list[np.ndarray] = []
    onnx_outputs: list[np.ndarray] = []
    for start in range(0, len(firsts), CHECK_BATCH):
        chunk = firsts[start:start + CHECK_BATCH]
        if seconds is None:
            reference = reference_tokenizer(chunk, truncation=True, max_length=spec.max_length, padding=True,
                                            return_tensors="pt")
            encodings = tokenizer.encode_batch(chunk)
        else:
            pairs = seconds[start:start + CHECK_BATCH]
            reference = reference_tokenizer(chunk, pairs, truncation=True, max_length=spec.max_length, padding=True,
                                            return_tensors="pt")
            encodings = tokenizer.encode_batch(list(zip(chunk, pairs, strict=True)))
        inputs = feed(encodings, spec.kind)
        if inputs["input_ids"].shape != tuple(reference["input_ids"].shape):
            id_mismatches += len(chunk)
        else:
            id_mismatches += int(np.sum(np.any(inputs["input_ids"] != reference["input_ids"].numpy(), axis=1)))
        with torch.no_grad():
            torch_outputs.append(wrapper(*[reference[name] for name in inputs]).numpy())
        onnx_outputs.append(session.run([output], inputs)[0])

    expected = np.concatenate(torch_outputs)
    got = np.concatenate(onnx_outputs)
    result: dict = {"rows": len(firsts), "token_id_mismatches": id_mismatches,
                    "max_difference": float(np.abs(expected - got).max())}
    if spec.kind == EMBEDDER:
        result["min_cosine"] = float(np.min(np.sum(expected * got, axis=1)))
        changes, ties = ranking_changes(similarities(expected), similarities(got))
    else:
        changes, ties = ranking_changes(expected.reshape(RERANK_QUERIES, RERANK_GROUP),
                                        got.reshape(RERANK_QUERIES, RERANK_GROUP))
    result["top_changes"] = changes
    result["top_ties"] = ties

    seconds_total = 0.0
    for index, first in enumerate(firsts):
        if seconds is None:
            encoding = tokenizer.encode(first)
        else:
            encoding = tokenizer.encode(first, seconds[index])
        inputs = feed([encoding], spec.kind)
        started = time.perf_counter()
        session.run([output], inputs)
        seconds_total += time.perf_counter() - started
    result["onnx_seconds_per_row"] = seconds_total / len(firsts)
    result["onnx_megabytes"] = (bundle / "model.onnx").stat().st_size / 1e6
    return result


def similarities(vectors: np.ndarray) -> np.ndarray:
    """Return each row's cosine similarity to every other row, its own left out."""
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, -np.inf)
    return similarity


def ranking_changes(expected: np.ndarray, got: np.ndarray) -> tuple[int, int]:
    """Count the rows whose top column changed, leaving out the rows whose reference top is a tie, and the ties."""
    ordered = np.sort(expected, axis=1)
    ties = ordered[:, -1] - ordered[:, -2] <= TIE
    changed = expected.argmax(axis=1) != got.argmax(axis=1)
    return int(np.sum(changed & ~ties)), int(np.sum(ties))


def write_bundle(name: str, spec: Spec, model_dir: Path, onnx: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(onnx, out / "model.onnx")
    shutil.copyfile(model_dir / "tokenizer.json", out / "tokenizer.json")
    return write_config(name, spec, model_dir, out)


def write_config(name: str, spec: Spec, model_dir: Path, out: Path) -> dict:
    """Write model.json beside the bundle's model.onnx, naming the model by that file's hash."""
    config: dict = {
        "model": model_id(out / "model.onnx"),
        "name": name,
        "checkpoint": spec.checkpoint,
        "revision": spec.revision,
        "kind": spec.kind,
        "max_length": spec.max_length,
        "pad_token": AutoTokenizer.from_pretrained(model_dir).pad_token,
    }
    if spec.kind == EMBEDDER:
        config["dimensions"] = AutoConfig.from_pretrained(model_dir).hidden_size
        config["query_prefix"] = spec.query_prefix
    (out / "model.json").write_text(json.dumps(config, indent=2) + "\n")
    return config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", action="append", choices=sorted(MODELS),
                        help="a model to export, every model when none is named")
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--out", type=Path, default=Path("models/retrieval"))
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--config-only", action="store_true",
                        help="rewrite model.json beside each existing model.onnx, keeping its bytes and its id")
    args = parser.parse_args(argv)
    rows = split_rows(args.dataset, "temporal_test")
    for name in args.name or sorted(MODELS):
        spec = MODELS[name]
        model_dir = Path(snapshot_download(spec.checkpoint, revision=spec.revision,
                                           allow_patterns=["*.json", "*.safetensors", "*.txt"]))
        if args.config_only:
            print(json.dumps(write_config(name, spec, model_dir, args.out / name), indent=2), flush=True)
            continue
        onnx = args.out / f"{name}.onnx"
        export(model_dir, spec.kind, onnx, spec.max_length)
        config = write_bundle(name, spec, model_dir, onnx, args.out / name)
        onnx.unlink()
        result = {**config, **check(spec, args.out / name, model_dir, rows)}
        (args.results / f"retrieval_onnx_{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
