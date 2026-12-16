"""Export retrieval embedders and cross-encoder rerankers to ONNX bundles and verify PyTorch parity.

Packages each pinned Hugging Face checkpoint as ``model.onnx``,
``tokenizer.json``, and ``model.json`` (keyed by SHA-256 prefix), exporting
float32 graphs with L2-normalized CLS embeddings or scalar pair logits.
Runtime serving lives in ``serve.retrieval`` and offline evals in sibling
``retrieval`` modules.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from evaluate.report import split_rows
from retrieval.text import posting_text, serving_tokenizer
from serve.bundle import model_id

__all__ = [
    "EMBEDDER",
    "MODELS",
    "RERANKER",
    "Spec",
    "check",
    "export",
    "main",
    "ranking_changes",
    "write_bundle",
    "write_config",
]

EMBEDDER = "embedder"
RERANKER = "reranker"
CHECK_ROWS = 200
CHECK_BATCH = 8
RERANK_QUERIES = 20
RERANK_GROUP = 10
THREADS = 2

# Sample batch (>1) and sequence length (>1) so dynamo traces both dimensions as dynamic.
EXPORT_BATCH = 2
EXPORT_SEQUENCE = 16
MIN_EXPORT_SEQUENCE = 2

# Decimal megabytes for reporting ONNX file footprint alongside runtime latency.
BYTES_PER_MB = 1e6

# Reference margins at or below 1e-5 are treated as ties (e.g. exact duplicate postings) rather than rank flips.
TIE = 1e-5


@dataclass(frozen=True)
class Spec:
    checkpoint: str
    revision: str
    kind: str
    max_length: int
    query_prefix: str = ""


MODELS = {
    "bge-small-en-v1.5": Spec(
        checkpoint="BAAI/bge-small-en-v1.5",
        revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        kind=EMBEDDER,
        max_length=512,
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    "gte-modernbert-base": Spec(
        checkpoint="Alibaba-NLP/gte-modernbert-base",
        revision="e7f32e3c00f91d699e8c43b53106206bcc72bb22",
        kind=EMBEDDER,
        max_length=1536,
    ),
    "ms-marco-minilm-l6-v2": Spec(
        checkpoint="cross-encoder/ms-marco-MiniLM-L6-v2",
        revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
        kind=RERANKER,
        max_length=512,
    ),
}


class Embeddings(torch.nn.Module):
    """Wrap an encoder so ONNX export outputs L2-normalized CLS embeddings."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        cls = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls, dim=-1)


class Scores(torch.nn.Module):
    """Wrap a sequence cross-encoder so ONNX export outputs one scalar score per pair."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).logits
        return logits[:, 0]


def load_wrapper(model_dir: Path, kind: str) -> torch.nn.Module:
    # Force float32 because gte-modernbert-base is stored in float16, which would export a float16 graph.
    if kind == EMBEDDER:
        return Embeddings(AutoModel.from_pretrained(model_dir, dtype=torch.float32)).eval()
    return Scores(AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32)).eval()


def export(model_dir: Path, kind: str, out: Path, max_length: int) -> None:
    """Export ``model_dir`` to a single-file float32 ONNX graph at ``out`` with dynamic batch/sequence axes."""
    wrapper = load_wrapper(model_dir, kind)
    batch_dim = torch.export.Dim("batch", min=1)
    sequence_dim = torch.export.Dim("sequence", min=MIN_EXPORT_SEQUENCE, max=max_length)

    input_names = ["input_ids", "attention_mask"]
    if kind == RERANKER:
        input_names.append("token_type_ids")
        output_name = "scores"
    else:
        output_name = "embeddings"

    sample_inputs = tuple(torch.ones((EXPORT_BATCH, EXPORT_SEQUENCE), dtype=torch.long) for _ in input_names)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        sample_inputs,
        str(out),
        input_names=input_names,
        output_names=[output_name],
        dynamic_shapes={name: {0: batch_dim, 1: sequence_dim} for name in input_names},
        dynamo=True,
        external_data=False,
    )


def build_feed(encodings: Sequence[Any], kind: str) -> dict[str, np.ndarray]:
    """Convert fast-tokenizer encodings into ONNX Runtime int64 feed arrays."""
    inputs = {
        "input_ids": np.array([encoding.ids for encoding in encodings], dtype=np.int64),
        "attention_mask": np.array([encoding.attention_mask for encoding in encodings], dtype=np.int64),
    }
    if kind == RERANKER:
        inputs["token_type_ids"] = np.array([encoding.type_ids for encoding in encodings], dtype=np.int64)
    return inputs


def similarities(vectors: np.ndarray) -> np.ndarray:
    """Return pairwise cosine similarities with each row's self-similarity masked to ``-inf``."""
    matrix = vectors @ vectors.T
    np.fill_diagonal(matrix, -np.inf)
    return matrix


def ranking_changes(expected: np.ndarray, got: np.ndarray) -> tuple[int, int]:
    """Return ``(top_changes, tie_count)`` comparing argmax per row while separating reference ties."""
    ordered = np.sort(expected, axis=1)
    ties = ordered[:, -1] - ordered[:, -2] <= TIE
    changed = expected.argmax(axis=1) != got.argmax(axis=1)
    return int(np.sum(changed & ~ties)), int(np.sum(ties))


def prepare_check_inputs(spec: Spec, rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[str] | None]:
    """Select single texts for embedder parity checks or query-passage pairs for reranker parity checks."""
    texts = [posting_text(row) for row in rows]
    if spec.kind == EMBEDDER:
        return texts[:CHECK_ROWS], None

    queries = texts[:RERANK_QUERIES]
    passages = texts[RERANK_QUERIES : RERANK_QUERIES + RERANK_QUERIES * RERANK_GROUP]
    firsts = [query for query in queries for _ in range(RERANK_GROUP)]
    return firsts, passages


def benchmark_latency(
    session: ort.InferenceSession,
    output_name: str,
    tokenizer: Any,
    kind: str,
    firsts: Sequence[str],
    seconds: Sequence[str] | None,
) -> float:
    """Measure batch-1 CPU ONNX Runtime latency in seconds per input."""
    elapsed = 0.0
    for index, first in enumerate(firsts):
        if seconds is None:
            encoding = tokenizer.encode(first)
        else:
            encoding = tokenizer.encode(first, seconds[index])
        inputs = build_feed([encoding], kind)
        started = time.perf_counter()
        session.run([output_name], inputs)
        elapsed += time.perf_counter() - started
    return elapsed / len(firsts)


def check(spec: Spec, bundle: Path, model_dir: Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare PyTorch vs. ONNX bundle token IDs, numerical outputs, top-1 rankings, and latency."""
    config = json.loads((bundle / "model.json").read_text())
    reference_tokenizer = AutoTokenizer.from_pretrained(model_dir)
    wrapper = load_wrapper(model_dir, spec.kind)
    fast_tokenizer = serving_tokenizer(bundle / "tokenizer.json", spec.max_length, config["pad_token"])

    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    session = ort.InferenceSession(str(bundle / "model.onnx"), options, providers=["CPUExecutionProvider"])
    output_name = session.get_outputs()[0].name

    firsts, seconds = prepare_check_inputs(spec, rows)
    token_id_mismatches = 0
    torch_outputs: list[np.ndarray] = []
    onnx_outputs: list[np.ndarray] = []

    for start in range(0, len(firsts), CHECK_BATCH):
        chunk = firsts[start : start + CHECK_BATCH]
        if seconds is None:
            reference = reference_tokenizer(
                chunk,
                truncation=True,
                max_length=spec.max_length,
                padding=True,
                return_tensors="pt",
            )
            encodings = fast_tokenizer.encode_batch(chunk)
        else:
            pairs = seconds[start : start + CHECK_BATCH]
            reference = reference_tokenizer(
                chunk,
                pairs,
                truncation=True,
                max_length=spec.max_length,
                padding=True,
                return_tensors="pt",
            )
            encodings = fast_tokenizer.encode_batch(list(zip(chunk, pairs, strict=True)))

        inputs = build_feed(encodings, spec.kind)
        reference_ids = reference["input_ids"].numpy()
        if inputs["input_ids"].shape != reference_ids.shape:
            token_id_mismatches += len(chunk)
        else:
            mismatched_rows = np.any(inputs["input_ids"] != reference_ids, axis=1)
            token_id_mismatches += int(np.sum(mismatched_rows))

        reference_tensors = [reference[name] for name in inputs]
        with torch.no_grad():
            torch_outputs.append(wrapper(*reference_tensors).numpy())
        onnx_outputs.append(session.run([output_name], inputs)[0])

    expected = np.concatenate(torch_outputs)
    got = np.concatenate(onnx_outputs)
    result: dict[str, Any] = {
        "rows": len(firsts),
        "token_id_mismatches": token_id_mismatches,
        "max_difference": float(np.abs(expected - got).max()),
    }
    if spec.kind == EMBEDDER:
        result["min_cosine"] = float(np.min(np.sum(expected * got, axis=1)))
        changes, ties = ranking_changes(similarities(expected), similarities(got))
    else:
        changes, ties = ranking_changes(
            expected.reshape(RERANK_QUERIES, RERANK_GROUP),
            got.reshape(RERANK_QUERIES, RERANK_GROUP),
        )

    result["top_changes"] = changes
    result["top_ties"] = ties
    result["onnx_seconds_per_row"] = benchmark_latency(session, output_name, fast_tokenizer, spec.kind, firsts, seconds)
    result["onnx_megabytes"] = (bundle / "model.onnx").stat().st_size / BYTES_PER_MB
    return result


def write_bundle(name: str, spec: Spec, model_dir: Path, onnx: Path, out: Path) -> dict[str, Any]:
    """Copy ``onnx`` and ``tokenizer.json`` into ``out`` and write ``model.json``."""
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(onnx, out / "model.onnx")
    shutil.copyfile(model_dir / "tokenizer.json", out / "tokenizer.json")
    return write_config(name, spec, model_dir, out)


def write_config(name: str, spec: Spec, model_dir: Path, out: Path) -> dict[str, Any]:
    """Write ``model.json`` beside ``model.onnx`` using the ONNX file's SHA-256 prefix as ``model``."""
    config: dict[str, Any] = {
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
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--name",
        action="append",
        choices=sorted(MODELS),
        help="a model to export, every model when none is named",
    )
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--out", type=Path, default=Path("models/retrieval"))
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument(
        "--config-only",
        action="store_true",
        help="rewrite model.json beside each existing model.onnx, keeping its bytes and its id",
    )
    args = parser.parse_args(argv)

    rows = split_rows(args.dataset, "temporal_test")
    args.results.mkdir(parents=True, exist_ok=True)
    selected_models = args.name or sorted(MODELS)

    for name in selected_models:
        spec = MODELS[name]
        model_dir = Path(
            snapshot_download(
                spec.checkpoint,
                revision=spec.revision,
                allow_patterns=["*.json", "*.safetensors", "*.txt"],
            )
        )
        bundle_dir = args.out / name
        if args.config_only:
            print(json.dumps(write_config(name, spec, model_dir, bundle_dir), indent=2), flush=True)
            continue

        temp_onnx = args.out / f"{name}.onnx"
        export(model_dir, spec.kind, temp_onnx, spec.max_length)
        config = write_bundle(name, spec, model_dir, temp_onnx, bundle_dir)
        temp_onnx.unlink()

        parity = check(spec, bundle_dir, model_dir, rows)
        result = {**config, **parity}
        (args.results / f"retrieval_onnx_{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
