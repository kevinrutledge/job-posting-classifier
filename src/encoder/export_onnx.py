"""Export the fine-tuned encoder to ONNX and check the serving path against the training path.

The graph takes input_ids and attention_mask, dynamic in the batch and the sequence, and returns the two logits. The
check scores the same rows two ways, through transformers' tokenizer and PyTorch on CPU, and through the tokenizers
library reading tokenizer.json and ONNX Runtime on CPU, which is what the serving image runs. It compares the token
ids, the logit margins, and the full-time cascade's decisions at the thresholds the cascade report chose for the 1%
target, and times ONNX Runtime per row.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from encoder.train import MAX_LENGTH, model_text
from evaluate.report import split_rows

__all__ = ["main", "export", "serving_tokenizer", "decide"]

CHECK_ROWS = 200
CHECK_BATCH = 8
TARGET = "0.01"


class Logits(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export(model_dir: Path, out: Path) -> None:
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    input_ids = torch.ones((2, 64), dtype=torch.long)
    attention_mask = torch.ones((2, 64), dtype=torch.long)
    batch = torch.export.Dim("batch", min=1)
    sequence = torch.export.Dim("sequence", min=2, max=MAX_LENGTH)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        Logits(model),
        (input_ids, attention_mask),
        str(out),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_shapes={"input_ids": {0: batch, 1: sequence}, "attention_mask": {0: batch, 1: sequence}},
        dynamo=True,
        external_data=False,
    )


def serving_tokenizer(model_dir: Path) -> Tokenizer:
    """Load tokenizer.json the way the serving image does, truncating at the training length and padding a batch."""
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=MAX_LENGTH)
    pad_id = tokenizer.token_to_id("[PAD]")
    tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")
    return tokenizer


def decide(probability: float, low: float, high: float) -> str:
    if probability >= high:
        return "in_reach"
    if probability <= low:
        return "out_of_reach"
    return "defer"


def check(model_dir: Path, onnx_path: Path, dataset: Path, cascade: Path) -> dict:
    rows = split_rows(dataset, "temporal_test")
    rows = [row for row in rows if row["lane"] == "full_time"][:CHECK_ROWS]
    texts = [model_text(row) for row in rows]
    run = json.loads(cascade.read_text())
    temperature = run["temperature"]
    low, high = run["cascades"][TARGET]["thresholds"]["full_time"]

    reference_tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    tokenizer = serving_tokenizer(model_dir)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    id_mismatches = 0
    torch_margins: list[float] = []
    onnx_margins: list[float] = []
    onnx_seconds = 0.0
    for start in range(0, len(texts), CHECK_BATCH):
        chunk = texts[start:start + CHECK_BATCH]
        reference = reference_tokenizer(chunk, truncation=True, max_length=MAX_LENGTH, padding=True,
                                        return_tensors="np")
        encodings = tokenizer.encode_batch(chunk)
        input_ids = np.array([encoding.ids for encoding in encodings], dtype=np.int64)
        attention_mask = np.array([encoding.attention_mask for encoding in encodings], dtype=np.int64)
        if input_ids.shape != reference["input_ids"].shape:
            id_mismatches += len(chunk)
        else:
            id_mismatches += int(np.sum(np.any(input_ids != reference["input_ids"], axis=1)))
        with torch.no_grad():
            logits = model(input_ids=torch.from_numpy(reference["input_ids"]),
                           attention_mask=torch.from_numpy(reference["attention_mask"])).logits.numpy()
        torch_margins.extend((logits[:, 1] - logits[:, 0]).tolist())
        started = time.perf_counter()
        onnx_logits = session.run(["logits"], {"input_ids": input_ids, "attention_mask": attention_mask})[0]
        onnx_seconds += time.perf_counter() - started
        onnx_margins.extend((onnx_logits[:, 1] - onnx_logits[:, 0]).tolist())

    differences = np.abs(np.array(torch_margins) - np.array(onnx_margins))
    decisions_differ = 0
    for torch_margin, onnx_margin in zip(torch_margins, onnx_margins, strict=True):
        torch_decision = decide(1 / (1 + np.exp(-torch_margin / temperature)), low, high)
        onnx_decision = decide(1 / (1 + np.exp(-onnx_margin / temperature)), low, high)
        if torch_decision != onnx_decision:
            decisions_differ += 1
    return {
        "rows": len(texts),
        "token_id_mismatches": id_mismatches,
        "max_margin_difference": float(differences.max()),
        "mean_margin_difference": float(differences.mean()),
        "decisions_differ": decisions_differ,
        "onnx_cpu_seconds_per_row": onnx_seconds / len(texts),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, default=Path("models/encoder"))
    parser.add_argument("--out", type=Path, default=Path("models/encoder.onnx"))
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--cascade", type=Path, default=Path("data/results/cascade.json"))
    parser.add_argument("--report", type=Path, default=Path("data/results/onnx_check.json"))
    args = parser.parse_args(argv)
    export(args.model_dir, args.out)
    result = check(args.model_dir, args.out, args.dataset, args.cascade)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
