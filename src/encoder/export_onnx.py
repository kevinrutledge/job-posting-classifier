"""Export the fine-tuned encoder to ONNX and verify serving parity against PyTorch.

Exports a dynamic-batch, dynamic-sequence logits graph and compares token IDs,
logit margins, and 1% full-time cascade decisions between transformers+PyTorch
and tokenizers+ONNX Runtime on CPU. Bundle packaging lives in ``serve``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from encoder.text import MAX_LENGTH, model_text
from evaluate.report import split_rows
from serve.model import decide, serving_tokenizer

__all__ = ["export", "main"]

CHECK_ROWS = 200
CHECK_BATCH = 8
TARGET = "0.01"
LANE = "full_time"

# Sample batch (>1) and sequence length (>1) so dynamo traces both dimensions as dynamic.
EXPORT_BATCH = 2
EXPORT_SEQUENCE = 64
MIN_EXPORT_SEQUENCE = 2


class Logits(torch.nn.Module):
    """Wrap a sequence classifier so ONNX export exposes a single ``logits`` tensor."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export(model_dir: Path, out: Path) -> None:
    """Export ``model_dir`` to a single-file ONNX graph at ``out`` with dynamic batch and sequence axes."""
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    input_ids = torch.ones((EXPORT_BATCH, EXPORT_SEQUENCE), dtype=torch.long)
    attention_mask = torch.ones((EXPORT_BATCH, EXPORT_SEQUENCE), dtype=torch.long)
    batch_dim = torch.export.Dim("batch", min=1)
    sequence_dim = torch.export.Dim("sequence", min=MIN_EXPORT_SEQUENCE, max=MAX_LENGTH)

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        Logits(model).eval(),
        (input_ids, attention_mask),
        str(out),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_shapes={
            "input_ids": {0: batch_dim, 1: sequence_dim},
            "attention_mask": {0: batch_dim, 1: sequence_dim},
        },
        dynamo=True,
        external_data=False,
    )


def calibrated_probability(margin: float, temperature: float) -> float:
    """Apply scalar temperature scaling and logistic sigmoid to a binary logit ``margin``."""
    return 1.0 / (1.0 + math.exp(-margin / temperature))


def check(model_dir: Path, onnx_path: Path, dataset: Path, cascade: Path) -> dict[str, Any]:
    """Compare PyTorch and ONNX Runtime token IDs, margins, decisions, and latency on temporal test."""
    full_time_rows = [row for row in split_rows(dataset, "temporal_test") if row["lane"] == LANE][:CHECK_ROWS]
    texts = [model_text(row) for row in full_time_rows]

    cascade_report = json.loads(cascade.read_text())
    temperature = float(cascade_report["temperature"])
    low, high = cascade_report["cascades"][TARGET]["thresholds"][LANE]

    reference_tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    fast_tokenizer = serving_tokenizer(model_dir / "tokenizer.json")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    token_id_mismatches = 0
    torch_margins: list[float] = []
    onnx_margins: list[float] = []
    onnx_seconds = 0.0

    for start in range(0, len(texts), CHECK_BATCH):
        chunk = texts[start : start + CHECK_BATCH]
        reference = reference_tokenizer(
            chunk,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="np",
        )
        encodings = fast_tokenizer.encode_batch(chunk)
        input_ids = np.array([encoding.ids for encoding in encodings], dtype=np.int64)
        attention_mask = np.array([encoding.attention_mask for encoding in encodings], dtype=np.int64)

        reference_ids = reference["input_ids"]
        if input_ids.shape != reference_ids.shape:
            token_id_mismatches += len(chunk)
        else:
            mismatched_rows = np.any(input_ids != reference_ids, axis=1)
            token_id_mismatches += int(np.sum(mismatched_rows))

        with torch.no_grad():
            torch_logits = model(
                input_ids=torch.from_numpy(reference_ids),
                attention_mask=torch.from_numpy(reference["attention_mask"]),
            ).logits.numpy()
        torch_margins.extend((torch_logits[:, 1] - torch_logits[:, 0]).tolist())

        started = time.perf_counter()
        onnx_logits = session.run(["logits"], {"input_ids": input_ids, "attention_mask": attention_mask})[0]
        onnx_seconds += time.perf_counter() - started
        onnx_margins.extend((onnx_logits[:, 1] - onnx_logits[:, 0]).tolist())

    differences = np.abs(np.array(torch_margins) - np.array(onnx_margins))
    decisions_differ = 0
    for torch_margin, onnx_margin in zip(torch_margins, onnx_margins, strict=True):
        torch_decision = decide(calibrated_probability(torch_margin, temperature), low, high)
        onnx_decision = decide(calibrated_probability(onnx_margin, temperature), low, high)
        if torch_decision != onnx_decision:
            decisions_differ += 1

    return {
        "rows": len(texts),
        "token_id_mismatches": token_id_mismatches,
        "max_margin_difference": float(differences.max()),
        "mean_margin_difference": float(differences.mean()),
        "decisions_differ": decisions_differ,
        "onnx_cpu_seconds_per_row": onnx_seconds / len(texts),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--model-dir", type=Path, default=Path("models/encoder"))
    parser.add_argument("--out", type=Path, default=Path("models/encoder.onnx"))
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--cascade", type=Path, default=Path("data/results/cascade.json"))
    parser.add_argument("--report", type=Path, default=Path("data/results/onnx_check.json"))
    args = parser.parse_args(argv)

    export(args.model_dir, args.out)
    result = check(args.model_dir, args.out, args.dataset, args.cascade)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
