"""ONNX Runtime seniority classifier and calibrated confidence-cascade decision logic.

Bundle creation lives in ``serve.bundle`` and HTTP routing lives in ``serve.app``;
this module loads ``model.onnx``, ``tokenizer.json``, and ``serving.json`` and
decides ``in_reach``, ``out_of_reach``, or ``defer`` per posting.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from encoder.text import MAX_LENGTH, model_text

__all__ = ["BATCH", "Classifier", "Decision", "decide", "serving_tokenizer"]

# Batch 1 ran faster per posting and at a quarter of batch 8's memory on 2 CPU threads because padding adds attention work.
BATCH = 1


@dataclass(frozen=True)
class Decision:
    job_url: str
    decision: str
    probability: float | None


def serving_tokenizer(path: Path) -> Tokenizer:
    """Load ``tokenizer.json`` configured to truncate at ``MAX_LENGTH`` and pad with ``[PAD]``."""
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.enable_truncation(max_length=MAX_LENGTH)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    return tokenizer


def decide(probability: float, low: float, high: float) -> str:
    """Map a calibrated probability against cascade bounds to ``in_reach``, ``out_of_reach``, or ``defer``."""
    if probability >= high:
        return "in_reach"
    if probability <= low:
        return "out_of_reach"
    return "defer"


def scaled_probability(margin: float, temperature: float) -> float:
    return 1.0 / (1.0 + math.exp(-margin / temperature))


class Classifier:
    def __init__(self, bundle: Path, threads: int) -> None:
        self.config: dict[str, Any] = json.loads((bundle / "serving.json").read_text())
        self.tokenizer = serving_tokenizer(bundle / "tokenizer.json")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(bundle / "model.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )

    @property
    def version(self) -> dict[str, Any]:
        """Return the model hash, label fingerprints, split cutoff, and cascade error target."""
        return {key: self.config[key] for key in ("model", "fingerprints", "cutoff", "target_error")}

    def margins(self, texts: Sequence[str]) -> list[float]:
        """Return the positive-minus-negative logit margin for each text."""
        margins: list[float] = []
        for start in range(0, len(texts), BATCH):
            batch_texts = list(texts[start : start + BATCH])
            encodings = self.tokenizer.encode_batch(batch_texts)
            inputs = {
                "input_ids": np.array([enc.ids for enc in encodings], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask for enc in encodings], dtype=np.int64),
            }
            logits = self.session.run(["logits"], inputs)[0]
            margins.extend((logits[:, 1] - logits[:, 0]).tolist())
        return margins

    def classify(self, postings: Sequence[dict[str, Any]]) -> list[Decision]:
        """Classify postings in cascaded lanes and defer all other lanes without invoking ONNX."""
        lanes: dict[str, dict[str, float]] = self.config["lanes"]
        temperature = float(self.config["temperature"])

        scored_postings = [posting for posting in postings if posting["lane"] in lanes]
        scored_margins = self.margins([model_text(posting) for posting in scored_postings])
        probability_iter = iter(scaled_probability(margin, temperature) for margin in scored_margins)

        decisions: list[Decision] = []
        for posting in postings:
            lane = posting["lane"]
            if lane not in lanes:
                decisions.append(Decision(job_url=posting["job_url"], decision="defer", probability=None))
                continue
            probability = next(probability_iter)
            lane_bounds = lanes[lane]
            verdict = decide(probability, lane_bounds["low"], lane_bounds["high"])
            decisions.append(Decision(job_url=posting["job_url"], decision=verdict, probability=probability))
        return decisions
