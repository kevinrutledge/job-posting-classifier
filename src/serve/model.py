"""The ONNX classifier the serving image runs, with the cascade rule that decides which reads it answers.

A bundle directory holds model.onnx, tokenizer.json, and serving.json, which carries the temperature and, for each lane
the cascade answers, the low and high thresholds. A posting in a lane serving.json names no thresholds for is deferred
without running the model, as an internship is, since the internship lane stays on Haiku. The model runs one posting
at a time: on two CPU threads, batch 1 ran at 0.71 seconds a posting with a 0.89 GiB peak, and batch 8 at 1.19
seconds with a 3.36 GiB peak, since padding a batch to its longest row adds attention work.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from encoder.text import MAX_LENGTH, model_text

__all__ = ["Classifier", "Decision", "serving_tokenizer", "decide", "BATCH"]

BATCH = 1


@dataclass(frozen=True)
class Decision:
    job_url: str
    decision: str
    probability: float | None


def serving_tokenizer(path: Path) -> Tokenizer:
    """Load tokenizer.json, truncating at the training length and padding a batch to its longest row."""
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.enable_truncation(max_length=MAX_LENGTH)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    return tokenizer


def decide(probability: float, low: float, high: float) -> str:
    if probability >= high:
        return "in_reach"
    if probability <= low:
        return "out_of_reach"
    return "defer"


class Classifier:
    def __init__(self, bundle: Path, threads: int) -> None:
        self.config = json.loads((bundle / "serving.json").read_text())
        self.tokenizer = serving_tokenizer(bundle / "tokenizer.json")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(bundle / "model.onnx"), options, providers=["CPUExecutionProvider"])

    @property
    def version(self) -> dict:
        """Return the model id and the labels it learned from, the fingerprints and the split cutoff."""
        return {key: self.config[key] for key in ("model", "fingerprints", "cutoff", "target_error")}

    def margins(self, texts: Sequence[str]) -> list[float]:
        """Return the logit margin, in reach minus out of reach, of each text."""
        margins: list[float] = []
        for start in range(0, len(texts), BATCH):
            encodings = self.tokenizer.encode_batch(list(texts[start:start + BATCH]))
            input_ids = np.array([encoding.ids for encoding in encodings], dtype=np.int64)
            attention_mask = np.array([encoding.attention_mask for encoding in encodings], dtype=np.int64)
            logits = self.session.run(["logits"], {"input_ids": input_ids, "attention_mask": attention_mask})[0]
            margins.extend((logits[:, 1] - logits[:, 0]).tolist())
        return margins

    def classify(self, postings: Sequence[dict]) -> list[Decision]:
        """Answer each posting in a cascaded lane from its probability, and defer the rest."""
        lanes = self.config["lanes"]
        scored = [posting for posting in postings if posting["lane"] in lanes]
        margins = self.margins([model_text(posting) for posting in scored])
        temperature = self.config["temperature"]
        probabilities = iter([float(1 / (1 + np.exp(-margin / temperature))) for margin in margins])
        decisions = []
        for posting in postings:
            if posting["lane"] not in lanes:
                decisions.append(Decision(posting["job_url"], "defer", None))
                continue
            probability = next(probabilities)
            low, high = lanes[posting["lane"]]["low"], lanes[posting["lane"]]["high"]
            decisions.append(Decision(posting["job_url"], decide(probability, low, high), probability))
        return decisions
