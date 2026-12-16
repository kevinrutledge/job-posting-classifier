"""Export per-row probabilities from the saved Keras TF-IDF baseline for bootstrap intervals.

Loads the saved ``.keras`` model, scores ``dev``, ``test``, and
``temporal_test`` row by row, and aborts unless predicted and true-positive
counts reproduce ``keras_tfidf.json`` at its stored threshold on every split
and lane. Leaves out model training and threshold selection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import keras
import tensorflow as tf

from baselines.keras_tfidf import model_text
from evaluate.report import Row, split_rows

__all__ = ["main"]

SPLITS = ("dev", "test", "temporal_test")
LANES = ("full_time", "internship")
INFERENCE_BATCH = 256


def verify_split_counts(
    split_name: str,
    rows: list[Row],
    scores: list[float],
    threshold: float,
    stored_results: dict[str, dict[str, Any]],
) -> None:
    """Exit with an error if per-lane predicted or true-positive counts differ from ``stored_results``."""
    for lane in LANES:
        predicted_count = 0
        true_positive_count = 0
        for row, score in zip(rows, scores, strict=True):
            if row["lane"] != lane:
                continue
            if score < threshold:
                continue
            predicted_count += 1
            if row["label"]:
                true_positive_count += 1

        expected = stored_results[f"{split_name}/{lane}"]
        scored_counts = (predicted_count, true_positive_count)
        expected_counts = (expected["predicted"], expected["true_positives"])
        if scored_counts != expected_counts:
            raise SystemExit(
                f"{split_name}/{lane}: scored {predicted_count} predicted and {true_positive_count} true positives, "
                f"keras_tfidf.json has {expected['predicted']} and {expected['true_positives']}"
            )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for exporting verified per-row Keras baseline scores."""
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--model", type=Path, default=Path("models/keras_tfidf.keras"))
    parser.add_argument("--results", type=Path, default=Path("data/results/keras_tfidf.json"))
    parser.add_argument("--out", type=Path, default=Path("data/results/keras_scores.json"))
    args = parser.parse_args(argv)

    model = keras.models.load_model(args.model)
    stored = json.loads(args.results.read_text())
    threshold = stored["threshold"]

    scores_by_split: dict[str, list[dict[str, Any]]] = {}
    for split_name in SPLITS:
        rows = split_rows(args.dataset, split_name)
        texts = tf.constant([model_text(row) for row in rows])
        raw_predictions = model.predict(texts, batch_size=INFERENCE_BATCH, verbose=0)
        scores = raw_predictions.reshape(-1).tolist()

        verify_split_counts(split_name, rows, scores, threshold, stored["results"])

        split_records: list[dict[str, Any]] = []
        for row, score in zip(rows, scores, strict=True):
            split_records.append(
                {
                    "job_url": row["job_url"],
                    "lane": row["lane"],
                    "label": row["label"],
                    "score": score,
                }
            )
        scores_by_split[split_name] = split_records

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"threshold": threshold, **scores_by_split}) + "\n")
    total_scored = sum(len(records) for records in scores_by_split.values())
    print(f"wrote {total_scored} scores at threshold {threshold:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
