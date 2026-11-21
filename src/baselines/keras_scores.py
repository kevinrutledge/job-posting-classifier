"""Score the saved Keras baseline on each split row by row, so its F1 gets an interval like the other models.

keras_tfidf.json keeps only the metrics, and an interval over duplicate groups needs each row's score. This loads the
saved model, scores the rows, and refuses to write unless the scores reproduce the stored predicted and true-positive
counts at the stored threshold on every split and lane, so the rows are the run the metrics came from.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import keras
import tensorflow as tf

from baselines.keras_tfidf import model_text
from evaluate.report import split_rows

__all__ = ["main"]

SPLITS = ("dev", "test", "temporal_test")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--model", type=Path, default=Path("models/keras_tfidf.keras"))
    parser.add_argument("--results", type=Path, default=Path("data/results/keras_tfidf.json"))
    parser.add_argument("--out", type=Path, default=Path("data/results/keras_scores.json"))
    args = parser.parse_args(argv)
    model = keras.models.load_model(args.model)
    stored = json.loads(args.results.read_text())
    threshold = stored["threshold"]
    out: dict[str, list[dict]] = {}
    for split in SPLITS:
        rows = split_rows(args.dataset, split)
        texts = tf.constant([model_text(row) for row in rows])
        scores = model.predict(texts, batch_size=256, verbose=0).reshape(-1).tolist()
        for lane in ("full_time", "internship"):
            pairs = [(row, score) for row, score in zip(rows, scores, strict=True) if row["lane"] == lane]
            predicted = sum(score >= threshold for _, score in pairs)
            true_positives = sum(score >= threshold and row["label"] for row, score in pairs)
            want = stored["results"][f"{split}/{lane}"]
            if (predicted, true_positives) != (want["predicted"], want["true_positives"]):
                raise SystemExit(f"{split}/{lane}: scored {predicted} predicted and {true_positives} true positives, "
                                 f"keras_tfidf.json has {want['predicted']} and {want['true_positives']}")
        out[split] = [{"job_url": row["job_url"], "lane": row["lane"], "label": row["label"], "score": score}
                      for row, score in zip(rows, scores, strict=True)]
    args.out.write_text(json.dumps({"threshold": threshold, **out}) + "\n")
    print(f"wrote {sum(len(rows) for rows in out.values())} scores at threshold {threshold:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
