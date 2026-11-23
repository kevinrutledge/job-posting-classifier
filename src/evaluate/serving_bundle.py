"""Score the deployed serving bundle on a pinned dataset, so it is compared with the baselines on the same rows.

The PyTorch checkpoint the bundle came from is not kept, and the bundle is what the service answers with, so this reads
the ONNX model through serve.model.Classifier, the code the image runs. A row's probability is its logit margin through
the bundle's temperature, the number the served cascade thresholds. The decision threshold maximizes F1 on the dataset's
dev split, the same rule and rows the baselines choose theirs on. Train is not scored, since the bundle trained on part
of an earlier train split and the rows say nothing about how it generalizes. Each row's probability is kept by url in a
file of its own, so a paired comparison with another model reads them without the two hours the bundle takes to score.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from encoder.text import model_text
from evaluate.metrics import best_threshold
from evaluate.report import HAND_SETS, Row, format_table, report, split_rows
from serve.model import Classifier

__all__ = ["main", "probabilities", "score_bundle", "SPLITS", "THREADS"]

SPLITS = ("dev", "test", "temporal_test")
THREADS = 8


class Margins(Protocol):
    config: dict

    def margins(self, texts: Sequence[str]) -> list[float]: ...


def probabilities(classifier: Margins, rows: Sequence[Row]) -> np.ndarray:
    """Return each row's in-reach probability, its margin through the bundle's temperature."""
    margins = np.array(classifier.margins([model_text(row) for row in rows]), dtype=float)
    return 1 / (1 + np.exp(-margins / classifier.config["temperature"]))


def score_bundle(classifier: Margins, dataset: Path, evals: Path, splits: Sequence[str] = SPLITS,
                 hand_sets: Sequence[tuple[str, str]] = HAND_SETS) -> dict:
    """Return the bundle's run record: its model id, the dataset it read, the dev threshold, every row set's metrics,
    and each row's probability by url."""
    dev = split_rows(dataset, "dev")
    threshold = best_threshold([row["label"] for row in dev], probabilities(classifier, dev))
    cache: dict[str, float] = {}

    def scores(rows: list[Row]) -> list[float]:
        missing = [row for row in rows if row["job_url"] not in cache]
        if missing:
            cache.update(zip((row["job_url"] for row in missing), probabilities(classifier, missing).tolist(),
                             strict=True))
        return [cache[row["job_url"]] for row in rows]

    def predict(rows: list[Row]) -> list[bool]:
        return [score >= threshold for score in scores(rows)]

    manifest = json.loads((dataset / "manifest.json").read_text())
    return {
        "model": classifier.config["model"],
        "dataset": {key: manifest.get(key) for key in ("database", "database_sha256", "cutoff", "fingerprints",
                                                         "files", "code")},
        "threshold": threshold,
        "results": report(dataset, evals, predict, scores, splits=splits, hand_sets=hand_sets),
        "scores": cache,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path, default=Path("models/serving"))
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets/jobs-2026-11-22"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--out", type=Path, default=Path("data/results/serving_bundle.json"))
    parser.add_argument("--scores", type=Path, default=Path("data/results/serving_bundle_scores.json"))
    args = parser.parse_args(argv)
    run = score_bundle(Classifier(args.bundle, THREADS), args.dataset, args.evals)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps({"model": run["model"], "threshold": run["threshold"],
                                       "scores": run.pop("scores")}) + "\n")
    args.out.write_text(json.dumps(run, indent=2) + "\n")
    print(f"bundle {run['model']}, dev threshold {run['threshold']:.3f}")
    print(format_table(run["results"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
