"""Evaluate the deployed ONNX serving bundle on a pinned dataset and cache per-URL probabilities.

Runs inference through ``serve.model.Classifier``, converts logit margins via
the bundle's temperature, selects the F1-maximizing dev threshold, writes the
metrics report, and saves per-URL probabilities so downstream paired tests skip
re-running ONNX inference. Leaves out ``train`` scoring because the bundle
trained on an earlier train split.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from encoder.text import model_text
from evaluate.metrics import best_threshold
from evaluate.report import HAND_SETS, Row, format_table, report, split_rows
from serve.model import Classifier

__all__ = ["Margins", "SPLITS", "THREADS", "main", "probabilities", "score_bundle"]

# Omit train because the serving bundle trained on an earlier snapshot of train rows.
SPLITS = ("dev", "test", "temporal_test")
# Intra-op ONNX Runtime thread count for offline batch evaluation.
THREADS = 8
MANIFEST_KEYS = ("database", "database_sha256", "cutoff", "fingerprints", "files", "code")


class Margins(Protocol):
    """Minimal serving classifier interface needed to compute temperature-scaled probabilities."""

    config: dict[str, Any]

    def margins(self, texts: Sequence[str]) -> list[float]: ...


def probabilities(classifier: Margins, rows: Sequence[Row]) -> np.ndarray:
    """Return temperature-scaled in-reach probabilities for ``rows``."""
    formatted_texts = [model_text(row) for row in rows]
    margins = np.array(classifier.margins(formatted_texts), dtype=float)
    temperature = classifier.config["temperature"]
    return 1.0 / (1.0 + np.exp(-margins / temperature))


def score_bundle(
    classifier: Margins,
    dataset: Path,
    evals: Path,
    splits: Sequence[str] = SPLITS,
    hand_sets: Sequence[tuple[str, str]] = HAND_SETS,
) -> dict[str, Any]:
    """Score ``classifier`` on ``splits`` and ``hand_sets`` using a dev-tuned F1 threshold.

    Returns the run metadata, dev threshold, per-subset metrics, and cached
    ``job_url -> probability`` mapping.
    """
    dev_rows = split_rows(dataset, "dev")
    dev_labels = [row["label"] for row in dev_rows]
    dev_probabilities = probabilities(classifier, dev_rows)
    threshold = best_threshold(dev_labels, dev_probabilities)
    probability_cache: dict[str, float] = {}

    def scores(rows: list[Row]) -> list[float]:
        uncached_rows = [row for row in rows if row["job_url"] not in probability_cache]
        if uncached_rows:
            computed = probabilities(classifier, uncached_rows).tolist()
            for row, score in zip(uncached_rows, computed, strict=True):
                probability_cache[row["job_url"]] = score
        return [probability_cache[row["job_url"]] for row in rows]

    def predict(rows: list[Row]) -> list[bool]:
        return [score >= threshold for score in scores(rows)]

    results = report(dataset, evals, predict, scores, splits=splits, hand_sets=hand_sets)
    manifest = json.loads((dataset / "manifest.json").read_text())
    dataset_metadata = {key: manifest.get(key) for key in MANIFEST_KEYS}
    return {
        "model": classifier.config["model"],
        "dataset": dataset_metadata,
        "threshold": threshold,
        "results": results,
        "scores": probability_cache,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for evaluating the serving bundle and saving metrics plus cached scores."""
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("--bundle", type=Path, default=Path("models/serving"))
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets/jobs-2026-11-22"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--out", type=Path, default=Path("data/results/serving_bundle.json"))
    parser.add_argument("--scores", type=Path, default=Path("data/results/serving_bundle_scores.json"))
    args = parser.parse_args(argv)

    classifier = Classifier(args.bundle, THREADS)
    run = score_bundle(classifier, args.dataset, args.evals)
    cached_scores = run.pop("scores")
    scores_payload = {
        "model": run["model"],
        "threshold": run["threshold"],
        "scores": cached_scores,
    }

    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores_payload) + "\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run, indent=2) + "\n")

    print(f"bundle {run['model']}, dev threshold {run['threshold']:.3f}")
    print(format_table(run["results"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
