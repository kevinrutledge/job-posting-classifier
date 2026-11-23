"""Train the classical baseline, TF-IDF features into logistic regression, and score it on every row set the repo reports.

The TensorFlow baseline scored below the title rule on full-time F1, so the encoder's lead over it says little. This model
reads the same text, the lane as a leading token, the title, and the first 6,000 characters of the description, so a
difference between the two baselines is the model and not the input. It follows scikit-learn's guidance for linear
models on text: sublinear term frequency, and no class weights, since reweighting the classes shifts the predicted
probabilities. The regularization strength and the n-gram range are chosen on dev PR-AUC over a fixed grid, the tuning
budget, so the search cannot run on. The decision threshold maximizes F1 on dev, the rule every model here reports
under, and the calibration error on dev is reported, since a logistic model is often calibrated as fit and is
recalibrated only if the error says so. The run names the pinned dataset it read, so the result traces to committed bytes.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from evaluate.metrics import best_threshold, calibration_error, ranking_metrics
from evaluate.report import Row, format_table, report, split_rows

__all__ = ["main", "model_text", "fit", "select", "GRID"]

MAX_DESCRIPTION = 6000
LANE_TOKENS = {"full_time": "lanefulltime", "internship": "laneinternship"}
SEED = 0
# a term in a single posting carries no pattern to learn
MIN_DF = 2
CALIBRATION_BINS = 15


class Params(TypedDict):
    c: float
    ngrams: list[int]


GRID: tuple[Params, ...] = tuple(Params(c=c, ngrams=[1, top]) for c in (0.1, 1.0, 10.0, 100.0) for top in (1, 2))


def model_text(row: Row) -> str:
    return f"{LANE_TOKENS[row['lane']]} {row['title']}\n{row['description'][:MAX_DESCRIPTION]}"


def fit(rows: Sequence[Row], c: float, ngrams: Sequence[int]) -> Pipeline:
    """Fit the vectorizer and the logistic regression on the rows."""
    model = make_pipeline(
        TfidfVectorizer(sublinear_tf=True, ngram_range=(ngrams[0], ngrams[1]), min_df=MIN_DF),
        LogisticRegression(C=c, solver="liblinear", max_iter=5000, random_state=SEED),
    )
    model.fit([model_text(row) for row in rows], [bool(row["label"]) for row in rows])
    return model


def probabilities(model: Pipeline, rows: Sequence[Row]) -> np.ndarray:
    return model.predict_proba([model_text(row) for row in rows])[:, 1]


def select(train: Sequence[Row], dev: Sequence[Row]) -> tuple[Params, list[dict]]:
    """Fit every grid point on train and return the one with the best dev PR-AUC, with every point's score."""
    labels = [bool(row["label"]) for row in dev]
    scored: list[tuple[float, Params]] = []
    for params in GRID:
        model = fit(train, params["c"], params["ngrams"])
        pr_auc = ranking_metrics(labels, probabilities(model, dev).tolist()).pr_auc
        scored.append((pr_auc if pr_auc is not None else float("nan"), params))
    best = max(scored, key=lambda entry: entry[0])[1]
    return best, [{"params": params, "dev_pr_auc": pr_auc} for pr_auc, params in scored]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets/jobs-2026-11-22"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--model", type=Path, default=Path("models/logistic_tfidf.joblib"))
    parser.add_argument("--out", type=Path, default=Path("data/results/logistic_tfidf.json"))
    args = parser.parse_args(argv)

    train = split_rows(args.dataset, "train")
    dev = split_rows(args.dataset, "dev")
    params, table = select(train, dev)
    model = fit(train, params["c"], params["ngrams"])
    dev_probabilities = probabilities(model, dev)
    dev_labels = [bool(row["label"]) for row in dev]
    threshold = best_threshold(dev_labels, dev_probabilities)

    def scores(rows: list[Row]) -> list[float]:
        return probabilities(model, rows).tolist()

    def predict(rows: list[Row]) -> list[bool]:
        return [bool(score >= threshold) for score in scores(rows)]

    results = report(args.dataset, args.evals, predict, scores)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    run = {
        "seed": SEED,
        "dataset": {key: manifest.get(key) for key in ("database", "database_sha256", "cutoff", "fingerprints",
                                                         "files", "code")},
        "grid": table,
        "params": params,
        "threshold": threshold,
        "dev_calibration_error": calibration_error(dev_probabilities.tolist(), dev_labels, CALIBRATION_BINS),
        "results": results,
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run, indent=2) + "\n")
    print(f"picked C {params['c']} n-grams {params['ngrams']}, threshold {threshold:.3f}, "
          f"dev calibration error {run['dev_calibration_error']:.4f}")
    print(format_table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
