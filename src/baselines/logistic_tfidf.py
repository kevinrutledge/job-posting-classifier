"""Train and evaluate the calibrated two-column TF-IDF logistic regression baseline.

Vectorizes lane-prefixed titles separately from truncated descriptions using
sublinear TF-IDF, selects ``C`` and n-gram range over a fixed grid by dev
PR-AUC, applies five-fold isotonic calibration on train, picks the
F1-maximizing dev threshold, and writes the joblib model and JSON report.
Leaves out class reweighting (which distorts calibrated probabilities) and
neural encoders.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict

import joblib
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from evaluate.metrics import best_threshold, calibration_error, ranking_metrics
from evaluate.report import Row, format_table, report, split_rows

__all__ = ["GRID", "Params", "calibrated", "fit", "main", "model_columns", "probabilities", "select"]

# Matches the description character window Haiku receives when labeling postings.
MAX_DESCRIPTION = 6000
LANE_TOKENS = {"full_time": "lanefulltime", "internship": "laneinternship"}
SEED = 0
# Terms appearing in only one posting carry no generalizable signal.
MIN_DF = 2
# High iteration cap ensures liblinear converges even at weak regularization (C=1000).
MAX_ITER = 5000
CALIBRATION_BINS = 15
CALIBRATION_FOLDS = 5
GRID_C_VALUES = (0.1, 1.0, 10.0, 100.0, 300.0, 1000.0)
GRID_MAX_NGRAMS = (1, 2)
MANIFEST_KEYS = ("database", "database_sha256", "cutoff", "fingerprints", "files", "code")


class Params(TypedDict):
    """Single grid point pairing inverse regularization strength ``c`` with n-gram bounds."""

    c: float
    ngrams: list[int]


GRID: tuple[Params, ...] = tuple(
    Params(c=regularization, ngrams=[1, max_ngram])
    for regularization in GRID_C_VALUES
    for max_ngram in GRID_MAX_NGRAMS
)


def model_columns(row: Row) -> tuple[str, str]:
    """Return ``(lane_and_title, truncated_description)`` inputs for the two TF-IDF columns."""
    lane_and_title = f"{LANE_TOKENS[row['lane']]} {row['title']}"
    truncated_description = row["description"][:MAX_DESCRIPTION]
    return lane_and_title, truncated_description


def features(rows: Sequence[Row]) -> np.ndarray:
    """Build the two-column object array expected by the ``ColumnTransformer``."""
    return np.array([model_columns(row) for row in rows], dtype=object)


def unfit(c: float, ngrams: Sequence[int]) -> Pipeline:
    """Return an unfitted two-column TF-IDF and ``LogisticRegression`` pipeline."""
    ngram_range = (ngrams[0], ngrams[1])

    # Vectorize title separately so short seniority keywords are not drowned out by long descriptions.
    title_vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=ngram_range, min_df=MIN_DF)
    description_vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=ngram_range, min_df=MIN_DF)
    columns = ColumnTransformer([("title", title_vectorizer, 0), ("description", description_vectorizer, 1)])
    classifier = LogisticRegression(C=c, solver="liblinear", max_iter=MAX_ITER, random_state=SEED)
    return make_pipeline(columns, classifier)


def labels_of(rows: Sequence[Row]) -> list[bool]:
    """Extract boolean labels from ``rows``."""
    return [bool(row["label"]) for row in rows]


def fit(rows: Sequence[Row], c: float, ngrams: Sequence[int]) -> Pipeline:
    """Fit the uncalibrated TF-IDF logistic regression pipeline on ``rows``."""
    return unfit(c, ngrams).fit(features(rows), labels_of(rows))


def calibrated(rows: Sequence[Row], c: float, ngrams: Sequence[int]) -> CalibratedClassifierCV:
    """Fit the pipeline with cross-validated isotonic calibration over ``CALIBRATION_FOLDS`` folds."""
    model = CalibratedClassifierCV(unfit(c, ngrams), method="isotonic", cv=CALIBRATION_FOLDS)
    return model.fit(features(rows), labels_of(rows))


def probabilities(model: BaseEstimator, rows: Sequence[Row]) -> np.ndarray:
    """Return predicted positive-class probabilities for ``rows``."""
    return model.predict_proba(features(rows))[:, 1]


def select(train: Sequence[Row], dev: Sequence[Row]) -> tuple[Params, list[dict[str, Any]]]:
    """Evaluate every point in ``GRID`` on ``dev`` PR-AUC and return ``(best_params, score_table)``."""
    dev_labels = labels_of(dev)
    scored: list[tuple[float, Params]] = []

    for params in GRID:
        model = fit(train, params["c"], params["ngrams"])
        dev_scores = probabilities(model, dev).tolist()
        pr_auc = ranking_metrics(dev_labels, dev_scores).pr_auc
        if pr_auc is None:
            score_value = float("nan")
        else:
            score_value = pr_auc
        scored.append((score_value, params))

    best_entry = max(scored, key=lambda entry: entry[0])
    best_params = best_entry[1]
    score_table = [{"params": params, "dev_pr_auc": pr_auc} for pr_auc, params in scored]
    return best_params, score_table


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training, calibrating, saving, and scoring the TF-IDF baseline."""
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets/jobs-2026-11-22"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--model", type=Path, default=Path("models/logistic_tfidf.joblib"))
    parser.add_argument("--out", type=Path, default=Path("data/results/logistic_tfidf.json"))
    args = parser.parse_args(argv)

    train_rows = split_rows(args.dataset, "train")
    dev_rows = split_rows(args.dataset, "dev")
    best_params, grid_scores = select(train_rows, dev_rows)
    dev_labels = labels_of(dev_rows)

    uncalibrated_model = fit(train_rows, best_params["c"], best_params["ngrams"])
    uncalibrated_probabilities = probabilities(uncalibrated_model, dev_rows).tolist()
    uncalibrated_error = calibration_error(uncalibrated_probabilities, dev_labels, CALIBRATION_BINS)

    model = calibrated(train_rows, best_params["c"], best_params["ngrams"])
    dev_probabilities = probabilities(model, dev_rows)
    threshold = best_threshold(dev_labels, dev_probabilities)
    calibrated_error = calibration_error(dev_probabilities.tolist(), dev_labels, CALIBRATION_BINS)

    def scores(rows: list[Row]) -> list[float]:
        return probabilities(model, rows).tolist()

    def predict(rows: list[Row]) -> list[bool]:
        return [bool(score >= threshold) for score in scores(rows)]

    results = report(args.dataset, args.evals, predict, scores)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    dataset_metadata = {key: manifest.get(key) for key in MANIFEST_KEYS}

    run: dict[str, Any] = {
        "seed": SEED,
        "dataset": dataset_metadata,
        "grid": grid_scores,
        "params": best_params,
        "threshold": threshold,
        "dev_calibration_error": {"uncalibrated": uncalibrated_error, "calibrated": calibrated_error},
        "results": results,
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run, indent=2) + "\n")

    print(
        f"picked C {best_params['c']} n-grams {best_params['ngrams']}, threshold {threshold:.3f}, "
        f"dev calibration error {uncalibrated_error:.4f} uncalibrated, {calibrated_error:.4f} calibrated"
    )
    print(format_table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
