"""Fit an interpretable full-time logistic regression model over policy-defined features.

Extracts the stated experience floor (encoded as an unconstrained cubic B-spline
with quantile knots) and five binary policy flags, checks floor monotonicity via
group-bootstrapped rise intervals, and writes the joblib model plus a JSON
report of curves, odds ratios, and full-time metrics. Leaves out internship rows
and open-vocabulary text features.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import SplineTransformer

from baselines.title_rule import SENIOR, names_level
from encoder.floor_check import stated_floors
from evaluate.metrics import best_threshold, binary_metrics, calibration_error, ranking_metrics
from evaluate.report import Row, hand_rows, read_jsonl, split_rows

__all__ = [
    "CAP",
    "FLAGS",
    "fit",
    "floor_curve",
    "main",
    "policy_features",
    "probabilities",
    "rise_intervals",
    "rises",
]

# Matches the description character window Haiku receives when labeling postings.
MAX_DESCRIPTION = 6000
LANE = "full_time"
# Floors from 12 to 15 are sparse in train, so values above CAP share the last spline knot.
CAP = 12
KNOTS = 5
SPLINE_DEGREE = 3
C = 1.0
MAX_ITER = 5000
SEED = 0
RESAMPLES = 1000
CALIBRATION_BINS = 15
INTERVAL_PERCENTILES = (2.5, 97.5)
EVAL_SPLITS = ("dev", "test", "temporal_test")
MANIFEST_KEYS = ("database", "database_sha256", "cutoff", "files", "code")
FLAGS = ("no_floor", "title_level", "body_senior", "graduate_degree", "new_grad")

# Matches the lower-level terms highlighted in the pipeline's labeling UI, including plurals.
NEW_GRAD = re.compile(
    r"\b(?:new[- ]grads?|new graduates?|recent graduates?|university graduates?|early[- ]career|"
    r"entry[- ]level|campus hires?)\b",
    flags=re.IGNORECASE,
)
GRADUATE = re.compile(r"(?i:\bmaster['\u2019]?s\b|\bph\.?\s?d\b|\bdoctorate\b)|\bMS\b")


def policy_features(row: Row) -> list[float]:
    """Return ``[capped_floor, *flag_values]`` ordered by ``FLAGS``."""
    title = row["title"]
    description = row["description"][:MAX_DESCRIPTION]
    floors = stated_floors(description)
    if floors:
        capped_floor = min(max(floors), CAP)
    else:
        capped_floor = 0

    no_floor = not floors
    title_level = names_level(title)
    body_senior = SENIOR.search(description) is not None
    graduate_degree = GRADUATE.search(description) is not None
    title_has_new_grad = NEW_GRAD.search(title) is not None
    body_has_new_grad = NEW_GRAD.search(description) is not None
    new_grad = title_has_new_grad or body_has_new_grad

    flag_values = (no_floor, title_level, body_senior, graduate_degree, new_grad)
    return [float(capped_floor), *(float(flag) for flag in flag_values)]


def matrix(rows: Sequence[Row]) -> np.ndarray:
    """Build the ``(n_rows, 1 + len(FLAGS))`` numeric feature matrix for ``rows``."""
    return np.array([policy_features(row) for row in rows])


def knots_of(features: np.ndarray) -> np.ndarray:
    """Return unique quantile knots over rows that state a floor, shaped ``(n_knots, 1)``."""
    stated_mask = features[:, 1] == 0
    stated_floors_column = features[stated_mask, 0]
    quantile_levels = np.linspace(0, 1, KNOTS)
    quantiles = np.quantile(stated_floors_column, quantile_levels)
    return np.unique(quantiles).reshape(-1, 1)


def fit_features(features: np.ndarray, labels: np.ndarray, knots: np.ndarray) -> Pipeline:
    """Fit the spline + passthrough flags logistic regression pipeline on precomputed arrays."""
    # Keep the spline unconstrained so monotonicity is tested empirically rather than enforced by construction.
    floor_spline = SplineTransformer(knots=knots, degree=SPLINE_DEGREE, extrapolation="linear")
    flag_indices = list(range(1, 1 + len(FLAGS)))
    columns = ColumnTransformer([("floor", floor_spline, [0]), ("flags", "passthrough", flag_indices)])
    classifier = LogisticRegression(C=C, max_iter=MAX_ITER, random_state=SEED)
    return make_pipeline(columns, classifier).fit(features, labels)


def fit(rows: Sequence[Row]) -> Pipeline:
    """Extract policy features from ``rows`` and fit the logistic regression pipeline."""
    feature_matrix = matrix(rows)
    labels = np.array([bool(row["label"]) for row in rows])
    knots = knots_of(feature_matrix)
    return fit_features(feature_matrix, labels, knots)


def probabilities(model: Pipeline, rows: Sequence[Row]) -> np.ndarray:
    """Return predicted positive-class probabilities for ``rows``."""
    return model.predict_proba(matrix(rows))[:, 1]


def floor_curve(model: Pipeline) -> list[float]:
    """Return the spline log-odds contribution at integer floors ``0..CAP``, shifted to ``0`` at floor 0."""
    spline = model[0].named_transformers_["floor"]
    spline_weights = model[-1].coef_[0][: spline.n_features_out_]
    floor_grid = np.arange(CAP + 1, dtype=float).reshape(-1, 1)
    log_odds = spline.transform(floor_grid) @ spline_weights
    return (log_odds - log_odds[0]).tolist()


def rises(curve: Sequence[float]) -> list[tuple[int, int]]:
    """Return ``(start, end)`` pairs for each strictly increasing run in ``curve``."""
    found: list[tuple[int, int]] = []
    floor = 0
    while floor < len(curve) - 1:
        if curve[floor + 1] <= curve[floor]:
            floor += 1
            continue

        start = floor
        while floor < len(curve) - 1 and curve[floor + 1] > curve[floor]:
            floor += 1
        found.append((start, floor))

    return found


def rise_intervals(
    features: np.ndarray,
    labels: np.ndarray,
    groups: Sequence[int],
    knots: np.ndarray,
    runs: Sequence[tuple[int, int]],
    resamples: int = RESAMPLES,
) -> list[dict[str, Any]]:
    """Refit on group-bootstrap draws and return median and 95% intervals for each rise in ``runs``."""
    members_by_group: dict[int, list[int]] = defaultdict(list)
    for row_index, group_id in enumerate(groups):
        members_by_group[group_id].append(row_index)

    group_keys = sorted(members_by_group)
    group_count = len(group_keys)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, group_count, size=(resamples, group_count))

    curves: list[list[float]] = []
    for draw in draws:
        selected_groups = [members_by_group[group_keys[group_position]] for group_position in draw]
        sampled_indices = np.concatenate(selected_groups)
        refit = fit_features(features[sampled_indices], labels[sampled_indices], knots)
        curves.append(floor_curve(refit))

    sampled_curves = np.array(curves)
    intervals: list[dict[str, Any]] = []
    for start, end in runs:
        rise_deltas = sampled_curves[:, end] - sampled_curves[:, start]
        low, high = np.percentile(rise_deltas, INTERVAL_PERCENTILES)
        intervals.append(
            {
                "from": start,
                "to": end,
                "median": float(np.median(rise_deltas)),
                "low": float(low),
                "high": float(high),
            }
        )
    return intervals


def scored(labels: list[bool], predicted_probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    """Combine binary metrics at ``threshold`` with ranking metrics for a scored row subset."""
    predictions = (predicted_probabilities >= threshold).tolist()
    binary = binary_metrics(labels, predictions)
    ranking = ranking_metrics(labels, predicted_probabilities.tolist())
    return {**vars(binary), **vars(ranking)}


def print_summary(run: dict[str, Any]) -> None:
    """Print knots, floor curve, rise intervals, odds ratios, and subset metrics to stdout."""
    print(
        f"knots {run['knots']}, threshold {run['threshold']:.3f}, "
        f"dev calibration error {run['dev_calibration_error']:.4f}"
    )

    curve_summary = " ".join(f"{floor}:{value:+.2f}" for floor, value in enumerate(run["floor_curve"]))
    print(f"floor log-odds from 0: {curve_summary}")

    for interval in run["floor_rises"]:
        print(
            f"rise {interval['from']} to {interval['to']}: {interval['median']:+.2f} "
            f"[{interval['low']:+.2f}, {interval['high']:+.2f}]"
        )
    print(f"floor passes: {run['floor_passes']}")

    odds_summary = " ".join(f"{flag} {ratio:.2f}" for flag, ratio in run["odds_ratios"].items())
    print(f"odds ratios: {odds_summary}")

    for subset_name, metrics in run["results"].items():
        print(
            f"{subset_name:<28} n {metrics['rows']:>5}  P {metrics['precision']:.3f}  R {metrics['recall']:.3f}  "
            f"F1 {metrics['f1']:.3f}  ROC {metrics['roc_auc']:.3f}  PR {metrics['pr_auc']:.3f}"
        )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for fitting, checking, saving, and reporting the policy logistic model."""
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets/jobs-2026-11-22"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--model", type=Path, default=Path("models/policy_logistic.joblib"))
    parser.add_argument("--out", type=Path, default=Path("data/results/policy_logistic.json"))
    args = parser.parse_args(argv)

    train_rows = [row for row in split_rows(args.dataset, "train") if row["lane"] == LANE]
    train_records = read_jsonl(args.dataset / "train.jsonl")
    train_groups = [record["group"] for record in train_records if record["lane"] == LANE]
    dev_rows = [row for row in split_rows(args.dataset, "dev") if row["lane"] == LANE]

    model = fit(train_rows)
    dev_labels = [bool(row["label"]) for row in dev_rows]
    dev_probabilities = probabilities(model, dev_rows)
    threshold = best_threshold(dev_labels, dev_probabilities)

    curve = floor_curve(model)
    train_features = matrix(train_rows)
    train_labels = np.array([bool(row["label"]) for row in train_rows])
    knots = knots_of(train_features)
    intervals = rise_intervals(train_features, train_labels, train_groups, knots, rises(curve))
    flag_weights = model[-1].coef_[0][-len(FLAGS) :]

    results: dict[str, dict[str, Any]] = {}
    for split_name in EVAL_SPLITS:
        full_time_rows = [row for row in split_rows(args.dataset, split_name) if row["lane"] == LANE]
        hard_rows = [row for row in full_time_rows if not names_level(row["title"])]
        for subset_label, subset in (("full_time", full_time_rows), ("full_time_hard", hard_rows)):
            subset_labels = [bool(row["label"]) for row in subset]
            subset_probabilities = probabilities(model, subset)
            results[f"{split_name}/{subset_label}"] = scored(subset_labels, subset_probabilities, threshold)

    hand = hand_rows(args.evals, "full_time.jsonl", LANE)
    hand_labels = [bool(row["label"]) for row in hand]
    results["hand/full_time"] = scored(hand_labels, probabilities(model, hand), threshold)

    manifest = json.loads((args.dataset / "manifest.json").read_text())
    dataset_metadata = {key: manifest.get(key) for key in MANIFEST_KEYS}
    dev_calibration_error = calibration_error(dev_probabilities.tolist(), dev_labels, CALIBRATION_BINS)
    floor_passes = all(interval["low"] <= 0 for interval in intervals)
    odds_ratios = {flag: float(np.exp(weight)) for flag, weight in zip(FLAGS, flag_weights, strict=True)}

    run: dict[str, Any] = {
        "seed": SEED,
        "dataset": dataset_metadata,
        "c": C,
        "knots": knots.ravel().tolist(),
        "threshold": threshold,
        "dev_calibration_error": dev_calibration_error,
        "floor_curve": curve,
        "resamples": RESAMPLES,
        "floor_rises": intervals,
        "floor_passes": floor_passes,
        "odds_ratios": odds_ratios,
        "results": results,
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run, indent=2) + "\n")

    print_summary(run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
