"""Fit logistic regression on the terms the labeling policy judges, so each term's effect on a full-time label is read.

The policy puts a full-time role in reach when its stated floor is five years or fewer and out when it names a senior
level or requires a graduate degree. The features are those terms read from the text Haiku read: the largest years
count stated near the word experience, from the same reader the floor CheckList uses, a flag for a posting stating none,
the title rule's level read, senior words and new-grad words in the body, and graduate-degree words. The floor's
in-reach rate on train is flat to five years and falls at six, so a linear term misfits it, and cutting it into bins
costs predictive performance (Collins et al. 2016), so it enters as a cubic B-spline with knots at the
quantiles of the floors train states. The fit is left unconstrained, since a constrained fit passes a monotonicity check
by construction. Each rise in the fitted floor curve, from a local minimum to the next local maximum, is refit on
bootstrap draws of train's duplicate groups, and the floor passes when no rise's 95 percent interval sits above zero, so
a wiggle the data does not support is not read as the model rewarding more years. The run records the curve, each rise's
interval, each flag's odds ratio, and the metrics on the full-time rows and the hard rows at the F1-best dev threshold.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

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

__all__ = ["main", "policy_features", "fit", "floor_curve", "rises", "rise_intervals", "FLAGS", "CAP"]

MAX_DESCRIPTION = 6000
LANE = "full_time"
# floors from 12 to 15 are few in train, so they share the spline's last knot
CAP = 12
KNOTS = 5
C = 1.0
SEED = 0
RESAMPLES = 1000
CALIBRATION_BINS = 15
FLAGS = ("no_floor", "title_level", "body_senior", "graduate_degree", "new_grad")
# the lower-level words the pipeline's label page marks, plurals included, which the title rule's pattern leaves out
NEW_GRAD = re.compile(r"\b(?:new[- ]grads?|new graduates?|recent graduates?|university graduates?|early[- ]career|"
                      r"entry[- ]level|campus hires?)\b", flags=re.IGNORECASE)
GRADUATE = re.compile(r"(?i:\bmaster['\u2019]?s\b|\bph\.?\s?d\b|\bdoctorate\b)|\bMS\b")


def policy_features(row: Row) -> list[float]:
    """Return the floor, capped, then each flag in FLAGS order."""
    text = row["description"][:MAX_DESCRIPTION]
    floors = stated_floors(text)
    floor = min(max(floors), CAP) if floors else 0
    new_grad = NEW_GRAD.search(row["title"]) is not None or NEW_GRAD.search(text) is not None
    flags = (not floors, names_level(row["title"]), SENIOR.search(text) is not None,
             GRADUATE.search(text) is not None, new_grad)
    return [float(floor), *(float(flag) for flag in flags)]


def matrix(rows: Sequence[Row]) -> np.ndarray:
    return np.array([policy_features(row) for row in rows])


def knots_of(features: np.ndarray) -> np.ndarray:
    """Return knots at the quantiles of the floors the rows state, as the column SplineTransformer takes."""
    stated = features[features[:, 1] == 0, 0]
    return np.unique(np.quantile(stated, np.linspace(0, 1, KNOTS))).reshape(-1, 1)


def fit_features(features: np.ndarray, labels: np.ndarray, knots: np.ndarray) -> Pipeline:
    columns = ColumnTransformer([
        ("floor", SplineTransformer(knots=knots, degree=3, extrapolation="linear"), [0]),
        ("flags", "passthrough", list(range(1, 1 + len(FLAGS)))),
    ])
    model = make_pipeline(columns, LogisticRegression(C=C, max_iter=5000, random_state=SEED))
    return model.fit(features, labels)


def fit(rows: Sequence[Row]) -> Pipeline:
    features = matrix(rows)
    return fit_features(features, np.array([bool(row["label"]) for row in rows]), knots_of(features))


def probabilities(model: Pipeline, rows: Sequence[Row]) -> np.ndarray:
    return model.predict_proba(matrix(rows))[:, 1]


def floor_curve(model: Pipeline) -> list[float]:
    """Return the floor term's log-odds at each floor from 0 to CAP, relative to a floor of 0."""
    spline = model[0].named_transformers_["floor"]
    weights = model[-1].coef_[0][:spline.n_features_out_]
    terms = spline.transform(np.arange(CAP + 1, dtype=float).reshape(-1, 1)) @ weights
    return (terms - terms[0]).tolist()


def rises(curve: Sequence[float]) -> list[tuple[int, int]]:
    """Return each run where the curve rises, from its local minimum to the next local maximum."""
    found = []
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


def rise_intervals(features: np.ndarray, labels: np.ndarray, groups: Sequence[int], knots: np.ndarray,
                   runs: Sequence[tuple[int, int]], resamples: int = RESAMPLES) -> list[dict]:
    """Refit on bootstrap draws of the duplicate groups and return each run's rise with its 95 percent interval."""
    members: dict[int, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        members[group].append(index)
    keys = sorted(members)
    draws = np.random.default_rng(SEED).integers(0, len(keys), size=(resamples, len(keys)))
    curves = []
    for draw in draws:
        rows = np.concatenate([members[keys[i]] for i in draw])
        curves.append(floor_curve(fit_features(features[rows], labels[rows], knots)))
    sampled = np.array(curves)
    intervals = []
    for start, end in runs:
        rise = sampled[:, end] - sampled[:, start]
        low, high = np.percentile(rise, [2.5, 97.5])
        intervals.append({"from": start, "to": end, "median": float(np.median(rise)), "low": float(low),
                          "high": float(high)})
    return intervals


def scored(labels: list[bool], probs: np.ndarray, threshold: float) -> dict:
    return {**vars(binary_metrics(labels, (probs >= threshold).tolist())),
            **vars(ranking_metrics(labels, probs.tolist()))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets/jobs-2026-11-22"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--model", type=Path, default=Path("models/policy_logistic.joblib"))
    parser.add_argument("--out", type=Path, default=Path("data/results/policy_logistic.json"))
    args = parser.parse_args(argv)

    train = [row for row in split_rows(args.dataset, "train") if row["lane"] == LANE]
    train_groups = [record["group"] for record in read_jsonl(args.dataset / "train.jsonl") if record["lane"] == LANE]
    dev = [row for row in split_rows(args.dataset, "dev") if row["lane"] == LANE]
    model = fit(train)
    dev_labels = [bool(row["label"]) for row in dev]
    dev_probs = probabilities(model, dev)
    threshold = best_threshold(dev_labels, dev_probs)
    curve = floor_curve(model)
    train_features = matrix(train)
    intervals = rise_intervals(train_features, np.array([bool(row["label"]) for row in train]), train_groups,
                               knots_of(train_features), rises(curve))
    flag_weights = model[-1].coef_[0][-len(FLAGS):]

    results = {}
    for split in ("dev", "test", "temporal_test"):
        rows = [row for row in split_rows(args.dataset, split) if row["lane"] == LANE]
        hard = [row for row in rows if not names_level(row["title"])]
        for name, subset in (("full_time", rows), ("full_time_hard", hard)):
            results[f"{split}/{name}"] = scored([bool(row["label"]) for row in subset], probabilities(model, subset),
                                                threshold)
    hand = hand_rows(args.evals, "full_time.jsonl", LANE)
    results["hand/full_time"] = scored([bool(row["label"]) for row in hand], probabilities(model, hand), threshold)

    manifest = json.loads((args.dataset / "manifest.json").read_text())
    run: dict = {
        "seed": SEED,
        "dataset": {key: manifest.get(key) for key in ("database", "database_sha256", "cutoff", "files", "code")},
        "c": C,
        "knots": knots_of(train_features).ravel().tolist(),
        "threshold": threshold,
        "dev_calibration_error": calibration_error(dev_probs.tolist(), dev_labels, CALIBRATION_BINS),
        "floor_curve": curve,
        "resamples": RESAMPLES,
        "floor_rises": intervals,
        "floor_passes": all(interval["low"] <= 0 for interval in intervals),
        "odds_ratios": {flag: float(np.exp(weight)) for flag, weight in zip(FLAGS, flag_weights, strict=True)},
        "results": results,
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run, indent=2) + "\n")
    print(f"knots {run['knots']}, threshold {threshold:.3f}, dev calibration error {run['dev_calibration_error']:.4f}")
    print("floor log-odds from 0: " + " ".join(f"{floor}:{value:+.2f}" for floor, value in enumerate(curve)))
    for interval in intervals:
        print(f"rise {interval['from']} to {interval['to']}: {interval['median']:+.2f} "
              f"[{interval['low']:+.2f}, {interval['high']:+.2f}]")
    print(f"floor passes: {run['floor_passes']}")
    print("odds ratios: " + " ".join(f"{flag} {ratio:.2f}" for flag, ratio in run["odds_ratios"].items()))
    for name, metrics in results.items():
        print(f"{name:<28} n {metrics['rows']:>5}  P {metrics['precision']:.3f}  R {metrics['recall']:.3f}  "
              f"F1 {metrics['f1']:.3f}  ROC {metrics['roc_auc']:.3f}  PR {metrics['pr_auc']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
