"""Compute group-bootstrapped intervals and paired tests for full-time encoder evaluations from cached scores.

Reads cached encoder margins, Keras scores, and Haiku eval verdicts to report
temporal-test F1 intervals, seen-vs-unseen employer slices, dev threshold
stability, test-to-temporal PR-AUC drops, and hand-labeled comparisons. Leaves
out model inference.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from baselines.title_rule import names_level, predict
from dataset.backlog import wilson_interval
from encoder.cascade import read_haiku_verdicts
from evaluate.intervals import RESAMPLES, SEED, group_bootstrap, mcnemar, paired_difference
from evaluate.metrics import best_threshold, binary_metrics
from evaluate.report import hand_rows, read_jsonl

__all__ = ["company", "f1_of", "main"]

LANE = "full_time"
INTERVAL_PERCENTILES = (2.5, 97.5)
CUT_PERCENTILES = (2.5, 25, 50, 75, 97.5)
CUT_PERCENTILE_KEYS = ("2.5", "25", "50", "75", "97.5")
F1_PERCENTILES = (2.5, 50, 97.5)
F1_PERCENTILE_KEYS = ("2.5", "50", "97.5")
# Grid spanning the operating range around the dev-fitted 0.470 decision threshold.
THRESHOLD_GRID = (0.2, 0.3, 0.4, 0.47, 0.5, 0.6, 0.7, 0.8)


def company(name: str | None) -> str:
    """Normalize an employer name for case- and whitespace-insensitive matching."""
    return (name or "").strip().lower()


def sigmoid(margins: np.ndarray) -> np.ndarray:
    """Convert raw logit margins to probabilities via the logistic function."""
    return 1.0 / (1.0 + np.exp(-margins))


def f1_of(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Return binary F1 for boolean arrays, or ``0.0`` when there are no true positives."""
    true_positives = float(np.sum(labels & predictions))
    if true_positives == 0:
        return 0.0
    return 2.0 * true_positives / (float(np.sum(labels)) + float(np.sum(predictions)))


def f1_interval(labels: np.ndarray, predictions: np.ndarray, groups: Sequence[int]) -> dict[str, float]:
    """Return the group-bootstrapped 95% F1 interval for ``predictions``."""
    return group_bootstrap(groups, lambda indices: f1_of(labels[indices], predictions[indices]))


def difference_interval(
    labels: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    groups: Sequence[int],
) -> dict[str, float]:
    """Return the group-bootstrapped 95% interval for ``F1(first) - F1(second)``."""
    return group_bootstrap(
        groups,
        lambda indices: f1_of(labels[indices], first[indices]) - f1_of(labels[indices], second[indices]),
    )


def slice_difference(
    labels: np.ndarray,
    predictions: np.ndarray,
    in_slice_mask: np.ndarray,
) -> Callable[[np.ndarray], float]:
    """Build a bootstrap statistic computing ``F1(in_slice) - F1(out_of_slice)``."""

    def statistic(indices: np.ndarray) -> float:
        in_slice = indices[in_slice_mask[indices]]
        out_of_slice = indices[~in_slice_mask[indices]]
        return f1_of(labels[in_slice], predictions[in_slice]) - f1_of(labels[out_of_slice], predictions[out_of_slice])

    return statistic


def group_member_arrays(groups: Sequence[int]) -> list[np.ndarray]:
    """Group row indices by sorted duplicate-group id."""
    members_by_group: dict[int, list[int]] = defaultdict(list)
    for row_index, group_id in enumerate(groups):
        members_by_group[group_id].append(row_index)
    return [np.array(members_by_group[group_id]) for group_id in sorted(members_by_group)]


def threshold_stability(
    dev: list[dict[str, Any]],
    dev_groups: Sequence[int],
    temporal_labels: np.ndarray,
    temporal_probabilities: np.ndarray,
) -> dict[str, Any]:
    """Refit the dev F1 threshold on resampled dev groups and evaluate ``temporal_probabilities`` at each refit."""
    dev_labels = np.array([row["label"] for row in dev])
    dev_probabilities = sigmoid(np.array([row["margin"] for row in dev]))
    group_arrays = group_member_arrays(dev_groups)
    group_count = len(group_arrays)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, group_count, size=(RESAMPLES, group_count))

    thresholds: list[float] = []
    temporal_f1_values: list[float] = []
    for draw in draws:
        selected_groups = [group_arrays[group_position] for group_position in draw]
        sampled_indices = np.concatenate(selected_groups)
        candidate_threshold = best_threshold(dev_labels[sampled_indices].tolist(), dev_probabilities[sampled_indices])
        thresholds.append(candidate_threshold)
        temporal_f1_values.append(f1_of(temporal_labels, temporal_probabilities >= candidate_threshold))

    fitted_threshold = best_threshold(dev_labels.tolist(), dev_probabilities)
    low_threshold, high_threshold = np.percentile(thresholds, INTERVAL_PERCENTILES)
    between_thresholds = (temporal_probabilities >= low_threshold) & (temporal_probabilities < high_threshold)

    curve: dict[str, dict[str, float]] = {}
    for candidate_threshold in THRESHOLD_GRID:
        curve[str(candidate_threshold)] = {
            "dev_f1": f1_of(dev_labels, dev_probabilities >= candidate_threshold),
            "temporal_f1": f1_of(temporal_labels, temporal_probabilities >= candidate_threshold),
        }

    cut_percentiles = dict(zip(CUT_PERCENTILE_KEYS, np.percentile(thresholds, CUT_PERCENTILES).tolist(), strict=True))
    temporal_f1_percentiles = dict(
        zip(F1_PERCENTILE_KEYS, np.percentile(temporal_f1_values, F1_PERCENTILES).tolist(), strict=True)
    )
    return {
        "fitted": fitted_threshold,
        "cut_percentiles": cut_percentiles,
        "temporal_f1_percentiles": temporal_f1_percentiles,
        "f1_at_cut": curve,
        "temporal_rows_between_cuts": int(between_thresholds.sum()),
        "temporal_rows": len(temporal_probabilities),
    }


def pr_auc_drop(
    test: tuple[np.ndarray, np.ndarray, list[int]],
    temporal: tuple[np.ndarray, np.ndarray, list[int]],
) -> dict[str, float]:
    """Return test and temporal PR-AUC plus the 95% bootstrap interval for ``test - temporal``."""
    rng = np.random.default_rng(SEED)
    sides: list[tuple[float, np.ndarray]] = []

    for labels, scores, groups in (test, temporal):
        group_arrays = group_member_arrays(groups)
        group_count = len(group_arrays)
        resampled_scores: list[float] = []
        for _ in range(RESAMPLES):
            draw = rng.integers(0, group_count, group_count)
            selected_groups = [group_arrays[group_position] for group_position in draw]
            sampled_indices = np.concatenate(selected_groups)
            resampled_scores.append(float(average_precision_score(labels[sampled_indices], scores[sampled_indices])))
        point_estimate = float(average_precision_score(labels, scores))
        sides.append((point_estimate, np.array(resampled_scores)))

    test_point, test_draws = sides[0]
    temporal_point, temporal_draws = sides[1]
    drops = test_draws - temporal_draws
    low, high = np.percentile(drops, INTERVAL_PERCENTILES)
    return {
        "test": test_point,
        "temporal_test": temporal_point,
        "drop": test_point - temporal_point,
        "low": float(low),
        "high": float(high),
    }


def build_temporal_section(
    labels: np.ndarray,
    groups: list[int],
    encoder_predictions: np.ndarray,
    rule_predictions: np.ndarray,
    keras_predictions: np.ndarray,
) -> dict[str, Any]:
    """Build temporal full-time F1 intervals and pairwise F1 difference intervals."""
    label_list = labels.tolist()
    return {
        "rows": len(labels),
        "positives": int(labels.sum()),
        "groups": len(set(groups)),
        "encoder": {
            **vars(binary_metrics(label_list, encoder_predictions.tolist())),
            "f1_interval": f1_interval(labels, encoder_predictions, groups),
        },
        "title_rule": {
            **vars(binary_metrics(label_list, rule_predictions.tolist())),
            "f1_interval": f1_interval(labels, rule_predictions, groups),
        },
        "keras": {
            **vars(binary_metrics(label_list, keras_predictions.tolist())),
            "f1_interval": f1_interval(labels, keras_predictions, groups),
        },
        "encoder_minus_rule": difference_interval(labels, encoder_predictions, rule_predictions, groups),
        "encoder_minus_keras": difference_interval(labels, encoder_predictions, keras_predictions, groups),
        "rule_minus_keras": difference_interval(labels, rule_predictions, keras_predictions, groups),
    }


def build_employer_section(
    dataset: Path,
    temporal_records: dict[str, dict[str, Any]],
    temporal_rows: list[dict[str, Any]],
    temporal_labels: np.ndarray,
    temporal_groups: list[int],
    encoder_predictions: np.ndarray,
    rule_predictions: np.ndarray,
) -> dict[str, Any]:
    """Compare F1 on employers seen in training versus employers unseen in training."""
    train_companies = {company(record["company_name"]) for record in read_jsonl(dataset / "train.jsonl")}
    seen_mask = np.array(
        [company(temporal_records[row["job_url"]]["company_name"]) in train_companies for row in temporal_rows]
    )
    unseen_mask = ~seen_mask
    unseen_minus_seen = group_bootstrap(
        temporal_groups,
        slice_difference(temporal_labels, encoder_predictions, unseen_mask),
    )

    return {
        "seen_rows": int(seen_mask.sum()),
        "unseen_rows": int(unseen_mask.sum()),
        "seen_positives": int(temporal_labels[seen_mask].sum()),
        "unseen_positives": int(temporal_labels[unseen_mask].sum()),
        "seen_f1": f1_of(temporal_labels[seen_mask], encoder_predictions[seen_mask]),
        "unseen_f1": f1_of(temporal_labels[unseen_mask], encoder_predictions[unseen_mask]),
        "unseen_minus_seen": unseen_minus_seen,
        "rule_seen_f1": f1_of(temporal_labels[seen_mask], rule_predictions[seen_mask]),
        "rule_unseen_f1": f1_of(temporal_labels[unseen_mask], rule_predictions[unseen_mask]),
    }


def build_hand_section(
    evals: Path,
    results_dir: Path,
    hand_margins: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    """Compare encoder, Haiku verdicts, and title rule on the hand-labeled full-time set."""
    hand = hand_rows(evals, "full_time.jsonl", LANE)
    margin_by_url = {record["job_url"]: record["margin"] for record in hand_margins}
    hand_labels = np.array([row["label"] for row in hand])
    hand_margin_array = np.array([margin_by_url[row["job_url"]] for row in hand])
    hand_encoder = sigmoid(hand_margin_array) >= threshold
    haiku_verdicts_path = results_dir / "haiku_eval_full_time.txt"
    haiku_predictions = np.array(read_haiku_verdicts(haiku_verdicts_path, hand))
    hand_rule = np.array([predict(row["title"], LANE) for row in hand])

    encoder_right = hand_encoder == hand_labels
    haiku_right = haiku_predictions == hand_labels
    rule_right = hand_rule == hand_labels
    versus_haiku = mcnemar(encoder_right.tolist(), haiku_right.tolist())
    paired_accuracy = paired_difference(
        versus_haiku["first_only_right"],
        versus_haiku["second_only_right"],
        len(hand),
    )

    no_level_mask = np.array([not names_level(row["title"]) for row in hand])
    hard_labels = hand_labels[no_level_mask]
    hard_encoder = hand_encoder[no_level_mask]
    hard_negatives = no_level_mask & ~hand_labels
    positive_count = int(hand_labels.sum())
    encoder_true_positives = int((hand_encoder & hand_labels).sum())
    haiku_true_positives = int((haiku_predictions & hand_labels).sum())

    return {
        "rows": len(hand),
        "positives": positive_count,
        "right": {
            "encoder": int(encoder_right.sum()),
            "haiku": int(haiku_right.sum()),
            "rule": int(rule_right.sum()),
        },
        "encoder_vs_haiku": {**versus_haiku, **paired_accuracy},
        "encoder_vs_rule": mcnemar(encoder_right.tolist(), rule_right.tolist()),
        "recall": {
            "encoder": [
                encoder_true_positives,
                positive_count,
                wilson_interval(encoder_true_positives, positive_count),
            ],
            "haiku": [
                haiku_true_positives,
                positive_count,
                wilson_interval(haiku_true_positives, positive_count),
            ],
        },
        "errors": {
            "encoder": int((~encoder_right).sum()),
            "haiku": int((~haiku_right).sum()),
            "shared": int((~encoder_right & ~haiku_right).sum()),
        },
        "no_level": {
            "rows": int(no_level_mask.sum()),
            "positives": int(hard_labels.sum()),
            "rule_precision": float(hard_labels.sum() / no_level_mask.sum()),
            "encoder": vars(binary_metrics(hard_labels.tolist(), hard_encoder.tolist())),
            "negatives": int(hard_negatives.sum()),
            "negatives_passed": {
                "rule": int(hand_rule[hard_negatives].sum()),
                "encoder": int(hand_encoder[hard_negatives].sum()),
                "haiku": int(haiku_predictions[hard_negatives].sum()),
                "haiku_and_encoder": int((haiku_predictions & hand_encoder)[hard_negatives].sum()),
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for writing and printing full-time encoder interval analyses."""
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--out", type=Path, default=Path("data/results/encoder_intervals.json"))
    args = parser.parse_args(argv)

    margins = json.loads((args.results / "encoder_margins.json").read_text())
    threshold = json.loads((args.results / "encoder.json").read_text())["threshold"]
    keras_scores = json.loads((args.results / "keras_scores.json").read_text())
    report: dict[str, Any] = {"threshold": threshold, "resamples": RESAMPLES, "seed": SEED}

    temporal_records = {
        record["job_url"]: record
        for record in read_jsonl(args.dataset / "temporal_test.jsonl")
        if record["lane"] == LANE
    }
    temporal_rows = [record for record in margins["temporal_test"] if record["lane"] == LANE]
    temporal_groups = [temporal_records[row["job_url"]]["group"] for row in temporal_rows]
    temporal_labels = np.array([row["label"] for row in temporal_rows])
    temporal_margins = np.array([row["margin"] for row in temporal_rows])
    temporal_probabilities = sigmoid(temporal_margins)

    encoder_predictions = temporal_probabilities >= threshold
    rule_predictions = np.array([predict(temporal_records[row["job_url"]]["title"], LANE) for row in temporal_rows])
    keras_temporal_by_url = {record["job_url"]: record["score"] for record in keras_scores["temporal_test"]}
    keras_temporal_scores = np.array([keras_temporal_by_url[row["job_url"]] for row in temporal_rows])
    keras_predictions = keras_temporal_scores >= keras_scores["threshold"]

    report["temporal_full_time"] = build_temporal_section(
        temporal_labels,
        temporal_groups,
        encoder_predictions,
        rule_predictions,
        keras_predictions,
    )
    report["employer_slices"] = build_employer_section(
        args.dataset,
        temporal_records,
        temporal_rows,
        temporal_labels,
        temporal_groups,
        encoder_predictions,
        rule_predictions,
    )

    dev_records = {record["job_url"]: record for record in read_jsonl(args.dataset / "dev.jsonl")}
    dev_rows = margins["dev"]
    dev_groups = [dev_records[row["job_url"]]["group"] for row in dev_rows]
    report["threshold_stability"] = threshold_stability(dev_rows, dev_groups, temporal_labels, temporal_probabilities)

    test_records = {record["job_url"]: record for record in read_jsonl(args.dataset / "test.jsonl")}
    test_rows = [record for record in margins["test"] if record["lane"] == LANE]
    test_labels = np.array([row["label"] for row in test_rows])
    test_groups = [test_records[row["job_url"]]["group"] for row in test_rows]
    test_margins = np.array([row["margin"] for row in test_rows])

    keras_test_by_url = {record["job_url"]: record["score"] for record in keras_scores["test"]}
    keras_test_scores = np.array([keras_test_by_url[row["job_url"]] for row in test_rows])
    report["pr_auc_drop"] = {
        "encoder": pr_auc_drop((test_labels, test_margins, test_groups), (temporal_labels, temporal_margins, temporal_groups)),
        "keras": pr_auc_drop(
            (test_labels, keras_test_scores, test_groups),
            (temporal_labels, keras_temporal_scores, temporal_groups),
        ),
    }

    report["hand_full_time"] = build_hand_section(args.evals, args.results, margins["hand/full_time"], threshold)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
