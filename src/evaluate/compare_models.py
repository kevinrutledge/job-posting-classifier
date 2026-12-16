"""Compare the serving bundle, logistic baselines, and title rule on identical held-out rows.

Evaluates full-time and hard full-time subsets across ``test`` and
``temporal_test`` at each model's dev-selected threshold, reporting group-
bootstrapped F1 intervals, paired F1 differences, exact McNemar tests, and
precision at the title rule's recall. Leaves out model training, threshold
tuning, and internship rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import precision_recall_curve

from baselines import logistic_tfidf, policy_logistic
from baselines.title_rule import names_level, predict
from evaluate.intervals import RESAMPLES, SEED, group_bootstrap, mcnemar
from evaluate.metrics import binary_metrics
from evaluate.report import Row, read_jsonl

__all__ = ["PAIRS", "SPLITS", "compare", "main", "precision_at_recall"]

SPLITS = ("test", "temporal_test")
PAIRS = (
    ("encoder", "logistic"),
    ("encoder", "policy"),
    ("encoder", "title_rule"),
    ("policy", "logistic"),
    ("policy", "title_rule"),
    ("logistic", "title_rule"),
)


def f1_of(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Return binary F1 for boolean arrays, or ``0.0`` when there are no true positives."""
    true_positives = float(np.sum(labels & predictions))
    if true_positives == 0:
        return 0.0
    return 2.0 * true_positives / (float(np.sum(labels)) + float(np.sum(predictions)))


def precision_at_recall(labels: np.ndarray, scores: np.ndarray, recall: float) -> float:
    """Return the maximum achievable precision among thresholds reaching at least ``recall``."""
    precisions, recalls, _ = precision_recall_curve(labels, scores)
    return float(np.max(precisions[recalls >= recall]))


def compare(
    labels: np.ndarray,
    groups: Sequence[int],
    predictions: dict[str, np.ndarray],
    scores: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute per-model metrics and F1 intervals, pairwise tests, and precision at rule recall."""

    def f1_statistic(predicted: np.ndarray) -> Callable[[np.ndarray], float]:
        def statistic(indices: np.ndarray) -> float:
            return f1_of(labels[indices], predicted[indices])

        return statistic

    def f1_difference_statistic(first: np.ndarray, second: np.ndarray) -> Callable[[np.ndarray], float]:
        def statistic(indices: np.ndarray) -> float:
            return f1_of(labels[indices], first[indices]) - f1_of(labels[indices], second[indices])

        return statistic

    models: dict[str, dict[str, Any]] = {}
    label_list = labels.tolist()
    for model_name, predicted in predictions.items():
        metrics = vars(binary_metrics(label_list, predicted.tolist()))
        models[model_name] = {
            **metrics,
            "f1_interval": group_bootstrap(groups, f1_statistic(predicted)),
        }

    pairs: dict[str, dict[str, Any]] = {}
    for first_name, second_name in PAIRS:
        first_predictions = predictions[first_name]
        second_predictions = predictions[second_name]
        first_correct = (first_predictions == labels).tolist()
        second_correct = (second_predictions == labels).tolist()
        pairs[f"{first_name}_minus_{second_name}"] = {
            "f1": group_bootstrap(groups, f1_difference_statistic(first_predictions, second_predictions)),
            "mcnemar": mcnemar(first_correct, second_correct),
        }

    rule_recall = models["title_rule"]["recall"]
    at_rule_recall: dict[str, float] = {}
    for model_name, model_scores in scores.items():
        at_rule_recall[model_name] = precision_at_recall(labels, model_scores, rule_recall)
    at_rule_recall["title_rule"] = models["title_rule"]["precision"]

    return {
        "rows": len(labels),
        "positives": int(labels.sum()),
        "groups": len(set(groups)),
        "models": models,
        "pairs": pairs,
        "precision_at_rule_recall": {"recall": rule_recall, **at_rule_recall},
    }


def print_comparison(run: dict[str, Any]) -> None:
    """Print per-subset model intervals, pairwise tests, and precision-at-rule-recall summaries."""
    for subset_key, block in run.items():
        if not isinstance(block, dict) or "models" not in block:
            continue

        print(f"{subset_key}: {block['rows']} rows, {block['positives']} in reach, {block['groups']} groups")
        for model_name, metrics in block["models"].items():
            interval = metrics["f1_interval"]
            print(
                f"  {model_name:<11} F1 {metrics['f1']:.3f} [{interval['low']:.3f}, {interval['high']:.3f}]  "
                f"P {metrics['precision']:.3f}  R {metrics['recall']:.3f}"
            )
        for pair_name, tests in block["pairs"].items():
            f1_difference = tests["f1"]
            mcnemar_result = tests["mcnemar"]
            print(
                f"  {pair_name:<26} dF1 {f1_difference['value']:+.3f} "
                f"[{f1_difference['low']:+.3f}, {f1_difference['high']:+.3f}]  "
                f"McNemar {mcnemar_result['first_only_right']} vs {mcnemar_result['second_only_right']}, "
                f"p {mcnemar_result['p']:.2g}"
            )
        precision_at_rule_recall = block["precision_at_rule_recall"]
        print(
            f"  precision at the rule's recall {precision_at_rule_recall['recall']:.3f}: "
            f"encoder {precision_at_rule_recall['encoder']:.3f}, "
            f"logistic {precision_at_rule_recall['logistic']:.3f}, "
            f"policy {precision_at_rule_recall['policy']:.3f}, "
            f"rule {precision_at_rule_recall['title_rule']:.3f}"
        )


def load_full_time_split(dataset: Path, split_name: str) -> tuple[list[dict[str, Any]], list[Row]]:
    """Load full-time JSONL records and their normalized evaluation rows for ``split_name``."""
    raw_records = read_jsonl(dataset / f"{split_name}.jsonl")
    records = [record for record in raw_records if record["lane"] == "full_time"]
    rows: list[Row] = []
    for record in records:
        rows.append(
            {
                "job_url": record["job_url"],
                "title": record["title"],
                "description": record["description"],
                "lane": record["lane"],
                "label": record["is_entry_level"],
            }
        )
    return records, rows


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running paired model comparisons and saving the JSON report."""
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets/jobs-2026-11-22"))
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--model", type=Path, default=Path("models/logistic_tfidf.joblib"))
    parser.add_argument("--policy-model", type=Path, default=Path("models/policy_logistic.joblib"))
    parser.add_argument("--out", type=Path, default=Path("data/results/compare_models.json"))
    args = parser.parse_args(argv)

    bundle = json.loads((args.results / "serving_bundle_scores.json").read_text())
    bundle_threshold = bundle["threshold"]
    baseline_model = joblib.load(args.model)
    baseline_threshold = json.loads((args.results / "logistic_tfidf.json").read_text())["threshold"]
    policy_model = joblib.load(args.policy_model)
    policy_threshold = json.loads((args.results / "policy_logistic.json").read_text())["threshold"]
    manifest = json.loads((args.dataset / "manifest.json").read_text())

    run: dict[str, Any] = {
        "bundle": bundle["model"],
        "thresholds": {
            "encoder": bundle_threshold,
            "logistic": baseline_threshold,
            "policy": policy_threshold,
        },
        "database_sha256": manifest.get("database_sha256"),
        "resamples": RESAMPLES,
        "seed": SEED,
    }

    for split_name in SPLITS:
        records, rows = load_full_time_split(args.dataset, split_name)
        encoder_scores = np.array([bundle["scores"][row["job_url"]] for row in rows])
        logistic_scores = logistic_tfidf.probabilities(baseline_model, rows)
        policy_scores = policy_logistic.probabilities(policy_model, rows)
        rule_predictions = np.array([predict(row["title"], row["lane"]) for row in rows])
        all_labels = np.array([bool(row["label"]) for row in rows])
        hard_mask = np.array([not names_level(row["title"]) for row in rows])
        all_mask = np.ones(len(rows), dtype=bool)

        for subset_label, mask in (("full_time", all_mask), ("full_time_hard", hard_mask)):
            subset_groups: list[int] = []
            for record, keep in zip(records, mask, strict=True):
                if keep:
                    subset_groups.append(record["group"])

            encoder_subset = encoder_scores[mask]
            logistic_subset = logistic_scores[mask]
            policy_subset = policy_scores[mask]
            run[f"{split_name}/{subset_label}"] = compare(
                labels=all_labels[mask],
                groups=subset_groups,
                predictions={
                    "encoder": encoder_subset >= bundle_threshold,
                    "logistic": logistic_subset >= baseline_threshold,
                    "policy": policy_subset >= policy_threshold,
                    "title_rule": rule_predictions[mask],
                },
                scores={
                    "encoder": encoder_subset,
                    "logistic": logistic_subset,
                    "policy": policy_subset,
                },
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run, indent=2, default=float) + "\n")
    print_comparison(run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
