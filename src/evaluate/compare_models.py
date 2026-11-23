"""Compare the serving bundle, the two logistic models, and the title rule on the same held-out rows, with paired tests.

Each model is read at the threshold it chose on dev. The full-time rows are reported whole and on the hard rows, the
titles that name no level, where the title rule calls every posting in reach and a model has to read the description.
A model's F1 gets a bootstrap interval over duplicate groups, each pair's F1 difference gets one on the same draws, and
each pair's errors get an exact McNemar test. Precision at the title rule's recall compares the scored models'
rankings at the rule's operating point, the threshold picked on the rows themselves, so it describes ranking and not
a deployable cut. The bundle's scores come from the file evaluate.serving_bundle writes, and the TF-IDF baseline's and
the policy model's from their saved models.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import precision_recall_curve

from baselines import logistic_tfidf, policy_logistic
from baselines.title_rule import names_level, predict
from evaluate.intervals import RESAMPLES, SEED, group_bootstrap, mcnemar
from evaluate.metrics import binary_metrics
from evaluate.report import read_jsonl

__all__ = ["main", "precision_at_recall", "compare", "SPLITS", "PAIRS"]

SPLITS = ("test", "temporal_test")
PAIRS = (("encoder", "logistic"), ("encoder", "policy"), ("encoder", "title_rule"), ("policy", "logistic"),
         ("policy", "title_rule"), ("logistic", "title_rule"))


def f1_of(labels: np.ndarray, predictions: np.ndarray) -> float:
    true_positives = float(np.sum(labels & predictions))
    if true_positives == 0:
        return 0.0
    return 2 * true_positives / (float(np.sum(labels)) + float(np.sum(predictions)))


def precision_at_recall(labels: np.ndarray, scores: np.ndarray, recall: float) -> float:
    """Return the best precision among the thresholds whose recall reaches the given recall."""
    precisions, recalls, _ = precision_recall_curve(labels, scores)
    return float(np.max(precisions[recalls >= recall]))


def compare(labels: np.ndarray, groups: Sequence[int], predictions: dict[str, np.ndarray],
            scores: dict[str, np.ndarray]) -> dict:
    """Return each model's metrics and F1 interval, each pair's paired tests, and precision at the rule's recall."""
    def f1_on(predicted: np.ndarray) -> Callable[[np.ndarray], float]:
        def statistic(rows: np.ndarray) -> float:
            return f1_of(labels[rows], predicted[rows])
        return statistic

    def f1_difference(first: np.ndarray, second: np.ndarray) -> Callable[[np.ndarray], float]:
        def statistic(rows: np.ndarray) -> float:
            return f1_of(labels[rows], first[rows]) - f1_of(labels[rows], second[rows])
        return statistic

    models = {}
    for name, predicted in predictions.items():
        models[name] = {**vars(binary_metrics(labels.tolist(), predicted.tolist())),
                        "f1_interval": group_bootstrap(groups, f1_on(predicted))}
    pairs = {}
    for first, second in PAIRS:
        a = predictions[first]
        b = predictions[second]
        pairs[f"{first}_minus_{second}"] = {
            "f1": group_bootstrap(groups, f1_difference(a, b)),
            "mcnemar": mcnemar((a == labels).tolist(), (b == labels).tolist()),
        }
    rule_recall = models["title_rule"]["recall"]
    at_rule_recall = {name: precision_at_recall(labels, score, rule_recall) for name, score in scores.items()}
    at_rule_recall["title_rule"] = models["title_rule"]["precision"]
    return {"rows": len(labels), "positives": int(labels.sum()), "groups": len(set(groups)), "models": models,
            "pairs": pairs, "precision_at_rule_recall": {"recall": rule_recall, **at_rule_recall}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets/jobs-2026-11-22"))
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--model", type=Path, default=Path("models/logistic_tfidf.joblib"))
    parser.add_argument("--policy-model", type=Path, default=Path("models/policy_logistic.joblib"))
    parser.add_argument("--out", type=Path, default=Path("data/results/compare_models.json"))
    args = parser.parse_args(argv)
    bundle = json.loads((args.results / "serving_bundle_scores.json").read_text())
    baseline = joblib.load(args.model)
    baseline_threshold = json.loads((args.results / "logistic_tfidf.json").read_text())["threshold"]
    policy = joblib.load(args.policy_model)
    policy_threshold = json.loads((args.results / "policy_logistic.json").read_text())["threshold"]
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    run: dict = {"bundle": bundle["model"], "thresholds": {"encoder": bundle["threshold"], "logistic": baseline_threshold,
                                                         "policy": policy_threshold},
                 "database_sha256": manifest.get("database_sha256"), "resamples": RESAMPLES, "seed": SEED}

    for split in SPLITS:
        records = [r for r in read_jsonl(args.dataset / f"{split}.jsonl") if r["lane"] == "full_time"]
        rows = [{"job_url": r["job_url"], "title": r["title"], "description": r["description"], "lane": r["lane"],
                 "label": r["is_entry_level"]} for r in records]
        encoder_scores = np.array([bundle["scores"][r["job_url"]] for r in rows])
        logistic_scores = logistic_tfidf.probabilities(baseline, rows)
        policy_scores = policy_logistic.probabilities(policy, rows)
        hard = np.array([not names_level(r["title"]) for r in rows])
        for name, inside in (("full_time", np.ones(len(rows), dtype=bool)), ("full_time_hard", hard)):
            labels = np.array([bool(r["label"]) for r in rows])[inside]
            encoder = encoder_scores[inside]
            logistic = logistic_scores[inside]
            policy_inside = policy_scores[inside]
            run[f"{split}/{name}"] = compare(
                labels, [r["group"] for r, keep in zip(records, inside, strict=True) if keep],
                {"encoder": encoder >= bundle["threshold"], "logistic": logistic >= baseline_threshold,
                 "policy": policy_inside >= policy_threshold,
                 "title_rule": np.array([predict(r["title"], r["lane"]) for r in rows])[inside]},
                {"encoder": encoder, "logistic": logistic, "policy": policy_inside})

    args.out.write_text(json.dumps(run, indent=2, default=float) + "\n")
    for key, block in run.items():
        if not isinstance(block, dict) or "models" not in block:
            continue
        print(f"{key}: {block['rows']} rows, {block['positives']} in reach, {block['groups']} groups")
        for name, metrics in block["models"].items():
            interval = metrics["f1_interval"]
            print(f"  {name:<11} F1 {metrics['f1']:.3f} [{interval['low']:.3f}, {interval['high']:.3f}]  "
                  f"P {metrics['precision']:.3f}  R {metrics['recall']:.3f}")
        for pair, tests in block["pairs"].items():
            f1 = tests["f1"]
            test = tests["mcnemar"]
            print(f"  {pair:<26} dF1 {f1['value']:+.3f} [{f1['low']:+.3f}, {f1['high']:+.3f}]  McNemar "
                  f"{test['first_only_right']} vs {test['second_only_right']}, p {test['p']:.2g}")
        at = block["precision_at_rule_recall"]
        print(f"  precision at the rule's recall {at['recall']:.3f}: encoder {at['encoder']:.3f}, logistic "
              f"{at['logistic']:.3f}, policy {at['policy']:.3f}, rule {at['title_rule']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
