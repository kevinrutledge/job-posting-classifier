"""Compare LoRA and encoder predictions on matched rows from cached outputs.

Runs exact McNemar and Wald paired-difference tests on full-time temporal-test
postings, group-bootstrapped F1 comparisons on test internships, dev lane
threshold refits, and dev checkpoint summaries without running any model.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from encoder.text import model_text
from evaluate.encoder_intervals import f1_of
from evaluate.intervals import group_bootstrap, mcnemar, paired_difference
from evaluate.metrics import best_threshold
from evaluate.report import HAND_SETS, SPLITS, hand_rows, read_jsonl, split_rows

__all__ = ["main"]

RESAMPLES = 10000
DEV_CHECKPOINTS = ("base", "0001000", "0001200", "0001400", "finish")
DEV_CURVE_METRICS = ("accuracy", "recall", "roc_auc")
LANES = ("full_time", "internship")


def sigmoid(margins: np.ndarray) -> np.ndarray:
    """Convert raw logit ``margins`` to probabilities in ``(0, 1)``."""
    return 1.0 / (1.0 + np.exp(-margins))


def reads_by_url(path: Path, text_of: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """Map every URL to its cached LoRA read, matching duplicate texts to the first stored copy."""
    reads_by_text = {text_of[record["job_url"]]: record for record in read_jsonl(path)}
    return {url: reads_by_text[text] for url, text in text_of.items() if text in reads_by_text}


def collect_model_texts(dataset_dir: Path, evals_dir: Path) -> dict[str, str]:
    """Map every split and hand-labeled job URL to its formatted encoder input text."""
    text_of: dict[str, str] = {}
    for split in SPLITS:
        for row in split_rows(dataset_dir, split):
            text_of[row["job_url"]] = model_text(row)
    for name, lane in HAND_SETS:
        for row in hand_rows(evals_dir, name, lane):
            text_of[row["job_url"]] = model_text(row)
    return text_of


def evaluate_temporal_full_time(
    rows: Sequence[Mapping[str, Any]],
    lora_reads: Mapping[str, Mapping[str, Any]],
    encoder_threshold: float,
    lora_threshold: float,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Compare LoRA verdict and thresholded score against the encoder on full-time temporal test."""
    labels = np.array([row["label"] for row in rows])
    encoder_margins = np.array([row["margin"] for row in rows])
    encoder_predictions = sigmoid(encoder_margins) >= encoder_threshold
    lora_verdicts = np.array([bool(lora_reads[row["job_url"]]["verdict"]) for row in rows])
    lora_thresholded = np.array([lora_reads[row["job_url"]]["score"] for row in rows]) >= lora_threshold

    comparisons: dict[str, dict[str, Any]] = {}
    for variant_name, lora_predictions in (("verdict", lora_verdicts), ("at_threshold", lora_thresholded)):
        lora_correct = (lora_predictions == labels).tolist()
        encoder_correct = (encoder_predictions == labels).tolist()
        test = mcnemar(lora_correct, encoder_correct)
        difference = paired_difference(test["first_only_right"], test["second_only_right"], len(rows))
        comparisons[f"temporal_full_time_{variant_name}"] = {
            "rows": len(rows),
            "lora_right": int((lora_predictions == labels).sum()),
            "encoder_right": int((encoder_predictions == labels).sum()),
            **test,
            **difference,
        }

    encoder_errors = int((encoder_predictions != labels).sum())
    lora_errors = int((lora_verdicts != labels).sum())
    independent_overlap = encoder_errors * lora_errors / len(rows)
    return comparisons, independent_overlap


def evaluate_test_internships(
    internship_rows: Sequence[Mapping[str, Any]],
    groups_by_url: Mapping[str, int],
    lora_reads: Mapping[str, Mapping[str, Any]],
    encoder_threshold: float,
    lora_threshold: float,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap encoder vs. LoRA internship F1 over duplicate groups."""
    labels = np.array([row["label"] for row in internship_rows])
    margins = np.array([row["margin"] for row in internship_rows])
    lora_scores = np.array([lora_reads[row["job_url"]]["score"] for row in internship_rows])
    groups = [groups_by_url[row["job_url"]] for row in internship_rows]

    lora_predictions = lora_scores >= lora_threshold
    encoder_predictions = sigmoid(margins) >= encoder_threshold

    def lora_f1(sample_indices: np.ndarray) -> float:
        return f1_of(labels[sample_indices], lora_predictions[sample_indices])

    def encoder_f1(sample_indices: np.ndarray) -> float:
        return f1_of(labels[sample_indices], encoder_predictions[sample_indices])

    def encoder_minus_lora_f1(sample_indices: np.ndarray) -> float:
        return encoder_f1(sample_indices) - lora_f1(sample_indices)

    section = {
        "rows": len(internship_rows),
        "positives": int(labels.sum()),
        "lora": {
            "called": int(lora_predictions.sum()),
            "right": int((lora_predictions & labels).sum()),
            "f1": group_bootstrap(groups, lora_f1, RESAMPLES),
        },
        "encoder": {
            "called": int(encoder_predictions.sum()),
            "right": int((encoder_predictions & labels).sum()),
            "f1": group_bootstrap(groups, encoder_f1, RESAMPLES),
        },
        "encoder_minus_lora": group_bootstrap(groups, encoder_minus_lora_f1, RESAMPLES),
        "top_verdict_score": float(lora_scores.max()),
    }
    return section, labels, margins, lora_scores


def evaluate_lane_thresholds(
    dev_internship_rows: Sequence[Mapping[str, Any]],
    dev_lora_reads: Mapping[str, Mapping[str, Any]],
    test_labels: np.ndarray,
    test_margins: np.ndarray,
    test_lora_scores: np.ndarray,
) -> dict[str, Any]:
    """Refit encoder and LoRA thresholds on dev internships alone and evaluate on test internships."""
    dev_labels = [row["label"] for row in dev_internship_rows]
    dev_encoder_probs = sigmoid(np.array([row["margin"] for row in dev_internship_rows]))
    dev_lora_scores = np.array([dev_lora_reads[row["job_url"]]["score"] for row in dev_internship_rows])

    lane_encoder_threshold = best_threshold(dev_labels, dev_encoder_probs)
    lane_lora_threshold = best_threshold(dev_labels, dev_lora_scores)
    lane_lora_predictions = test_lora_scores >= lane_lora_threshold
    lane_encoder_predictions = sigmoid(test_margins) >= lane_encoder_threshold

    return {
        "dev_internships": len(dev_internship_rows),
        "encoder": {
            "threshold": lane_encoder_threshold,
            "test_f1": f1_of(test_labels, lane_encoder_predictions),
        },
        "lora": {
            "threshold": lane_lora_threshold,
            "called": int(lane_lora_predictions.sum()),
            "right": int((lane_lora_predictions & test_labels).sum()),
            "test_f1": f1_of(test_labels, lane_lora_predictions),
        },
    }


def load_dev_curve(results_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Read dev accuracy, recall, and ROC-AUC across saved LoRA checkpoints."""
    curve: dict[str, dict[str, dict[str, Any]]] = {}
    for checkpoint in DEV_CHECKPOINTS:
        stored = json.loads((results_dir / f"lora_dev_{checkpoint}.json").read_text())["results"]
        curve[checkpoint] = {
            lane: {metric: stored[f"dev/{lane}"].get(metric) for metric in DEV_CURVE_METRICS}
            for lane in LANES
        }
    return curve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--out", type=Path, default=Path("data/results/lora_paired.json"))
    args = parser.parse_args(argv)

    margins = json.loads((args.results / "encoder_margins.json").read_text())
    encoder_threshold = float(json.loads((args.results / "encoder.json").read_text())["threshold"])
    lora_threshold = float(json.loads((args.results / "lora.json").read_text())["threshold"])

    text_of = collect_model_texts(args.dataset, args.evals)
    lora_reads = reads_by_url(args.results / "lora_reads.jsonl", text_of)
    dev_lora_reads = reads_by_url(args.results / "lora_dev_0001400_reads.jsonl", text_of)

    temporal_full_time = [row for row in margins["temporal_test"] if row["lane"] == "full_time"]
    comparisons, independent_overlap = evaluate_temporal_full_time(
        temporal_full_time,
        lora_reads,
        encoder_threshold,
        lora_threshold,
    )

    groups_by_url = {row["job_url"]: int(row["group"]) for row in read_jsonl(args.dataset / "test.jsonl")}
    test_internships = [row for row in margins["test"] if row["lane"] == "internship"]
    test_internship_section, test_labels, test_margins, test_lora_scores = evaluate_test_internships(
        test_internships,
        groups_by_url,
        lora_reads,
        encoder_threshold,
        lora_threshold,
    )

    dev_internships = [row for row in margins["dev"] if row["lane"] == "internship"]
    lane_thresholds = evaluate_lane_thresholds(
        dev_internships,
        dev_lora_reads,
        test_labels,
        test_margins,
        test_lora_scores,
    )

    report: dict[str, Any] = {
        "encoder_threshold": encoder_threshold,
        "lora_threshold": lora_threshold,
        "resamples": RESAMPLES,
        **comparisons,
        "independent_overlap": independent_overlap,
        "test_internship": test_internship_section,
        "lane_thresholds": lane_thresholds,
        "dev_curve": load_dev_curve(args.results),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
