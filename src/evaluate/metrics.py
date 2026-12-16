"""Binary classification, ranking, threshold selection, and calibration metrics for ``is_entry_level``.

Provides the metric calculations shared across baselines, encoders, and
fine-tuned models. Leaves out dataset loading, formatting, and bootstrap
intervals (handled by ``evaluate.report`` and ``evaluate.intervals``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

__all__ = [
    "BinaryMetrics",
    "RankingMetrics",
    "best_threshold",
    "binary_metrics",
    "calibration_error",
    "ranking_metrics",
]

# Fallback decision cut when no candidate threshold produces a true positive.
DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class BinaryMetrics:
    """Confusion-matrix counts and derived rates; rates are ``None`` when their denominator is zero."""

    rows: int
    positives: int
    predicted: int
    true_positives: int
    accuracy: float | None
    precision: float | None
    recall: float | None
    f1: float | None


def binary_metrics(labels: Sequence[bool], predictions: Sequence[bool]) -> BinaryMetrics:
    """Compute binary classification counts and rates, raising ``ValueError`` on mismatched lengths."""
    if len(labels) != len(predictions):
        raise ValueError("labels and predictions differ in length")

    row_count = len(labels)
    positive_count = sum(labels)
    predicted_count = sum(predictions)
    true_positive_count = 0
    correct_count = 0

    for label, prediction in zip(labels, predictions, strict=True):
        if label and prediction:
            true_positive_count += 1
        if label == prediction:
            correct_count += 1

    accuracy: float | None = None
    if row_count:
        accuracy = correct_count / row_count

    precision: float | None = None
    if predicted_count:
        precision = true_positive_count / predicted_count

    recall: float | None = None
    if positive_count:
        recall = true_positive_count / positive_count

    f1: float | None = None
    if precision and recall:
        f1 = 2 * precision * recall / (precision + recall)

    return BinaryMetrics(
        rows=row_count,
        positives=positive_count,
        predicted=predicted_count,
        true_positives=true_positive_count,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
    )


@dataclass(frozen=True)
class RankingMetrics:
    """Threshold-free ROC-AUC and PR-AUC; both are ``None`` when ``labels`` has fewer than two classes."""

    roc_auc: float | None
    pr_auc: float | None


def ranking_metrics(labels: Sequence[bool], scores: Sequence[float]) -> RankingMetrics:
    """Compute ROC-AUC and average precision, returning ``None`` fields on single-class inputs."""
    if len(set(labels)) < 2:
        return RankingMetrics(roc_auc=None, pr_auc=None)

    roc_auc = float(roc_auc_score(labels, scores))
    pr_auc = float(average_precision_score(labels, scores))
    return RankingMetrics(roc_auc=roc_auc, pr_auc=pr_auc)


def best_threshold(labels: list[bool], scores: np.ndarray) -> float:
    """Return the threshold among observed ``scores`` values that maximizes binary F1."""
    label_array = np.array(labels, dtype=bool)
    positive_count = int(label_array.sum())
    best_threshold_value = DEFAULT_THRESHOLD
    best_f1 = -1.0

    for threshold in np.unique(scores):
        predicted = scores >= threshold
        true_positives = int(np.sum(predicted & label_array))
        if true_positives == 0:
            continue

        predicted_count = int(np.sum(predicted))
        precision = true_positives / predicted_count
        recall = true_positives / positive_count
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best_threshold_value = float(threshold)
            best_f1 = f1

    return best_threshold_value


def calibration_error(probs: Sequence[float], labels: Sequence[bool], bins: int) -> float:
    """Return expected calibration error across ``bins`` equal-width probability intervals on ``[0, 1]``."""
    probabilities = np.asarray(probs, dtype=float)
    targets = np.asarray(labels, dtype=float)
    edges = np.linspace(0, 1, bins + 1)

    weighted_gap = 0.0
    for bin_index in range(bins):
        lower = edges[bin_index]
        upper = edges[bin_index + 1]
        if bin_index == bins - 1:
            in_bin = (probabilities >= lower) & (probabilities <= upper)
        else:
            in_bin = (probabilities >= lower) & (probabilities < upper)

        if not in_bin.any():
            continue

        bin_count = float(in_bin.sum())
        mean_probability = float(probabilities[in_bin].mean())
        mean_target = float(targets[in_bin].mean())
        weighted_gap += bin_count * abs(mean_probability - mean_target)

    return weighted_gap / len(probabilities)
