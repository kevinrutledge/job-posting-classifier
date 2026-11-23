"""Binary metrics on is_entry_level, the numbers every model in this repo reports against the same rows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

__all__ = ["BinaryMetrics", "binary_metrics", "RankingMetrics", "ranking_metrics", "best_threshold", "calibration_error"]


@dataclass(frozen=True)
class BinaryMetrics:
    rows: int
    positives: int
    predicted: int
    true_positives: int
    accuracy: float | None
    precision: float | None
    recall: float | None
    f1: float | None


def binary_metrics(labels: Sequence[bool], predictions: Sequence[bool]) -> BinaryMetrics:
    """Count the confusion matrix and return the metrics, None where a denominator is zero."""
    if len(labels) != len(predictions):
        raise ValueError("labels and predictions differ in length")
    rows = len(labels)
    positives = sum(labels)
    predicted = sum(predictions)
    true_positives = 0
    correct = 0
    for label, prediction in zip(labels, predictions, strict=True):
        if label and prediction:
            true_positives += 1
        if label == prediction:
            correct += 1

    accuracy = None
    if rows:
        accuracy = correct / rows
    precision = None
    if predicted:
        precision = true_positives / predicted
    recall = None
    if positives:
        recall = true_positives / positives
    f1 = None
    if precision and recall:
        f1 = 2 * precision * recall / (precision + recall)
    return BinaryMetrics(rows, positives, predicted, true_positives, accuracy, precision, recall, f1)


@dataclass(frozen=True)
class RankingMetrics:
    roc_auc: float | None
    pr_auc: float | None


def ranking_metrics(labels: Sequence[bool], scores: Sequence[float]) -> RankingMetrics:
    """Return ROC-AUC and average precision, None when the rows hold one class."""
    if len(set(labels)) < 2:
        return RankingMetrics(None, None)
    return RankingMetrics(float(roc_auc_score(labels, scores)), float(average_precision_score(labels, scores)))


def best_threshold(labels: list[bool], scores: np.ndarray) -> float:
    """Return the score threshold that maximizes F1 over the given rows."""
    best, best_f1 = 0.5, -1.0
    for threshold in np.unique(scores):
        predicted = scores >= threshold
        true_positives = int(np.sum(predicted & np.array(labels)))
        if true_positives == 0:
            continue
        precision = true_positives / int(np.sum(predicted))
        recall = true_positives / sum(labels)
        f1 = 2 * precision * recall / (precision + recall)
        if f1 > best_f1:
            best, best_f1 = float(threshold), f1
    return best


def calibration_error(probs: Sequence[float], labels: Sequence[bool], bins: int) -> float:
    """Return the expected calibration error over equal-width bins of the in-reach probability."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        if i == bins - 1:
            in_bin = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            in_bin = (p >= edges[i]) & (p < edges[i + 1])
        if in_bin.any():
            total += in_bin.sum() * abs(p[in_bin].mean() - y[in_bin].mean())
    return total / len(p)
