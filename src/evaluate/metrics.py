"""Binary metrics on is_entry_level, the numbers every model in this repo reports against the same rows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = ["BinaryMetrics", "binary_metrics"]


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
