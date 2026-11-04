import numpy as np
import pytest

from evaluate.metrics import best_threshold, binary_metrics, ranking_metrics


def test_the_metrics_follow_the_confusion_matrix():
    metrics = binary_metrics([True, True, False, False], [True, False, True, False])
    assert (metrics.rows, metrics.positives, metrics.predicted, metrics.true_positives) == (4, 2, 2, 1)
    assert metrics.accuracy == 0.5
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1 == 0.5


def test_a_zero_denominator_gives_none():
    metrics = binary_metrics([False, False], [False, False])
    assert metrics.accuracy == 1.0
    assert metrics.precision is None
    assert metrics.recall is None
    assert metrics.f1 is None


def test_no_rows_gives_none():
    assert binary_metrics([], []).accuracy is None


def test_lengths_must_match():
    with pytest.raises(ValueError):
        binary_metrics([True], [])


def test_the_ranking_metrics_score_a_perfect_ranking_at_one():
    metrics = ranking_metrics([False, True, False, True], [0.1, 0.9, 0.2, 0.8])
    assert metrics.roc_auc == 1.0
    assert metrics.pr_auc == 1.0


def test_one_class_gives_no_ranking_metrics():
    assert ranking_metrics([True, True], [0.4, 0.6]).roc_auc is None


def test_the_threshold_maximizes_f1():
    labels = [False, False, True, True]
    assert best_threshold(labels, np.array([0.1, 0.4, 0.6, 0.9])) == 0.6
