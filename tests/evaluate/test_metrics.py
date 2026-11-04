import pytest

from evaluate.metrics import binary_metrics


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
