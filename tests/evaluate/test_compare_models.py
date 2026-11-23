import numpy as np
import pytest

from evaluate.compare_models import compare, precision_at_recall

LABELS = np.array([True, True, True, False, False, False])
SCORES = np.array([0.9, 0.8, 0.3, 0.7, 0.2, 0.1])


def test_precision_at_recall_is_the_best_precision_reaching_that_recall():
    assert precision_at_recall(LABELS, SCORES, 2 / 3) == 1.0
    assert precision_at_recall(LABELS, SCORES, 1.0) == pytest.approx(0.75)


def test_each_pair_is_tested_on_the_rows_where_the_models_split():
    rule = np.array([True, True, True, True, True, False])
    encoder = SCORES >= 0.5
    logistic = SCORES >= 0.25
    result = compare(LABELS, [0, 1, 2, 3, 4, 5],
                     {"encoder": encoder, "logistic": logistic, "policy": logistic, "title_rule": rule},
                     {"encoder": SCORES, "logistic": SCORES, "policy": SCORES})
    assert result["models"]["title_rule"]["recall"] == 1.0
    assert result["precision_at_rule_recall"]["encoder"] == pytest.approx(0.75)
    assert result["precision_at_rule_recall"]["title_rule"] == pytest.approx(0.6)
    versus = result["pairs"]["encoder_minus_title_rule"]["mcnemar"]
    assert (versus["first_only_right"], versus["second_only_right"]) == (1, 1)
