import math

import numpy as np
import pytest

from encoder.cascade import cascade_thresholds, fit_temperature, read_haiku_verdicts, run_cascade
from evaluate.metrics import calibration_error


def test_the_temperature_softens_an_overconfident_margin():
    rng = np.random.default_rng(0)
    labels = rng.random(2000) < 0.5
    true_margin = np.where(labels, 1.0, -1.0) + rng.normal(0, 1, 2000)
    assert fit_temperature(true_margin * 4, labels) == pytest.approx(4 * fit_temperature(true_margin, labels), rel=0.01)


def test_a_calibrated_set_has_no_calibration_error():
    assert calibration_error([0.0, 0.0, 1.0, 1.0], [False, False, True, True], 15) == 0.0


def test_the_calibration_error_weighs_each_bin_by_its_rows():
    assert calibration_error([0.9, 0.9], [True, False], 15) == pytest.approx(0.4)


def test_the_bands_are_the_widest_within_the_target():
    probs = [0.95, 0.9, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05]
    labels = [True, True, False, True, False, True, False, False]
    assert cascade_thresholds(probs, labels, 0.0) == (0.1, 0.9)


def test_a_band_with_no_qualifying_row_answers_nothing():
    low, high = cascade_thresholds([0.9, 0.1], [False, True], 0.0)
    assert (low, high) == (-math.inf, math.inf)


def test_the_cascade_answers_the_bands_and_defers_the_middle():
    result, predictions = run_cascade([0.95, 0.5, 0.05, 0.02], [True, True, False, True], 0.1, 0.9,
                                      deferred=[False, False, False, False])
    assert predictions == [True, False, False, False]
    assert (result.answered, result.answered_errors, result.answered_false_negatives) == (3, 1, 1)
    assert result.coverage == 0.75


def test_a_deferred_row_without_haiku_verdicts_takes_its_label():
    _, predictions = run_cascade([0.5], [True], 0.1, 0.9)
    assert predictions == [True]


def test_haiku_verdicts_flip_only_the_listed_rows(tmp_path):
    path = tmp_path / "eval.txt"
    path.write_text("  read         2\n  unparsed     0\n  differs: labeled in reach, read out, https://a\n")
    rows = [{"job_url": "https://a", "label": True}, {"job_url": "https://b", "label": False}]
    assert read_haiku_verdicts(path, rows) == [False, False]


def test_haiku_verdicts_refuse_an_incomplete_run(tmp_path):
    path = tmp_path / "eval.txt"
    path.write_text("  read         1\n  unparsed     0\n")
    with pytest.raises(ValueError):
        read_haiku_verdicts(path, [{"job_url": "a", "label": True}, {"job_url": "b", "label": True}])
