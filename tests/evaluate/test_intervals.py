import numpy as np
import pytest

from evaluate.intervals import group_bootstrap, mcnemar, paired_difference


class TestMcnemar:
    def test_counts_the_split_rows_and_an_even_split_gives_one(self):
        first = [True, True, False, False, True]
        second = [True, False, True, False, True]
        result = mcnemar(first, second)
        assert (result["first_only_right"], result["second_only_right"], result["both_wrong"]) == (1, 1, 1)
        assert result["p"] == pytest.approx(1.0)

    def test_no_split_rows_gives_one(self):
        assert mcnemar([True, False], [True, False])["p"] == 1.0


class TestPairedDifference:
    def test_even_split_centers_on_zero(self):
        result = paired_difference(22, 22, 1025)
        assert result["difference"] == 0
        assert result["high"] == pytest.approx(-result["low"])
        assert result["high"] == pytest.approx(1.96 * np.sqrt(44) / 1025, rel=1e-3)


class TestGroupBootstrap:
    def test_a_group_is_drawn_whole(self):
        groups = [1, 1, 2]
        values = np.array([1.0, 1.0, 0.0])
        result = group_bootstrap(groups, lambda rows: float(np.mean(values[rows])), resamples=200)
        assert result["value"] == pytest.approx(2 / 3)
        assert result["low"] == pytest.approx(0.0)
        assert result["high"] == pytest.approx(1.0)

    def test_the_same_seed_reproduces(self):
        groups = list(range(30))
        values = np.arange(30, dtype=float)
        first = group_bootstrap(groups, lambda rows: float(np.mean(values[rows])), resamples=100)
        second = group_bootstrap(groups, lambda rows: float(np.mean(values[rows])), resamples=100)
        assert first == second
