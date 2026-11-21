"""The paired tests and the grouped bootstrap the follow-up analyses report on a classifier's rows.

A count of errors gets dataset.backlog's Wilson interval, since the normal approximation runs below zero on a small
count. Two models read on the same rows are compared by an exact McNemar test on the rows where they split, with a
Wald interval on the paired difference in accuracy. A split's rows share duplicate groups, the unit the split itself places, so a bootstrap
draws whole groups, and every draw comes from one seeded generator so a rerun reproduces.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np
from scipy.stats import binomtest

from dataset.backlog import Z

__all__ = ["mcnemar", "paired_difference", "group_bootstrap", "RESAMPLES", "SEED"]

RESAMPLES = 5000
SEED = 0


def mcnemar(first_right: Sequence[bool], second_right: Sequence[bool]) -> dict:
    """Count the rows each model alone gets right and return the exact two-sided McNemar p on them."""
    first_only = sum(a and not b for a, b in zip(first_right, second_right, strict=True))
    second_only = sum(b and not a for a, b in zip(first_right, second_right, strict=True))
    both_wrong = sum(not a and not b for a, b in zip(first_right, second_right, strict=True))
    p = 1.0
    if first_only + second_only:
        p = float(binomtest(first_only, first_only + second_only, 0.5).pvalue)
    return {"first_only_right": first_only, "second_only_right": second_only, "both_wrong": both_wrong, "p": p}


def paired_difference(first_only: int, second_only: int, rows: int) -> dict:
    """Return the first model's accuracy minus the second's with its 95 percent Wald interval for paired rows."""
    difference = (first_only - second_only) / rows
    variance = (first_only + second_only - (first_only - second_only) ** 2 / rows) / rows**2
    half = Z * float(np.sqrt(variance))
    return {"difference": difference, "low": difference - half, "high": difference + half}


def group_bootstrap(groups: Sequence[int], statistic: Callable[[np.ndarray], float], resamples: int = RESAMPLES,
                    seed: int = SEED) -> dict:
    """Return the statistic on every row and its 95 percent percentile interval over resampled duplicate groups.

    The statistic takes the row indices of one draw, a row repeated as often as its group was drawn.
    """
    members: dict[int, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        members[group].append(index)
    keys = sorted(members)
    rows_of = [np.array(members[key]) for key in keys]
    draws = np.random.default_rng(seed).integers(0, len(keys), size=(resamples, len(keys)))
    values = np.array([statistic(np.concatenate([rows_of[i] for i in draw])) for draw in draws])
    low, high = np.percentile(values, [2.5, 97.5])
    return {"value": statistic(np.arange(len(groups))), "low": float(low), "high": float(high),
            "share_at_or_below_zero": float(np.mean(values <= 0))}
