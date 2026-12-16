"""Paired significance tests and group-cluster bootstrap intervals for classifier comparisons.

Provides exact two-sided McNemar tests, paired accuracy Wald intervals, and
seeded percentile bootstrap intervals that resample whole duplicate groups so
reposted jobs stay together. Leaves out Wilson binomial intervals (provided by
``dataset.backlog.wilson_interval``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.stats import binomtest

from dataset.backlog import Z

__all__ = ["RESAMPLES", "SEED", "group_bootstrap", "mcnemar", "paired_difference"]

# Draw count balancing 95% percentile interval stability against evaluation runtime.
RESAMPLES = 5000
SEED = 0
INTERVAL_PERCENTILES = (2.5, 97.5)


def mcnemar(first_right: Sequence[bool], second_right: Sequence[bool]) -> dict[str, Any]:
    """Count discordant correctness outcomes and return the exact two-sided McNemar ``p`` value."""
    first_only = 0
    second_only = 0
    both_wrong = 0

    for first_correct, second_correct in zip(first_right, second_right, strict=True):
        if first_correct and not second_correct:
            first_only += 1
        elif second_correct and not first_correct:
            second_only += 1
        elif not first_correct and not second_correct:
            both_wrong += 1

    discordant = first_only + second_only
    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(first_only, discordant, 0.5).pvalue)

    return {
        "first_only_right": first_only,
        "second_only_right": second_only,
        "both_wrong": both_wrong,
        "p": p_value,
    }


def paired_difference(first_only: int, second_only: int, rows: int) -> dict[str, float]:
    """Return paired accuracy difference ``(first - second)`` and its 95% Wald interval."""
    difference = (first_only - second_only) / rows
    variance = (first_only + second_only - (first_only - second_only) ** 2 / rows) / rows**2
    half_width = Z * float(np.sqrt(variance))
    return {
        "difference": difference,
        "low": difference - half_width,
        "high": difference + half_width,
    }


def group_bootstrap(
    groups: Sequence[int],
    statistic: Callable[[np.ndarray], float],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict[str, float]:
    """Compute ``statistic`` on all rows plus its 95% percentile interval over resampled duplicate groups.

    ``statistic`` receives the concatenated row indices of one bootstrap draw,
    repeating rows as many times as their group is sampled.
    """
    members_by_group: dict[int, list[int]] = defaultdict(list)
    for row_index, group_id in enumerate(groups):
        members_by_group[group_id].append(row_index)

    group_keys = sorted(members_by_group)
    group_arrays = [np.array(members_by_group[key]) for key in group_keys]
    group_count = len(group_keys)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, group_count, size=(resamples, group_count))

    sampled_values: list[float] = []
    for draw in draws:
        selected_groups = [group_arrays[group_position] for group_position in draw]
        sampled_indices = np.concatenate(selected_groups)
        sampled_values.append(statistic(sampled_indices))

    draw_values = np.array(sampled_values)
    low, high = np.percentile(draw_values, INTERVAL_PERCENTILES)
    full_value = statistic(np.arange(len(groups)))
    return {
        "value": full_value,
        "low": float(low),
        "high": float(high),
        "share_at_or_below_zero": float(np.mean(draw_values <= 0)),
    }
