"""Compute per-query retrieval metrics with cluster-aware uncertainty estimates.

Accounts for correlated queries sharing a copy group or source posting via
cluster bootstrap confidence intervals, paired cluster sign-flip permutation
tests, and leak-free cluster splits. Ranking runs live in ``retrieval.systems``.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np
from ranx import Qrels, Run, evaluate

from retrieval.systems import RunScores

__all__ = ["RESAMPLES", "SEED", "cluster_bootstrap", "cluster_permutation", "per_query", "split_by_cluster"]

RESAMPLES = 10000
SEED = 0

# Two-sided 95% percentile bootstrap interval bounds.
CI_LOW_PERCENTILE = 2.5
CI_HIGH_PERCENTILE = 97.5

# Floating-point slack so exact ties under sign flips count as >= observed.
PERMUTATION_TIE_EPS = 1e-12


def per_query(qrels: Mapping[str, Mapping[str, int]], run: RunScores, metric: str) -> dict[str, float]:
    """Evaluate ``metric`` per query in ``qrels``, assigning ``0.0`` when ``run`` omits a query."""
    queries = sorted(qrels)
    scored_run = Run({query: dict(run.get(query, {})) for query in queries})
    qrels_obj = Qrels({query: dict(qrels[query]) for query in queries})
    evaluate(qrels_obj, scored_run, metric, make_comparable=True)
    return {query: float(scored_run.scores[metric].get(query, 0.0)) for query in queries}


def group_by_cluster(values: Mapping[str, float], cluster_of: Mapping[str, str]) -> list[np.ndarray]:
    """Group per-query values into sorted per-cluster NumPy arrays for deterministic resampling."""
    clusters: dict[str, list[float]] = defaultdict(list)
    for query in sorted(values):
        clusters[cluster_of[query]].append(values[query])
    return [np.array(clusters[cluster]) for cluster in sorted(clusters)]


def cluster_bootstrap(
    values: Mapping[str, float],
    cluster_of: Mapping[str, str],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Return ``(mean, ci_low, ci_high)`` over queries using cluster-level percentile resampling."""
    clusters = group_by_cluster(values, cluster_of)
    sums = np.array([cluster.sum() for cluster in clusters])
    sizes = np.array([len(cluster) for cluster in clusters])

    draws = np.random.default_rng(seed).integers(0, len(clusters), size=(resamples, len(clusters)))
    resampled_means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    low, high = np.percentile(resampled_means, [CI_LOW_PERCENTILE, CI_HIGH_PERCENTILE])
    point_mean = float(sums.sum() / sizes.sum())
    return point_mean, float(low), float(high)


def cluster_permutation(
    first: Mapping[str, float],
    second: Mapping[str, float],
    cluster_of: Mapping[str, str],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> float:
    """Return the two-sided paired permutation p-value by randomly flipping cluster difference signs."""
    differences = {query: first[query] - second[query] for query in first}
    clusters = group_by_cluster(differences, cluster_of)
    cluster_sums = np.array([cluster.sum() for cluster in clusters])
    query_count = sum(len(cluster) for cluster in clusters)

    observed_mean_difference = abs(cluster_sums.sum()) / query_count
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(resamples, len(clusters)))
    flipped_mean_differences = np.abs(signs @ cluster_sums) / query_count
    extreme_count = int(np.sum(flipped_mean_differences >= observed_mean_difference - PERMUTATION_TIE_EPS))
    return float((1 + extreme_count) / (1 + resamples))


def split_by_cluster(
    queries: Sequence[str],
    cluster_of: Mapping[str, str],
    share: float,
    seed: int = SEED,
) -> tuple[list[str], list[str]]:
    """Partition ``queries`` into ``(tune, test)`` keeping every cluster wholly on one side."""
    clusters = sorted({cluster_of[query] for query in queries})
    random.Random(seed).shuffle(clusters)
    tune_count = round(len(clusters) * share)
    tune_clusters = set(clusters[:tune_count])

    tune = [query for query in queries if cluster_of[query] in tune_clusters]
    test = [query for query in queries if cluster_of[query] not in tune_clusters]
    return tune, test
