"""Per-query retrieval metrics with uncertainty estimated over query clusters rather than queries.

Queries drawn from one cluster, the postings of one labeled copy group or the queries written from one posting, are
not independent, so resampling queries alone understates the variance. The bootstrap resamples clusters with
replacement and averages every query in the drawn clusters, and the paired permutation test flips the sign of each
cluster's summed difference between two systems. Both draw from one seeded generator, so a report reproduces.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np
from ranx import Qrels, Run, evaluate

from retrieval.systems import RunScores

__all__ = ["per_query", "cluster_bootstrap", "cluster_permutation", "split_by_cluster", "RESAMPLES", "SEED"]

RESAMPLES = 10000
SEED = 0


def per_query(qrels: Mapping[str, Mapping[str, int]], run: RunScores, metric: str) -> dict[str, float]:
    """Return metric for each query in qrels, a query the run lists nothing for scoring 0."""
    queries = sorted(qrels)
    scored = Run({query: dict(run.get(query, {})) for query in queries})
    evaluate(Qrels({query: dict(qrels[query]) for query in queries}), scored, metric, make_comparable=True)
    return {query: float(scored.scores[metric].get(query, 0.0)) for query in queries}


def grouped(values: Mapping[str, float], cluster_of: Mapping[str, str]) -> list[np.ndarray]:
    clusters: dict[str, list[float]] = defaultdict(list)
    for query in sorted(values):
        clusters[cluster_of[query]].append(values[query])
    return [np.array(clusters[cluster]) for cluster in sorted(clusters)]


def cluster_bootstrap(values: Mapping[str, float], cluster_of: Mapping[str, str], resamples: int = RESAMPLES,
                      seed: int = SEED) -> tuple[float, float, float]:
    """Return the mean over queries and its 95 percent percentile interval from resampled clusters."""
    clusters = grouped(values, cluster_of)
    sums = np.array([cluster.sum() for cluster in clusters])
    sizes = np.array([len(cluster) for cluster in clusters])
    draws = np.random.default_rng(seed).integers(0, len(clusters), size=(resamples, len(clusters)))
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(sums.sum() / sizes.sum()), float(low), float(high)


def cluster_permutation(first: Mapping[str, float], second: Mapping[str, float], cluster_of: Mapping[str, str],
                        resamples: int = RESAMPLES, seed: int = SEED) -> float:
    """Return the two-sided p of the mean paired difference, flipping each cluster's sign at random."""
    differences = {query: first[query] - second[query] for query in first}
    clusters = grouped(differences, cluster_of)
    sums = np.array([cluster.sum() for cluster in clusters])
    count = sum(len(cluster) for cluster in clusters)
    observed = abs(sums.sum()) / count
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(resamples, len(clusters)))
    flipped = np.abs(signs @ sums) / count
    return float((1 + np.sum(flipped >= observed - 1e-12)) / (1 + resamples))


def split_by_cluster(queries: Sequence[str], cluster_of: Mapping[str, str], share: float,
                     seed: int = SEED) -> tuple[list[str], list[str]]:
    """Split the queries into a tuning share and a test rest, every cluster wholly on one side."""
    clusters = sorted({cluster_of[query] for query in queries})
    random.Random(seed).shuffle(clusters)
    tune = set(clusters[:round(len(clusters) * share)])
    first = [query for query in queries if cluster_of[query] in tune]
    rest = [query for query in queries if cluster_of[query] not in tune]
    return first, rest
