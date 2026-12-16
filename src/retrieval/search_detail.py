"""Break down search evaluation results by per-query wins/losses, fusion weights, RRF, and rerank deltas.

Rebuilds the ``retrieval.search_eval`` runs on the frozen corpus, verifies that
BM25 and convex fusion reproduce the stored ``TUNE_METRIC`` means, and reports
paired cluster bootstrap intervals, permutation p-values, weight sweeps, RRF
comparisons, and reranker deltas against each stack's own first stage.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from evaluate.report import read_jsonl
from retrieval.corpus import digest, read_corpus
from retrieval.reranker import Reranker
from retrieval.search_eval import (
    CORPUS_DIGEST,
    CORPUS_THREADS,
    DEPTHS,
    EMBEDDER,
    METRICS,
    RERANKER,
    SNAPSHOT,
    TUNE_METRIC,
    TUNE_SHARE,
    WEIGHTS,
    QuerySet,
    copy_clusters,
    corpus_vectors,
    dense_variants,
    memoized,
    nl_set,
    posting_set,
)
from retrieval.stats import cluster_bootstrap, cluster_permutation, per_query, split_by_cluster
from retrieval.systems import RunScores, bm25_runs, convex, dense_runs, rerank_runs, rrf
from serve.retrieval import Embedder

__all__ = ["main", "paired"]

# Floating-point threshold separating a win/loss from an exact tie in per-query differences.
TIE_TOLERANCE = 1e-9

# Tolerance when verifying reproduced means against stored search_eval.json outputs.
REPRO_TOLERANCE = 1e-6


def mean_score(values: Mapping[str, float]) -> float:
    """Return the unweighted arithmetic mean across per-query metric values."""
    return float(np.mean(list(values.values())))


def paired(
    first: Mapping[str, float],
    second: Mapping[str, float],
    clusters: Mapping[str, str],
) -> dict[str, Any]:
    """Return cluster-bootstrapped mean difference (``first - second``), permutation p-value, and win/loss/tie counts."""
    differences = {query: first[query] - second[query] for query in first}
    mean, low, high = cluster_bootstrap(differences, clusters)
    p_value = cluster_permutation(first, second, clusters)

    wins = sum(difference > TIE_TOLERANCE for difference in differences.values())
    losses = sum(difference < -TIE_TOLERANCE for difference in differences.values())
    ties = sum(abs(difference) <= TIE_TOLERANCE for difference in differences.values())
    return {
        "difference": mean,
        "low": low,
        "high": high,
        "p": p_value,
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def detail(
    name: str,
    query_set: QuerySet,
    corpus: list[dict[str, Any]],
    vectors: np.ndarray,
    embedder: Embedder,
    reranker: Reranker,
    dense_name: str,
    stored: Mapping[str, Any],
) -> dict[str, Any]:
    """Recompute runs for ``query_set`` and produce paired comparisons, weight grid, RRF, and rerank deltas."""
    urls = [row["job_url"] for row in corpus]
    position = {url: index for index, url in enumerate(urls)}
    by_url = {row["job_url"]: row for row in corpus}
    tune, test = split_by_cluster(sorted(query_set.texts), query_set.cluster_of, TUNE_SHARE)

    bm25 = bm25_runs(corpus, query_set.texts, query_set.own)
    dense_queries = dense_variants(name, query_set, embedder, vectors, position)[dense_name]
    dense = dense_runs(vectors, urls, dense_queries, query_set.own)
    weight = float(stored["tuned"][f"convex {dense_name}"]["weight"])
    fused = convex(bm25, dense, weight)

    test_qrels = {query: query_set.qrels[query] for query in test}
    tune_qrels = {query: query_set.qrels[query] for query in tune}
    clusters = {query: query_set.cluster_of[query] for query in test}

    def test_values(run: RunScores, metric: str) -> dict[str, float]:
        return per_query(test_qrels, run, metric)

    reproduced = {
        "bm25": mean_score(test_values(bm25, TUNE_METRIC)),
        f"convex {dense_name}": mean_score(test_values(fused, TUNE_METRIC)),
    }
    for system, mean in reproduced.items():
        expected_mean = float(stored["systems"][system][TUNE_METRIC]["mean"])
        if abs(mean - expected_mean) > REPRO_TOLERANCE:
            raise SystemExit(f"{name} {system}: {mean} does not reproduce search_eval's {expected_mean}")

    grid: dict[str, dict[str, float]] = {}
    for step in WEIGHTS:
        candidate = convex(bm25, dense, step)
        grid[str(step)] = {
            "tune": mean_score(per_query(tune_qrels, candidate, TUNE_METRIC)),
            "test": mean_score(test_values(candidate, TUNE_METRIC)),
        }

    reciprocal = rrf(bm25, dense)
    score_fn = memoized(reranker, query_set.texts, by_url)
    fused_vs_bm25: dict[str, dict[str, Any]] = {}
    rrf_report: dict[str, dict[str, Any]] = {}

    for metric in METRICS:
        fused_values = test_values(fused, metric)
        bm25_values = test_values(bm25, metric)
        rrf_values = test_values(reciprocal, metric)
        fused_vs_bm25[metric] = paired(fused_values, bm25_values, clusters)
        rrf_report[metric] = {
            "mean": mean_score(rrf_values),
            "fused_minus_rrf": paired(fused_values, rrf_values, clusters),
            "rrf_minus_bm25": paired(rrf_values, bm25_values, clusters),
        }

    rerank_report: dict[str, dict[str, Any]] = {}
    for depth in DEPTHS:
        reranked = rerank_runs(fused, score_fn, depth)
        depth_metrics: dict[str, dict[str, Any]] = {}
        for metric in METRICS:
            reranked_values = test_values(reranked, metric)
            first_stage_values = test_values(fused, metric)
            depth_metrics[metric] = {
                "mean": mean_score(reranked_values),
                "rerank_minus_first_stage": paired(reranked_values, first_stage_values, clusters),
            }
        rerank_report[str(depth)] = depth_metrics

    return {
        "weight": weight,
        "reproduced": reproduced,
        "grid": grid,
        "fused_vs_bm25": fused_vs_bm25,
        "rrf": rrf_report,
        "rerank": rerank_report,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--pipeline", type=Path, default=Path("../job-search-automation"))
    parser.add_argument("--bundles", type=Path, default=Path("models/retrieval"))
    parser.add_argument("--cache", type=Path, default=Path("data/retrieval"))
    parser.add_argument("--stored", type=Path, default=Path("data/results/retrieval_search.json"))
    parser.add_argument("--out", type=Path, default=Path("data/results/search_detail.json"))
    args = parser.parse_args(argv)

    evals = args.pipeline / "evals"
    corpus = read_corpus(evals, args.pipeline / SNAPSHOT)
    corpus_hash = digest(corpus)
    if corpus_hash != CORPUS_DIGEST:
        raise SystemExit(f"the corpus digest is {corpus_hash}, the judgments were read on {CORPUS_DIGEST}")

    embedder = Embedder(args.bundles / EMBEDDER, CORPUS_THREADS)
    reranker = Reranker(args.bundles / RERANKER, CORPUS_THREADS)
    vectors = corpus_vectors(embedder, corpus, args.cache)
    by_url = {row["job_url"]: row for row in corpus}
    search_queries = read_jsonl(evals / "search_queries.jsonl")
    stored = json.loads(args.stored.read_text())

    nl_query_set = nl_set(read_jsonl(evals / "search_nl.jsonl"), copy_clusters(search_queries))
    posting_query_set = posting_set(search_queries, by_url)
    result = {
        "nl": detail("nl", nl_query_set, corpus, vectors, embedder, reranker, "bge prefix", stored["nl"]),
        "posting": detail("posting", posting_query_set, corpus, vectors, embedder, reranker, "bge", stored["posting"]),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
