"""Break the natural-language search result down by query, by fusion weight, and against each system's own baseline.

retrieval.search_eval reports each system's mean and its p against BM25 and bge alone. A reader of the fused stack
asks how many queries it wins, whether its weight sits on a broad top or a lucky point, whether reciprocal rank
fusion would have done as well, and whether the reranker lowered its own first stage. This rebuilds the runs the way
search_eval scores them, on the same frozen corpus, split, and judgments, checks that BM25 and the fused stack
reproduce search_eval's means, and reports the per-query wins and losses, every fusion weight on the tuning and test
queries, RRF, and each rerank depth against the stack it reorders, for every metric, on both query sets.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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

TOLERANCE = 1e-9


def paired(first: dict[str, float], second: dict[str, float], clusters: dict[str, str]) -> dict:
    """Return the mean difference first minus second, its cluster interval and p, and the per-query tally."""
    differences = {query: first[query] - second[query] for query in first}
    mean, low, high = cluster_bootstrap(differences, clusters)
    return {"difference": mean, "low": low, "high": high, "p": cluster_permutation(first, second, clusters),
            "wins": sum(d > TOLERANCE for d in differences.values()),
            "losses": sum(d < -TOLERANCE for d in differences.values()),
            "ties": sum(abs(d) <= TOLERANCE for d in differences.values())}


def detail(name: str, qset: QuerySet, corpus: list[dict], vectors: np.ndarray, embedder: Embedder,
           reranker: Reranker, dense_name: str, stored: dict) -> dict:
    urls = [row["job_url"] for row in corpus]
    position = {url: index for index, url in enumerate(urls)}
    by_url = {row["job_url"]: row for row in corpus}
    tune, test = split_by_cluster(sorted(qset.texts), qset.cluster_of, TUNE_SHARE)
    bm25 = bm25_runs(corpus, qset.texts, qset.own)
    dense = dense_runs(vectors, urls, dense_variants(name, qset, embedder, vectors, position)[dense_name], qset.own)
    weight = stored["tuned"][f"convex {dense_name}"]["weight"]
    fused = convex(bm25, dense, weight)
    test_qrels = {query: qset.qrels[query] for query in test}
    tune_qrels = {query: qset.qrels[query] for query in tune}
    clusters = {query: qset.cluster_of[query] for query in test}

    def values(run: RunScores, metric: str) -> dict[str, float]:
        return per_query(test_qrels, run, metric)

    checks = {"bm25": float(np.mean(list(values(bm25, TUNE_METRIC).values()))),
              f"convex {dense_name}": float(np.mean(list(values(fused, TUNE_METRIC).values())))}
    for system, mean in checks.items():
        want = stored["systems"][system][TUNE_METRIC]["mean"]
        if abs(mean - want) > 1e-6:
            raise SystemExit(f"{name} {system}: {mean} does not reproduce search_eval's {want}")

    grid = {}
    for step in WEIGHTS:
        run = convex(bm25, dense, step)
        grid[str(step)] = {"tune": float(np.mean(list(per_query(tune_qrels, run, TUNE_METRIC).values()))),
                           "test": float(np.mean(list(values(run, TUNE_METRIC).values())))}
    reciprocal = rrf(bm25, dense)
    score = memoized(reranker, qset.texts, by_url)
    report: dict = {"weight": weight, "reproduced": checks, "grid": grid, "fused_vs_bm25": {}, "rrf": {},
                    "rerank": {}}
    for metric in METRICS:
        fused_values = values(fused, metric)
        report["fused_vs_bm25"][metric] = paired(fused_values, values(bm25, metric), clusters)
        rrf_values = values(reciprocal, metric)
        report["rrf"][metric] = {"mean": float(np.mean(list(rrf_values.values()))),
                                 "fused_minus_rrf": paired(fused_values, rrf_values, clusters),
                                 "rrf_minus_bm25": paired(rrf_values, values(bm25, metric), clusters)}
    for depth in DEPTHS:
        reranked = rerank_runs(fused, score, depth)
        report["rerank"][str(depth)] = {
            metric: {"mean": float(np.mean(list(values(reranked, metric).values()))),
                     "rerank_minus_first_stage": paired(values(reranked, metric), values(fused, metric), clusters)}
            for metric in METRICS
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pipeline", type=Path, default=Path("../job-search-automation"))
    parser.add_argument("--bundles", type=Path, default=Path("models/retrieval"))
    parser.add_argument("--cache", type=Path, default=Path("data/retrieval"))
    parser.add_argument("--stored", type=Path, default=Path("data/results/retrieval_search.json"))
    parser.add_argument("--out", type=Path, default=Path("data/results/search_detail.json"))
    args = parser.parse_args(argv)
    evals = args.pipeline / "evals"
    corpus = read_corpus(evals, args.pipeline / SNAPSHOT)
    if digest(corpus) != CORPUS_DIGEST:
        raise SystemExit(f"the corpus digest is {digest(corpus)}, the judgments were read on {CORPUS_DIGEST}")
    embedder = Embedder(args.bundles / EMBEDDER, CORPUS_THREADS)
    reranker = Reranker(args.bundles / RERANKER, CORPUS_THREADS)
    vectors = corpus_vectors(embedder, corpus, args.cache)
    by_url = {row["job_url"]: row for row in corpus}
    search_queries = read_jsonl(evals / "search_queries.jsonl")
    stored = json.loads(args.stored.read_text())
    result = {
        "nl": detail("nl", nl_set(read_jsonl(evals / "search_nl.jsonl"), copy_clusters(search_queries)), corpus,
                     vectors, embedder, reranker, "bge prefix", stored["nl"]),
        "posting": detail("posting", posting_set(search_queries, by_url), corpus, vectors, embedder, reranker, "bge",
                          stored["posting"]),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
