"""Build judgment pools and evaluate retrieval stacks on the hard corpus.

Evaluates BM25, ``bge-small-en-v1.5`` (plain and query-prefixed), convex
fusion tuned on one-third of query clusters, and cross-encoder reranking at
depths 20, 30, and 50 on both posting queries and natural-language queries.
Per-query win/loss and weight-grid breakdowns live in ``retrieval.search_detail``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from evaluate.report import read_jsonl
from retrieval.corpus import digest, read_corpus
from retrieval.reranker import Reranker
from retrieval.stats import cluster_bootstrap, cluster_permutation, per_query, split_by_cluster
from retrieval.systems import WORDS, RunScores, bm25_runs, convex, dense_runs, ranked, rerank_runs
from retrieval.text import posting_text
from serve.retrieval import Embedder

__all__ = [
    "CORPUS_DIGEST",
    "CORPUS_THREADS",
    "DEPTHS",
    "EMBEDDER",
    "METRICS",
    "QuerySet",
    "RERANKER",
    "SNAPSHOT",
    "TUNE_METRIC",
    "TUNE_SHARE",
    "WEIGHTS",
    "copy_clusters",
    "corpus_vectors",
    "dense_variants",
    "judged_share",
    "main",
    "memoized",
    "nl_set",
    "overlap",
    "overlap_slices",
    "pool_rows",
    "posting_set",
    "tune_weight",
]

EMBEDDER = "bge-small-en-v1.5"
RERANKER = "ms-marco-minilm-l6-v2"

# Uniform 0.1 fusion-weight grid across [0.0, 1.0].
WEIGHTS = tuple(step / 10 for step in range(11))

# Fixed weights used to build natural-language judgment pools before tuning weights on judgments.
POOL_WEIGHTS = (0.2, 0.5, 0.8)
POOL_RERANK_WEIGHT = 0.5
DEPTHS = (20, 30, 50)
POOL_DEPTH = 20
TUNE_SHARE = 1 / 3
TUNE_METRIC = "ndcg@10"
METRICS = ("recall@10", "recall@50", "mrr@100", "ndcg@10")
BASELINES = ("bge", "bm25")

# Matches the four performance cores on Apple M3 for offline corpus embedding.
CORPUS_THREADS = 4

# Frozen SQLite snapshot and digest tying natural-language judgments to exact distractor text.
SNAPSHOT = Path("data/snapshots/jobs-2026-11-06.db")
CORPUS_DIGEST = "886b8843f9729c71"


@dataclass(frozen=True)
class QuerySet:
    texts: dict[str, str]
    qrels: dict[str, dict[str, int]]
    cluster_of: dict[str, str]
    own: dict[str, str]
    judged: dict[str, set[str]]
    dropped: int
    sources: dict[str, str]


def copy_clusters(search_queries: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Map every labeled posting URL to the lexicographically first URL in its copy group."""
    cluster_of: dict[str, str] = {}
    for row in search_queries:
        members = sorted([row["query"], *row["relevant"]])
        for url in members:
            cluster_of[url] = members[0]
    return cluster_of


def posting_set(search_queries: Sequence[Mapping[str, Any]], by_url: Mapping[str, Mapping[str, Any]]) -> QuerySet:
    """Build the posting-query evaluation set, excluding each query's own URL from its results."""
    cluster_of = copy_clusters(search_queries)
    queries = [row["query"] for row in search_queries]
    return QuerySet(
        texts={url: posting_text(by_url[url]) for url in queries},
        qrels={row["query"]: dict(row["relevant"]) for row in search_queries},
        cluster_of={url: cluster_of[url] for url in queries},
        own={url: url for url in queries},
        judged={row["query"]: set(row["relevant"]) for row in search_queries},
        dropped=0,
        sources={url: url for url in queries},
    )


def nl_set(rows: Sequence[Mapping[str, Any]], cluster_of: Mapping[str, str]) -> QuerySet:
    """Build the natural-language evaluation set, dropping queries with no relevant judgment."""
    texts: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}
    query_clusters: dict[str, str] = {}
    judged: dict[str, set[str]] = {}
    sources: dict[str, str] = {}
    dropped = 0

    for row in rows:
        relevant_grades = {url: grade for url, grade in row["judged"].items() if grade > 0}
        if not relevant_grades:
            dropped += 1
            continue

        query_id = row["id"]
        source_url = row["source"]
        texts[query_id] = row["query"]
        qrels[query_id] = relevant_grades
        query_clusters[query_id] = cluster_of.get(source_url, source_url)
        judged[query_id] = set(row["judged"])
        sources[query_id] = source_url

    return QuerySet(
        texts=texts,
        qrels=qrels,
        cluster_of=query_clusters,
        own={},
        judged=judged,
        dropped=dropped,
        sources=sources,
    )


def tune_weight(
    lexical: RunScores,
    dense: RunScores,
    qrels: Mapping[str, Mapping[str, int]],
    queries: Sequence[str],
) -> tuple[float, float]:
    """Return ``(best_weight, mean_metric)`` maximizing ``TUNE_METRIC`` on ``queries`` (lower weight on ties)."""
    subset = {query: qrels[query] for query in queries}
    best_weight = WEIGHTS[0]
    best_mean = -1.0

    for weight in WEIGHTS:
        fused = convex(lexical, dense, weight)
        values = per_query(subset, fused, TUNE_METRIC)
        mean = float(np.mean(list(values.values())))
        if mean > best_mean:
            best_weight = weight
            best_mean = mean

    return best_weight, best_mean


def judged_share(run: RunScores, judged: Mapping[str, set[str]], queries: Sequence[str], depth: int = 10) -> float:
    """Return the fraction of top-``depth`` results across ``queries`` that received a judgment."""
    judged_hits = 0
    total_slots = 0

    for query in queries:
        top_urls = ranked(run[query])[:depth]
        judged_urls = judged[query]
        for url in top_urls:
            total_slots += 1
            if url in judged_urls:
                judged_hits += 1

    return judged_hits / total_slots


def overlap(query: str, source: str) -> float:
    """Return the fraction of distinct query words that also appear in ``source``."""
    query_words = set(WORDS.findall(query.lower()))
    source_words = set(WORDS.findall(source.lower()))
    return len(query_words & source_words) / len(query_words)


def overlap_slices(values: Mapping[str, Mapping[str, float]], overlaps: Mapping[str, float]) -> dict[str, Any]:
    """Split queries at the median source-word overlap and report each system's low/high slice means."""
    median_overlap = float(np.median(list(overlaps.values())))
    low_queries = [query for query in overlaps if overlaps[query] <= median_overlap]
    high_queries = [query for query in overlaps if overlaps[query] > median_overlap]

    systems: dict[str, dict[str, float | None]] = {}
    for system, per_query_values in values.items():
        low_mean = float(np.mean([per_query_values[query] for query in low_queries]))
        if high_queries:
            high_mean: float | None = float(np.mean([per_query_values[query] for query in high_queries]))
        else:
            high_mean = None
        systems[system] = {"low": low_mean, "high": high_mean}

    return {
        "median": median_overlap,
        "low_queries": len(low_queries),
        "high_queries": len(high_queries),
        "systems": systems,
    }


def pool_rows(
    queries: Sequence[Mapping[str, Any]],
    runs: Mapping[str, RunScores],
    depth: int = POOL_DEPTH,
) -> list[dict[str, Any]]:
    """Attach each query's sorted union of its source URL and every system's top-``depth`` URLs."""
    rows: list[dict[str, Any]] = []
    for query in queries:
        candidates = {query["source"]}
        for run in runs.values():
            candidates.update(ranked(run[query["id"]])[:depth])
        rows.append({**query, "candidates": sorted(candidates)})
    return rows


def corpus_vectors(embedder: Embedder, corpus: Sequence[dict[str, Any]], cache: Path) -> np.ndarray:
    """Return cached or freshly computed float32 corpus vectors keyed by model ID and corpus digest."""
    cache_path = cache / f"{embedder.model}_{digest(corpus)}.npz"
    if cache_path.exists():
        return np.load(cache_path)["vectors"]

    vectors = np.array(embedder.embed(corpus), dtype=np.float32)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, vectors=vectors)
    return vectors


def memoized(
    reranker: Reranker,
    texts: Mapping[str, str],
    by_url: Mapping[str, Mapping[str, Any]],
) -> Callable[[str, list[str]], list[float]]:
    """Memoize cross-encoder scores per ``(query, url)`` across rerank depths."""
    cache: dict[tuple[str, str], float] = {}

    def score(query: str, urls: list[str]) -> list[float]:
        missing = [url for url in urls if (query, url) not in cache]
        if missing:
            candidate_texts = [posting_text(by_url[url]) for url in missing]
            values = reranker.score_texts(texts[query], candidate_texts)
            for url, value in zip(missing, values, strict=True):
                cache[(query, url)] = value
        return [cache[(query, url)] for url in urls]

    return score


def dense_variants(
    name: str,
    query_set: QuerySet,
    embedder: Embedder,
    vectors: np.ndarray,
    position: Mapping[str, int],
) -> dict[str, dict[str, np.ndarray]]:
    """Return dense query vectors: document embeddings for posting queries, plain and prefixed for NL queries."""
    if name == "posting":
        return {"bge": {query: vectors[position[query]] for query in query_set.texts}}

    queries = list(query_set.texts)
    query_texts = [query_set.texts[query] for query in queries]
    plain = np.array(embedder.embed_texts(query_texts), dtype=np.float32)
    prefixed = np.array(embedder.embed_queries(query_texts), dtype=np.float32)
    return {
        "bge": dict(zip(queries, plain, strict=True)),
        "bge prefix": dict(zip(queries, prefixed, strict=True)),
    }


def interval(values: Mapping[str, float], cluster_of: Mapping[str, str]) -> dict[str, float]:
    """Return the cluster-bootstrapped mean and 95% interval bounds as a mapping."""
    mean, low, high = cluster_bootstrap(values, cluster_of)
    return {"mean": mean, "low": low, "high": high}


def score_set(
    name: str,
    query_set: QuerySet,
    corpus: Sequence[dict[str, Any]],
    vectors: np.ndarray,
    embedder: Embedder,
    reranker: Reranker,
) -> dict[str, Any]:
    """Tune fusion weights on one-third of clusters and report held-out metrics, CIs, and p-values."""
    urls = [row["job_url"] for row in corpus]
    position = {url: index for index, url in enumerate(urls)}
    by_url = {row["job_url"]: row for row in corpus}
    tune, test = split_by_cluster(sorted(query_set.texts), query_set.cluster_of, TUNE_SHARE)

    runs: dict[str, RunScores] = {"bm25": bm25_runs(corpus, query_set.texts, query_set.own)}
    tuned: dict[str, dict[str, float]] = {}
    for dense_name, queries in dense_variants(name, query_set, embedder, vectors, position).items():
        runs[dense_name] = dense_runs(vectors, urls, queries, query_set.own)
        weight, tune_mean = tune_weight(runs["bm25"], runs[dense_name], query_set.qrels, tune)
        runs[f"convex {dense_name}"] = convex(runs["bm25"], runs[dense_name], weight)
        tuned[f"convex {dense_name}"] = {"weight": weight, TUNE_METRIC: tune_mean}

    tune_qrels = {query: query_set.qrels[query] for query in tune}
    tune_means = {
        system: float(np.mean(list(per_query(tune_qrels, run, TUNE_METRIC).values())))
        for system, run in runs.items()
    }
    first_stage = max(tune_means, key=tune_means.__getitem__)

    score_fn = memoized(reranker, query_set.texts, by_url)
    for depth in DEPTHS:
        runs[f"{first_stage} + rerank@{depth}"] = rerank_runs(runs[first_stage], score_fn, depth)
    print(f"{name}: scored {len(runs)} systems", flush=True)

    test_qrels = {query: query_set.qrels[query] for query in test}
    clusters = {query: query_set.cluster_of[query] for query in test}
    values = {
        system: {metric: per_query(test_qrels, run, metric) for metric in METRICS}
        for system, run in runs.items()
    }

    systems: dict[str, dict[str, Any]] = {}
    for system in runs:
        entry: dict[str, Any] = {metric: interval(values[system][metric], clusters) for metric in METRICS}
        for baseline in BASELINES:
            if system == baseline:
                continue
            entry[f"p_vs_{baseline}"] = {
                metric: cluster_permutation(values[system][metric], values[baseline][metric], clusters)
                for metric in METRICS
            }
        if name == "nl":
            entry["judged_at_10"] = judged_share(runs[system], query_set.judged, test)
        systems[system] = entry

    extra: dict[str, Any] = {}
    if name == "nl":
        overlaps = {
            query: overlap(query_set.texts[query], posting_text(by_url[query_set.sources[query]]))
            for query in test
        }
        extra["overlap"] = overlap_slices({system: values[system][TUNE_METRIC] for system in runs}, overlaps)

    return {
        **extra,
        "queries": len(query_set.texts),
        "dropped": query_set.dropped,
        "tune_queries": len(tune),
        "test_queries": len(test),
        "test_clusters": len(set(clusters.values())),
        "tuned": tuned,
        "tune_means": tune_means,
        "first_stage": first_stage,
        "systems": systems,
    }


def build_pool(
    queries: Sequence[Mapping[str, Any]],
    corpus: Sequence[dict[str, Any]],
    vectors: np.ndarray,
    embedder: Embedder,
    reranker: Reranker,
) -> list[dict[str, Any]]:
    """Build natural-language candidate pools across BM25, dense, fixed-weight convex, and reranked runs."""
    texts = {query["id"]: query["query"] for query in queries}
    query_set = QuerySet(
        texts=texts,
        qrels={},
        cluster_of={},
        own={},
        judged={},
        dropped=0,
        sources={},
    )
    urls = [row["job_url"] for row in corpus]
    position = {url: index for index, url in enumerate(urls)}
    by_url = {row["job_url"]: row for row in corpus}

    runs: dict[str, RunScores] = {"bm25": bm25_runs(corpus, texts)}
    score_fn = memoized(reranker, texts, by_url)
    for dense_name, query_vectors in dense_variants("nl", query_set, embedder, vectors, position).items():
        runs[dense_name] = dense_runs(vectors, urls, query_vectors)
        for weight in POOL_WEIGHTS:
            runs[f"convex {dense_name} {weight}"] = convex(runs["bm25"], runs[dense_name], weight)
        base_run = runs[f"convex {dense_name} {POOL_RERANK_WEIGHT}"]
        runs[f"rerank {dense_name}"] = rerank_runs(base_run, score_fn, max(DEPTHS))

    return pool_rows(queries, runs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("action", choices=["pool", "score"])
    parser.add_argument("--pipeline", type=Path, default=Path("../job-search-automation"))
    parser.add_argument("--db", type=Path, help="the database the distractors are read from, the pipeline's SNAPSHOT")
    parser.add_argument("--bundles", type=Path, default=Path("models/retrieval"))
    parser.add_argument("--cache", type=Path, default=Path("data/retrieval"))
    parser.add_argument("--pool", type=Path, default=Path("data/results/search_nl_pool.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/results/retrieval_search.json"))
    args = parser.parse_args(argv)

    evals = args.pipeline / "evals"
    corpus = read_corpus(evals, args.db or args.pipeline / SNAPSHOT)
    corpus_hash = digest(corpus)
    if corpus_hash != CORPUS_DIGEST:
        raise SystemExit(f"the corpus digest is {corpus_hash}, the judgments were read on {CORPUS_DIGEST}")

    embedder = Embedder(args.bundles / EMBEDDER, CORPUS_THREADS)
    reranker = Reranker(args.bundles / RERANKER, CORPUS_THREADS)
    vectors = corpus_vectors(embedder, corpus, args.cache)
    by_url = {row["job_url"]: row for row in corpus}
    search_queries = read_jsonl(evals / "search_queries.jsonl")

    if args.action == "pool":
        queries = read_jsonl(evals / "search_nl_queries.jsonl")
        rows = build_pool(queries, corpus, vectors, embedder, reranker)
        args.pool.parent.mkdir(parents=True, exist_ok=True)
        args.pool.write_text("".join(json.dumps(row) + "\n" for row in rows))
        sizes = [len(row["candidates"]) for row in rows]
        print(f"{len(rows)} queries pooled, {sum(sizes)} candidates, {min(sizes)} to {max(sizes)} a query")
        return 0

    result: dict[str, Any] = {
        "corpus": {
            "postings": len(corpus),
            "digest": corpus_hash,
            "embedder": embedder.model,
            "reranker": reranker.model,
        },
        "posting": score_set("posting", posting_set(search_queries, by_url), corpus, vectors, embedder, reranker),
    }
    judged_path = evals / "search_nl.jsonl"
    if judged_path.exists():
        nl_query_set = nl_set(read_jsonl(judged_path), copy_clusters(search_queries))
        result["nl"] = score_set("nl", nl_query_set, corpus, vectors, embedder, reranker)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
