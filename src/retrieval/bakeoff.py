"""Benchmark BM25, dense embedders, RRF fusion, and reranking on the same-posting evaluation set.

Scores search quality (recall, MRR, nDCG with Fisher's randomization test),
same-posting pair ranks, zero-false-join thresholds, and catalog-scale CPU
costs. Natural-language search evaluation on the harder corpus lives in
``retrieval.search_eval``.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
from ranx import Qrels, Run, compare

from evaluate.report import SPLITS, read_jsonl, split_rows
from retrieval.reranker import Reranker
from retrieval.systems import POOL, RunScores, bm25_runs, dense_runs, ranked, rerank_runs, rrf
from serve.retrieval import Embedder

__all__ = ["auc", "corpus_rows", "main", "pair_ranks", "zero_false_joins"]

EMBEDDERS = ("bge-small-en-v1.5", "gte-modernbert-base")
RERANKER = "ms-marco-minilm-l6-v2"
DISTRACTORS = 2000
SEED = 0
RERANK_DEPTH = 50

# Matches the four performance cores on Apple M3 for offline corpus embedding.
CORPUS_THREADS = 4

TOP_PAIR_CUTOFF = 10
TIMING_TRIALS = 5
FLOAT32_BYTES = 4
BYTES_PER_MB = 1e6
SECONDS_PER_HOUR = 3600.0
METRICS = ["recall@10", "recall@50", "mrr@100", "ndcg@10"]


def corpus_rows(
    labeled: Sequence[Mapping[str, Any]],
    dataset: Sequence[Mapping[str, Any]],
    size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Combine ``labeled`` postings with ``size`` seeded distractors excluding matching URLs or descriptions."""
    labeled_urls = {row["job_url"] for row in labeled}
    labeled_descriptions = {row["description"] for row in labeled}
    candidates = [
        row
        for row in dataset
        if row["job_url"] not in labeled_urls and row["description"] not in labeled_descriptions
    ]

    sample = random.Random(seed).sample(candidates, size)
    combined = [*labeled, *sample]
    return [{key: row[key] for key in ("job_url", "title", "description")} for row in combined]


def pair_ranks(run: RunScores, pairs: Sequence[Mapping[str, Any]]) -> list[int | None]:
    """Return the better (smaller) 1-based rank each side of a pair gives the other, or ``None`` if absent."""
    ranks: list[int | None] = []
    for pair in pairs:
        candidate_ranks: list[int] = []
        for query, other in ((pair["a"], pair["b"]), (pair["b"], pair["a"])):
            order = ranked(run[query])
            if other in order:
                candidate_ranks.append(order.index(other) + 1)

        if candidate_ranks:
            ranks.append(min(candidate_ranks))
        else:
            ranks.append(None)

    return ranks


def zero_false_joins(scores: Sequence[float], same: Sequence[bool]) -> tuple[int, float]:
    """Return ``(joined_same_count, threshold)`` at the highest negative score (zero false joins)."""
    negative_scores = [score for score, is_same in zip(scores, same, strict=True) if not is_same]
    threshold = max(negative_scores)
    joined_count = sum(
        score > threshold for score, is_same in zip(scores, same, strict=True) if is_same
    )
    return joined_count, threshold


def auc(scores: Sequence[float], same: Sequence[bool]) -> float:
    """Return exact pairwise ROC-AUC (probability a positive outscores a negative, ties counting 0.5)."""
    positives = [score for score, is_same in zip(scores, same, strict=True) if is_same]
    negatives = [score for score, is_same in zip(scores, same, strict=True) if not is_same]

    pair_wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                pair_wins += 1.0
            elif positive == negative:
                pair_wins += 0.5

    total_pairs = len(positives) * len(negatives)
    return pair_wins / total_pairs


def embed_corpus(bundle: Path, corpus: Sequence[dict[str, Any]], cache: Path) -> np.ndarray:
    """Return cached or freshly computed float32 corpus embeddings keyed by bundle model ID."""
    embedder = Embedder(bundle, CORPUS_THREADS)
    cache_path = cache / f"{embedder.model}.npz"
    urls = [row["job_url"] for row in corpus]

    if cache_path.exists():
        stored = np.load(cache_path)
        if stored["urls"].tolist() == urls:
            return stored["vectors"]

    vectors = np.array(embedder.embed(corpus), dtype=np.float32)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, urls=np.array(urls), vectors=vectors)
    return vectors


def search_report(
    qrels: Mapping[str, Mapping[str, int]],
    runs: Mapping[str, RunScores],
    queries: Sequence[str],
) -> dict[str, Any]:
    """Evaluate every system on ``queries`` with ``ranx`` and Fisher's randomization test."""
    subset = Qrels({query: dict(qrels[query]) for query in queries})
    named_runs = [Run({query: run[query] for query in queries}, name=name) for name, run in runs.items()]
    comparison = compare(subset, named_runs, METRICS, stat_test="fisher").to_dict()

    report: dict[str, Any] = {"queries": len(queries)}
    for name in runs:
        report[name] = {
            "scores": comparison[name]["scores"],
            "p": comparison[name]["comparisons"],
        }
    return report


def ranked_counts(ranks: Sequence[int | None]) -> dict[str, int]:
    """Count total pairs, rank-1 hits, and top-``TOP_PAIR_CUTOFF`` hits."""
    ranked_first = sum(rank == 1 for rank in ranks)
    in_top_ten = sum(rank is not None and rank <= TOP_PAIR_CUTOFF for rank in ranks)
    return {"pairs": len(ranks), "ranked_first": ranked_first, "in_top_10": in_top_ten}


def pair_report(
    runs: Mapping[str, RunScores],
    pairs: Sequence[Mapping[str, Any]],
    missed: set[int],
) -> dict[str, Any]:
    """Count rank-1 and top-10 hits across same pairs, PostingIndex-missed pairs, and different pairs."""
    report: dict[str, Any] = {}
    for name, run in runs.items():
        ranks = pair_ranks(run, pairs)
        same_ranks = [rank for rank, pair in zip(ranks, pairs, strict=True) if pair["same"]]
        missed_ranks = [ranks[index] for index in sorted(missed)]
        different_ranks = [rank for rank, pair in zip(ranks, pairs, strict=True) if not pair["same"]]
        report[name] = {
            "same": ranked_counts(same_ranks),
            "missed": ranked_counts(missed_ranks),
            "different": ranked_counts(different_ranks),
        }
    return report


def join_report(scores: Sequence[float], pairs: Sequence[Mapping[str, Any]], missed: set[int]) -> dict[str, Any]:
    """Evaluate a scalar pair score as a zero-false-join rule and report ROC-AUC and missed-pair recall."""
    same = [bool(pair["same"]) for pair in pairs]
    joined, threshold = zero_false_joins(scores, same)
    caught = sum(scores[index] > threshold for index in missed)
    return {
        "auc": auc(scores, same),
        "threshold": threshold,
        "same_joined": joined,
        "same_pairs": sum(same),
        "missed_joined": caught,
        "missed_pairs": len(missed),
    }


def search_seconds(rows: int, dimensions: int) -> float:
    """Measure median brute-force cosine top-``POOL`` latency across ``TIMING_TRIALS`` runs."""
    vectors = np.random.default_rng(SEED).standard_normal((rows, dimensions), dtype=np.float32)
    query = vectors[0]

    timings: list[float] = []
    for _ in range(TIMING_TRIALS):
        started = time.perf_counter()
        np.argpartition(-(vectors @ query), POOL)[:POOL]
        timings.append(time.perf_counter() - started)

    return float(np.median(timings))


def catalog_rows(database: Path) -> int:
    """Count non-empty job descriptions in the read-only pipeline SQLite database."""
    with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as connection:
        count = connection.execute("select count(*) from jobs where length(description) > 0").fetchone()[0]
    return int(count)


def cost_report(bundles_dir: Path, results_dir: Path, catalog_size: int) -> dict[str, Any]:
    """Compute per-model footprint, search latency, and single-pod backfill hours at ``catalog_size``."""
    cost: dict[str, Any] = {"catalog_rows": catalog_size}
    for name in [*EMBEDDERS, RERANKER]:
        bundle = json.loads((bundles_dir / name / "model.json").read_text())
        parity = json.loads((results_dir / f"retrieval_onnx_{name}.json").read_text())
        seconds_per_input = float(parity["onnx_seconds_per_row"])

        entry: dict[str, Any] = {
            "model": bundle["model"],
            "seconds_per_input": seconds_per_input,
            "onnx_megabytes": parity["onnx_megabytes"],
        }
        if bundle["kind"] == "embedder":
            dimensions = int(bundle["dimensions"])
            entry["index_megabytes"] = catalog_size * dimensions * FLOAT32_BYTES / BYTES_PER_MB
            entry["search_seconds"] = search_seconds(catalog_size, dimensions)
            entry["backfill_hours_one_pod"] = catalog_size * seconds_per_input / SECONDS_PER_HOUR
        else:
            entry["rerank_seconds"] = RERANK_DEPTH * seconds_per_input
        cost[name] = entry

    return cost


def load_all_dataset_rows(dataset_dir: Path) -> list[dict[str, Any]]:
    """Collect rows across all exported dataset splits for distractor sampling."""
    rows: list[dict[str, Any]] = []
    for split in SPLITS:
        rows.extend(split_rows(dataset_dir, split))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--pipeline", type=Path, default=Path("../job-search-automation"))
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--bundles", type=Path, default=Path("models/retrieval"))
    parser.add_argument("--joins", type=Path, default=Path("data/results/posting_index_joins.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("data/retrieval"))
    parser.add_argument("--out", type=Path, default=Path("data/results/retrieval.json"))
    args = parser.parse_args(argv)

    evals = args.pipeline / "evals"
    labeled = read_jsonl(evals / "same_posting_postings.jsonl")
    pairs = read_jsonl(evals / "same_posting.jsonl")
    search = read_jsonl(evals / "search_queries.jsonl")
    existing_joins = {(row["a"], row["b"]) for row in read_jsonl(args.joins)}

    dataset = load_all_dataset_rows(args.dataset)
    corpus = corpus_rows(labeled, dataset, DISTRACTORS, SEED)
    urls = [row["job_url"] for row in corpus]
    position = {url: index for index, url in enumerate(urls)}
    by_url = {row["job_url"]: row for row in corpus}
    queries = [row["job_url"] for row in labeled]

    texts = {url: f"{by_url[url]['title']} {by_url[url]['description']}" for url in queries}
    exclude_self = {url: url for url in queries}
    runs: dict[str, RunScores] = {"bm25": bm25_runs(corpus, texts, exclude_self)}
    print("bm25 done", flush=True)

    vectors: dict[str, np.ndarray] = {}
    for name in EMBEDDERS:
        vectors[name] = embed_corpus(args.bundles / name, corpus, args.cache)
        query_vectors = {url: vectors[name][position[url]] for url in queries}
        runs[name] = dense_runs(vectors[name], urls, query_vectors, exclude_self)
        runs[f"rrf {name}"] = rrf(runs["bm25"], runs[name])
        print(f"{name} done", flush=True)

    reranker = Reranker(args.bundles / RERANKER, CORPUS_THREADS)

    def score_candidates(query: str, candidates: list[str]) -> list[float]:
        return reranker.score(by_url[query], [by_url[url] for url in candidates])

    for name in EMBEDDERS:
        runs[f"rrf {name} + rerank"] = rerank_runs(runs[f"rrf {name}"], score_candidates, RERANK_DEPTH)
        print(f"rerank {name} done", flush=True)

    qrels = {row["query"]: row["relevant"] for row in search}
    hard_queries: list[str] = []
    for row in search:
        has_missed_relevant = any(
            tuple(sorted((row["query"], other))) not in existing_joins for other in row["relevant"]
        )
        if has_missed_relevant:
            hard_queries.append(row["query"])

    missed_pairs: set[int] = set()
    for index, pair in enumerate(pairs):
        if pair["same"] and tuple(sorted((pair["a"], pair["b"]))) not in existing_joins:
            missed_pairs.add(index)

    joins_report: dict[str, Any] = {}
    for name in EMBEDDERS:
        cosines = [float(vectors[name][position[pair["a"]]] @ vectors[name][position[pair["b"]]]) for pair in pairs]
        joins_report[name] = join_report(cosines, pairs, missed_pairs)

    rerank_scores: list[float] = []
    for pair in pairs:
        forward_score = score_candidates(pair["a"], [pair["b"]])[0]
        reverse_score = score_candidates(pair["b"], [pair["a"]])[0]
        rerank_scores.append((forward_score + reverse_score) / 2.0)
    joins_report[RERANKER] = join_report(rerank_scores, pairs, missed_pairs)

    catalog_size = catalog_rows(args.pipeline / "data" / "jobs.db")
    result = {
        "corpus": {"labeled": len(labeled), "distractors": DISTRACTORS, "seed": SEED},
        "search": {
            "all": search_report(qrels, runs, list(qrels)),
            "missed": search_report(qrels, runs, hard_queries),
        },
        "pairs": pair_report(runs, pairs, missed_pairs),
        "joins": joins_report,
        "cost": cost_report(args.bundles, args.out.parent, catalog_size),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
