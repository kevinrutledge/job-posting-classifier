"""Score BM25, each embedder, their RRF fusion, and the fusion reranked, on the pipeline's labeled same-posting set.

The corpus is the 250 labeled postings in evals/same_posting_postings.jsonl and a seeded sample of 2,000 dataset rows
as distractors, leaving out a row whose url or description is one of the 250, since an unlabeled copy of a query would
score as a miss. Every labeled posting is a query, its own row left out of its results. BM25 is SQLite FTS5's over the
title and the description, the index the pipeline stores, queried with the OR of the query's distinct words. Each
embedder ranks by cosine. RRF fuses BM25's top 100 with an embedder's at k = 60, and the reranker rescores the fused
top 50, the rest kept below them in fused order.

Two tasks read the rankings. The search queries in evals/search_queries.jsonl are scored with ranx, recall at 10 and
50, MRR, and nDCG at 10, each system against the others by Fisher's randomization test. The 252 labeled pairs are
scored by the rank each side gives the other, the better of the two, so a pair labeled one posting should rank first
and one labeled two postings is a hard negative. Each embedder's cosine and the reranker's score, the mean of both
orders, are scored as a join rule too, the pairs labeled one posting it joins at the highest threshold that joins no
pair labeled two, the rule core/dedup.py is tested against. Both tasks report the slice the pipeline's PostingIndex
misses, the queries with a relevant row it does not join and the same pairs it does not join, from the file
tools.posting_index_joins writes.

Corpus vectors are computed on four threads, the fastest on the M3's four performance cores, and cached under
data/retrieval by bundle id. Latency is the serving path's at batch 1 on two threads, from the parity check's timings,
with a brute-force search over the catalog's vectors timed here. The index size and the backfill time are computed at
the catalog's size.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from ranx import Qrels, Run, compare

from evaluate.report import SPLITS, read_jsonl, split_rows
from retrieval.systems import POOL, RunScores, bm25_runs, dense_runs, ranked, rerank_runs, rrf
from serve.retrieval import Embedder, Reranker

__all__ = ["main", "corpus_rows", "pair_ranks", "zero_false_joins", "auc"]

EMBEDDERS = ("bge-small-en-v1.5", "gte-modernbert-base")
RERANKER = "ms-marco-minilm-l6-v2"
DISTRACTORS = 2000
SEED = 0
RERANK_DEPTH = 50
CORPUS_THREADS = 4
METRICS = ["recall@10", "recall@50", "mrr@100", "ndcg@10"]

def corpus_rows(labeled: Sequence[dict], dataset: Sequence[dict], size: int, seed: int) -> list[dict]:
    """Return the labeled postings and a seeded sample of dataset rows that are none of them."""
    urls = {row["job_url"] for row in labeled}
    descriptions = {row["description"] for row in labeled}
    candidates = [row for row in dataset if row["job_url"] not in urls and row["description"] not in descriptions]
    sample = random.Random(seed).sample(candidates, size)
    return [{key: row[key] for key in ("job_url", "title", "description")} for row in [*labeled, *sample]]


def pair_ranks(run: RunScores, pairs: Sequence[dict]) -> list[int | None]:
    """Return the better of the ranks each side of a pair gives the other, None when neither is in the other's pool."""
    ranks: list[int | None] = []
    for pair in pairs:
        found = []
        for query, other in ((pair["a"], pair["b"]), (pair["b"], pair["a"])):
            order = ranked(run[query])
            if other in order:
                found.append(order.index(other) + 1)
        ranks.append(min(found) if found else None)
    return ranks


def zero_false_joins(scores: Sequence[float], same: Sequence[bool]) -> tuple[int, float]:
    """Return the same pairs scored above every pair labeled two postings, and that threshold."""
    threshold = max(score for score, label in zip(scores, same, strict=True) if not label)
    return sum(score > threshold for score, label in zip(scores, same, strict=True) if label), threshold


def auc(scores: Sequence[float], same: Sequence[bool]) -> float:
    """Return the chance a pair labeled one posting outscores a pair labeled two, a tie counting half."""
    positives = [score for score, label in zip(scores, same, strict=True) if label]
    negatives = [score for score, label in zip(scores, same, strict=True) if not label]
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def embed_corpus(bundle: Path, corpus: Sequence[dict], cache: Path) -> np.ndarray:
    embedder = Embedder(bundle, CORPUS_THREADS)
    path = cache / f"{embedder.model}.npz"
    urls = [row["job_url"] for row in corpus]
    if path.exists():
        stored = np.load(path)
        if stored["urls"].tolist() == urls:
            return stored["vectors"]
    vectors = np.array(embedder.embed(corpus), dtype=np.float32)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(path, urls=np.array(urls), vectors=vectors)
    return vectors


def search_report(qrels: dict, runs: dict[str, RunScores], queries: Sequence[str]) -> dict:
    """Score each system on the queries with ranx, with Fisher's p for every pair of systems."""
    subset = Qrels({query: qrels[query] for query in queries})
    named = [Run({query: run[query] for query in queries}, name=name) for name, run in runs.items()]
    result = compare(subset, named, METRICS, stat_test="fisher").to_dict()
    report: dict = {"queries": len(queries)}
    for name in runs:
        report[name] = {"scores": result[name]["scores"], "p": result[name]["comparisons"]}
    return report


def ranked_counts(ranks: Sequence[int | None]) -> dict:
    return {"pairs": len(ranks), "ranked_first": sum(rank == 1 for rank in ranks),
            "in_top_10": sum(rank is not None and rank <= 10 for rank in ranks)}


def pair_report(runs: dict[str, RunScores], pairs: Sequence[dict], missed: set[int]) -> dict:
    """Count each system's pairs ranked first and in the top 10, for the same pairs, the missed slice, and the rest."""
    report: dict = {}
    for name, run in runs.items():
        ranks = pair_ranks(run, pairs)
        report[name] = {
            "same": ranked_counts([rank for rank, pair in zip(ranks, pairs, strict=True) if pair["same"]]),
            "missed": ranked_counts([ranks[index] for index in sorted(missed)]),
            "different": ranked_counts([rank for rank, pair in zip(ranks, pairs, strict=True) if not pair["same"]]),
        }
    return report


def join_report(scores: Sequence[float], pairs: Sequence[dict], missed: set[int]) -> dict:
    same = [pair["same"] for pair in pairs]
    joined, threshold = zero_false_joins(scores, same)
    caught = sum(scores[index] > threshold for index in missed)
    return {"auc": auc(scores, same), "threshold": threshold, "same_joined": joined, "same_pairs": sum(same),
            "missed_joined": caught, "missed_pairs": len(missed)}


def search_seconds(rows: int, dimensions: int) -> float:
    """Time one brute-force cosine search over rows vectors, the median of five."""
    vectors = np.random.default_rng(SEED).standard_normal((rows, dimensions), dtype=np.float32)
    query = vectors[0]
    timings = []
    for _ in range(5):
        started = time.perf_counter()
        np.argpartition(-(vectors @ query), POOL)[:POOL]
        timings.append(time.perf_counter() - started)
    return float(np.median(timings))


def catalog_rows(database: Path) -> int:
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    count = connection.execute("select count(*) from jobs where length(description) > 0").fetchone()[0]
    connection.close()
    return int(count)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
    joins = {(row["a"], row["b"]) for row in read_jsonl(args.joins)}
    dataset = [row for split in SPLITS for row in split_rows(args.dataset, split)]
    corpus = corpus_rows(labeled, dataset, DISTRACTORS, SEED)
    urls = [row["job_url"] for row in corpus]
    queries = [row["job_url"] for row in labeled]

    by_url = {row["job_url"]: row for row in corpus}
    texts = {url: f"{by_url[url]['title']} {by_url[url]['description']}" for url in queries}
    own = {url: url for url in queries}
    runs: dict[str, RunScores] = {"bm25": bm25_runs(corpus, texts, own)}
    print("bm25 done", flush=True)
    vectors: dict[str, np.ndarray] = {}
    for name in EMBEDDERS:
        vectors[name] = embed_corpus(args.bundles / name, corpus, args.cache)
        position = {url: index for index, url in enumerate(urls)}
        query_vectors = {url: vectors[name][position[url]] for url in queries}
        runs[name] = dense_runs(vectors[name], urls, query_vectors, own)
        runs[f"rrf {name}"] = rrf(runs["bm25"], runs[name])
        print(f"{name} done", flush=True)

    reranker = Reranker(args.bundles / RERANKER, CORPUS_THREADS)

    def score(query: str, candidates: list[str]) -> list[float]:
        return reranker.score(by_url[query], [by_url[url] for url in candidates])

    for name in EMBEDDERS:
        runs[f"rrf {name} + rerank"] = rerank_runs(runs[f"rrf {name}"], score, RERANK_DEPTH)
        print(f"rerank {name} done", flush=True)

    qrels = {row["query"]: row["relevant"] for row in search}
    hard = [row["query"] for row in search
            if any(tuple(sorted((row["query"], other))) not in joins for other in row["relevant"])]
    missed = {index for index, pair in enumerate(pairs)
              if pair["same"] and tuple(sorted((pair["a"], pair["b"]))) not in joins}

    joins_report: dict = {}
    for name in EMBEDDERS:
        position = {url: index for index, url in enumerate(urls)}
        cosines = [float(vectors[name][position[pair["a"]]] @ vectors[name][position[pair["b"]]]) for pair in pairs]
        joins_report[name] = join_report(cosines, pairs, missed)
    rerank_scores = [(score(pair["a"], [pair["b"]])[0] + score(pair["b"], [pair["a"]])[0]) / 2 for pair in pairs]
    joins_report[RERANKER] = join_report(rerank_scores, pairs, missed)

    catalog = catalog_rows(args.pipeline / "data" / "jobs.db")
    cost: dict = {"catalog_rows": catalog}
    for name in [*EMBEDDERS, RERANKER]:
        bundle = json.loads((args.bundles / name / "model.json").read_text())
        parity = json.loads((args.out.parent / f"retrieval_onnx_{name}.json").read_text())
        entry = {"model": bundle["model"], "seconds_per_input": parity["onnx_seconds_per_row"],
                 "onnx_megabytes": parity["onnx_megabytes"]}
        if bundle["kind"] == "embedder":
            entry["index_megabytes"] = catalog * bundle["dimensions"] * 4 / 1e6
            entry["search_seconds"] = search_seconds(catalog, bundle["dimensions"])
            entry["backfill_hours_one_pod"] = catalog * parity["onnx_seconds_per_row"] / 3600
        else:
            entry["rerank_seconds"] = RERANK_DEPTH * parity["onnx_seconds_per_row"]
        cost[name] = entry

    result = {
        "corpus": {"labeled": len(labeled), "distractors": DISTRACTORS, "seed": SEED},
        "search": {"all": search_report(qrels, runs, list(qrels)), "missed": search_report(qrels, runs, hard)},
        "pairs": pair_report(runs, pairs, missed),
        "joins": joins_report,
        "cost": cost,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
