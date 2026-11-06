"""The rankers the retrieval evals compare, each returning a run, a query's candidates mapped to scores.

BM25 is SQLite FTS5's over the title and the description, the index the pipeline stores, queried with the OR of the
query's distinct words. Dense ranks by cosine. RRF fuses rankings by reciprocal rank at k = 60, and convex fusion
mixes min-max normalized scores with one weight (Bruch, Gai, and Ingber), a candidate missing from one run taking 0
there. A rerank rescores a run's head and keeps the rest below it in order. Each run keeps its top POOL.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence

import numpy as np

__all__ = ["RunScores", "POOL", "RRF_K", "bm25_runs", "dense_runs", "rrf", "convex", "rerank_runs", "ranked"]

RunScores = dict[str, dict[str, float]]
POOL = 100
RRF_K = 60
WORDS = re.compile(r"\w+")


def ranked(run: Mapping[str, float]) -> list[str]:
    return sorted(run, key=run.__getitem__, reverse=True)


def bm25_runs(corpus: Sequence[dict], queries: Mapping[str, str],
              exclude: Mapping[str, str] | None = None) -> RunScores:
    """Rank the corpus for each query text by FTS5's BM25, best score highest, leaving out the url exclude names."""
    connection = sqlite3.connect(":memory:")
    connection.execute("create virtual table postings using fts5(job_url unindexed, title, description)")
    connection.executemany("insert into postings values (?, ?, ?)",
                           [(row["job_url"], row["title"], row["description"]) for row in corpus])
    runs: RunScores = {}
    for query, text in queries.items():
        own = (exclude or {}).get(query)
        match = " OR ".join(f'"{word}"' for word in dict.fromkeys(WORDS.findall(text.lower())))
        found = connection.execute(
            "select job_url, bm25(postings) from postings where postings match ? order by bm25(postings) limit ?",
            (match, POOL + 1)).fetchall()
        hits = [(url, -score) for url, score in found if url != own]
        runs[query] = dict(hits[:POOL])
    connection.close()
    return runs


def dense_runs(vectors: np.ndarray, urls: Sequence[str], queries: Mapping[str, np.ndarray],
               exclude: Mapping[str, str] | None = None) -> RunScores:
    """Rank the corpus for each query vector by cosine, leaving out the url exclude names."""
    runs: RunScores = {}
    for query, vector in queries.items():
        own = (exclude or {}).get(query)
        similarity = vectors @ vector
        order = [index for index in np.argsort(-similarity) if urls[index] != own]
        runs[query] = {urls[index]: float(similarity[index]) for index in order[:POOL]}
    return runs


def rrf(*runs: RunScores) -> RunScores:
    """Fuse rankings by reciprocal rank at RRF_K, keeping the top POOL of each query."""
    fused: RunScores = {}
    for query in runs[0]:
        scores: dict[str, float] = {}
        for run in runs:
            for rank, url in enumerate(ranked(run[query]), start=1):
                scores[url] = scores.get(url, 0.0) + 1 / (RRF_K + rank)
        fused[query] = {url: scores[url] for url in ranked(scores)[:POOL]}
    return fused


def normalized(run: Mapping[str, float]) -> dict[str, float]:
    """Scale a query's scores to [0, 1] by min-max, a single score or equal scores taking 1."""
    low, high = min(run.values()), max(run.values())
    if high == low:
        return dict.fromkeys(run, 1.0)
    return {url: (score - low) / (high - low) for url, score in run.items()}


def convex(lexical: RunScores, dense: RunScores, weight: float) -> RunScores:
    """Mix the normalized dense and lexical scores, weight on dense, keeping the top POOL of each query."""
    fused: RunScores = {}
    for query in dense:
        lexical_scores = normalized(lexical[query]) if lexical[query] else {}
        dense_scores = normalized(dense[query])
        urls = set(lexical_scores) | set(dense_scores)
        scores = {url: weight * dense_scores.get(url, 0.0) + (1 - weight) * lexical_scores.get(url, 0.0)
                  for url in urls}
        fused[query] = {url: scores[url] for url in sorted(urls, key=lambda url: (-scores[url], url))[:POOL]}
    return fused


def rerank_runs(run: RunScores, score: Callable[[str, list[str]], list[float]], depth: int) -> RunScores:
    """Rescore each query's top depth, and keep the rest below them in order."""
    reranked: RunScores = {}
    for query, candidates in run.items():
        order = ranked(candidates)
        head, tail = order[:depth], order[depth:]
        scores = dict(zip(head, score(query, head), strict=True))
        floor = min(scores.values(), default=0.0)
        for offset, url in enumerate(tail, start=1):
            scores[url] = floor - offset
        reranked[query] = scores
    return reranked
