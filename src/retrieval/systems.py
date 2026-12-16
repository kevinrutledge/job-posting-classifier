"""Lexical, dense, fused, and reranked retrieval rankers for job-posting search evaluation.

Evaluates BM25 via SQLite FTS5, dense cosine similarity, reciprocal rank fusion
(RRF), min-max convex fusion, and head reranking, keeping the top ``POOL``
candidates per query.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "POOL",
    "RRF_K",
    "RunScores",
    "WORDS",
    "bm25_runs",
    "convex",
    "dense_runs",
    "normalized",
    "ranked",
    "rerank_runs",
    "rrf",
]

RunScores = dict[str, dict[str, float]]

# Retain the top 100 candidates per query across all rankers and fusion methods.
POOL = 100

# Standard reciprocal-rank-fusion damping constant (Cormack, Clarke, and Buettcher).
RRF_K = 60

WORDS = re.compile(r"\w+")


def ranked(run: Mapping[str, float]) -> list[str]:
    """Return candidate URLs ordered by descending score."""
    return sorted(run, key=run.__getitem__, reverse=True)


def bm25_runs(
    corpus: Sequence[dict[str, Any]],
    queries: Mapping[str, str],
    exclude: Mapping[str, str] | None = None,
) -> RunScores:
    """Rank ``corpus`` per query by SQLite FTS5 BM25 (higher is better), omitting any excluded URL."""
    with sqlite3.connect(":memory:") as connection:
        connection.execute("create virtual table postings using fts5(job_url unindexed, title, description)")
        connection.executemany(
            "insert into postings values (?, ?, ?)",
            [(row["job_url"], row["title"], row["description"]) for row in corpus],
        )
        runs: RunScores = {}
        for query, text in queries.items():
            excluded_url = (exclude or {}).get(query)
            match_expr = " OR ".join(f'"{word}"' for word in dict.fromkeys(WORDS.findall(text.lower())))
            found = connection.execute(
                "select job_url, bm25(postings) from postings where postings match ? order by bm25(postings) limit ?",
                (match_expr, POOL + 1),
            ).fetchall()
            # SQLite FTS5 returns negative BM25 scores (more negative = better match), so negate to sort descending.
            hits = [(url, -score) for url, score in found if url != excluded_url]
            runs[query] = dict(hits[:POOL])
    return runs


def dense_runs(
    vectors: np.ndarray,
    urls: Sequence[str],
    queries: Mapping[str, np.ndarray],
    exclude: Mapping[str, str] | None = None,
) -> RunScores:
    """Rank unit-normalized ``vectors`` per query by cosine similarity, omitting any excluded URL."""
    runs: RunScores = {}
    for query, query_vector in queries.items():
        excluded_url = (exclude or {}).get(query)
        similarity = vectors @ query_vector
        order = [index for index in np.argsort(-similarity) if urls[index] != excluded_url]
        runs[query] = {urls[index]: float(similarity[index]) for index in order[:POOL]}
    return runs


def rrf(*runs: RunScores) -> RunScores:
    """Fuse multiple runs by reciprocal rank at ``RRF_K``, keeping the top ``POOL`` per query."""
    fused: RunScores = {}
    for query in runs[0]:
        scores: dict[str, float] = {}
        for run in runs:
            for rank, url in enumerate(ranked(run[query]), start=1):
                scores[url] = scores.get(url, 0.0) + 1.0 / (RRF_K + rank)
        fused[query] = {url: scores[url] for url in ranked(scores)[:POOL]}
    return fused


def normalized(run: Mapping[str, float]) -> dict[str, float]:
    """Scale scores to ``[0, 1]``, returning ``1.0`` when all candidates share the same score."""
    low, high = min(run.values()), max(run.values())
    if high == low:
        return dict.fromkeys(run, 1.0)
    return {url: (score - low) / (high - low) for url, score in run.items()}


def convex(lexical: RunScores, dense: RunScores, weight: float) -> RunScores:
    """Fuse min-max normalized dense and lexical scores with ``weight`` on dense (missing = 0)."""
    fused: RunScores = {}
    for query in dense:
        lexical_scores = normalized(lexical[query]) if lexical[query] else {}
        dense_scores = normalized(dense[query])
        urls = set(lexical_scores) | set(dense_scores)
        scores = {
            url: weight * dense_scores.get(url, 0.0) + (1.0 - weight) * lexical_scores.get(url, 0.0)
            for url in urls
        }
        top_urls = sorted(urls, key=lambda url: (-scores[url], url))[:POOL]
        fused[query] = {url: scores[url] for url in top_urls}
    return fused


def rerank_runs(run: RunScores, score: Callable[[str, list[str]], list[float]], depth: int) -> RunScores:
    """Rescore each query's top ``depth`` candidates and preserve the remaining tail order below them."""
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
