"""Score the retrieval stacks on the pipeline's hard corpus, for posting queries and natural-language queries.

The corpus is the pipeline's evals/search_corpus.jsonl, the labeled postings among same-company, same-title, and
multi-site distractors and random catalog rows, read with retrieval.corpus. The posting set is
evals/search_queries.jsonl, each query a labeled posting's text with its own row left out and its copies relevant,
clustered by copy group. The natural-language set is evals/search_nl.jsonl, queries written from a source posting
with relevance judged over a pool, clustered by the source's copy group. A query no judgment marks relevant is
dropped and counted.

The systems are BM25, bge-small-en-v1.5, bge with its query prefix on the natural-language set alone, since a posting
query is a document, convex fusion of BM25 with each dense run, and the reranker at depths 20, 30, and 50 over
the first stage that scored best on the tuning third. A third of the clusters tunes the fusion weight and picks that
first stage, on nDCG at 10. Every reported number is on the other two thirds, with a 95 percent bootstrap interval
over clusters and the permutation p against bge alone, the stack chosen on retrieval.bakeoff's scores, and against
BM25 alone, the lexical stack fusion has to beat.

pool writes, for each natural-language query in evals/search_nl_queries.jsonl, its source and the union of every
system's top 20 for judging, convex fusion at fixed weights, since tuning needs the judgments, and the reranker at
depth 50 over convex fusion at weight 0.5 with each dense run, so the reranked rows the scored depths reach are judged.
The score reports what share of each system's top 10 was judged, since an unjudged posting scores as not relevant,
and each system's nDCG at 10 on the queries whose words overlap their source posting's text at or under the median
and above it, since a query sharing its source's words favors BM25.

The distractors' text is read from SNAPSHOT, the frozen copy of the pipeline's database the agent evals read, since
the bodies stage rewrites a stored description. A run refuses a corpus whose digest differs from CORPUS_DIGEST, the
corpus the judgments were read on, so a new corpus waits for its pool to be judged again. Corpus vectors are computed
on four threads and cached under data/retrieval by bundle id and corpus digest.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evaluate.report import read_jsonl
from retrieval.corpus import digest, read_corpus
from retrieval.reranker import Reranker
from retrieval.stats import cluster_bootstrap, cluster_permutation, per_query, split_by_cluster
from retrieval.systems import WORDS, RunScores, bm25_runs, convex, dense_runs, ranked, rerank_runs
from retrieval.text import posting_text
from serve.retrieval import Embedder

__all__ = ["main", "QuerySet", "copy_clusters", "posting_set", "nl_set", "tune_weight", "judged_share", "pool_rows",
           "overlap", "overlap_slices"]

EMBEDDER = "bge-small-en-v1.5"
RERANKER = "ms-marco-minilm-l6-v2"
WEIGHTS = tuple(step / 10 for step in range(11))
POOL_WEIGHTS = (0.2, 0.5, 0.8)
DEPTHS = (20, 30, 50)
POOL_DEPTH = 20
TUNE_SHARE = 1 / 3
TUNE_METRIC = "ndcg@10"
METRICS = ("recall@10", "recall@50", "mrr@100", "ndcg@10")
BASELINES = ("bge", "bm25")
CORPUS_THREADS = 4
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


def copy_clusters(search_queries: Sequence[dict]) -> dict[str, str]:
    """Name each labeled posting's copy group by its first url."""
    cluster_of = {}
    for row in search_queries:
        members = sorted([row["query"], *row["relevant"]])
        for url in members:
            cluster_of[url] = members[0]
    return cluster_of


def posting_set(search_queries: Sequence[dict], by_url: Mapping[str, dict]) -> QuerySet:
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


def nl_set(rows: Sequence[dict], cluster_of: Mapping[str, str]) -> QuerySet:
    """Build the natural-language set from judged rows, dropping a query no judgment marks relevant."""
    kept = [row for row in rows if any(grade > 0 for grade in row["judged"].values())]
    return QuerySet(
        texts={row["id"]: row["query"] for row in kept},
        qrels={row["id"]: {url: grade for url, grade in row["judged"].items() if grade > 0} for row in kept},
        cluster_of={row["id"]: cluster_of.get(row["source"], row["source"]) for row in kept},
        own={},
        judged={row["id"]: set(row["judged"]) for row in kept},
        dropped=len(rows) - len(kept),
        sources={row["id"]: row["source"] for row in kept},
    )


def tune_weight(lexical: RunScores, dense: RunScores, qrels: Mapping[str, Mapping[str, int]],
                queries: Sequence[str]) -> tuple[float, float]:
    """Return the fusion weight with the best mean TUNE_METRIC on the queries, the lower on a tie, and that mean."""
    subset = {query: qrels[query] for query in queries}
    best = (WEIGHTS[0], -1.0)
    for weight in WEIGHTS:
        values = per_query(subset, convex(lexical, dense, weight), TUNE_METRIC)
        mean = float(np.mean(list(values.values())))
        if mean > best[1]:
            best = (weight, mean)
    return best


def judged_share(run: RunScores, judged: Mapping[str, set[str]], queries: Sequence[str], depth: int = 10) -> float:
    """Return the share of the run's top depth across the queries that was judged."""
    top = [(query, url) for query in queries for url in ranked(run[query])[:depth]]
    return sum(url in judged[query] for query, url in top) / len(top)


def overlap(query: str, source: str) -> float:
    """Return the share of the query's distinct words that its source posting's text has."""
    words = set(WORDS.findall(query.lower()))
    return len(words & set(WORDS.findall(source.lower()))) / len(words)


def overlap_slices(values: Mapping[str, Mapping[str, float]], overlaps: Mapping[str, float]) -> dict:
    """Return each system's mean on the queries at or under the median overlap and on those above it."""
    median = float(np.median(list(overlaps.values())))
    low = [query for query in overlaps if overlaps[query] <= median]
    high = [query for query in overlaps if overlaps[query] > median]
    slices: dict = {"median": median, "low_queries": len(low), "high_queries": len(high), "systems": {}}
    for system, per_query_values in values.items():
        slices["systems"][system] = {
            "low": float(np.mean([per_query_values[query] for query in low])),
            "high": float(np.mean([per_query_values[query] for query in high])) if high else None,
        }
    return slices


def pool_rows(queries: Sequence[dict], runs: Mapping[str, RunScores], depth: int = POOL_DEPTH) -> list[dict]:
    """Return each query with its source and the union of every run's top depth, sorted."""
    rows = []
    for query in queries:
        candidates = {query["source"]}
        for run in runs.values():
            candidates.update(ranked(run[query["id"]])[:depth])
        rows.append({**query, "candidates": sorted(candidates)})
    return rows


def corpus_vectors(embedder: Embedder, corpus: Sequence[dict], cache: Path) -> np.ndarray:
    path = cache / f"{embedder.model}_{digest(list(corpus))}.npz"
    if path.exists():
        return np.load(path)["vectors"]
    vectors = np.array(embedder.embed(corpus), dtype=np.float32)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(path, vectors=vectors)
    return vectors


def memoized(reranker: Reranker, texts: Mapping[str, str], by_url: Mapping[str, dict]) -> Callable:
    """Score each query and posting pair once, however many depths rerank it."""
    seen: dict[tuple[str, str], float] = {}

    def score(query: str, urls: list[str]) -> list[float]:
        missing = [url for url in urls if (query, url) not in seen]
        values = reranker.score_texts(texts[query], [posting_text(by_url[url]) for url in missing])
        for url, value in zip(missing, values, strict=True):
            seen[(query, url)] = value
        return [seen[(query, url)] for url in urls]

    return score


def dense_variants(name: str, qset: QuerySet, embedder: Embedder, vectors: np.ndarray,
                   position: Mapping[str, int]) -> dict[str, dict[str, np.ndarray]]:
    if name == "posting":
        return {"bge": {query: vectors[position[query]] for query in qset.texts}}
    queries = list(qset.texts)
    plain = np.array(embedder.embed_texts([qset.texts[query] for query in queries]), dtype=np.float32)
    prefixed = np.array(embedder.embed_queries([qset.texts[query] for query in queries]), dtype=np.float32)
    return {"bge": dict(zip(queries, plain, strict=True)), "bge prefix": dict(zip(queries, prefixed, strict=True))}


def interval(values: Mapping[str, float], cluster_of: Mapping[str, str]) -> dict:
    mean, low, high = cluster_bootstrap(values, cluster_of)
    return {"mean": mean, "low": low, "high": high}


def score_set(name: str, qset: QuerySet, corpus: Sequence[dict], vectors: np.ndarray, embedder: Embedder,
              reranker: Reranker) -> dict:
    urls = [row["job_url"] for row in corpus]
    position = {url: index for index, url in enumerate(urls)}
    by_url = {row["job_url"]: row for row in corpus}
    tune, test = split_by_cluster(sorted(qset.texts), qset.cluster_of, TUNE_SHARE)

    runs: dict[str, RunScores] = {"bm25": bm25_runs(corpus, qset.texts, qset.own)}
    tuned: dict[str, dict] = {}
    for dense_name, queries in dense_variants(name, qset, embedder, vectors, position).items():
        runs[dense_name] = dense_runs(vectors, urls, queries, qset.own)
        weight, tune_mean = tune_weight(runs["bm25"], runs[dense_name], qset.qrels, tune)
        runs[f"convex {dense_name}"] = convex(runs["bm25"], runs[dense_name], weight)
        tuned[f"convex {dense_name}"] = {"weight": weight, TUNE_METRIC: tune_mean}

    tune_qrels = {query: qset.qrels[query] for query in tune}
    tune_means = {system: float(np.mean(list(per_query(tune_qrels, run, TUNE_METRIC).values())))
                  for system, run in runs.items()}
    first_stage = max(tune_means, key=tune_means.__getitem__)
    score = memoized(reranker, qset.texts, by_url)
    for depth in DEPTHS:
        runs[f"{first_stage} + rerank@{depth}"] = rerank_runs(runs[first_stage], score, depth)
    print(f"{name}: scored {len(runs)} systems", flush=True)

    test_qrels = {query: qset.qrels[query] for query in test}
    clusters = {query: qset.cluster_of[query] for query in test}
    values = {system: {metric: per_query(test_qrels, run, metric) for metric in METRICS}
              for system, run in runs.items()}
    systems: dict = {}
    for system in runs:
        entry: dict = {metric: interval(values[system][metric], clusters) for metric in METRICS}
        for baseline in BASELINES:
            if system == baseline:
                continue
            entry[f"p_vs_{baseline}"] = {
                metric: cluster_permutation(values[system][metric], values[baseline][metric], clusters)
                for metric in METRICS
            }
        if name == "nl":
            entry["judged_at_10"] = judged_share(runs[system], qset.judged, test)
        systems[system] = entry
    report: dict = {}
    if name == "nl":
        overlaps = {query: overlap(qset.texts[query], posting_text(by_url[qset.sources[query]])) for query in test}
        report["overlap"] = overlap_slices({system: values[system][TUNE_METRIC] for system in runs}, overlaps)
    return {**report, "queries": len(qset.texts), "dropped": qset.dropped, "tune_queries": len(tune),
            "test_queries": len(test), "test_clusters": len(set(clusters.values())), "tuned": tuned,
            "tune_means": tune_means, "first_stage": first_stage, "systems": systems}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
    if digest(corpus) != CORPUS_DIGEST:
        raise SystemExit(f"the corpus digest is {digest(corpus)}, the judgments were read on {CORPUS_DIGEST}")
    embedder = Embedder(args.bundles / EMBEDDER, CORPUS_THREADS)
    reranker = Reranker(args.bundles / RERANKER, CORPUS_THREADS)
    vectors = corpus_vectors(embedder, corpus, args.cache)
    by_url = {row["job_url"]: row for row in corpus}
    search_queries = read_jsonl(evals / "search_queries.jsonl")

    if args.action == "pool":
        queries = read_jsonl(evals / "search_nl_queries.jsonl")
        texts = {query["id"]: query["query"] for query in queries}
        qset = QuerySet(texts, {}, {}, {}, {}, 0, {})
        urls = [row["job_url"] for row in corpus]
        position = {url: index for index, url in enumerate(urls)}
        runs: dict[str, RunScores] = {"bm25": bm25_runs(corpus, texts)}
        score = memoized(reranker, texts, by_url)
        for dense_name, query_vectors in dense_variants("nl", qset, embedder, vectors, position).items():
            runs[dense_name] = dense_runs(vectors, urls, query_vectors)
            for weight in POOL_WEIGHTS:
                runs[f"convex {dense_name} {weight}"] = convex(runs["bm25"], runs[dense_name], weight)
            runs[f"rerank {dense_name}"] = rerank_runs(runs[f"convex {dense_name} 0.5"], score, max(DEPTHS))
        rows = pool_rows(queries, runs)
        args.pool.write_text("".join(json.dumps(row) + "\n" for row in rows))
        sizes = [len(row["candidates"]) for row in rows]
        print(f"{len(rows)} queries pooled, {sum(sizes)} candidates, {min(sizes)} to {max(sizes)} a query")
        return 0

    result: dict = {"corpus": {"postings": len(corpus), "digest": digest(corpus), "embedder": embedder.model,
                               "reranker": reranker.model}}
    result["posting"] = score_set("posting", posting_set(search_queries, by_url), corpus, vectors, embedder, reranker)
    judged = evals / "search_nl.jsonl"
    if judged.exists():
        qset = nl_set(read_jsonl(judged), copy_clusters(search_queries))
        result["nl"] = score_set("nl", qset, corpus, vectors, embedder, reranker)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
