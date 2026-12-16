"""Summarize retrieval evaluation datasets, blind-check agreement, bundle parity, and chat stats.

Reads committed eval JSONL files, ONNX parity reports, and LoRA chat statistics
without invoking any model.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evaluate.report import read_jsonl

__all__ = ["main"]

BUNDLES = ("bge-small-en-v1.5", "gte-modernbert-base", "ms-marco-minilm-l6-v2")
PARITY_KEYS = (
    "dimensions",
    "max_length",
    "onnx_seconds_per_row",
    "onnx_megabytes",
    "token_id_mismatches",
    "top_changes",
)


def summarize_judgments(
    judged: Sequence[Mapping[str, Any]],
    blind_check: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate relevance grade distributions and blind-check agreement within each Claude grade."""
    grades: Counter[int] = Counter()
    source_grades: Counter[int] = Counter()
    pool_sizes: list[int] = []
    claude_grade_by_pair: dict[tuple[str, str], int] = {}

    for row in judged:
        grades.update(row["judged"].values())
        source_grade = row["judged"].get(row["source"], -1)
        source_grades[source_grade] += 1
        pool_sizes.append(len(row["judged"]))
        for url, grade in row["judged"].items():
            claude_grade_by_pair[(row["id"], url)] = grade

    within_grade: dict[str, dict[str, int]] = {}
    for row in blind_check:
        claude_grade = claude_grade_by_pair[(row["id"], row["job_url"])]
        cell = within_grade.setdefault(str(claude_grade), {"rows": 0, "agree": 0})
        cell["rows"] += 1
        cell["agree"] += int(row["owner"] == claude_grade)

    judgment_summary = {
        "total": sum(grades.values()),
        "by_grade": {str(grade): count for grade, count in sorted(grades.items())},
        "pool_min": min(pool_sizes),
        "pool_max": max(pool_sizes),
        "source_grade": {str(grade): count for grade, count in sorted(source_grades.items())},
    }
    check_summary = {
        "rows": len(blind_check),
        "agree": sum(cell["agree"] for cell in within_grade.values()),
        "within_claude_grade": within_grade,
    }
    return judgment_summary, check_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--pipeline", type=Path, default=Path("../job-search-automation"))
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--finetune", type=Path, default=Path("data/finetune"))
    parser.add_argument("--out", type=Path, default=Path("data/results/eval_facts.json"))
    args = parser.parse_args(argv)

    evals = args.pipeline / "evals"
    corpus = read_jsonl(evals / "search_corpus.jsonl")
    queries = read_jsonl(evals / "search_nl_queries.jsonl")
    judged = read_jsonl(evals / "search_nl.jsonl")
    blind_check = read_jsonl(evals / "search_nl_check.jsonl")

    judgment_summary, check_summary = summarize_judgments(judged, blind_check)
    word_counts = sorted(len(query["query"].split()) for query in queries)
    median_word_count = word_counts[len(word_counts) // 2]

    bundles: dict[str, dict[str, Any]] = {}
    for name in BUNDLES:
        parity = json.loads((args.results / f"retrieval_onnx_{name}.json").read_text())
        bundles[name] = {key: parity.get(key) for key in PARITY_KEYS}

    report = {
        "corpus": {
            "postings": len(corpus),
            "kinds": dict(Counter(row["kind"] for row in corpus)),
        },
        "nl_queries": {
            "queries": len(queries),
            "words_min": word_counts[0],
            "words_median": median_word_count,
            "words_max": word_counts[-1],
        },
        "judgments": judgment_summary,
        "blind_check": check_summary,
        "bundles": bundles,
        "chat_data": json.loads((args.finetune / "stats.json").read_text()),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
