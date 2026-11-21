"""Count what the retrieval evals and the LoRA chat data are made of, from the committed files, with no model run.

The search evals' corpus, queries, judgments, and the owner's blind check live in the pipeline's evals/, and each
bundle's size, width, and CPU time in its parity file here, so the counts a reader asks for, how the corpus was
built, how the grades fell, how the blind check agreed within each of Claude's grades, and how long the chat prompts
run, are read from those files rather than restated by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from evaluate.report import read_jsonl

__all__ = ["main"]

BUNDLES = ("bge-small-en-v1.5", "gte-modernbert-base", "ms-marco-minilm-l6-v2")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pipeline", type=Path, default=Path("../job-search-automation"))
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--finetune", type=Path, default=Path("data/finetune"))
    parser.add_argument("--out", type=Path, default=Path("data/results/eval_facts.json"))
    args = parser.parse_args(argv)
    evals = args.pipeline / "evals"
    corpus = read_jsonl(evals / "search_corpus.jsonl")
    queries = read_jsonl(evals / "search_nl_queries.jsonl")
    judged = read_jsonl(evals / "search_nl.jsonl")
    check = read_jsonl(evals / "search_nl_check.jsonl")
    grades: Counter[int] = Counter()
    source_grades: Counter[int] = Counter()
    pools = []
    for row in judged:
        grades.update(row["judged"].values())
        source_grades[row["judged"].get(row["source"], -1)] += 1
        pools.append(len(row["judged"]))
    claude = {(row["id"], url): grade for row in judged for url, grade in row["judged"].items()}
    within: dict[str, dict[str, int]] = {}
    for row in check:
        grade = claude[(row["id"], row["job_url"])]
        cell = within.setdefault(str(grade), {"rows": 0, "agree": 0})
        cell["rows"] += 1
        cell["agree"] += int(row["owner"] == grade)
    words = sorted(len(query["query"].split()) for query in queries)
    report = {
        "corpus": {"postings": len(corpus), "kinds": dict(Counter(row["kind"] for row in corpus))},
        "nl_queries": {"queries": len(queries), "words_min": words[0], "words_median": words[len(words) // 2],
                       "words_max": words[-1]},
        "judgments": {"total": sum(grades.values()), "by_grade": {str(g): n for g, n in sorted(grades.items())},
                      "pool_min": min(pools), "pool_max": max(pools),
                      "source_grade": {str(g): n for g, n in sorted(source_grades.items())}},
        "blind_check": {"rows": len(check), "agree": sum(c["agree"] for c in within.values()),
                        "within_claude_grade": within},
        "bundles": {},
        "chat_data": json.loads((args.finetune / "stats.json").read_text()),
    }
    for name in BUNDLES:
        parity = json.loads((args.results / f"retrieval_onnx_{name}.json").read_text())
        report["bundles"][name] = {key: parity.get(key) for key in
                                   ("dimensions", "max_length", "onnx_seconds_per_row", "onnx_megabytes",
                                    "token_id_mismatches", "top_changes")}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
