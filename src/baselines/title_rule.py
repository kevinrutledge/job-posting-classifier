"""The title rule, the floor a trained model has to clear.

A full-time title naming a senior level, a manager, or a director predicts out of reach, unless it also names a new-grad
program or a lower level beside the senior one, as Engineer/Senior Engineer and Mid/Senior do, and every other
full-time title predicts in reach. Member of Technical Staff names no level. An internship title asking for a PhD alone
or naming a research or applied scientist predicts out of reach, and every other internship title predicts in reach.
The rule reads the title alone, so the full-time rows whose title names no level are where a model reading the
description has to earn its place, and the report breaks them out as the hard rows.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

from evaluate.metrics import BinaryMetrics, binary_metrics

__all__ = ["main", "predict", "names_level", "names_two_levels", "evaluate_rows", "HAND_SETS"]

SENIOR = re.compile(r"\b(senior|staff|lead|principal|sr|manager|mgr|director)\b\.?", re.IGNORECASE)
LOWER = re.compile(r"\b(junior|jr|mid|entry)\b", re.IGNORECASE)
BESIDE_SENIOR = re.compile(r"(\S+)\s*/\s*(senior|sr)\b", re.IGNORECASE)
TECHNICAL_STAFF = re.compile(r"\bmember of (the )?technical staff\b", re.IGNORECASE)
NEW_GRAD = re.compile(r"\b(new grad(uate)?|newgrad|university grad(uate)?|campus hire)\b", re.IGNORECASE)
PHD = re.compile(r"\bph\.?\s?d\b", re.IGNORECASE)
OTHER_DEGREE = re.compile(r"\b(ms|m\.s|masters?|master's|bs|b\.s|bachelors?|bachelor's|undergrad(uate)?)\b", re.IGNORECASE)
SCIENTIST = re.compile(r"\b(research|applied) scien(ce|tists?)\b", re.IGNORECASE)
SPLITS = ("train", "dev", "test", "temporal_test")
HAND_SETS = (("full_time.jsonl", "full_time"), ("internship.jsonl", "internship"), ("internship_gate.jsonl", "internship"))


def names_two_levels(title: str) -> bool:
    """Return True if a title names a lower level, or joins a word that names no level to a senior one with a slash."""
    if LOWER.search(title):
        return True
    return any(not SENIOR.fullmatch(match.group(1).strip(".(")) for match in BESIDE_SENIOR.finditer(title))


def names_level(title: str) -> bool:
    """Return True if a full-time title names a senior level, a manager, or a director, open at no lower level."""
    if NEW_GRAD.search(title):
        return False
    title = TECHNICAL_STAFF.sub("", title)
    if names_two_levels(title):
        return False
    return SENIOR.search(title) is not None


def predict(title: str, lane: str) -> bool:
    """Predict is_entry_level from the title alone."""
    if lane == "full_time":
        return not names_level(title)
    if PHD.search(title) and not OTHER_DEGREE.search(title):
        return False
    return SCIENTIST.search(title) is None


def evaluate_rows(rows: list[dict]) -> BinaryMetrics:
    labels = [row["label"] for row in rows]
    predictions = [predict(row["title"], row["lane"]) for row in rows]
    return binary_metrics(labels, predictions)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def split_rows(dataset: Path, split: str) -> list[dict]:
    rows = []
    for record in read_jsonl(dataset / f"{split}.jsonl"):
        rows.append({"title": record["title"], "lane": record["lane"], "label": record["is_entry_level"]})
    return rows


def hand_rows(evals: Path, name: str, lane: str) -> list[dict]:
    rows = []
    for record in read_jsonl(evals / name):
        rows.append({"title": record["title"], "lane": lane, "label": record["in_reach"]})
    return rows


def report(dataset: Path, evals: Path) -> dict[str, dict]:
    """Score the rule on each split's lanes, the hard full-time rows, and each hand-labeled set."""
    results: dict[str, dict] = {}
    for split in SPLITS:
        rows = split_rows(dataset, split)
        for lane in ("full_time", "internship"):
            lane_rows = [row for row in rows if row["lane"] == lane]
            results[f"{split}/{lane}"] = asdict(evaluate_rows(lane_rows))
        hard = [row for row in rows if row["lane"] == "full_time" and not names_level(row["title"])]
        results[f"{split}/full_time_hard"] = asdict(evaluate_rows(hard))
    for name, lane in HAND_SETS:
        results[f"hand/{name.removesuffix('.jsonl')}"] = asdict(evaluate_rows(hand_rows(evals, name, lane)))
    return results


def format_table(results: dict[str, dict]) -> str:
    lines = [f"{'rows':<28}{'n':>6}{'pos':>6}{'acc':>7}{'prec':>7}{'rec':>7}{'f1':>7}"]
    for name, metrics in results.items():
        cells = []
        for key in ("accuracy", "precision", "recall", "f1"):
            value = metrics[key]
            if value is None:
                cells.append(f"{'-':>7}")
            else:
                cells.append(f"{value:>7.3f}")
        lines.append(f"{name:<28}{metrics['rows']:>6}{metrics['positives']:>6}{''.join(cells)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--out", type=Path, default=Path("data/results/title_rule.json"))
    args = parser.parse_args(argv)
    results = report(args.dataset, args.evals)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(format_table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
