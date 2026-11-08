"""The report every model runs, on each split's lanes, the hard full-time rows, and each hand-labeled set.

The hard rows are the full-time rows whose title names no level, since the title rule calls each of those in reach and
a model has to read the description to do better there.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

from baselines.title_rule import names_level
from evaluate.metrics import binary_metrics, ranking_metrics

__all__ = ["Row", "SPLITS", "HAND_SETS", "read_jsonl", "split_rows", "hand_rows", "report", "format_table"]

Row = dict
SPLITS = ("train", "dev", "test", "temporal_test")
HAND_SETS = (("full_time.jsonl", "full_time"), ("internship.jsonl", "internship"), ("internship_gate.jsonl", "internship"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def split_rows(dataset: Path, split: str) -> list[Row]:
    rows = []
    for record in read_jsonl(dataset / f"{split}.jsonl"):
        rows.append({"job_url": record["job_url"], "title": record["title"], "description": record["description"],
                     "lane": record["lane"], "label": record["is_entry_level"]})
    return rows


def hand_rows(evals: Path, name: str, lane: str) -> list[Row]:
    rows = []
    for record in read_jsonl(evals / name):
        rows.append({"job_url": record["job_url"], "title": record["title"], "description": record["description"],
                     "lane": lane, "label": record["in_reach"]})
    return rows


def score_rows(rows: list[Row], predict: Callable[[list[Row]], Sequence[bool]],
               scores: Callable[[list[Row]], Sequence[float]] | None) -> dict:
    labels = [row["label"] for row in rows]
    result = asdict(binary_metrics(labels, predict(rows)))
    if scores is not None:
        result.update(asdict(ranking_metrics(labels, scores(rows))))
    return result


def report(dataset: Path, evals: Path, predict: Callable[[list[Row]], Sequence[bool]],
           scores: Callable[[list[Row]], Sequence[float]] | None = None, splits: Sequence[str] = SPLITS,
           hand_sets: Sequence[tuple[str, str]] = HAND_SETS) -> dict[str, dict]:
    """Score a model's predictions, and its scores where it has them, on the row sets the repo reports.

    A model that reads each posting slowly passes fewer splits or hand sets, and every model scores a set the same way.
    """
    results: dict[str, dict] = {}
    for split in splits:
        rows = split_rows(dataset, split)
        for lane in ("full_time", "internship"):
            lane_rows = [row for row in rows if row["lane"] == lane]
            results[f"{split}/{lane}"] = score_rows(lane_rows, predict, scores)
        hard = [row for row in rows if row["lane"] == "full_time" and not names_level(row["title"])]
        results[f"{split}/full_time_hard"] = score_rows(hard, predict, scores)
    for name, lane in hand_sets:
        results[f"hand/{name.removesuffix('.jsonl')}"] = score_rows(hand_rows(evals, name, lane), predict, scores)
    return results


def format_table(results: dict[str, dict]) -> str:
    keys = ["accuracy", "precision", "recall", "f1"]
    headers = ["acc", "prec", "rec", "f1"]
    if "roc_auc" in next(iter(results.values())):
        keys += ["roc_auc", "pr_auc"]
        headers += ["roc", "pr"]
    lines = [f"{'rows':<28}{'n':>6}{'pos':>6}" + "".join(f"{header:>7}" for header in headers)]
    for name, metrics in results.items():
        cells = []
        for key in keys:
            value = metrics[key]
            if value is None:
                cells.append(f"{'-':>7}")
            else:
                cells.append(f"{value:>7.3f}")
        lines.append(f"{name:<28}{metrics['rows']:>6}{metrics['positives']:>6}{''.join(cells)}")
    return "\n".join(lines)
