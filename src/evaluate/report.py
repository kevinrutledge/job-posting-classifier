"""Load split and hand-labeled row sets, evaluate predictors, and format metric tables.

Scores every model over the same split lanes, hard full-time rows (titles
naming no seniority level), and hand-labeled evaluation files. Leaves out model
training, inference, and threshold selection.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from baselines.title_rule import names_level
from evaluate.metrics import binary_metrics, ranking_metrics

__all__ = ["HAND_SETS", "Row", "SPLITS", "format_table", "hand_rows", "read_jsonl", "report", "split_rows"]

Row = dict[str, Any]
SPLITS = ("train", "dev", "test", "temporal_test")
LANES = ("full_time", "internship")
HAND_SETS = (
    ("full_time.jsonl", "full_time"),
    ("internship.jsonl", "internship"),
    ("internship_gate.jsonl", "internship"),
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON lines from ``path``."""
    records: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        records.append(json.loads(line))
    return records


def split_rows(dataset: Path, split: str) -> list[Row]:
    """Load rows from ``dataset / f'{split}.jsonl'`` normalized to the common evaluation schema."""
    rows: list[Row] = []
    for record in read_jsonl(dataset / f"{split}.jsonl"):
        rows.append(
            {
                "job_url": record["job_url"],
                "title": record["title"],
                "description": record["description"],
                "lane": record["lane"],
                "label": record["is_entry_level"],
            }
        )
    return rows


def hand_rows(evals: Path, name: str, lane: str) -> list[Row]:
    """Load hand-labeled rows from ``evals / name`` tagged with ``lane``."""
    rows: list[Row] = []
    for record in read_jsonl(evals / name):
        rows.append(
            {
                "job_url": record["job_url"],
                "title": record["title"],
                "description": record["description"],
                "lane": lane,
                "label": record["in_reach"],
            }
        )
    return rows


def score_rows(
    rows: list[Row],
    predict: Callable[[list[Row]], Sequence[bool]],
    scores: Callable[[list[Row]], Sequence[float]] | None,
) -> dict[str, Any]:
    """Compute binary metrics and optional ranking metrics for ``rows``."""
    labels = [row["label"] for row in rows]
    metrics = asdict(binary_metrics(labels, predict(rows)))
    if scores is not None:
        metrics.update(asdict(ranking_metrics(labels, scores(rows))))
    return metrics


def report(
    dataset: Path,
    evals: Path,
    predict: Callable[[list[Row]], Sequence[bool]],
    scores: Callable[[list[Row]], Sequence[float]] | None = None,
    splits: Sequence[str] = SPLITS,
    hand_sets: Sequence[tuple[str, str]] = HAND_SETS,
) -> dict[str, dict[str, Any]]:
    """Evaluate ``predict`` (and optional ``scores``) across ``splits`` and ``hand_sets``."""
    results: dict[str, dict[str, Any]] = {}

    for split_name in splits:
        rows = split_rows(dataset, split_name)
        rows_by_lane: dict[str, list[Row]] = {}
        for lane in LANES:
            lane_rows = [row for row in rows if row["lane"] == lane]
            rows_by_lane[lane] = lane_rows
            results[f"{split_name}/{lane}"] = score_rows(lane_rows, predict, scores)

        # Hard full-time rows have titles naming no level, so models must read descriptions to beat the title rule.
        hard_rows = [row for row in rows_by_lane["full_time"] if not names_level(row["title"])]
        results[f"{split_name}/full_time_hard"] = score_rows(hard_rows, predict, scores)

    for filename, lane in hand_sets:
        set_name = filename.removesuffix(".jsonl")
        eval_rows = hand_rows(evals, filename, lane)
        results[f"hand/{set_name}"] = score_rows(eval_rows, predict, scores)

    return results


def format_table(results: dict[str, dict[str, Any]]) -> str:
    """Format a ``report`` dictionary as a fixed-width text table."""
    metric_keys = ["accuracy", "precision", "recall", "f1"]
    headers = ["acc", "prec", "rec", "f1"]
    first_metrics = next(iter(results.values()))
    if "roc_auc" in first_metrics:
        metric_keys.extend(["roc_auc", "pr_auc"])
        headers.extend(["roc", "pr"])

    header_columns = "".join(f"{header:>7}" for header in headers)
    lines = [f"{'rows':<28}{'n':>6}{'pos':>6}{header_columns}"]

    for subset_name, metrics in results.items():
        cells: list[str] = []
        for key in metric_keys:
            value = metrics[key]
            if value is None:
                cells.append(f"{'-':>7}")
            else:
                cells.append(f"{value:>7.3f}")
        lines.append(f"{subset_name:<28}{metrics['rows']:>6}{metrics['positives']:>6}{''.join(cells)}")

    return "\n".join(lines)
