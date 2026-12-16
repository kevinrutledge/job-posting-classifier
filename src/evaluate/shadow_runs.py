"""Analyze shadow-mode serving decisions by run date and dataset split membership.

Reads ``shadow_reads`` joined with current-fingerprint Haiku ``scores`` from
the pipeline SQLite database in read-only mode, reports coverage and error
rates with 95% Wilson intervals overall, per run date, and on postings absent
from frozen splits, and compares first-run disagreements with offline cascade
errors. Leaves out inference and database writes.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any

from dataset.backlog import wilson_interval
from evaluate.report import SPLITS, read_jsonl

__all__ = ["main", "tally"]

ShadowRead = tuple[str, str, str, int]

READS_QUERY = (
    "SELECT r.job_url, r.read_on, r.decision, s.is_entry_level "
    "FROM shadow_reads r JOIN scores s ON s.job_url = r.job_url "
    "WHERE r.model = ? AND r.classify_version = s.classify_version "
    "AND s.is_entry_level IS NOT NULL"
)


def tally(reads: list[ShadowRead]) -> dict[str, Any]:
    """Summarize coverage, agreement counts, and 95% Wilson intervals for ``reads``."""
    answered_count = 0
    passed_count = 0
    dropped_in_reach = 0
    passed_out_of_reach = 0
    haiku_in_reach_answered = 0
    haiku_in_reach_deferred = 0

    for _, _, decision, raw_haiku in reads:
        haiku_in_reach = bool(raw_haiku)
        if decision == "defer":
            if haiku_in_reach:
                haiku_in_reach_deferred += 1
            continue

        answered_count += 1
        if haiku_in_reach:
            haiku_in_reach_answered += 1
        if decision == "out_of_reach" and haiku_in_reach:
            dropped_in_reach += 1
        elif decision == "in_reach":
            passed_count += 1
            if not haiku_in_reach:
                passed_out_of_reach += 1

    error_count = dropped_in_reach + passed_out_of_reach
    result: dict[str, Any] = {
        "read": len(reads),
        "answered": answered_count,
        "errors": error_count,
        "dropped_in_reach": dropped_in_reach,
        "passed_out_of_reach": passed_out_of_reach,
        "passed": passed_count,
        "haiku_in_reach_answered": haiku_in_reach_answered,
        "haiku_in_reach_deferred": haiku_in_reach_deferred,
    }

    if reads:
        result["coverage"] = answered_count / len(reads)
        result["coverage_interval"] = wilson_interval(answered_count, len(reads))
    if answered_count:
        result["error_rate"] = error_count / answered_count
        result["error_interval"] = wilson_interval(error_count, answered_count)
    if passed_count:
        result["pass_band_interval"] = wilson_interval(passed_out_of_reach, passed_count)

    return result


def load_split_membership(dataset: Path) -> dict[str, str]:
    """Map every ``job_url`` across frozen dataset splits to its split name."""
    split_by_url: dict[str, str] = {}
    for split_name in SPLITS:
        for record in read_jsonl(dataset / f"{split_name}.jsonl"):
            split_by_url[record["job_url"]] = split_name
    return split_by_url


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for summarizing shadow-mode runs and printing the JSON report."""
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("--db", type=Path, default=Path("../job-search-automation/data/jobs.db"))
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--serving", type=Path, default=Path("models/serving/serving.json"))
    parser.add_argument("--errors", type=Path, default=Path("data/results/cascade_rows.json"))
    parser.add_argument("--out", type=Path, default=Path("data/results/shadow_runs.json"))
    args = parser.parse_args(argv)

    model_id = json.loads(args.serving.read_text())["model"]
    split_by_url = load_split_membership(args.dataset)

    with closing(sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)) as connection:
        reads: list[ShadowRead] = connection.execute(READS_QUERY, (model_id,)).fetchall()

    reads_by_day: dict[str, list[ShadowRead]] = defaultdict(list)
    for read in reads:
        _, read_on, _, _ = read
        reads_by_day[read_on].append(read)

    report: dict[str, Any] = {"model": model_id, "all": tally(reads), "runs": {}, "fresh_runs": {}}
    for day in sorted(reads_by_day):
        day_reads = reads_by_day[day]
        in_temporal = 0
        in_any_split = 0
        fresh_day_reads: list[ShadowRead] = []

        for read in day_reads:
            job_url, _, _, _ = read
            if split_by_url.get(job_url) == "temporal_test":
                in_temporal += 1
            if job_url in split_by_url:
                in_any_split += 1
            else:
                fresh_day_reads.append(read)

        report["runs"][day] = {
            **tally(day_reads),
            "in_temporal_test": in_temporal,
            "in_any_split": in_any_split,
        }
        report["fresh_runs"][day] = tally(fresh_day_reads)

    first_day = min(report["runs"])
    fresh_after_first: list[ShadowRead] = []
    first_run_errors: set[str] = set()
    for read in reads:
        job_url, read_on, decision, raw_haiku = read
        if job_url not in split_by_url and read_on != first_day:
            fresh_after_first.append(read)
        if read_on != first_day or decision == "defer":
            continue
        predicted_in_reach = decision == "in_reach"
        if predicted_in_reach != bool(raw_haiku):
            first_run_errors.add(job_url)

    report["fresh_after_first_run"] = tally(fresh_after_first)
    cascade_records = json.loads(args.errors.read_text())["temporal_errors"]
    cascade_errors = {entry["job_url"] for entry in cascade_records}
    report["first_run_errors_match_cascade"] = {
        "first_run": len(first_run_errors),
        "cascade": len(cascade_errors),
        "shared": len(first_run_errors & cascade_errors),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
