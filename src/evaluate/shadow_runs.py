"""Split the pipeline's shadow decisions by run and by whether the posting sits in any of the frozen splits.

The shadow stage sends postings first seen on or after the cutoff, so the first run is mostly temporal test postings
and measures the serving path on rows already scored offline. A posting in no split is one the model was never scored
on. This reads the pipeline's shadow_reads beside Haiku's current read of each posting, the way tools.shadow_report
does, opening the database read only, and reports each run's coverage and agreement, the same for the postings in no
split, with Wilson intervals, and whether the first run's disagreements are the temporal test's cascade errors.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from dataset.backlog import wilson_interval
from evaluate.report import SPLITS, read_jsonl

__all__ = ["main", "tally"]

READS = (
    "SELECT r.job_url, r.read_on, r.decision, s.is_entry_level FROM shadow_reads r JOIN scores s "
    "ON s.job_url = r.job_url WHERE r.model = ? AND r.classify_version = s.classify_version "
    "AND s.is_entry_level IS NOT NULL"
)


def tally(reads: list[tuple[str, str, str, int]]) -> dict:
    answered = [(decision, bool(haiku)) for _, _, decision, haiku in reads if decision != "defer"]
    dropped = sum(decision == "out_of_reach" and haiku for decision, haiku in answered)
    passed = sum(decision == "in_reach" and not haiku for decision, haiku in answered)
    errors = dropped + passed
    result: dict = {"read": len(reads), "answered": len(answered), "errors": errors,
                    "dropped_in_reach": dropped, "passed_out_of_reach": passed,
                    "passed": sum(decision == "in_reach" for decision, _ in answered),
                    "haiku_in_reach_answered": sum(haiku for _, haiku in answered),
                    "haiku_in_reach_deferred": sum(bool(h) for _, _, d, h in reads if d == "defer")}
    if reads:
        result["coverage"] = len(answered) / len(reads)
        result["coverage_interval"] = wilson_interval(len(answered), len(reads))
    if answered:
        result["error_rate"] = errors / len(answered)
        result["error_interval"] = wilson_interval(errors, len(answered))
    if result["passed"]:
        result["pass_band_interval"] = wilson_interval(passed, result["passed"])
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=Path("../job-search-automation/data/jobs.db"))
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--serving", type=Path, default=Path("models/serving/serving.json"))
    parser.add_argument("--errors", type=Path, default=Path("data/results/cascade_rows.json"))
    parser.add_argument("--out", type=Path, default=Path("data/results/shadow_runs.json"))
    args = parser.parse_args(argv)
    model = json.loads(args.serving.read_text())["model"]
    split_of = {}
    for split in SPLITS:
        for record in read_jsonl(args.dataset / f"{split}.jsonl"):
            split_of[record["job_url"]] = split
    connection = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    try:
        reads = connection.execute(READS, (model,)).fetchall()
    finally:
        connection.close()
    report: dict = {"model": model, "all": tally(reads), "runs": {}, "fresh_runs": {}}
    for day in sorted({read_on for _, read_on, _, _ in reads}):
        day_reads = [r for r in reads if r[1] == day]
        report["runs"][day] = {**tally(day_reads),
                               "in_temporal_test": sum(split_of.get(r[0]) == "temporal_test" for r in day_reads),
                               "in_any_split": sum(r[0] in split_of for r in day_reads)}
        report["fresh_runs"][day] = tally([r for r in day_reads if r[0] not in split_of])
    fresh = [r for r in reads if r[0] not in split_of]
    first = min(report["runs"])
    report["fresh_after_first_run"] = tally([r for r in fresh if r[1] != first])
    cascade_errors = {e["job_url"] for e in json.loads(args.errors.read_text())["temporal_errors"]}
    first_errors = {url for url, day, decision, haiku in reads if day == first and decision != "defer"
                    and (decision == "in_reach") != bool(haiku)}
    report["first_run_errors_match_cascade"] = {"first_run": len(first_errors), "cascade": len(cascade_errors),
                                                "shared": len(first_errors & cascade_errors)}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
