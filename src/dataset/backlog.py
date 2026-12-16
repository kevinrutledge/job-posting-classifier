"""Sample unclassified full-time backlog postings into shards and summarize cascade coverage.

The ``shard`` action queries the pipeline's read-only database through the
pipeline's own filter code and writes seeded JSONL shards for the Kubernetes
Indexed Job. The ``summarize`` action aggregates written decisions and projects
answered backlog volume with a 95% Wilson score interval. Leaves out model
inference and any database writes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any

__all__ = ["Z", "main", "pending_full_time_urls", "summarize", "wilson_interval", "write_shards"]

# Two-sided 95% standard normal critical value used for Wilson and Wald intervals.
Z = 1.96
# Matches the default completion count in k8s/backlog/.
DEFAULT_SHARDS = 12
DEFAULT_SAMPLE = 3000
DEFAULT_SEED = 0

PENDING_CODE = """
import sqlite3, sys
from core.detection.internship import is_internship
from enrichment.classify import MIN_DESCRIPTION, current_fingerprints
from storage.store import fetch_unclassified
conn = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
conn.row_factory = sqlite3.Row
for job in fetch_unclassified(conn, current_fingerprints()):
    if not is_internship(job) and len(job.description or "") >= MIN_DESCRIPTION:
        print(job.job_url)
"""


def pending_full_time_urls(pipeline: Path) -> list[str]:
    """Return unclassified full-time job URLs using the pipeline's own selection logic."""
    environment = {**os.environ, "PYTHONPATH": str(pipeline / "src")}
    python_path = str(pipeline / ".venv" / "bin" / "python")
    database_path = str(pipeline / "data" / "jobs.db")
    result = subprocess.run(
        [python_path, "-c", PENDING_CODE, database_path],
        capture_output=True,
        text=True,
        check=True,
        env=environment,
    )
    return result.stdout.split()


def write_shards(database: Path, urls: list[str], sample: int, shards: int, seed: int, out: Path) -> dict[str, Any]:
    """Write a seeded random sample of ``urls`` across ``shards`` JSONL files and return the manifest."""
    sample_size = min(sample, len(urls))
    picked_urls = random.Random(seed).sample(sorted(urls), sample_size)

    postings: list[dict[str, Any]] = []
    with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as connection:
        for job_url in picked_urls:
            query_row = connection.execute(
                "select title, description from jobs where job_url = ?",
                (job_url,),
            ).fetchone()
            title, description = query_row
            postings.append(
                {
                    "job_url": job_url,
                    "title": title or "",
                    "description": description,
                    "lane": "full_time",
                }
            )

    shard_dir = out / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale shard files so a smaller shard count does not leave old completions on disk.
    for existing_shard in shard_dir.glob("shard-*.jsonl"):
        existing_shard.unlink()

    for shard_index in range(shards):
        shard_postings = postings[shard_index::shards]
        shard_lines = [json.dumps(posting) + "\n" for posting in shard_postings]
        (shard_dir / f"shard-{shard_index:03d}.jsonl").write_text("".join(shard_lines))

    manifest: dict[str, Any] = {
        "pending": len(urls),
        "sample": len(postings),
        "shards": shards,
        "seed": seed,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """Return the two-sided 95% Wilson score interval ``(low, high)`` for ``successes / trials``."""
    proportion = successes / trials
    z_squared = Z**2
    denominator = 1 + z_squared / trials
    center = (proportion + z_squared / (2 * trials)) / denominator
    variance_term = proportion * (1 - proportion) / trials
    correction_term = z_squared / (4 * trials**2)
    margin = Z * math.sqrt(variance_term + correction_term) / denominator
    return center - margin, center + margin


def summarize(out: Path) -> dict[str, Any]:
    """Aggregate shard decision files under ``out / 'decisions'`` and project backlog coverage."""
    manifest = json.loads((out / "manifest.json").read_text())
    decisions_dir = out / "decisions"
    decision_files = sorted(decisions_dir.glob("decisions-*.jsonl"))

    decision_counts: Counter[str] = Counter()
    models: set[str] = set()
    for decision_path in decision_files:
        for line in decision_path.read_text().splitlines():
            record = json.loads(line)
            decision_counts[record["decision"]] += 1
            models.add(record["model"])

    scored_count = sum(decision_counts.values())
    answered_count = decision_counts["in_reach"] + decision_counts["out_of_reach"]
    coverage = answered_count / scored_count
    low, high = wilson_interval(answered_count, scored_count)

    pending_count = manifest["pending"]
    projected_reads = round(coverage * pending_count)
    projected_low = round(low * pending_count)
    projected_high = round(high * pending_count)

    return {
        "models": sorted(models),
        "shards_done": len(decision_files),
        "shards": manifest["shards"],
        "scored": scored_count,
        "decisions": dict(decision_counts),
        "coverage": coverage,
        "coverage_interval": [low, high],
        "pending": pending_count,
        "projected_reads_answered": projected_reads,
        "projected_interval": [projected_low, projected_high],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``shard`` and ``summarize`` backlog actions."""
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("action", choices=("shard", "summarize"))
    parser.add_argument("--pipeline", type=Path, default=Path("../job-search-automation"))
    parser.add_argument("--out", type=Path, default=Path("data/backlog"))
    parser.add_argument("--sample", type=int, default=DEFAULT_SAMPLE)
    parser.add_argument("--shards", type=int, default=DEFAULT_SHARDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    if args.action == "shard":
        pipeline = args.pipeline.resolve()
        database = pipeline / "data" / "jobs.db"
        urls = pending_full_time_urls(pipeline)
        result = write_shards(database, urls, args.sample, args.shards, args.seed, args.out)
    else:
        result = summarize(args.out)

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
