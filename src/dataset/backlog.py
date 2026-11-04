"""Sample the pipeline's classify backlog into shards for the Indexed Job, and project the cascade's coverage from it.

The backlog is the full-time postings the pipeline owes a classify read, the rows its daily export would send to
Haiku. The pipeline's own code lists them, fetch_unclassified under every current fingerprint, less the internships
is_internship names and the rows too short to read, so the list matches what the daily run reads. The database is
opened read only.

shard writes a seeded random sample of that list as JSONL shards under data/backlog/shards, one per Job completion
index, and summarize reads the decisions the Job wrote under data/backlog/decisions and projects the share of the
backlog the cascade would answer, the reads it would take off Haiku, with a 95% Wilson interval on the sample.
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
from pathlib import Path

__all__ = ["main", "pending_full_time_urls", "write_shards", "summarize", "wilson_interval"]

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
Z = 1.96


def pending_full_time_urls(pipeline: Path) -> list[str]:
    """Ask the pipeline's own code for the full-time postings it owes a classify read."""
    env = {**os.environ, "PYTHONPATH": str(pipeline / "src")}
    result = subprocess.run(
        [str(pipeline / ".venv" / "bin" / "python"), "-c", PENDING_CODE, str(pipeline / "data" / "jobs.db")],
        capture_output=True, text=True, check=True, env=env,
    )
    return result.stdout.split()


def write_shards(database: Path, urls: list[str], sample: int, shards: int, seed: int, out: Path) -> dict:
    """Write a seeded sample of the urls' postings as shards and return the manifest."""
    picked = random.Random(seed).sample(sorted(urls), min(sample, len(urls)))
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    postings = []
    for url in picked:
        title, description = connection.execute(
            "select title, description from jobs where job_url = ?", (url,)
        ).fetchone()
        postings.append({"job_url": url, "title": title or "", "description": description, "lane": "full_time"})
    connection.close()

    shard_dir = out / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    for path in shard_dir.glob("shard-*.jsonl"):
        path.unlink()
    for index in range(shards):
        lines = [json.dumps(posting) + "\n" for posting in postings[index::shards]]
        (shard_dir / f"shard-{index:03d}.jsonl").write_text("".join(lines))
    manifest = {"pending": len(urls), "sample": len(postings), "shards": shards, "seed": seed}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """Return the 95% Wilson score interval on a proportion."""
    share = successes / trials
    denominator = 1 + Z**2 / trials
    center = (share + Z**2 / (2 * trials)) / denominator
    margin = Z * math.sqrt(share * (1 - share) / trials + Z**2 / (4 * trials**2)) / denominator
    return center - margin, center + margin


def summarize(out: Path) -> dict:
    """Read the Job's decisions and project the backlog reads the cascade would answer."""
    manifest = json.loads((out / "manifest.json").read_text())
    decisions: Counter[str] = Counter()
    models = set()
    files = sorted((out / "decisions").glob("decisions-*.jsonl"))
    for path in files:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            decisions[record["decision"]] += 1
            models.add(record["model"])
    scored = sum(decisions.values())
    answered = decisions["in_reach"] + decisions["out_of_reach"]
    low, high = wilson_interval(answered, scored)
    return {
        "models": sorted(models),
        "shards_done": len(files),
        "shards": manifest["shards"],
        "scored": scored,
        "decisions": dict(decisions),
        "coverage": answered / scored,
        "coverage_interval": [low, high],
        "pending": manifest["pending"],
        "projected_reads_answered": round(answered / scored * manifest["pending"]),
        "projected_interval": [round(low * manifest["pending"]), round(high * manifest["pending"])],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("shard", "summarize"))
    parser.add_argument("--pipeline", type=Path, default=Path("../job-search-automation"))
    parser.add_argument("--out", type=Path, default=Path("data/backlog"))
    parser.add_argument("--sample", type=int, default=3000)
    parser.add_argument("--shards", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.action == "shard":
        pipeline = args.pipeline.resolve()
        urls = pending_full_time_urls(pipeline)
        result = write_shards(pipeline / "data" / "jobs.db", urls, args.sample, args.shards, args.seed, args.out)
    else:
        result = summarize(args.out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
