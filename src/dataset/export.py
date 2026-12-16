"""Export current-prompt Haiku labels into frozen, leak-free dataset splits.

Reads the pipeline SQLite database in read-only mode, excludes hand-labeled
evals, gold samples, and their duplicates, groups reposts by ``dedup_key`` or
collapsed description hash, and writes JSONL splits plus a SHA-256 manifest.
Leaves out older-prompt rows, curated title-stamped rows, and correction-queue
arm relabeling (handled by ``dataset.arms``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from collections.abc import Iterable, Sequence
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TextIO

__all__ = [
    "MIN_DESCRIPTION",
    "Row",
    "assign_split",
    "code_state",
    "current_fingerprints",
    "export",
    "file_sha256",
    "group_rows",
    "main",
    "read_rows",
    "text_hash",
]

# Only LLM reads reflect the description; curated rows were stamped from titles alone.
READ_VIA = ("sub-haiku", "api-haiku")
# Matches the pipeline's minimum description length floor for classifying a posting.
MIN_DESCRIPTION = 50
EVAL_FILES = ("full_time.jsonl", "internship.jsonl", "internship_gate.jsonl", "qualify.jsonl")
SPLIT_NAMES = ("train", "dev", "test", "temporal_test")
# Percentage buckets for pre-cutoff groups; shares must sum to HASH_BUCKETS.
SPLITS = (("train", 85), ("dev", 5), ("test", 10))
HASH_BUCKETS = 100
# 1 MiB streaming chunks keep peak memory flat on multi-gigabyte SQLite snapshots.
HASH_CHUNK_BYTES = 1 << 20

FINGERPRINT_CODE = (
    "from enrichment.classify import classify_fingerprint, internship_fingerprint;"
    "print(classify_fingerprint(), internship_fingerprint())"
)

QUERY = """
select j.job_url, j.title, j.company_name, j.site, j.description, j.dedup_key, j.first_seen_at,
       s.is_entry_level, s.years_experience_required, s.classify_version, s.classified_via
from jobs j join scores s using (job_url)
where s.classify_version in (?, ?)
  and s.classified_via in (?, ?)
  and length(coalesce(j.description, '')) >= ?
"""


@dataclass(frozen=True)
class Row:
    """Single exported posting with its Haiku label and normalized description hash."""

    job_url: str
    title: str
    company_name: str | None
    site: str
    description: str
    dedup_key: str | None
    first_seen_at: str
    lane: str
    is_entry_level: bool
    years_floor: int | None
    classified_via: str
    text_hash: str


def open_readonly(database: Path) -> sqlite3.Connection:
    """Open ``database`` in SQLite read-only URI mode so export never mutates the source."""
    return sqlite3.connect(f"file:{database}?mode=ro", uri=True)


def current_fingerprints(pipeline: Path) -> tuple[str, str]:
    """Return ``(full_time, internship)`` prompt fingerprints from the pipeline environment."""
    environment = {**os.environ, "PYTHONPATH": str(pipeline / "src")}
    python_path = str(pipeline / ".venv" / "bin" / "python")
    result = subprocess.run(
        [python_path, "-c", FINGERPRINT_CODE],
        capture_output=True,
        text=True,
        check=True,
        env=environment,
    )
    full_time, internship = result.stdout.split()
    return full_time, internship


def text_hash(description: str) -> str:
    """Return the SHA-256 hex digest of ``description`` after collapsing whitespace."""
    normalized = " ".join(description.split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def read_rows(database: Path, full_time: str, internship: str) -> list[Row]:
    """Read eligible Haiku-scored rows matching either current prompt fingerprint."""
    parameters = (full_time, internship, *READ_VIA, MIN_DESCRIPTION)
    with closing(open_readonly(database)) as connection:
        records = connection.execute(QUERY, parameters).fetchall()

    rows: list[Row] = []
    for (
        job_url,
        title,
        company_name,
        site,
        description,
        dedup_key,
        first_seen_at,
        is_entry_level,
        years_floor,
        classify_version,
        classified_via,
    ) in records:
        if classify_version == full_time:
            lane = "full_time"
        else:
            lane = "internship"

        rows.append(
            Row(
                job_url=job_url,
                title=title,
                company_name=company_name,
                site=site,
                description=description,
                dedup_key=dedup_key,
                first_seen_at=first_seen_at,
                lane=lane,
                is_entry_level=bool(is_entry_level),
                years_floor=years_floor,
                classified_via=classified_via,
                text_hash=text_hash(description),
            )
        )
    return rows


def read_eval_postings(evals: Path) -> list[dict[str, Any]]:
    """Read every posting from the hand-labeled eval JSONL files."""
    postings: list[dict[str, Any]] = []
    for filename in EVAL_FILES:
        file_path = evals / filename
        for line in file_path.read_text().splitlines():
            if not line.strip():
                continue
            postings.append(json.loads(line))
    return postings


def read_gold_postings(database: Path) -> list[dict[str, Any]]:
    """Return every posting drawn into ``gold_labels``, labeled or not, with its description."""
    query = "select distinct j.job_url, j.description from gold_labels g join jobs j on j.job_url = g.job_url"
    with closing(open_readonly(database)) as connection:
        records = connection.execute(query).fetchall()
    return [{"job_url": job_url, "description": description} for job_url, description in records]


def eval_exclusions(postings: Iterable[dict[str, Any]], database: Path) -> tuple[set[str], set[str], set[str]]:
    """Return ``(urls, dedup_keys, description_hashes)`` for every posting to keep out of training."""
    urls: set[str] = set()
    hashes: set[str] = set()
    for posting in postings:
        urls.add(posting["job_url"])
        description = posting.get("description")
        if description:
            hashes.add(text_hash(description))

    keys: set[str] = set()
    with closing(open_readonly(database)) as connection:
        for job_url in urls:
            found = connection.execute("select dedup_key from jobs where job_url = ?", (job_url,)).fetchone()
            if found is not None and found[0]:
                keys.add(found[0])

    return urls, keys, hashes


def is_eval_twin(row: Row, urls: set[str], keys: set[str], hashes: set[str]) -> bool:
    """Return True when ``row`` matches an excluded eval or gold posting by URL, key, or text."""
    return row.job_url in urls or row.dedup_key in keys or row.text_hash in hashes


def group_rows(rows: Sequence[Row]) -> list[int]:
    """Assign each row a connected-component group id joining shared text hashes or ``dedup_key`` values."""
    parent = list(range(len(rows)))

    def find_root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    first_seen_by_token: dict[str, int] = {}
    for index, row in enumerate(rows):
        tokens = [f"text:{row.text_hash}"]
        if row.dedup_key:
            tokens.append(f"key:{row.dedup_key}")

        for token in tokens:
            if token in first_seen_by_token:
                parent[find_root(index)] = find_root(first_seen_by_token[token])
            else:
                first_seen_by_token[token] = index

    return [find_root(index) for index in range(len(rows))]


def assign_split(group_url: str, group_first_seen: str, cutoff: str) -> str:
    """Assign a group to ``temporal_test`` on or after ``cutoff``, else a deterministic hash split."""
    if group_first_seen >= cutoff:
        return "temporal_test"

    digest_int = int(hashlib.sha256(group_url.encode()).hexdigest(), 16)
    bucket = digest_int % HASH_BUCKETS
    upper_bound = 0
    for split_name, share in SPLITS:
        upper_bound += share
        if bucket < upper_bound:
            return split_name

    raise AssertionError("split shares must sum to HASH_BUCKETS")


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of ``path`` by streaming in fixed-size chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def code_state() -> dict[str, Any]:
    """Return the current git commit SHA and whether the working tree has uncommitted changes."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
    return {"commit": commit, "dirty": bool(status.strip())}


def export(database: Path, evals: Path, out: Path, fingerprints: tuple[str, str], cutoff: str) -> dict[str, Any]:
    """Write ``train``, ``dev``, ``test``, and ``temporal_test`` JSONL files plus ``manifest.json``."""
    full_time, internship = fingerprints
    rows = read_rows(database, full_time, internship)

    # Exclude both hand-labeled eval sets and gold samples (plus their reposts) so evaluation stays leak-free.
    eval_postings = read_eval_postings(evals)
    gold_postings = read_gold_postings(database)
    eval_urls, eval_keys, eval_hashes = eval_exclusions(eval_postings + gold_postings, database)
    kept_rows = [row for row in rows if not is_eval_twin(row, eval_urls, eval_keys, eval_hashes)]
    groups = group_rows(kept_rows)

    # Anchor each duplicate group at its earliest posting so late reposts cannot cross the temporal cutoff.
    earliest_by_group: dict[int, Row] = {}
    for row, group_id in zip(kept_rows, groups, strict=True):
        if group_id not in earliest_by_group or row.first_seen_at < earliest_by_group[group_id].first_seen_at:
            earliest_by_group[group_id] = row

    split_by_group: dict[int, str] = {}
    for group_id, earliest_row in earliest_by_group.items():
        split_by_group[group_id] = assign_split(earliest_row.job_url, earliest_row.first_seen_at, cutoff)

    out.mkdir(parents=True, exist_ok=True)
    split_counts: dict[str, dict[str, int]] = {name: {"rows": 0, "positive": 0} for name in SPLIT_NAMES}
    lane_counts: dict[str, dict[str, int]] = {name: {"full_time": 0, "internship": 0} for name in SPLIT_NAMES}

    with ExitStack() as stack:
        handles: dict[str, TextIO] = {}
        for split_name in SPLIT_NAMES:
            split_path = out / f"{split_name}.jsonl"
            handles[split_name] = stack.enter_context(split_path.open("w"))

        for row, group_id in zip(kept_rows, groups, strict=True):
            split_name = split_by_group[group_id]
            record = {**asdict(row), "group": group_id}
            handles[split_name].write(json.dumps(record) + "\n")
            split_counts[split_name]["rows"] += 1
            split_counts[split_name]["positive"] += int(row.is_entry_level)
            lane_counts[split_name][row.lane] += 1

    file_hashes = {name: file_sha256(out / f"{name}.jsonl") for name in SPLIT_NAMES}
    manifest: dict[str, Any] = {
        "database": database.name,
        "database_sha256": file_sha256(database),
        "fingerprints": {"full_time": full_time, "internship": internship},
        "cutoff": cutoff,
        "read": len(rows),
        "eval_twins_dropped": len(rows) - len(kept_rows),
        "groups": len(earliest_by_group),
        "splits": split_counts,
        "lanes": lane_counts,
        "files": file_hashes,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for exporting frozen dataset splits and optionally recording the manifest."""
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("--pipeline", type=Path, default=Path("../job-search-automation"))
    parser.add_argument("--out", type=Path, default=Path("data/dataset"))
    parser.add_argument("--cutoff", required=True, help="first_seen_at on or after this date is the temporal test")
    parser.add_argument(
        "--db",
        type=Path,
        help="the database to read, a snapshot under data/snapshots for a pinned export, "
        "the pipeline's live database by default",
    )
    parser.add_argument("--record", type=Path, help="also write the manifest here, a tracked file results can name")
    args = parser.parse_args(argv)

    pipeline = args.pipeline.resolve()
    if args.db is not None:
        database = args.db
    else:
        database = pipeline / "data" / "jobs.db"

    fingerprints = current_fingerprints(pipeline)
    manifest = export(database, pipeline / "evals", args.out, fingerprints, args.cutoff)
    manifest["code"] = code_state()
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    (args.out / "manifest.json").write_text(manifest_text)

    if args.record is not None:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(manifest_text)

    print(manifest_text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
