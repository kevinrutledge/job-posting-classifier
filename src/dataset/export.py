"""Export the pipeline's Haiku labels as frozen train, dev, test, and temporal-test splits.

The pipeline's database is opened read only. A row is exported when Haiku read it under the pipeline's current
full-time or internship prompt, since a row under an older prompt carries the misses that prompt was changed to fix,
and a curated row was stamped from its title rather than read from its text. Every posting in the hand-labeled sets is
left out, along with every row sharing its dedup_key or its description, so the hand labels stay a clean final test,
and so is every posting in the pipeline's gold sample, the owner's labels the promotion gates read.
Rows that share a description or a dedup_key form one group, and a group lands in one split, so a repost never sits on
both sides of a split.

The pipeline's database changes with every read, so the manifest pins what an export came from and what it wrote: the
database file's SHA-256, each split file's SHA-256, and the commit of this repo's code. Exporting from a frozen
snapshot under the pipeline's data/snapshots/ with --db, and committing the manifest with --record, makes any result
trained or scored on the splits reproducible from a committed file.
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
from dataclasses import asdict, dataclass
from pathlib import Path

__all__ = ["main", "export", "Row", "current_fingerprints", "text_hash", "group_rows", "assign_split", "file_sha256",
           "code_state"]

READ_VIA = ("sub-haiku", "api-haiku")
MIN_DESCRIPTION = 50
EVAL_FILES = ("full_time.jsonl", "internship.jsonl", "internship_gate.jsonl", "qualify.jsonl")
SPLITS = (("train", 85), ("dev", 5), ("test", 10))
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


def current_fingerprints(pipeline: Path) -> tuple[str, str]:
    """Ask the pipeline's own code for its current full-time and internship prompt fingerprints."""
    env = {**os.environ, "PYTHONPATH": str(pipeline / "src")}
    result = subprocess.run(
        [str(pipeline / ".venv" / "bin" / "python"), "-c", FINGERPRINT_CODE],
        capture_output=True, text=True, check=True, env=env,
    )
    full_time, internship = result.stdout.split()
    return full_time, internship


def text_hash(description: str) -> str:
    """Hash a description with its whitespace collapsed, so a repost differing only in spacing hashes the same."""
    return hashlib.sha256(" ".join(description.split()).encode()).hexdigest()


def read_rows(database: Path, full_time: str, internship: str) -> list[Row]:
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    records = connection.execute(QUERY, (full_time, internship, *READ_VIA, MIN_DESCRIPTION)).fetchall()
    connection.close()
    rows = []
    for url, title, company, site, description, dedup_key, first_seen, entry, years, version, via in records:
        if version == full_time:
            lane = "full_time"
        else:
            lane = "internship"
        rows.append(Row(url, title, company, site, description, dedup_key, first_seen, lane, bool(entry), years, via,
                        text_hash(description)))
    return rows


def read_eval_postings(evals: Path) -> list[dict]:
    postings = []
    for name in EVAL_FILES:
        path = evals / name
        for line in path.read_text().splitlines():
            if line.strip():
                postings.append(json.loads(line))
    return postings


def read_gold_postings(database: Path) -> list[dict]:
    """Return every posting the pipeline's gold sample drew, labeled or not, with its stored description."""
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    rows = connection.execute(
        "select distinct j.job_url, j.description from gold_labels g join jobs j on j.job_url = g.job_url"
    ).fetchall()
    connection.close()
    return [{"job_url": url, "description": description} for url, description in rows]


def eval_exclusions(postings: Iterable[dict], database: Path) -> tuple[set[str], set[str], set[str]]:
    """Return the eval postings' urls, their stored dedup_keys, and their description hashes."""
    urls = {posting["job_url"] for posting in postings}
    hashes = {text_hash(posting["description"]) for posting in postings if posting.get("description")}
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    keys = set()
    for url in urls:
        found = connection.execute("select dedup_key from jobs where job_url = ?", (url,)).fetchone()
        if found and found[0]:
            keys.add(found[0])
    connection.close()
    return urls, keys, hashes


def is_eval_twin(row: Row, urls: set[str], keys: set[str], hashes: set[str]) -> bool:
    return row.job_url in urls or row.dedup_key in keys or row.text_hash in hashes


def group_rows(rows: Sequence[Row]) -> list[int]:
    """Return a group id per row, joining rows that share a description hash or a dedup_key."""
    parent = list(range(len(rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_by_value: dict[str, int] = {}
    for i, row in enumerate(rows):
        for value in (f"text:{row.text_hash}", f"key:{row.dedup_key}" if row.dedup_key else None):
            if value is None:
                continue
            if value in first_by_value:
                parent[find(i)] = find(first_by_value[value])
            else:
                first_by_value[value] = i
    return [find(i) for i in range(len(rows))]


def assign_split(group_url: str, group_first_seen: str, cutoff: str) -> str:
    """Place a group by its earliest posting: on or after the cutoff is temporal_test, else a stable hash bucket."""
    if group_first_seen >= cutoff:
        return "temporal_test"
    bucket = int(hashlib.sha256(group_url.encode()).hexdigest(), 16) % 100
    upper = 0
    for name, share in SPLITS:
        upper += share
        if bucket < upper:
            return name
    raise AssertionError("the split shares sum to 100")


def file_sha256(path: Path) -> str:
    """Return a file's SHA-256, read in chunks since a database snapshot runs to gigabytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_state() -> dict:
    """Return this repo's commit and whether its tree has uncommitted changes, which the commit would not pin."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
    return {"commit": commit, "dirty": bool(status.strip())}


def export(database: Path, evals: Path, out: Path, fingerprints: tuple[str, str], cutoff: str) -> dict:
    """Write one JSONL file per split and a manifest, and return the manifest."""
    full_time, internship = fingerprints
    rows = read_rows(database, full_time, internship)
    urls, keys, hashes = eval_exclusions(read_eval_postings(evals) + read_gold_postings(database), database)
    kept = [row for row in rows if not is_eval_twin(row, urls, keys, hashes)]
    groups = group_rows(kept)

    earliest: dict[int, Row] = {}
    for row, group in zip(kept, groups, strict=True):
        if group not in earliest or row.first_seen_at < earliest[group].first_seen_at:
            earliest[group] = row
    split_of = {group: assign_split(row.job_url, row.first_seen_at, cutoff) for group, row in earliest.items()}

    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    lanes: dict[str, dict[str, int]] = {}
    handles = {}
    for name in ("train", "dev", "test", "temporal_test"):
        handles[name] = (out / f"{name}.jsonl").open("w")
        counts[name] = {"rows": 0, "positive": 0}
        lanes[name] = {"full_time": 0, "internship": 0}
    for row, group in zip(kept, groups, strict=True):
        name = split_of[group]
        handles[name].write(json.dumps({**asdict(row), "group": group}) + "\n")
        counts[name]["rows"] += 1
        counts[name]["positive"] += int(row.is_entry_level)
        lanes[name][row.lane] += 1
    for handle in handles.values():
        handle.close()

    manifest = {
        "database": database.name,
        "database_sha256": file_sha256(database),
        "fingerprints": {"full_time": full_time, "internship": internship},
        "cutoff": cutoff,
        "read": len(rows),
        "eval_twins_dropped": len(rows) - len(kept),
        "groups": len(earliest),
        "splits": counts,
        "lanes": lanes,
        "files": {name: file_sha256(out / f"{name}.jsonl") for name in ("train", "dev", "test", "temporal_test")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pipeline", type=Path, default=Path("../job-search-automation"))
    parser.add_argument("--out", type=Path, default=Path("data/dataset"))
    parser.add_argument("--cutoff", required=True, help="first_seen_at on or after this date is the temporal test")
    parser.add_argument("--db", type=Path, help="the database to read, a snapshot under data/snapshots for a pinned "
                        "export, the pipeline's live database by default")
    parser.add_argument("--record", type=Path, help="also write the manifest here, a tracked file results can name")
    args = parser.parse_args(argv)
    pipeline = args.pipeline.resolve()
    database = args.db if args.db is not None else pipeline / "data" / "jobs.db"
    manifest = export(database, pipeline / "evals", args.out, current_fingerprints(pipeline), args.cutoff)
    manifest["code"] = code_state()
    text = json.dumps(manifest, indent=2) + "\n"
    (args.out / "manifest.json").write_text(text)
    if args.record is not None:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
