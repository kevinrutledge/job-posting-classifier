"""Build paired arm-a (Haiku labels) and arm-b (owner corrections) datasets over identical rows.

Arm ``a`` appends queued full-time postings to a pinned dataset's ``train``
split under Haiku's draw-time labels while dropping twins of pinned
``train``/``dev``/``test`` rows and removing queued copies from
``temporal_test``. Arm ``b`` reads arm ``a``'s JSONL files and swaps only the
labels where the owner recorded a correction, keeping every row text identical.
Leaves out initial dataset export and model training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dataset.export import MIN_DESCRIPTION, Row, code_state, file_sha256, text_hash

__all__ = ["build_arm_a", "build_arm_b", "main", "read_corrections", "read_queue"]

ARMS = ("a", "b")
SPLITS = ("train", "dev", "test", "temporal_test")
PINNED_EXCLUSION_SPLITS = ("train", "dev", "test")

QUEUE_QUERY = """
select q.job_url, q.haiku_in_reach, q.classify_version, j.title, j.company_name, j.site, j.description, j.dedup_key,
       j.first_seen_at, s.years_experience_required, s.classified_via
from correction_queue q join jobs j using (job_url) join scores s using (job_url)
order by q.position
"""

CORRECTIONS_QUERY = """
select c.job_url, c.in_reach from label_corrections c join correction_queue q using (job_url)
where c.rowid = (select max(rowid) from label_corrections where job_url = c.job_url)
order by q.position
"""


def open_readonly(database: Path) -> sqlite3.Connection:
    """Open ``database`` in SQLite read-only URI mode."""
    return sqlite3.connect(f"file:{database}?mode=ro", uri=True)


def read_queue(database: Path, fingerprint: str) -> list[Row]:
    """Return queued postings as full-time rows in queue order.

    Raises ``ValueError`` if any queued row was classified under a prompt
    fingerprint other than ``fingerprint``.
    """
    with closing(open_readonly(database)) as connection:
        records = connection.execute(QUEUE_QUERY).fetchall()

    rows: list[Row] = []
    for (
        job_url,
        haiku_in_reach,
        classify_version,
        title,
        company_name,
        site,
        description,
        dedup_key,
        first_seen_at,
        years_floor,
        classified_via,
    ) in records:
        if classify_version != fingerprint:
            raise ValueError(f"{job_url} was queued on a read under {classify_version}, not the pinned {fingerprint}")

        body = description or ""
        rows.append(
            Row(
                job_url=job_url,
                title=title,
                company_name=company_name,
                site=site,
                description=body,
                dedup_key=dedup_key,
                first_seen_at=first_seen_at,
                lane="full_time",
                is_entry_level=bool(haiku_in_reach),
                years_floor=years_floor,
                classified_via=classified_via,
                text_hash=text_hash(body),
            )
        )
    return rows


def read_corrections(database: Path) -> dict[str, bool]:
    """Return the owner's latest ``in_reach`` label keyed by ``job_url`` for corrected queue rows."""
    with closing(open_readonly(database)) as connection:
        records = connection.execute(CORRECTIONS_QUERY).fetchall()
    return {job_url: bool(in_reach) for job_url, in_reach in records}


def read_split(dataset: Path, split_name: str) -> list[dict[str, Any]]:
    """Load non-empty JSONL records from ``dataset / f'{split_name}.jsonl'``."""
    lines = (dataset / f"{split_name}.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def write_splits(out: Path, splits_by_name: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Replace ``out`` with JSONL split files and return per-split row counts, positives, and SHA-256."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    summary: dict[str, dict[str, Any]] = {}
    for split_name, records in splits_by_name.items():
        split_path = out / f"{split_name}.jsonl"
        serialized_lines = [json.dumps(record) + "\n" for record in records]
        split_path.write_text("".join(serialized_lines))

        positive_count = sum(int(record["is_entry_level"]) for record in records)
        summary[split_name] = {
            "rows": len(records),
            "positive": positive_count,
            "sha256": file_sha256(split_path),
        }
    return summary


def pinned_identities(splits: dict[str, list[dict[str, Any]]]) -> tuple[set[str], set[str]]:
    """Collect all ``dedup_key`` values and description hashes present in pinned ``train``/``dev``/``test``."""
    keys: set[str] = set()
    hashes: set[str] = set()
    for split_name in PINNED_EXCLUSION_SPLITS:
        for record in splits[split_name]:
            if record["dedup_key"]:
                keys.add(record["dedup_key"])
            hashes.add(record["text_hash"])
    return keys, hashes


def relabel_train_records(
    records: list[dict[str, Any]],
    corrections: dict[str, bool],
) -> tuple[list[dict[str, Any]], int]:
    """Apply owner corrections onto queued ``train`` records and return ``(relabeled_records, labels_changed)``."""
    relabeled: list[dict[str, Any]] = []
    labels_changed = 0

    for record in records:
        job_url = record["job_url"]
        if not record.get("queued") or job_url not in corrections:
            relabeled.append(record)
            continue

        corrected_label = corrections[job_url]
        if corrected_label != record["is_entry_level"]:
            labels_changed += 1
        relabeled.append({**record, "is_entry_level": corrected_label})

    return relabeled, labels_changed


def build_arm_a(dataset: Path, database: Path, out: Path) -> dict[str, Any]:
    """Write arm ``a`` by adding eligible queued rows under Haiku labels to ``train`` and return its manifest."""
    pinned_manifest = json.loads((dataset / "manifest.json").read_text())
    queued_rows = read_queue(database, pinned_manifest["fingerprints"]["full_time"])
    splits = {split_name: read_split(dataset, split_name) for split_name in SPLITS}
    pinned_keys, pinned_hashes = pinned_identities(splits)

    added_records: list[dict[str, Any]] = []
    dropped_counts = {"short": 0, "pinned_twin": 0}
    for row in queued_rows:
        if len(row.description) < MIN_DESCRIPTION:
            dropped_counts["short"] += 1
            continue
        if row.dedup_key in pinned_keys or row.text_hash in pinned_hashes:
            dropped_counts["pinned_twin"] += 1
            continue
        added_records.append({**asdict(row), "group": None, "queued": True})

    # Remove queued postings and their copies from temporal_test because they now belong to train.
    added_keys = {record["dedup_key"] for record in added_records if record["dedup_key"]}
    added_hashes = {record["text_hash"] for record in added_records}
    temporal_records: list[dict[str, Any]] = []
    for record in splits["temporal_test"]:
        if record["dedup_key"] in added_keys or record["text_hash"] in added_hashes:
            continue
        temporal_records.append(record)

    written_splits = {
        "train": splits["train"] + added_records,
        "dev": splits["dev"],
        "test": splits["test"],
        "temporal_test": temporal_records,
    }
    queue_urls_bytes = json.dumps([row.job_url for row in queued_rows]).encode()
    manifest: dict[str, Any] = {
        "arm": "a",
        "pinned_dataset": dataset.name,
        "pinned_manifest_sha256": file_sha256(dataset / "manifest.json"),
        "database": database.name,
        "fingerprints": pinned_manifest["fingerprints"],
        "cutoff": pinned_manifest["cutoff"],
        "queued": len(queued_rows),
        "queue_sha256": hashlib.sha256(queue_urls_bytes).hexdigest(),
        "added": len(added_records),
        "dropped": dropped_counts,
        "temporal_test_removed": len(splits["temporal_test"]) - len(temporal_records),
        "splits": write_splits(out, written_splits),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def build_arm_b(arm_a: Path, database: Path, out: Path) -> dict[str, Any]:
    """Write arm ``b`` by applying owner corrections onto arm ``a``'s exact split rows and return its manifest.

    Reads rows from ``arm_a`` rather than the database so later description
    edits in SQLite cannot introduce text differences between arms.
    """
    corrections = read_corrections(database)
    written_splits: dict[str, list[dict[str, Any]]] = {}
    labels_changed = 0

    for split_name in SPLITS:
        records = read_split(arm_a, split_name)
        if split_name == "train":
            records, labels_changed = relabel_train_records(records, corrections)
        written_splits[split_name] = records

    arm_a_manifest = json.loads((arm_a / "manifest.json").read_text())
    corrections_bytes = json.dumps(sorted(corrections.items())).encode()
    manifest: dict[str, Any] = {
        "arm": "b",
        "arm_a_manifest_sha256": file_sha256(arm_a / "manifest.json"),
        "pinned_dataset": arm_a_manifest["pinned_dataset"],
        "database": database.name,
        "fingerprints": arm_a_manifest["fingerprints"],
        "cutoff": arm_a_manifest["cutoff"],
        "corrections": len(corrections),
        "corrections_sha256": hashlib.sha256(corrections_bytes).hexdigest(),
        "labels_changed": labels_changed,
        "splits": write_splits(out, written_splits),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building arm ``a`` or arm ``b`` and printing its manifest."""
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("--arm", required=True, choices=ARMS, help="a on Haiku's labels, b on the owner's corrections")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/datasets/jobs-2026-11-24"),
        help="with a, the pinned dataset the queued postings are added to",
    )
    parser.add_argument(
        "--arm-a",
        type=Path,
        default=Path("data/datasets/arm-a"),
        help="with b, arm a's directory, whose rows b relabels",
    )
    parser.add_argument("--db", type=Path, default=Path("../job-search-automation/data/jobs.db"))
    parser.add_argument("--out", type=Path, help="the arm's directory, data/datasets/arm-<arm> by default")
    args = parser.parse_args(argv)

    if args.out is not None:
        out_dir = args.out
    else:
        out_dir = Path(f"data/datasets/arm-{args.arm}")

    if args.arm == "a":
        manifest = build_arm_a(args.dataset, args.db, out_dir)
    else:
        manifest = build_arm_b(args.arm_a, args.db, out_dir)

    manifest["code"] = code_state()
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    (out_dir / "manifest.json").write_text(manifest_text)
    print(manifest_text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
