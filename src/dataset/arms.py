"""Write the two training sets that pair Haiku's labels with the owner's corrections over the same rows.

The pipeline's correction queue names the postings the owner corrects Haiku's labels on, those where the serving
bundle disagreed with Haiku or deferred. Arm a adds every queued posting to a pinned dataset's train split under
Haiku's label at the draw, and arm b relabels arm a's rows with the owner's latest correction where he gave one and
keeps Haiku's label where he did not, so the two arms differ only in the labels he changed and a retrain on each
measures what the corrections buy. Arm a needs no correction and can train while the owner labels.

A queued posting is read from the database, since some were first seen after the pinned snapshot, and the split
files' SHA-256 pin the rows it gave. One sharing a dedup_key or a description with a row of the pinned train, dev, or
test split is left out of both arms, since it is already trained on or would leak into what measures the arm, and the
queued postings and their copies leave the temporal test, since they now train. The manifest names the pinned dataset, the queue, and the corrections, each by
its SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path

from dataset.export import MIN_DESCRIPTION, Row, code_state, file_sha256, text_hash

__all__ = ["main", "build_arm_a", "build_arm_b", "read_queue", "read_corrections"]

ARMS = ("a", "b")
SPLITS = ("train", "dev", "test", "temporal_test")

QUEUE = """
select q.job_url, q.haiku_in_reach, q.classify_version, j.title, j.company_name, j.site, j.description, j.dedup_key,
       j.first_seen_at, s.years_experience_required, s.classified_via
from correction_queue q join jobs j using (job_url) join scores s using (job_url)
order by q.position
"""

CORRECTIONS = """
select c.job_url, c.in_reach from label_corrections c join correction_queue q using (job_url)
where c.rowid = (select max(rowid) from label_corrections where job_url = c.job_url)
order by q.position
"""


def read_queue(database: Path, fingerprint: str) -> list[Row]:
    """Return each queued posting as a full-time row under Haiku's label at the draw, in labeling order, refusing a
    queue drawn on reads under another prompt than the pinned dataset's, whose labels would answer another question."""
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    records = connection.execute(QUEUE).fetchall()
    connection.close()
    rows = []
    for url, haiku, version, title, company, site, description, key, seen, years, via in records:
        if version != fingerprint:
            raise ValueError(f"{url} was queued on a read under {version}, not the pinned {fingerprint}")
        rows.append(Row(url, title, company, site, description or "", key, seen, "full_time", bool(haiku), years, via,
                        text_hash(description or "")))
    return rows


def read_corrections(database: Path) -> dict[str, bool]:
    """Return the owner's latest in-reach label for each queued posting he corrected."""
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    found = {url: bool(in_reach) for url, in_reach in connection.execute(CORRECTIONS).fetchall()}
    connection.close()
    return found


def read_split(dataset: Path, name: str) -> list[dict]:
    return [json.loads(line) for line in (dataset / f"{name}.jsonl").read_text().splitlines() if line.strip()]


def write_splits(out: Path, written: dict[str, list[dict]]) -> dict[str, dict]:
    """Write each split's rows to out, replacing what was there, and return each split's counts and SHA-256."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name, records in written.items():
        (out / f"{name}.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
    return {name: {"rows": len(records), "positive": sum(int(r["is_entry_level"]) for r in records),
                   "sha256": file_sha256(out / f"{name}.jsonl")} for name, records in written.items()}


def build_arm_a(dataset: Path, database: Path, out: Path) -> dict:
    """Write arm a, the pinned dataset with every queued posting added to train under Haiku's label, and return its
    manifest."""
    pinned = json.loads((dataset / "manifest.json").read_text())
    queued = read_queue(database, pinned["fingerprints"]["full_time"])
    splits = {name: read_split(dataset, name) for name in SPLITS}
    keys = set()
    hashes = set()
    for name in ("train", "dev", "test"):
        for record in splits[name]:
            if record["dedup_key"]:
                keys.add(record["dedup_key"])
            hashes.add(record["text_hash"])

    added = []
    dropped = {"short": 0, "pinned_twin": 0}
    for row in queued:
        if len(row.description) < MIN_DESCRIPTION:
            dropped["short"] += 1
        elif row.dedup_key in keys or row.text_hash in hashes:
            dropped["pinned_twin"] += 1
        else:
            added.append({**asdict(row), "group": None, "queued": True})
    added_keys = {record["dedup_key"] for record in added if record["dedup_key"]}
    added_hashes = {record["text_hash"] for record in added}
    temporal = [record for record in splits["temporal_test"]
                if record["dedup_key"] not in added_keys and record["text_hash"] not in added_hashes]
    written = {"train": splits["train"] + added, "dev": splits["dev"], "test": splits["test"],
               "temporal_test": temporal}
    manifest = {
        "arm": "a",
        "pinned_dataset": dataset.name,
        "pinned_manifest_sha256": file_sha256(dataset / "manifest.json"),
        "database": database.name,
        "fingerprints": pinned["fingerprints"],
        "cutoff": pinned["cutoff"],
        "queued": len(queued),
        "queue_sha256": hashlib.sha256(json.dumps([row.job_url for row in queued]).encode()).hexdigest(),
        "added": len(added),
        "dropped": dropped,
        "temporal_test_removed": len(splits["temporal_test"]) - len(temporal),
        "splits": write_splits(out, written),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def build_arm_b(arm_a: Path, database: Path, out: Path) -> dict:
    """Write arm b, arm a's rows with each queued posting under the owner's latest correction where he gave one, and
    return its manifest. Reading arm a's files rather than the database keeps the rows identical, since a description
    stored later could differ."""
    corrections = read_corrections(database)
    written = {}
    changed = 0
    for name in SPLITS:
        records = read_split(arm_a, name)
        if name == "train":
            relabeled = []
            for record in records:
                if record.get("queued") and record["job_url"] in corrections:
                    label = corrections[record["job_url"]]
                    if label != record["is_entry_level"]:
                        changed += 1
                    record = {**record, "is_entry_level": label}
                relabeled.append(record)
            records = relabeled
        written[name] = records
    arm_a_manifest = json.loads((arm_a / "manifest.json").read_text())
    manifest = {
        "arm": "b",
        "arm_a_manifest_sha256": file_sha256(arm_a / "manifest.json"),
        "pinned_dataset": arm_a_manifest["pinned_dataset"],
        "database": database.name,
        "fingerprints": arm_a_manifest["fingerprints"],
        "cutoff": arm_a_manifest["cutoff"],
        "corrections": len(corrections),
        "corrections_sha256": hashlib.sha256(json.dumps(sorted(corrections.items())).encode()).hexdigest(),
        "labels_changed": changed,
        "splits": write_splits(out, written),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", required=True, choices=ARMS, help="a on Haiku's labels, b on the owner's corrections")
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets/jobs-2026-11-24"),
                        help="with a, the pinned dataset the queued postings are added to")
    parser.add_argument("--arm-a", type=Path, default=Path("data/datasets/arm-a"),
                        help="with b, arm a's directory, whose rows b relabels")
    parser.add_argument("--db", type=Path, default=Path("../job-search-automation/data/jobs.db"))
    parser.add_argument("--out", type=Path, help="the arm's directory, data/datasets/arm-<arm> by default")
    args = parser.parse_args(argv)
    out = args.out or Path(f"data/datasets/arm-{args.arm}")
    if args.arm == "a":
        manifest = build_arm_a(args.dataset, args.db, out)
    else:
        manifest = build_arm_b(args.arm_a, args.db, out)
    manifest["code"] = code_state()
    text = json.dumps(manifest, indent=2) + "\n"
    (out / "manifest.json").write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
