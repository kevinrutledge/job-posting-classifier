import json
import sqlite3
from pathlib import Path

import pytest

from dataset.arms import build_arm_a, build_arm_b, main
from dataset.export import text_hash

FINGERPRINT = "ft-current"
LONG = "Build data pipelines in Python and SQL for the analytics team. " * 3


def make_database(path: Path, queued: list[dict], corrections: list[tuple[str, int]] = ()) -> Path:
    connection = sqlite3.connect(path)
    connection.execute("create table jobs (job_url text primary key, title text, company_name text, site text, "
                       "description text, dedup_key text, first_seen_at text)")
    connection.execute("create table scores (job_url text primary key, is_entry_level integer, "
                       "years_experience_required integer, classify_version text, classified_via text)")
    connection.execute("create table correction_queue (position integer primary key, job_url text, "
                       "haiku_in_reach integer, classify_version text)")
    connection.execute("create table label_corrections (job_url text, in_reach integer)")
    for position, row in enumerate(queued, start=1):
        connection.execute("insert into jobs values (?, 'Data Engineer', 'Acme', 'greenhouse', ?, ?, '2026-11-10')",
                           (row["url"], row.get("description", f"{LONG} {row['url']}"), row.get("key")))
        connection.execute("insert into scores values (?, ?, 2, ?, 'sub-haiku')",
                           (row["url"], row["haiku"], row.get("version", FINGERPRINT)))
        connection.execute("insert into correction_queue values (?, ?, ?, ?)",
                           (position, row["url"], row["haiku"], row.get("version", FINGERPRINT)))
    connection.executemany("insert into label_corrections values (?, ?)", corrections)
    connection.commit()
    connection.close()
    return path


def record(url: str, label: bool, key: str | None = None, description: str | None = None) -> dict:
    text = description or f"{LONG} {url}"
    return {"job_url": url, "title": "Data Engineer", "description": text, "lane": "full_time",
            "is_entry_level": label, "dedup_key": key, "text_hash": text_hash(text)}


def make_dataset(path: Path, temporal: list[dict] = (), train: list[dict] = (), test: list[dict] = ()) -> Path:
    path.mkdir()
    splits = {"train": [record("t1", True), *train], "dev": [record("d1", False)], "test": [record("s1", True), *test],
              "temporal_test": [record("late", False), *temporal]}
    for name, records in splits.items():
        (path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (path / "manifest.json").write_text(json.dumps({"fingerprints": {"full_time": FINGERPRINT}, "cutoff": "2026-11-03"}))
    return path


def split(out: Path, name: str) -> list[dict]:
    return [json.loads(line) for line in (out / f"{name}.jsonl").read_text().splitlines()]


def test_arm_a_adds_every_queued_posting_under_haikus_label(tmp_path):
    database = make_database(tmp_path / "jobs.db", [{"url": "q1", "haiku": 1}, {"url": "q2", "haiku": 0}],
                             [("q1", 0)])
    manifest = build_arm_a(make_dataset(tmp_path / "pinned"), database, tmp_path / "arm-a")
    train = split(tmp_path / "arm-a", "train")
    assert [(r["job_url"], r["is_entry_level"]) for r in train] == [("t1", True), ("q1", True), ("q2", False)]
    assert (manifest["queued"], manifest["added"]) == (2, 2)


def test_arm_b_takes_the_owners_latest_correction_and_haikus_label_elsewhere(tmp_path):
    database = make_database(tmp_path / "jobs.db", [{"url": "q1", "haiku": 1}, {"url": "q2", "haiku": 0}],
                             [("q1", 1), ("q1", 0)])
    build_arm_a(make_dataset(tmp_path / "pinned"), database, tmp_path / "arm-a")
    manifest = build_arm_b(tmp_path / "arm-a", database, tmp_path / "arm-b")
    train = split(tmp_path / "arm-b", "train")
    assert [(r["job_url"], r["is_entry_level"]) for r in train] == [("t1", True), ("q1", False), ("q2", False)]
    assert (manifest["corrections"], manifest["labels_changed"]) == (1, 1)


def test_both_arms_hold_the_same_rows(tmp_path):
    database = make_database(tmp_path / "jobs.db", [{"url": "q1", "haiku": 1}], [("q1", 0)])
    pinned = make_dataset(tmp_path / "pinned")
    build_arm_a(pinned, database, tmp_path / "arm-a")
    build_arm_b(tmp_path / "arm-a", database, tmp_path / "arm-b")
    for name in ("train", "dev", "test", "temporal_test"):
        assert [r["job_url"] for r in split(tmp_path / "arm-a", name)] == [r["job_url"] for r in split(tmp_path / "arm-b", name)]


def test_a_copy_of_a_pinned_train_or_test_row_is_left_out_of_both_arms(tmp_path):
    """A copy of a test row in training would leak its label into what measures the arm."""
    database = make_database(tmp_path / "jobs.db", [
        {"url": "copy-of-test", "haiku": 1, "key": "acme|engineer|sf"},
        {"url": "copy-of-train", "haiku": 1, "description": "Same text as a train row, long enough to be exported by the pinned export."},
        {"url": "short", "haiku": 1, "description": "Too short."},
        {"url": "kept", "haiku": 0},
    ])
    pinned = make_dataset(tmp_path / "pinned", test=[record("s2", True, key="acme|engineer|sf")],
                          train=[record("t2", True, description="Same  text as a train row, long enough to be exported by the pinned  export.")])
    manifest = build_arm_a(pinned, database, tmp_path / "arm-a")
    assert [r["job_url"] for r in split(tmp_path / "arm-a", "train") if r.get("queued")] == ["kept"]
    assert manifest["dropped"] == {"short": 1, "pinned_twin": 2}


def test_queued_postings_and_their_copies_leave_the_temporal_test(tmp_path):
    database = make_database(tmp_path / "jobs.db", [{"url": "q1", "haiku": 1, "key": "beta|engineer|sf"}])
    pinned = make_dataset(tmp_path / "pinned", temporal=[record("q1", True), record("repost", True, key="beta|engineer|sf")])
    manifest = build_arm_a(pinned, database, tmp_path / "arm-a")
    assert [r["job_url"] for r in split(tmp_path / "arm-a", "temporal_test")] == ["late"]
    assert manifest["temporal_test_removed"] == 2


def test_a_queue_read_under_another_prompt_is_refused(tmp_path):
    database = make_database(tmp_path / "jobs.db", [{"url": "q1", "haiku": 1, "version": "ft-old"}])
    with pytest.raises(ValueError, match="ft-old"):
        build_arm_a(make_dataset(tmp_path / "pinned"), database, tmp_path / "arm-a")


def test_arm_b_keeps_arm_as_text_when_a_stored_description_changes_later(tmp_path):
    """A rewritten description would make the arms differ in more than the labels."""
    database = make_database(tmp_path / "jobs.db", [{"url": "q1", "haiku": 1}], [("q1", 0)])
    build_arm_a(make_dataset(tmp_path / "pinned"), database, tmp_path / "arm-a")
    connection = sqlite3.connect(database)
    connection.execute("update jobs set description = 'rewritten' where job_url = 'q1'")
    connection.commit()
    connection.close()
    build_arm_b(tmp_path / "arm-a", database, tmp_path / "arm-b")
    assert split(tmp_path / "arm-b", "train")[-1]["description"] == split(tmp_path / "arm-a", "train")[-1]["description"]


def test_main_writes_the_arm_with_its_manifest(tmp_path, capsys):
    database = make_database(tmp_path / "jobs.db", [{"url": "q1", "haiku": 1}])
    pinned = make_dataset(tmp_path / "pinned")
    assert main(["--arm", "a", "--dataset", str(pinned), "--db", str(database), "--out", str(tmp_path / "arm-a")]) == 0
    assert main(["--arm", "b", "--arm-a", str(tmp_path / "arm-a"), "--db", str(database),
                 "--out", str(tmp_path / "arm-b")]) == 0
    manifest = json.loads((tmp_path / "arm-b" / "manifest.json").read_text())
    assert manifest["arm"] == "b" and "code" in manifest
