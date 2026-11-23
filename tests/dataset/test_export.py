import hashlib
import json
import sqlite3
from pathlib import Path

from dataset.export import Row, assign_split, export, group_rows, main, read_rows, text_hash

FULL_TIME = "ft-current"
INTERNSHIP = "in-current"
LONG = "Build data pipelines in Python and SQL for the analytics team. " * 3


def make_database(path: Path, rows: list[dict], gold: tuple[str, ...] = ()) -> Path:
    connection = sqlite3.connect(path)
    connection.execute("create table gold_labels (batch_id integer, job_url text)")
    connection.executemany("insert into gold_labels values (1, ?)", [(url,) for url in gold])
    connection.execute(
        "create table jobs (job_url text primary key, title text, company_name text, site text, description text,"
        " dedup_key text, first_seen_at text)"
    )
    connection.execute(
        "create table scores (job_url text primary key, is_entry_level integer, years_experience_required integer,"
        " classify_version text, classified_via text)"
    )
    for row in rows:
        connection.execute(
            "insert into jobs values (?, ?, ?, ?, ?, ?, ?)",
            (row["url"], row.get("title", "Data Engineer"), "Acme", "greenhouse", row.get("description", LONG),
             row.get("key"), row.get("seen", "2026-10-01")),
        )
        connection.execute(
            "insert into scores values (?, ?, ?, ?, ?)",
            (row["url"], row.get("entry", 1), row.get("years"), row.get("version", FULL_TIME),
             row.get("via", "sub-haiku")),
        )
    connection.commit()
    connection.close()
    return path


def make_evals(path: Path, postings: list[dict]) -> Path:
    path.mkdir()
    for name in ("full_time.jsonl", "internship.jsonl", "internship_gate.jsonl", "qualify.jsonl"):
        (path / name).write_text("")
    (path / "full_time.jsonl").write_text("".join(json.dumps(posting) + "\n" for posting in postings))
    return path


def exported(out: Path) -> dict[str, list[dict]]:
    splits = {}
    for name in ("train", "dev", "test", "temporal_test"):
        splits[name] = [json.loads(line) for line in (out / f"{name}.jsonl").read_text().splitlines()]
    return splits


def run(
    tmp_path: Path, rows: list[dict], evals: list[dict] | None = None, cutoff: str = "2026-10-28",
    gold: tuple[str, ...] = (),
):
    database = make_database(tmp_path / "jobs.db", rows, gold)
    evals_dir = make_evals(tmp_path / "evals", evals or [])
    manifest = export(database, evals_dir, tmp_path / "out", (FULL_TIME, INTERNSHIP), cutoff)
    return manifest, exported(tmp_path / "out")


def all_urls(splits: dict[str, list[dict]]) -> set[str]:
    return {row["job_url"] for rows in splits.values() for row in rows}


def test_only_haiku_reads_under_the_current_prompts_are_exported(tmp_path):
    rows = [
        {"url": "a", "description": LONG + "a"},
        {"url": "b", "description": LONG + "b", "version": INTERNSHIP},
        {"url": "old", "description": LONG + "old", "version": "ft-older"},
        {"url": "curated", "description": LONG + "curated", "via": "curated"},
        {"url": "bodyless", "description": "short"},
    ]
    _, splits = run(tmp_path, rows)
    assert all_urls(splits) == {"a", "b"}


def test_the_lane_follows_the_fingerprint(tmp_path):
    rows = [{"url": "a", "description": LONG + "a"}, {"url": "b", "description": LONG + "b", "version": INTERNSHIP}]
    database = make_database(tmp_path / "jobs.db", rows)
    lanes = {row.job_url: row.lane for row in read_rows(database, FULL_TIME, INTERNSHIP)}
    assert lanes == {"a": "full_time", "b": "internship"}


def test_eval_postings_and_their_twins_are_left_out(tmp_path):
    rows = [
        {"url": "eval", "description": LONG + "eval", "key": "acme|de"},
        {"url": "same-key", "description": LONG + "other", "key": "acme|de"},
        {"url": "same-text", "description": "  " + LONG + "eval  "},
        {"url": "kept", "description": LONG + "kept"},
    ]
    manifest, splits = run(tmp_path, rows, evals=[{"job_url": "eval", "description": LONG + "eval"}])
    assert all_urls(splits) == {"kept"}
    assert manifest["eval_twins_dropped"] == 3


def test_gold_postings_and_their_twins_are_left_out(tmp_path):
    """The promotion gates read the owner's gold labels as an evaluation set, so no gold posting or copy may train."""
    rows = [
        {"url": "gold", "description": LONG + "gold", "key": "acme|de"},
        {"url": "same-key", "description": LONG + "other", "key": "acme|de"},
        {"url": "same-text", "description": "  " + LONG + "gold  "},
        {"url": "kept", "description": LONG + "kept"},
    ]
    manifest, splits = run(tmp_path, rows, gold=("gold",))
    assert all_urls(splits) == {"kept"}
    assert manifest["eval_twins_dropped"] == 3


def make_row(url: str, description: str, key: str | None) -> Row:
    return Row(url, "Data Engineer", "Acme", "greenhouse", description, key, "2026-10-01", "full_time", True, None,
               "sub-haiku", text_hash(description))


def test_rows_sharing_a_description_or_a_key_form_one_group():
    rows = [make_row("a", "one", "k1"), make_row("b", "one", "k2"), make_row("c", "two", "k2"),
            make_row("d", "three", None)]
    groups = group_rows(rows)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def test_a_group_lands_in_one_split_placed_by_its_earliest_posting(tmp_path):
    rows = [
        {"url": "early", "description": LONG + "shared", "seen": "2026-10-20"},
        {"url": "late", "description": LONG + "shared", "seen": "2026-11-01"},
        {"url": "new", "description": LONG + "new", "seen": "2026-11-02"},
    ]
    _, splits = run(tmp_path, rows)
    placed = {row["job_url"]: name for name, rows_in in splits.items() for row in rows_in}
    assert placed["early"] == placed["late"]
    assert placed["early"] != "temporal_test"
    assert placed["new"] == "temporal_test"


def test_the_split_of_a_group_is_stable():
    assert assign_split("url-1", "2026-10-01", "2026-10-28") == assign_split("url-1", "2026-10-01", "2026-10-28")


def test_the_manifest_counts_rows_and_positives_per_split(tmp_path):
    rows = [
        {"url": "p", "description": LONG + "p", "seen": "2026-11-01", "entry": 1},
        {"url": "n", "description": LONG + "n", "seen": "2026-11-01", "entry": 0},
    ]
    manifest, _ = run(tmp_path, rows)
    assert manifest["splits"]["temporal_test"] == {"rows": 2, "positive": 1}
    assert manifest["fingerprints"] == {"full_time": FULL_TIME, "internship": INTERNSHIP}


def test_the_manifest_counts_rows_per_lane(tmp_path):
    rows = [
        {"url": "f", "description": LONG + "f", "seen": "2026-11-01"},
        {"url": "i", "description": LONG + "i", "seen": "2026-11-01", "version": INTERNSHIP},
    ]
    manifest, _ = run(tmp_path, rows)
    assert manifest["lanes"]["temporal_test"] == {"full_time": 1, "internship": 1}


def test_a_description_hashes_the_same_with_different_spacing():
    assert text_hash("Python  and\nSQL") == text_hash(" Python and SQL ")



def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_manifest_pins_the_database_and_every_split_file_by_hash(tmp_path):
    """The pipeline's database changes with every read, so a result names the bytes it trained and scored on."""
    rows = [{"url": "a", "description": LONG + "a"}, {"url": "b", "description": LONG + "b", "seen": "2026-11-01"}]
    manifest, _ = run(tmp_path, rows)
    assert manifest["database_sha256"] == sha256(tmp_path / "jobs.db")
    assert manifest["files"] == {name: sha256(tmp_path / "out" / f"{name}.jsonl")
                                 for name in ("train", "dev", "test", "temporal_test")}


def test_main_exports_from_the_named_snapshot_and_records_the_manifest(tmp_path, monkeypatch):
    snapshot = make_database(tmp_path / "snapshot.db", [{"url": "a", "description": LONG + "a"}])
    pipeline = tmp_path / "pipeline"
    pipeline.mkdir()
    make_evals(pipeline / "evals", [])
    monkeypatch.setattr("dataset.export.current_fingerprints", lambda path: (FULL_TIME, INTERNSHIP))
    monkeypatch.setattr("dataset.export.code_state", lambda: {"commit": "abc123", "dirty": False})
    record = tmp_path / "datasets" / "snapshot.json"
    assert main(["--pipeline", str(pipeline), "--db", str(snapshot), "--out", str(tmp_path / "out"),
                 "--cutoff", "2026-10-28", "--record", str(record)]) == 0
    recorded = json.loads(record.read_text())
    assert recorded["database_sha256"] == sha256(snapshot)
    assert recorded["database"] == "snapshot.db"
    assert recorded["code"] == {"commit": "abc123", "dirty": False}
    assert recorded == json.loads((tmp_path / "out" / "manifest.json").read_text())
