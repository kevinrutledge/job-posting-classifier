import json
import sqlite3

import pytest

from dataset.backlog import summarize, wilson_interval, write_shards


def make_database(path, urls):
    connection = sqlite3.connect(path)
    connection.execute("create table jobs (job_url text primary key, title text, description text)")
    connection.executemany("insert into jobs values (?, ?, ?)", [(url, "Engineer", "Python " * 20) for url in urls])
    connection.commit()
    connection.close()
    return path


def test_the_sample_is_seeded_and_split_across_the_shards(tmp_path):
    urls = [f"u{i}" for i in range(20)]
    database = make_database(tmp_path / "jobs.db", urls)
    manifest = write_shards(database, urls, sample=10, shards=3, seed=0, out=tmp_path / "a")
    write_shards(database, list(reversed(urls)), sample=10, shards=3, seed=0, out=tmp_path / "b")
    assert manifest == {"pending": 20, "sample": 10, "shards": 3, "seed": 0}
    first = [(tmp_path / "a" / "shards" / f"shard-{i:03d}.jsonl").read_text() for i in range(3)]
    second = [(tmp_path / "b" / "shards" / f"shard-{i:03d}.jsonl").read_text() for i in range(3)]
    assert first == second
    sampled = [json.loads(line)["job_url"] for text in first for line in text.splitlines()]
    assert len(sampled) == len(set(sampled)) == 10


def test_the_summary_projects_the_answered_share_onto_the_backlog(tmp_path):
    out = tmp_path / "backlog"
    (out / "decisions").mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps({"pending": 1000, "sample": 4, "shards": 2, "seed": 0}))
    records = [("a", "in_reach"), ("b", "out_of_reach"), ("c", "defer"), ("d", "in_reach")]
    for index, chunk in enumerate((records[:2], records[2:])):
        lines = [json.dumps({"job_url": u, "decision": d, "probability": 0.5, "model": "m1"}) + "\n" for u, d in chunk]
        (out / "decisions" / f"decisions-{index:03d}.jsonl").write_text("".join(lines))
    summary = summarize(out)
    assert summary["coverage"] == 0.75
    assert summary["projected_reads_answered"] == 750
    assert summary["shards_done"] == 2
    assert summary["models"] == ["m1"]


def test_the_wilson_interval_brackets_the_share():
    low, high = wilson_interval(780, 1000)
    assert low < 0.78 < high
    assert high - low == pytest.approx(0.051, abs=0.002)
