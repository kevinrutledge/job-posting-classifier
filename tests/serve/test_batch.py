import json

from serve.batch import score_shard
from serve.model import Classifier


def write_shard(data, index, urls):
    shards = data / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"job_url": url, "title": "Data Engineer", "description": "python and sql",
                         "lane": "full_time"}) + "\n" for url in urls]
    (shards / f"shard-{index:03d}.jsonl").write_text("".join(lines))


def test_a_shard_is_scored_into_its_decisions_file(bundle, tmp_path):
    write_shard(tmp_path, 3, ["a", "b"])
    assert score_shard(Classifier(bundle, threads=1), tmp_path, 3) == 2
    records = [json.loads(line) for line in (tmp_path / "decisions" / "decisions-003.jsonl").read_text().splitlines()]
    assert [record["job_url"] for record in records] == ["a", "b"]
    assert {record["model"] for record in records} == {"m1"}
    assert not list((tmp_path / "decisions").glob("*.partial"))


def test_a_shard_with_output_is_skipped(bundle, tmp_path):
    write_shard(tmp_path, 0, ["a"])
    (tmp_path / "decisions").mkdir()
    (tmp_path / "decisions" / "decisions-000.jsonl").write_text("done\n")
    assert score_shard(Classifier(bundle, threads=1), tmp_path, 0) == 0
    assert (tmp_path / "decisions" / "decisions-000.jsonl").read_text() == "done\n"
