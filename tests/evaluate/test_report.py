import json
from pathlib import Path

from evaluate.report import format_table, report
from evaluate.title_rule import predict_rows


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def make_sets(tmp_path: Path) -> tuple[Path, Path]:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for split in ("train", "dev", "test", "temporal_test"):
        write_jsonl(dataset / f"{split}.jsonl", [
            {"title": "Senior Data Engineer", "job_url": "u", "description": "d", "lane": "full_time", "is_entry_level": False},
            {"title": "Data Engineer", "job_url": "u", "description": "d", "lane": "full_time", "is_entry_level": False},
            {"title": "Data Analyst", "job_url": "u", "description": "d", "lane": "full_time", "is_entry_level": True},
            {"title": "Software Engineer Intern", "job_url": "u", "description": "d", "lane": "internship", "is_entry_level": True},
        ])
    evals = tmp_path / "evals"
    evals.mkdir()
    write_jsonl(evals / "full_time.jsonl", [{"title": "Data Engineer", "job_url": "u", "description": "d", "in_reach": True}])
    write_jsonl(evals / "internship.jsonl",
                [{"title": "Research Scientist Intern", "job_url": "u", "description": "d", "in_reach": False}])
    write_jsonl(evals / "internship_gate.jsonl", [{"title": "Data Intern", "job_url": "u", "description": "d", "in_reach": True}])
    return dataset, evals


def test_the_report_scores_each_split_lane_the_hard_rows_and_the_hand_sets(tmp_path):
    dataset, evals = make_sets(tmp_path)
    results = report(dataset, evals, predict_rows)
    assert results["test/full_time"]["rows"] == 3
    assert results["test/full_time"]["true_positives"] == 1
    assert results["test/full_time_hard"]["rows"] == 2
    assert results["test/internship"]["recall"] == 1.0
    assert results["hand/full_time"]["recall"] == 1.0
    assert results["hand/internship"]["accuracy"] == 1.0
    assert results["hand/internship_gate"]["rows"] == 1
    assert "roc_auc" not in results["test/full_time"]


def test_a_model_with_scores_reports_the_ranking_metrics(tmp_path):
    dataset, evals = make_sets(tmp_path)

    def scores(rows):
        return [float(row["title"] == "Data Analyst") for row in rows]

    results = report(dataset, evals, predict_rows, scores)
    assert results["test/full_time"]["roc_auc"] == 1.0
    assert results["test/internship"]["roc_auc"] is None
    assert "roc" in format_table(results).splitlines()[0]


def test_a_slow_model_scores_only_the_sets_it_names(tmp_path):
    dataset, evals = make_sets(tmp_path)
    results = report(dataset, evals, predict_rows, splits=("dev",), hand_sets=())
    assert set(results) == {"dev/full_time", "dev/internship", "dev/full_time_hard"}
