import json
import sqlite3

import pytest

from retrieval.corpus import digest, read_corpus


def write(evals, database, corpus, stored):
    evals.mkdir()
    (evals / "same_posting_postings.jsonl").write_text(
        json.dumps({"job_url": "u0", "title": "Data Engineer", "description": "labeled text"}) + "\n")
    (evals / "search_corpus.jsonl").write_text("".join(json.dumps(row) + "\n" for row in corpus))
    connection = sqlite3.connect(database)
    connection.execute("create table jobs (job_url text primary key, title text, description text)")
    connection.executemany("insert into jobs values (?, ?, ?)", stored)
    connection.commit()
    connection.close()


def test_a_labeled_posting_reads_its_labeled_text_and_a_distractor_its_stored_text(tmp_path):
    corpus = [{"job_url": "u0", "kind": "labeled"}, {"job_url": "u1", "kind": "same_company", "source": "u0"}]
    write(tmp_path / "evals", tmp_path / "jobs.db", corpus,
          [("u0", "Data Engineer", "text refetched later"), ("u1", "Designer", "design")])
    rows = read_corpus(tmp_path / "evals", tmp_path / "jobs.db")
    assert rows == [
        {"job_url": "u0", "kind": "labeled", "title": "Data Engineer", "description": "labeled text"},
        {"job_url": "u1", "kind": "same_company", "source": "u0", "title": "Designer", "description": "design"},
    ]


def test_a_url_the_database_no_longer_has_stops_the_read(tmp_path):
    write(tmp_path / "evals", tmp_path / "jobs.db", [{"job_url": "gone", "kind": "random"}], [])
    with pytest.raises(LookupError, match="gone"):
        read_corpus(tmp_path / "evals", tmp_path / "jobs.db")


def test_the_digest_changes_with_any_text():
    row = {"job_url": "u", "kind": "random", "title": "T", "description": "d"}
    assert digest([row]) != digest([{**row, "description": "e"}])
