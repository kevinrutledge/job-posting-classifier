"""Read the retrieval corpus the pipeline commits in evals/search_corpus.jsonl, with each posting's text.

The file lists urls and their kind. A labeled posting's text comes from evals/same_posting_postings.jsonl, the text it
was labeled on, and every other posting's from the pipeline's database, opened read only. A url the database no
longer has stops the read, since scoring a smaller corpus would change every result. The digest covers each url, kind,
title, and description in file order, so a report names the exact corpus it ranked.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from evaluate.report import read_jsonl

__all__ = ["read_corpus", "digest"]


def read_corpus(evals: Path, database: Path) -> list[dict]:
    """Return each corpus posting with its kind, its title and description, and the labeled posting it was drawn for."""
    labeled = {row["job_url"]: row for row in read_jsonl(evals / "same_posting_postings.jsonl")}
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    rows = []
    for entry in read_jsonl(evals / "search_corpus.jsonl"):
        url = entry["job_url"]
        if entry["kind"] == "labeled":
            title, description = labeled[url]["title"], labeled[url]["description"]
        else:
            found = connection.execute("select title, description from jobs where job_url = ?", (url,)).fetchone()
            if found is None:
                connection.close()
                raise LookupError(f"{url} is in the corpus and not in {database}")
            title, description = found
        rows.append({**entry, "title": title or "", "description": description or ""})
    connection.close()
    return rows


def digest(rows: list[dict]) -> str:
    content = hashlib.sha256()
    for row in rows:
        content.update(json.dumps([row["job_url"], row["kind"], row["title"], row["description"]]).encode())
    return content.hexdigest()[:16]
