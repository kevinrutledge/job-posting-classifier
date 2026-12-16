"""Load and hash the retrieval evaluation corpus from committed evals and a read-only SQLite snapshot.

Labeled rows read their frozen text from ``same_posting_postings.jsonl`` while
distractor rows load from the SQLite snapshot, failing fast if any corpus URL
is missing. Ranking and metric computation live in sibling retrieval modules.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from evaluate.report import read_jsonl

__all__ = ["digest", "read_corpus"]

# 16 hex characters (64 bits) match the bundle model_id convention for corpus provenance checks.
DIGEST_HEX_LENGTH = 16


def read_corpus(evals: Path, database: Path) -> list[dict[str, Any]]:
    """Return every corpus posting with its kind, title, and description, raising ``LookupError`` on missing URLs."""
    labeled_by_url = {row["job_url"]: row for row in read_jsonl(evals / "same_posting_postings.jsonl")}
    rows: list[dict[str, Any]] = []

    with closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as connection:
        for entry in read_jsonl(evals / "search_corpus.jsonl"):
            url = entry["job_url"]
            if entry["kind"] == "labeled":
                title = labeled_by_url[url]["title"]
                description = labeled_by_url[url]["description"]
            else:
                found = connection.execute(
                    "select title, description from jobs where job_url = ?",
                    (url,),
                ).fetchone()
                if found is None:
                    raise LookupError(f"{url} is in the corpus and not in {database}")
                title, description = found
            rows.append({**entry, "title": title or "", "description": description or ""})

    return rows


def digest(rows: Sequence[Mapping[str, Any]]) -> str:
    """Return a 16-hex-character SHA-256 prefix over ``(job_url, kind, title, description)`` in order."""
    content = hashlib.sha256()
    for row in rows:
        payload = json.dumps([row["job_url"], row["kind"], row["title"], row["description"]])
        content.update(payload.encode())
    return content.hexdigest()[:DIGEST_HEX_LENGTH]
