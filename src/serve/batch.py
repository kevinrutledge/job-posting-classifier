"""Score one Indexed Job backlog shard with the serving ONNX classifier.

Reads ``DATA/shards/shard-<index>.jsonl`` and atomically writes
``DATA/decisions/decisions-<index>.jsonl``, skipping already-completed shards so
retried Kubernetes completions are idempotent.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from serve.model import Classifier

__all__ = ["main", "score_shard"]


def load_shard_postings(shard_path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in shard_path.read_text().splitlines()]


def score_shard(classifier: Classifier, data: Path, index: int) -> int:
    """Score shard ``index`` under ``data`` and return postings scored, or ``0`` if already done."""
    output_path = data / "decisions" / f"decisions-{index:03d}.jsonl"
    if output_path.exists():
        return 0

    postings = load_shard_postings(data / "shards" / f"shard-{index:03d}.jsonl")
    model = classifier.version["model"]
    decisions = classifier.classify(postings)
    lines = [json.dumps({**asdict(decision), "model": model}) + "\n" for decision in decisions]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_suffix(".partial")
    partial_path.write_text("".join(lines))
    os.replace(partial_path, output_path)
    return len(lines)


def main() -> int:
    classifier = Classifier(Path(os.environ["BUNDLE"]), int(os.environ["THREADS"]))
    index = int(os.environ["JOB_COMPLETION_INDEX"])
    scored = score_shard(classifier, Path(os.environ["DATA"]), index)
    print(json.dumps({"index": index, "scored": scored}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
