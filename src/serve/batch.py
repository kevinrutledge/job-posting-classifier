"""Score one shard of postings, the work of one completion of the backlog's Indexed Job.

Kubernetes sets JOB_COMPLETION_INDEX on each pod of an Indexed Job, and the pod scores shards/shard-<index>.jsonl
under DATA with the same classifier the service runs, writing decisions/decisions-<index>.jsonl. The output is written
to a temporary file and renamed into place, so a pod killed partway leaves no partial file, and an index whose output
exists is skipped, so a retried completion does not score its shard twice.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from serve.model import Classifier

__all__ = ["main", "score_shard"]


def score_shard(classifier: Classifier, data: Path, index: int) -> int:
    """Score shard index under data and return the postings scored, or 0 when its output exists."""
    out = data / "decisions" / f"decisions-{index:03d}.jsonl"
    if out.exists():
        return 0
    postings = [json.loads(line) for line in (data / "shards" / f"shard-{index:03d}.jsonl").read_text().splitlines()]
    model = classifier.version["model"]
    lines = [json.dumps({**asdict(decision), "model": model}) + "\n" for decision in classifier.classify(postings)]
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial")
    partial.write_text("".join(lines))
    os.replace(partial, out)
    return len(lines)


def main() -> int:
    classifier = Classifier(Path(os.environ["BUNDLE"]), int(os.environ["THREADS"]))
    index = int(os.environ["JOB_COMPLETION_INDEX"])
    scored = score_shard(classifier, Path(os.environ["DATA"]), index)
    print(json.dumps({"index": index, "scored": scored}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
