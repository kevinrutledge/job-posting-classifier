"""Evaluate the title-rule baseline across all dataset splits and hand-labeled sets.

Wraps ``baselines.title_rule.predict`` for ``evaluate.report`` and writes the
JSON report and formatted table. Leaves out the title-matching patterns
themselves (defined in ``baselines.title_rule``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from baselines.title_rule import predict
from evaluate.report import Row, format_table, report

__all__ = ["main", "predict_rows"]


def predict_rows(rows: list[Row]) -> list[bool]:
    """Apply ``baselines.title_rule.predict`` to each row's title and lane."""
    return [predict(row["title"], row["lane"]) for row in rows]


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for writing and printing the title-rule evaluation report."""
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--out", type=Path, default=Path("data/results/title_rule.json"))
    args = parser.parse_args(argv)

    results = report(args.dataset, args.evals, predict_rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(format_table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
