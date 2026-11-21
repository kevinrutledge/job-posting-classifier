"""Name the rows behind the cascade's full-time counts, from the cached margins, with no model run.

cascade.json keeps the totals. This lists the temporal test rows the 1 percent cascade answered wrong, each with its
posting, band, and duplicate group, and counts each band with its Wilson interval on the temporal test and the test
split. It counts what the deferred rows contain, where the encoder alone disagrees with Haiku, what the 2 and 5 percent
targets add, and the cascade's answers on the 117 labeled full-time postings. It also counts, in training, the
full-time postings that mention a master's or PhD, and the Apple research titles, the pattern two of the errors share.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from dataset.backlog import wilson_interval
from encoder.cascade import TARGETS, cascade_thresholds, fit_temperature, probabilities
from evaluate.report import hand_rows, read_jsonl

__all__ = ["main", "GRADUATE"]

LANE = "full_time"
GRADUATE = re.compile(r"\b(master'?s|m\.s\.|ph\.?\s?d)\b", re.IGNORECASE)
APPLE_RESEARCH = re.compile(r"\bresearch\b", re.IGNORECASE)


def band_counts(rows: list[dict], probs: list[float], low: float, high: float) -> dict:
    high_rows = [r for r, p in zip(rows, probs, strict=True) if p >= high]
    low_rows = [r for r, p in zip(rows, probs, strict=True) if p <= low]
    high_errors = sum(not r["label"] for r in high_rows)
    low_errors = sum(r["label"] for r in low_rows)
    answered = len(high_rows) + len(low_rows)
    errors = high_errors + low_errors
    return {
        "rows": len(rows), "answered": answered, "errors": errors, "error_interval": wilson_interval(errors, answered),
        "high": len(high_rows), "high_errors": high_errors, "high_interval": wilson_interval(high_errors, len(high_rows)),
        "low": len(low_rows), "low_errors": low_errors, "low_interval": wilson_interval(low_errors, len(low_rows)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--out", type=Path, default=Path("data/results/cascade_rows.json"))
    args = parser.parse_args(argv)
    margins = json.loads((args.results / "encoder_margins.json").read_text())
    threshold = json.loads((args.results / "encoder.json").read_text())["threshold"]
    dev = margins["dev"]
    temperature = fit_temperature([r["margin"] for r in dev], [r["label"] for r in dev])
    lane_dev = [r for r in dev if r["lane"] == LANE]
    dev_probs = probabilities([r["margin"] for r in lane_dev], temperature)
    cuts = {target: cascade_thresholds(dev_probs, [r["label"] for r in lane_dev], target) for target in TARGETS}
    low, high = cuts[0.01]
    report: dict = {"temperature": temperature, "thresholds": {str(t): c for t, c in cuts.items()}}

    for split in ("test", "temporal_test"):
        rows = [r for r in margins[split] if r["lane"] == LANE]
        probs = probabilities([r["margin"] for r in rows], temperature)
        report[split] = {str(target): band_counts(rows, probs, *cuts[target]) for target in TARGETS}

    records = {r["job_url"]: r for r in read_jsonl(args.dataset / "temporal_test.jsonl")}
    rows = [r for r in margins["temporal_test"] if r["lane"] == LANE]
    probs = probabilities([r["margin"] for r in rows], temperature)
    errors = []
    deferred = []
    encoder_disagrees = 0
    for row, prob in zip(rows, probs, strict=True):
        alone = 1 / (1 + pow(2.718281828459045, -row["margin"])) >= threshold
        encoder_disagrees += alone != row["label"]
        if low < prob < high:
            deferred.append((row, alone))
            continue
        answer = prob >= high
        if answer != row["label"]:
            record = records[row["job_url"]]
            errors.append({
                "job_url": row["job_url"], "company": record["company_name"], "title": record["title"],
                "haiku_in_reach": row["label"], "cascade_in_reach": answer, "probability": prob,
                "group": record["group"], "years_floor": record["years_floor"],
                "description_chars": len(record["description"]),
                "graduate_offsets": [m.start() for m in GRADUATE.finditer(record["description"])],
            })
    report["temporal_errors"] = errors
    report["temporal_error_postings"] = len({e["group"] for e in errors})
    report["encoder_alone"] = {"disagreements": encoder_disagrees, "rows": len(rows),
                               "interval": wilson_interval(encoder_disagrees, len(rows))}
    report["deferred"] = {
        "rows": len(deferred),
        "haiku_in_reach": sum(r["label"] for r, _ in deferred),
        "encoder_alone_disagrees": sum(alone != r["label"] for r, alone in deferred),
    }
    for target in (0.02, 0.05):
        tally = report["temporal_test"][str(target)]
        base = report["temporal_test"]["0.01"]
        added = tally["answered"] - base["answered"]
        added_errors = tally["errors"] - base["errors"]
        report[f"added_at_{target}"] = {"answered": added, "errors": added_errors,
                                        "rate": added_errors / added if added else None}

    hand = hand_rows(args.evals, "full_time.jsonl", LANE)
    hand_margin = {r["job_url"]: r["margin"] for r in margins["hand/full_time"]}
    hand_probs = probabilities([hand_margin[r["job_url"]] for r in hand], temperature)
    report["hand_full_time"] = band_counts(hand, hand_probs, low, high)

    train = [r for r in read_jsonl(args.dataset / "train.jsonl") if r["lane"] == LANE]
    graduate = [r for r in train if GRADUATE.search(r["description"])]
    apple = [r for r in train if r["company_name"] and "apple" in r["company_name"].lower()
             and APPLE_RESEARCH.search(r["title"])]
    report["train_graduate"] = {
        "full_time_rows": len(train), "in_reach": sum(r["is_entry_level"] for r in train),
        "mention_graduate": len(graduate), "mention_graduate_in_reach": sum(r["is_entry_level"] for r in graduate),
        "apple_research_titles": [{"title": r["title"], "in_reach": r["is_entry_level"]} for r in apple],
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
