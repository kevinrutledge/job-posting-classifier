"""Break down full-time cascade errors, band counts, and deferred rows from cached margins.

Reads precomputed encoder margins without running a model and reports Wilson
intervals per band, temporal-test error records, deferred-row disagreements,
and training counts for graduate-degree mentions and Apple research titles.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dataset.backlog import wilson_interval
from encoder.cascade import TARGETS, cascade_thresholds, fit_temperature, probabilities
from evaluate.report import hand_rows, read_jsonl

__all__ = ["GRADUATE", "main"]

LANE = "full_time"
BASE_TARGET = 0.01
ADDED_TARGETS = (0.02, 0.05)
SCORED_SPLITS = ("test", "temporal_test")

GRADUATE = re.compile(r"\b(master'?s|m\.s\.|ph\.?\s?d)\b", re.IGNORECASE)
APPLE_RESEARCH = re.compile(r"\bresearch\b", re.IGNORECASE)


def sigmoid(margin: float) -> float:
    """Convert an uncalibrated binary logit margin to a probability in ``(0, 1)``."""
    return 1.0 / (1.0 + math.exp(-margin))


def band_counts(
    rows: Sequence[Mapping[str, Any]],
    calibrated_probabilities: Sequence[float],
    low: float,
    high: float,
) -> dict[str, Any]:
    """Count answered rows, errors, and Wilson intervals in the low and high cascade bands."""
    high_rows: list[Mapping[str, Any]] = []
    low_rows: list[Mapping[str, Any]] = []

    for row, probability in zip(rows, calibrated_probabilities, strict=True):
        if probability >= high:
            high_rows.append(row)
        elif probability <= low:
            low_rows.append(row)

    high_errors = sum(not row["label"] for row in high_rows)
    low_errors = sum(row["label"] for row in low_rows)
    answered_count = len(high_rows) + len(low_rows)
    error_count = high_errors + low_errors

    return {
        "rows": len(rows),
        "answered": answered_count,
        "errors": error_count,
        "error_interval": wilson_interval(error_count, answered_count),
        "high": len(high_rows),
        "high_errors": high_errors,
        "high_interval": wilson_interval(high_errors, len(high_rows)),
        "low": len(low_rows),
        "low_errors": low_errors,
        "low_interval": wilson_interval(low_errors, len(low_rows)),
    }


def inspect_temporal_rows(
    rows: Sequence[Mapping[str, Any]],
    calibrated_probabilities: Sequence[float],
    records_by_url: Mapping[str, Mapping[str, Any]],
    low: float,
    high: float,
    threshold: float,
) -> tuple[list[dict[str, Any]], list[tuple[Mapping[str, Any], bool]], int]:
    """Collect 1% cascade errors, deferred rows, and standalone encoder disagreements."""
    errors: list[dict[str, Any]] = []
    deferred: list[tuple[Mapping[str, Any], bool]] = []
    encoder_disagreements = 0

    for row, probability in zip(rows, calibrated_probabilities, strict=True):
        standalone_prediction = sigmoid(row["margin"]) >= threshold
        if standalone_prediction != row["label"]:
            encoder_disagreements += 1

        if low < probability < high:
            deferred.append((row, standalone_prediction))
            continue

        cascade_prediction = probability >= high
        if cascade_prediction == row["label"]:
            continue

        record = records_by_url[row["job_url"]]
        graduate_offsets = [match.start() for match in GRADUATE.finditer(record["description"])]
        errors.append(
            {
                "job_url": row["job_url"],
                "company": record["company_name"],
                "title": record["title"],
                "haiku_in_reach": row["label"],
                "cascade_in_reach": cascade_prediction,
                "probability": probability,
                "group": record["group"],
                "years_floor": record["years_floor"],
                "description_chars": len(record["description"]),
                "graduate_offsets": graduate_offsets,
            }
        )

    return errors, deferred, encoder_disagreements


def summarize_train_graduates(train_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Count full-time training rows mentioning graduate degrees and Apple research titles."""
    graduate_rows: list[Mapping[str, Any]] = []
    apple_research_titles: list[dict[str, Any]] = []

    for row in train_rows:
        if GRADUATE.search(row["description"]):
            graduate_rows.append(row)
        company_name = row["company_name"] or ""
        if "apple" in company_name.lower() and APPLE_RESEARCH.search(row["title"]):
            apple_research_titles.append({"title": row["title"], "in_reach": row["is_entry_level"]})

    return {
        "full_time_rows": len(train_rows),
        "in_reach": sum(row["is_entry_level"] for row in train_rows),
        "mention_graduate": len(graduate_rows),
        "mention_graduate_in_reach": sum(row["is_entry_level"] for row in graduate_rows),
        "apple_research_titles": apple_research_titles,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--out", type=Path, default=Path("data/results/cascade_rows.json"))
    args = parser.parse_args(argv)

    margins = json.loads((args.results / "encoder_margins.json").read_text())
    threshold = float(json.loads((args.results / "encoder.json").read_text())["threshold"])

    dev_rows = margins["dev"]
    dev_margins = [row["margin"] for row in dev_rows]
    dev_labels = [row["label"] for row in dev_rows]
    temperature = fit_temperature(dev_margins, dev_labels)

    lane_dev_rows = [row for row in dev_rows if row["lane"] == LANE]
    lane_dev_probabilities = probabilities([row["margin"] for row in lane_dev_rows], temperature)
    lane_dev_labels = [row["label"] for row in lane_dev_rows]
    thresholds_by_target = {
        target: cascade_thresholds(lane_dev_probabilities, lane_dev_labels, target)
        for target in TARGETS
    }
    low, high = thresholds_by_target[BASE_TARGET]

    report: dict[str, Any] = {
        "temperature": temperature,
        "thresholds": {str(target): bounds for target, bounds in thresholds_by_target.items()},
    }

    for split in SCORED_SPLITS:
        split_lane_rows = [row for row in margins[split] if row["lane"] == LANE]
        split_probabilities = probabilities([row["margin"] for row in split_lane_rows], temperature)
        report[split] = {
            str(target): band_counts(split_lane_rows, split_probabilities, *thresholds_by_target[target])
            for target in TARGETS
        }

    temporal_records = {row["job_url"]: row for row in read_jsonl(args.dataset / "temporal_test.jsonl")}
    temporal_rows = [row for row in margins["temporal_test"] if row["lane"] == LANE]
    temporal_probabilities = probabilities([row["margin"] for row in temporal_rows], temperature)
    errors, deferred, encoder_disagreements = inspect_temporal_rows(
        temporal_rows,
        temporal_probabilities,
        temporal_records,
        low,
        high,
        threshold,
    )

    report["temporal_errors"] = errors
    report["temporal_error_postings"] = len({error["group"] for error in errors})
    report["encoder_alone"] = {
        "disagreements": encoder_disagreements,
        "rows": len(temporal_rows),
        "interval": wilson_interval(encoder_disagreements, len(temporal_rows)),
    }
    report["deferred"] = {
        "rows": len(deferred),
        "haiku_in_reach": sum(row["label"] for row, _ in deferred),
        "encoder_alone_disagrees": sum(alone != row["label"] for row, alone in deferred),
    }

    base_tally = report["temporal_test"][str(BASE_TARGET)]
    for target in ADDED_TARGETS:
        tally = report["temporal_test"][str(target)]
        added_answered = tally["answered"] - base_tally["answered"]
        added_errors = tally["errors"] - base_tally["errors"]
        if added_answered > 0:
            added_error_rate: float | None = added_errors / added_answered
        else:
            added_error_rate = None
        report[f"added_at_{target}"] = {
            "answered": added_answered,
            "errors": added_errors,
            "rate": added_error_rate,
        }

    hand = hand_rows(args.evals, "full_time.jsonl", LANE)
    hand_margin_by_url = {row["job_url"]: row["margin"] for row in margins["hand/full_time"]}
    hand_probabilities = probabilities([hand_margin_by_url[row["job_url"]] for row in hand], temperature)
    report["hand_full_time"] = band_counts(hand, hand_probabilities, low, high)

    train_full_time = [row for row in read_jsonl(args.dataset / "train.jsonl") if row["lane"] == LANE]
    report["train_graduate"] = summarize_train_graduates(train_full_time)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
