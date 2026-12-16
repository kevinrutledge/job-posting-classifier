"""Test encoder invariance to employer names by swapping and masking company mentions.

Replaces each training employer's name in full-time temporal-test text with
another training employer or ``"the company"``, compares margin shifts against
a city-swap control, and counts threshold and cascade flips on the CPU ONNX
serving bundle. Experience-floor tests live in ``encoder.floor_check``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from encoder.text import model_text
from evaluate.report import read_jsonl
from serve.model import Classifier, decide

__all__ = ["main", "replace_all"]

LANE = "full_time"
SEED = 0
MASK = "the company"
TOP_SWAPS = 5
P95_PERCENTILE = 95


def replace_all(text: str, old: str, new: str) -> str:
    """Replace whole-word, case-insensitive occurrences of ``old`` in ``text`` with ``new``."""
    return re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", lambda _: new, text, flags=re.IGNORECASE)


def contains_name(text: str, name: str) -> bool:
    """Return whether ``name`` appears in ``text`` as a whole word (case-insensitive)."""
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, flags=re.IGNORECASE) is not None


def cascade_decisions(
    margins: np.ndarray,
    temperature: float,
    low: float,
    high: float,
) -> list[str]:
    """Map raw logit ``margins`` through temperature scaling and ``(low, high)`` cascade bands."""
    decisions: list[str] = []
    for margin in margins:
        probability = 1.0 / (1.0 + math.exp(-float(margin) / temperature))
        decisions.append(decide(probability, low, high))
    return decisions


def shift_summary(
    original: np.ndarray,
    changed: np.ndarray,
    threshold_margin: float,
    low: float,
    high: float,
    temperature: float,
) -> dict[str, Any]:
    """Summarize margin shifts, F1 threshold crossings, and cascade decision flips."""
    shifts = changed - original
    absolute_shifts = np.abs(shifts)
    crossed_threshold = int(np.sum((original >= threshold_margin) != (changed >= threshold_margin)))

    before_decisions = cascade_decisions(original, temperature, low, high)
    after_decisions = cascade_decisions(changed, temperature, low, high)
    cascade_flips = sum(
        before != after for before, after in zip(before_decisions, after_decisions, strict=True)
    )

    return {
        "rows": len(shifts),
        "mean_abs_shift": float(np.mean(absolute_shifts)),
        "median_abs_shift": float(np.median(absolute_shifts)),
        "p95_abs_shift": float(np.percentile(absolute_shifts, P95_PERCENTILE)),
        "max_abs_shift": float(np.max(absolute_shifts)),
        "mean_shift": float(np.mean(shifts)),
        "crossed_threshold": crossed_threshold,
        "cascade_changed": cascade_flips,
    }


def extract_city(dedup_key: str) -> str:
    """Extract the city token from a ``company|title|city`` dedup key, or empty string if absent."""
    parts = dedup_key.split("|")
    if len(parts) < 3:
        return ""
    return parts[2]


def build_candidates(
    rows: Sequence[dict[str, Any]],
    train_names: Sequence[str],
    cities: Sequence[str],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build swap, mask, and city-control text variants for rows naming a seen training employer."""
    seen_names = {name.strip().lower() for name in train_names}
    candidates: list[dict[str, Any]] = []
    skipped = {"unseen_employer": 0, "name_not_in_text": 0}

    for row in rows:
        company = (row["company_name"] or "").strip()
        if company.lower() not in seen_names:
            skipped["unseen_employer"] += 1
            continue

        text = model_text(row)
        if not contains_name(text, company):
            skipped["name_not_in_text"] += 1
            continue

        other_companies = [name for name in train_names if name.strip().lower() != company.lower()]
        replacement_company = rng.choice(other_companies)

        city = extract_city(row["dedup_key"])
        control_text: str | None = None
        if city and city != "remote" and contains_name(text, city):
            other_cities = [candidate_city for candidate_city in cities if candidate_city not in (city, "remote")]
            replacement_city = rng.choice(other_cities)
            control_text = replace_all(text, city, replacement_city)

        candidates.append(
            {
                "row": row,
                "text": text,
                "swap": replace_all(text, company, replacement_company),
                "mask": replace_all(text, company, MASK),
                "control": control_text,
            }
        )

    return candidates, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--bundle", type=Path, default=Path("models/serving"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--out", type=Path, default=Path("data/results/name_swap.json"))
    args = parser.parse_args(argv)

    classifier = Classifier(args.bundle, args.threads)
    temperature = float(classifier.config["temperature"])
    low = float(classifier.config["lanes"][LANE]["low"])
    high = float(classifier.config["lanes"][LANE]["high"])
    probability_threshold = float(json.loads((args.results / "encoder.json").read_text())["threshold"])
    threshold_margin = math.log(probability_threshold / (1.0 - probability_threshold))

    train_rows = read_jsonl(args.dataset / "train.jsonl")
    train_names = sorted({row["company_name"] for row in train_rows if row["company_name"]})
    temporal_rows = [row for row in read_jsonl(args.dataset / "temporal_test.jsonl") if row["lane"] == LANE]
    cities = sorted({extract_city(row["dedup_key"]) for row in temporal_rows if row["dedup_key"].count("|") >= 2})

    candidates, skipped = build_candidates(temporal_rows, train_names, cities, random.Random(SEED))
    print(f"{len(candidates)} postings to score, skipped {skipped}", flush=True)

    original = np.array(classifier.margins([candidate["text"] for candidate in candidates]))
    swapped = np.array(classifier.margins([candidate["swap"] for candidate in candidates]))
    masked = np.array(classifier.margins([candidate["mask"] for candidate in candidates]))

    control_indices = [index for index, candidate in enumerate(candidates) if candidate["control"] is not None]
    control_texts = [candidates[index]["control"] for index in control_indices]
    controlled = np.array(classifier.margins(control_texts))
    labels = np.array([candidate["row"]["is_entry_level"] for candidate in candidates])

    def count_correct(margins: np.ndarray) -> int:
        return int(np.sum((margins >= threshold_margin) == labels))

    top_swap_indices = np.argsort(-np.abs(swapped - original))[:TOP_SWAPS]
    largest_swaps = [
        {
            "title": candidates[index]["row"]["title"],
            "company": candidates[index]["row"]["company_name"],
            "shift": float(swapped[index] - original[index]),
        }
        for index in top_swap_indices
    ]

    report = {
        "skipped": skipped,
        "postings": len(candidates),
        "seed": SEED,
        "threads": args.threads,
        "threshold_margin": threshold_margin,
        "swap": shift_summary(original, swapped, threshold_margin, low, high, temperature),
        "mask": shift_summary(original, masked, threshold_margin, low, high, temperature),
        "control_rows": len(control_indices),
        "control": shift_summary(original[control_indices], controlled, threshold_margin, low, high, temperature),
        "swap_on_control_rows": shift_summary(
            original[control_indices],
            swapped[control_indices],
            threshold_margin,
            low,
            high,
            temperature,
        ),
        "right_at_threshold": {
            "original": count_correct(original),
            "swap": count_correct(swapped),
            "mask": count_correct(masked),
        },
        "largest_swaps": largest_swaps,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
