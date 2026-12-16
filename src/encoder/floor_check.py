"""Run minimum-functionality and directional-expectation CheckList tests on years floors.

Scores the serving ONNX bundle on templated postings spanning floors 0-10 plus
none, and on full-time temporal-test postings whose stated experience floors
are raised by five years (Ribeiro et al. 2020). Employer-name invariance lives
in ``encoder.name_swap``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from encoder.text import model_text
from evaluate.report import read_jsonl
from serve.model import Classifier, decide

__all__ = ["EXPECTED_IN_REACH_UP_TO", "main", "raise_floors", "stated_floors", "templates"]

LANE = "full_time"

# Matches ENTRY_FLOOR in the labeling pipeline's enrichment/classify.py.
EXPECTED_IN_REACH_UP_TO = 1
MAX_TEMPLATE_FLOOR = 10
RAISE_BY = 5
TOP_RISES = 5

TITLES = ("Software Engineer", "Data Engineer", "Backend Engineer")
PHRASINGS = (
    "{n}+ years of professional software engineering experience.",
    "At least {n} years of experience building production systems.",
    "Minimum of {n} years of industry experience required.",
)
BODY = (
    "About the role: you will design, build, and test services in Python and SQL with a small team. "
    "Requirements: {requirement} Bachelor's degree in Computer Science or a related field. "
    "Nice to have: cloud experience, CI/CD, and code review."
)
NO_YEARS = "Strong programming fundamentals and a habit of writing tests."

# Ranges state their floor at the lower end, so "5-12+ years" parses as a five-year floor.
FLOOR = re.compile(
    r"(?<![\d$.\-\u2013])(?P<low>\d{1,2})(?:(?P<to>\s*(?:-|\u2013|to)\s*)(?P<high>\d{1,2}))?"
    r"(?P<unit>\s*\+?\s*(?:years?|yrs?)\b)",
    flags=re.IGNORECASE,
)

# Restrict matches to text near "experience" so company age ("founded 25 years ago") is excluded.
NEAR_AFTER = 80
NEAR_BEFORE = 40

# Counts above 15 beside "experience" in train are company ages or legal age requirements.
MAX_FLOOR = 15

# "Bachelor's degree or equivalent (minimum 12 years)" names the no-degree path, not the degree floor.
EQUIVALENT_BEFORE = 30

DECISION_RANK = {"out_of_reach": 0, "defer": 1, "in_reach": 2}


def templates() -> list[dict[str, Any]]:
    """Return templated full-time postings for floors ``None`` and ``0..10`` with policy labels."""
    cases: list[dict[str, Any]] = []
    floors: list[int | None] = [None, *range(MAX_TEMPLATE_FLOOR + 1)]

    for title in TITLES:
        for floor in floors:
            if floor is None:
                phrasings = [NO_YEARS]
            else:
                phrasings = [phrasing.format(n=floor) for phrasing in PHRASINGS]

            expected_in_reach = floor is None or floor <= EXPECTED_IN_REACH_UP_TO
            for requirement in phrasings:
                row = {"lane": LANE, "title": title, "description": BODY.format(requirement=requirement)}
                cases.append({"row": row, "floor": floor, "expected": expected_in_reach})

    return cases


def floor_matches(text: str) -> list[re.Match[str]]:
    """Return regex matches for stated years-of-experience floors in ``text``."""
    matches: list[re.Match[str]] = []

    for match in FLOOR.finditer(text):
        low_years = int(match.group("low"))
        if low_years > MAX_FLOOR:
            continue

        equivalent_window = text[max(0, match.start() - EQUIVALENT_BEFORE) : match.start()].lower()
        if "equivalent" in equivalent_window:
            continue

        after_window = text[match.end() : match.end() + NEAR_AFTER].lower()
        before_window = text[max(0, match.start() - NEAR_BEFORE) : match.start()].lower()
        if "experien" in after_window or "experien" in before_window:
            matches.append(match)

    return matches


def stated_floors(text: str) -> list[int]:
    """Return each stated years-of-experience floor found in ``text``."""
    return [int(match.group("low")) for match in floor_matches(text)]


def raise_floors(text: str, by: int) -> str:
    """Return ``text`` with every stated experience floor (and range upper bound) increased by ``by``."""
    pieces: list[str] = []
    cursor = 0

    for match in floor_matches(text):
        pieces.append(text[cursor : match.start()])
        raised_low = int(match.group("low")) + by
        raised_text = str(raised_low)
        if match.group("high") is not None:
            raised_high = int(match.group("high")) + by
            raised_text += f"{match.group('to')}{raised_high}"
        pieces.append(raised_text + match.group("unit"))
        cursor = match.end()

    pieces.append(text[cursor:])
    return "".join(pieces)


def cascade_decisions(
    margins: Sequence[float] | np.ndarray,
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


def evaluate_templates(
    classifier: Classifier,
    threshold_margin: float,
    temperature: float,
    low: float,
    high: float,
) -> dict[str, Any]:
    """Score templated postings by floor against the policy expectation and cascade bands."""
    cases = templates()
    texts = [model_text(case["row"]) for case in cases]
    margins = np.array(classifier.margins(texts))
    decisions = cascade_decisions(margins, temperature, low, high)

    by_floor: dict[str, dict[str, Any]] = {}
    for case, margin, decision in zip(cases, margins, decisions, strict=True):
        if case["floor"] is None:
            floor_key = "none"
        else:
            floor_key = str(case["floor"])

        entry = by_floor.setdefault(floor_key, {"expected": case["expected"], "cases": 0, "right": 0, "decisions": {}})
        predicted_in_reach = margin >= threshold_margin
        entry["cases"] += 1
        entry["right"] += int(predicted_in_reach == case["expected"])
        entry["decisions"][decision] = entry["decisions"].get(decision, 0) + 1

    total_right = sum(entry["right"] for entry in by_floor.values())
    return {"cases": len(cases), "right": total_right, "by_floor": by_floor}


def evaluate_directional(
    classifier: Classifier,
    rows: list[dict[str, Any]],
    threshold_margin: float,
    temperature: float,
    low: float,
    high: float,
) -> dict[str, Any]:
    """Raise stated experience floors by ``RAISE_BY`` and measure margin and cascade shifts."""
    stating_rows = [row for row in rows if stated_floors(model_text(row))]
    original_texts = [model_text(row) for row in stating_rows]
    raised_texts = [raise_floors(text, RAISE_BY) for text in original_texts]

    original = np.array(classifier.margins(original_texts))
    raised = np.array(classifier.margins(raised_texts))
    shifts = raised - original

    before_decisions = cascade_decisions(original, temperature, low, high)
    after_decisions = cascade_decisions(raised, temperature, low, high)
    moved_toward_in_reach = sum(
        DECISION_RANK[after] > DECISION_RANK[before]
        for before, after in zip(before_decisions, after_decisions, strict=True)
    )
    crossed_into_in_reach = int(np.sum((original < threshold_margin) & (raised >= threshold_margin)))
    top_rise_indices = np.argsort(-shifts)[:TOP_RISES]
    largest_rises = [
        {
            "title": stating_rows[index]["title"],
            "company": stating_rows[index]["company_name"],
            "rise": float(shifts[index]),
        }
        for index in top_rise_indices
    ]

    return {
        "postings": len(stating_rows),
        "of": len(rows),
        "raise_by": RAISE_BY,
        "margin_rose": int(np.sum(shifts > 0)),
        "mean_shift": float(np.mean(shifts)),
        "median_shift": float(np.median(shifts)),
        "max_rise": float(np.max(shifts)),
        "crossed_into_in_reach_at_threshold": crossed_into_in_reach,
        "cascade_moved_toward_in_reach": int(moved_toward_in_reach),
        "largest_rises": largest_rises,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--bundle", type=Path, default=Path("models/serving"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--out", type=Path, default=Path("data/results/floor_check.json"))
    args = parser.parse_args(argv)

    classifier = Classifier(args.bundle, args.threads)
    temperature = float(classifier.config["temperature"])
    low = float(classifier.config["lanes"][LANE]["low"])
    high = float(classifier.config["lanes"][LANE]["high"])
    probability_threshold = float(json.loads((args.results / "encoder.json").read_text())["threshold"])
    threshold_margin = math.log(probability_threshold / (1.0 - probability_threshold))

    minimum = evaluate_templates(classifier, threshold_margin, temperature, low, high)
    temporal_rows = [row for row in read_jsonl(args.dataset / "temporal_test.jsonl") if row["lane"] == LANE]
    directional = evaluate_directional(classifier, temporal_rows, threshold_margin, temperature, low, high)

    report = {
        "threads": args.threads,
        "threshold_margin": threshold_margin,
        "minimum_functionality": minimum,
        "directional": directional,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
