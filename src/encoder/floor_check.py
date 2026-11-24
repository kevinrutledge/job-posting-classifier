"""Test whether the served encoder reads a posting's years floor the way the labeling policy does, two CheckList tests.

The pipeline's labels put a full-time role in range when its stated floor is at most the entry floor, two years, the
pipeline's ENTRY_FLOOR, or when it states no years, so the encoder, distilled from those labels, should read the floor.
A bundle trained on labels from before the entry floor came in learned five years and fails here. A minimum functionality test scores
templated postings at each floor from 0 to 10 and with none, three titles and three phrasings each, against the label
the policy gives them. A directional expectation test takes the full-time temporal test postings that state a floor
beside the word experience, raises every such floor by five, and counts the postings whose margin rose and whose
cascade decision moved toward in reach, since a higher floor never makes a role more reachable (Ribeiro et al. 2020).
It runs the serving ONNX bundle on CPU, like the name swap check.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from encoder.text import model_text
from evaluate.report import read_jsonl
from serve.model import Classifier, decide

__all__ = ["main", "templates", "stated_floors", "raise_floors", "EXPECTED_IN_REACH_UP_TO"]

LANE = "full_time"
# the pipeline's ENTRY_FLOOR in enrichment/classify.py, the floor its stored labels were derived under
EXPECTED_IN_REACH_UP_TO = 2
RAISE_BY = 5
TITLES = ("Software Engineer", "Data Engineer", "Backend Engineer")
PHRASINGS = (
    "{n}+ years of professional software engineering experience.",
    "At least {n} years of experience building production systems.",
    "Minimum of {n} years of industry experience required.",
)
BODY = ("About the role: you will design, build, and test services in Python and SQL with a small team. "
        "Requirements: {requirement} Bachelor's degree in Computer Science or a related field. "
        "Nice to have: cloud experience, CI/CD, and code review.")
NO_YEARS = "Strong programming fundamentals and a habit of writing tests."
# a range states its floor at its lower end, so "5-12+ years" is a five-year floor
FLOOR = re.compile(r"(?<![\d$.\-\u2013])(?P<low>\d{1,2})(?:(?P<to>\s*(?:-|\u2013|to)\s*)(?P<high>\d{1,2}))?"
                   r"(?P<unit>\s*\+?\s*(?:years?|yrs?)\b)", flags=re.IGNORECASE)
# a floor counts only near the word experience, so "founded 25 years ago" or "a 10 year history" is not one
NEAR_AFTER = 80
NEAR_BEFORE = 40
# over 15, the counts beside experience in train are a company's age or a legal age, "for more than 25 years"
MAX_FLOOR = 15
# "a bachelor's degree or equivalent (minimum 12 years)" names the path without the degree, not the floor with it
EQUIVALENT_BEFORE = 30


def templates() -> list[dict]:
    """Return each templated posting with its stated floor, None for none, and the label the policy gives it."""
    cases = []
    floors: list[int | None] = [None, *range(11)]
    for title in TITLES:
        for floor in floors:
            phrasings = [NO_YEARS]
            if floor is not None:
                phrasings = [phrasing.format(n=floor) for phrasing in PHRASINGS]
            for requirement in phrasings:
                row = {"lane": LANE, "title": title, "description": BODY.format(requirement=requirement)}
                expected = floor is None or floor <= EXPECTED_IN_REACH_UP_TO
                cases.append({"row": row, "floor": floor, "expected": expected})
    return cases


def floor_matches(text: str) -> list[re.Match[str]]:
    matches = []
    for match in FLOOR.finditer(text):
        if int(match.group("low")) > MAX_FLOOR:
            continue
        if "equivalent" in text[max(0, match.start() - EQUIVALENT_BEFORE):match.start()].lower():
            continue
        after = text[match.end():match.end() + NEAR_AFTER].lower()
        before = text[max(0, match.start() - NEAR_BEFORE):match.start()].lower()
        if "experien" in after or "experien" in before:
            matches.append(match)
    return matches


def stated_floors(text: str) -> list[int]:
    """Return each years count the text states near the word experience."""
    return [int(match.group("low")) for match in floor_matches(text)]


def raise_floors(text: str, by: int) -> str:
    """Return the text with each years count stated near the word experience raised by the given number."""
    pieces = []
    last = 0
    for match in floor_matches(text):
        pieces.append(text[last:match.start()])
        raised = str(int(match.group("low")) + by)
        if match.group("high") is not None:
            raised += f"{match.group('to')}{int(match.group('high')) + by}"
        pieces.append(raised + match.group("unit"))
        last = match.end()
    pieces.append(text[last:])
    return "".join(pieces)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--bundle", type=Path, default=Path("models/serving"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--out", type=Path, default=Path("data/results/floor_check.json"))
    args = parser.parse_args(argv)
    classifier = Classifier(args.bundle, args.threads)
    temperature = classifier.config["temperature"]
    low, high = classifier.config["lanes"][LANE]["low"], classifier.config["lanes"][LANE]["high"]
    probability = json.loads((args.results / "encoder.json").read_text())["threshold"]
    threshold_margin = float(np.log(probability / (1 - probability)))

    def decisions(margins: np.ndarray) -> list[str]:
        return [decide(float(1 / (1 + np.exp(-m / temperature))), low, high) for m in margins]

    cases = templates()
    margins = np.array(classifier.margins([model_text(case["row"]) for case in cases]))
    by_floor: dict[str, dict] = {}
    for case, margin, decision in zip(cases, margins, decisions(margins), strict=True):
        key = "none"
        if case["floor"] is not None:
            key = str(case["floor"])
        entry = by_floor.setdefault(key, {"expected": case["expected"], "cases": 0, "right": 0, "decisions": {}})
        entry["cases"] += 1
        entry["right"] += int((margin >= threshold_margin) == case["expected"])
        entry["decisions"][decision] = entry["decisions"].get(decision, 0) + 1
    minimum = {"cases": len(cases), "right": sum(e["right"] for e in by_floor.values()), "by_floor": by_floor}

    rows = [r for r in read_jsonl(args.dataset / "temporal_test.jsonl") if r["lane"] == LANE]
    stating = [r for r in rows if stated_floors(model_text(r))]
    original = np.array(classifier.margins([model_text(r) for r in stating]))
    raised = np.array(classifier.margins([raise_floors(model_text(r), RAISE_BY) for r in stating]))
    shifts = raised - original
    rank = {"out_of_reach": 0, "defer": 1, "in_reach": 2}
    toward_in = sum(rank[b] > rank[a] for a, b in zip(decisions(original), decisions(raised), strict=True))
    directional = {
        "postings": len(stating), "of": len(rows), "raise_by": RAISE_BY,
        "margin_rose": int(np.sum(shifts > 0)), "mean_shift": float(np.mean(shifts)),
        "median_shift": float(np.median(shifts)), "max_rise": float(np.max(shifts)),
        "crossed_into_in_reach_at_threshold": int(np.sum((original < threshold_margin) & (raised >= threshold_margin))),
        "cascade_moved_toward_in_reach": int(toward_in),
        "largest_rises": [
            {"title": stating[i]["title"], "company": stating[i]["company_name"], "rise": float(shifts[i])}
            for i in np.argsort(-shifts)[:5]
        ],
    }
    report = {"threads": args.threads, "threshold_margin": threshold_margin, "minimum_functionality": minimum,
              "directional": directional}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
