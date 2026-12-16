"""Rule-based title baseline that trained seniority models must clear.

Predicts ``is_entry_level`` from posting title and lane alone: full-time titles
naming a senior, manager, or director level predict out of reach unless they
also name a new-grad program or a lower level alongside it, and internship
titles requiring a PhD alone or naming a research/applied scientist predict out
of reach. Leaves out description text and learned weights.
"""

from __future__ import annotations

import re

__all__ = ["SENIOR", "names_level", "names_two_levels", "predict"]

SENIOR = re.compile(r"\b(senior|staff|lead|principal|sr|manager|mgr|director)\b\.?", re.IGNORECASE)
LOWER = re.compile(r"\b(junior|jr|mid|entry)\b", re.IGNORECASE)
BESIDE_SENIOR = re.compile(r"(\S+)\s*/\s*(senior|sr)\b", re.IGNORECASE)
# "Member of Technical Staff" is a flat title rather than a Staff level, so strip it before matching SENIOR.
TECHNICAL_STAFF = re.compile(r"\bmember of (the )?technical staff\b", re.IGNORECASE)
NEW_GRAD = re.compile(r"\b(new grad(uate)?|newgrad|university grad(uate)?|campus hire)\b", re.IGNORECASE)
PHD = re.compile(r"\bph\.?\s?d\b", re.IGNORECASE)
OTHER_DEGREE = re.compile(
    r"\b(ms|m\.s|masters?|master's|bs|b\.s|bachelors?|bachelor's|undergrad(uate)?)\b",
    re.IGNORECASE,
)
SCIENTIST = re.compile(r"\b(research|applied) scien(ce|tists?)\b", re.IGNORECASE)


def names_two_levels(title: str) -> bool:
    """Return True when ``title`` includes a lower level or pairs a non-senior token with a senior level via ``/``."""
    if LOWER.search(title):
        return True

    for match in BESIDE_SENIOR.finditer(title):
        # Strip trailing periods or opening parentheses from abbreviations such as "(SE / Sr SE)" or "Sr./Senior".
        preceding_token = match.group(1).strip(".(")
        if not SENIOR.fullmatch(preceding_token):
            return True

    return False


def names_level(title: str) -> bool:
    """Return True when a full-time ``title`` names a senior, manager, or director level with no lower level."""
    if NEW_GRAD.search(title):
        return False

    cleaned_title = TECHNICAL_STAFF.sub("", title)
    if names_two_levels(cleaned_title):
        return False

    return SENIOR.search(cleaned_title) is not None


def predict(title: str, lane: str) -> bool:
    """Predict ``is_entry_level`` from ``title`` and ``lane`` alone."""
    if lane == "full_time":
        return not names_level(title)

    if PHD.search(title) and not OTHER_DEGREE.search(title):
        return False

    return SCIENTIST.search(title) is None
