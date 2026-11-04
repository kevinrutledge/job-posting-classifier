"""The title rule, the floor a trained model has to clear.

A full-time title naming a senior level, a manager, or a director predicts out of reach, unless it also names a new-grad
program or a lower level beside the senior one, as Engineer/Senior Engineer and Mid/Senior do, and every other
full-time title predicts in reach. Member of Technical Staff names no level. An internship title asking for a PhD alone
or naming a research or applied scientist predicts out of reach, and every other internship title predicts in reach.
The rule reads the title alone.
"""

from __future__ import annotations

import re

__all__ = ["predict", "names_level", "names_two_levels"]

SENIOR = re.compile(r"\b(senior|staff|lead|principal|sr|manager|mgr|director)\b\.?", re.IGNORECASE)
LOWER = re.compile(r"\b(junior|jr|mid|entry)\b", re.IGNORECASE)
BESIDE_SENIOR = re.compile(r"(\S+)\s*/\s*(senior|sr)\b", re.IGNORECASE)
TECHNICAL_STAFF = re.compile(r"\bmember of (the )?technical staff\b", re.IGNORECASE)
NEW_GRAD = re.compile(r"\b(new grad(uate)?|newgrad|university grad(uate)?|campus hire)\b", re.IGNORECASE)
PHD = re.compile(r"\bph\.?\s?d\b", re.IGNORECASE)
OTHER_DEGREE = re.compile(r"\b(ms|m\.s|masters?|master's|bs|b\.s|bachelors?|bachelor's|undergrad(uate)?)\b", re.IGNORECASE)
SCIENTIST = re.compile(r"\b(research|applied) scien(ce|tists?)\b", re.IGNORECASE)


def names_two_levels(title: str) -> bool:
    """Return True if a title names a lower level, or joins a word that names no level to a senior one with a slash."""
    if LOWER.search(title):
        return True
    return any(not SENIOR.fullmatch(match.group(1).strip(".(")) for match in BESIDE_SENIOR.finditer(title))


def names_level(title: str) -> bool:
    """Return True if a full-time title names a senior level, a manager, or a director, open at no lower level."""
    if NEW_GRAD.search(title):
        return False
    title = TECHNICAL_STAFF.sub("", title)
    if names_two_levels(title):
        return False
    return SENIOR.search(title) is not None


def predict(title: str, lane: str) -> bool:
    """Predict is_entry_level from the title alone."""
    if lane == "full_time":
        return not names_level(title)
    if PHD.search(title) and not OTHER_DEGREE.search(title):
        return False
    return SCIENTIST.search(title) is None
