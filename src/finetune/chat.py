"""Define the Qwen3-1.7B chat prompt, target JSON answer, and response parser.

Shared by LoRA chat dataset generation, zero-shot scoring, and tuned-model
scoring so every run formats postings identically to the encoder input.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from encoder.text import model_text

__all__ = ["INSTRUCTION", "MODEL", "REVISION", "answer", "messages", "parse_answer", "prompt"]

MODEL = "mlx-community/Qwen3-1.7B-4bit"
REVISION = "3b1b1768f8f8cf8351c712464f906e86c2b8269e"
INSTRUCTION = (
    'Read the job posting below and reply with only a JSON object, {"is_entry_level": true or false, "years_floor": '
    "integer or null}. is_entry_level is whether the candidate can take the role, and years_floor is the minimum years "
    "of experience the posting states, or null when it states none or the posting is an internship."
)


def prompt(row: Mapping[str, Any]) -> str:
    """Return the fixed instruction followed by the encoder's posting text."""
    return f"{INSTRUCTION}\n\n{model_text(row)}"


def answer(row: Mapping[str, Any]) -> str:
    """Serialize ``row``'s binary verdict and years floor as compact JSON."""
    return json.dumps({"is_entry_level": row["is_entry_level"], "years_floor": row["years_floor"]})


def messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Return the two-turn user/assistant training chat for ``row``."""
    return [
        {"role": "user", "content": prompt(row)},
        {"role": "assistant", "content": answer(row)},
    ]


def parse_answer(text: str) -> tuple[bool, int | None] | None:
    """Extract ``(is_entry_level, years_floor)`` from the first JSON object in ``text``, or ``None``.

    Zero-shot responses often wrap JSON in markdown fences or prose, so parsing
    searches for the first ``{...}`` block rather than requiring a bare object.
    """
    start = text.find("{")
    end = text.find("}", start)
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("is_entry_level"), bool):
        return None
    floor = data.get("years_floor")
    if floor is not None and (not isinstance(floor, int) or isinstance(floor, bool)):
        return None
    return data["is_entry_level"], floor
