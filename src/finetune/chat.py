"""The chat the LoRA model reads and the answer it writes, shared by the training data, the zero-shot score, and the
tuned model's score.

The prompt is one fixed instruction above the encoder's input text, so the model reads what the encoder reads, the lane
prefix, the title, and the first 6,000 characters of the description, and learns the policy from the labels the way the
encoder does. The answer is the two fields the dataset carries, `is_entry_level` and `years_floor`, as compact JSON.
"""

from __future__ import annotations

import json

from encoder.text import model_text

__all__ = ["MODEL", "REVISION", "INSTRUCTION", "prompt", "answer", "messages", "parse_answer"]

MODEL = "mlx-community/Qwen3-1.7B-4bit"
REVISION = "3b1b1768f8f8cf8351c712464f906e86c2b8269e"
INSTRUCTION = (
    'Read the job posting below and reply with only a JSON object, {"is_entry_level": true or false, "years_floor": '
    "integer or null}. is_entry_level is whether the candidate can take the role, and years_floor is the minimum years "
    "of experience the posting states, or null when it states none or the posting is an internship."
)


def prompt(row: dict) -> str:
    return f"{INSTRUCTION}\n\n{model_text(row)}"


def answer(row: dict) -> str:
    return json.dumps({"is_entry_level": row["is_entry_level"], "years_floor": row["years_floor"]})


def messages(row: dict) -> list[dict]:
    """Return the training chat for a dataset row, the prompt and its labeled answer."""
    return [{"role": "user", "content": prompt(row)}, {"role": "assistant", "content": answer(row)}]


def parse_answer(text: str) -> tuple[bool, int | None] | None:
    """Return the verdict and the floor from the first JSON object in a generated answer, or None when it has none of
    the answer's shape. A zero-shot model often fences its JSON or writes a sentence around it, so the object is read
    wherever it sits, and every model is scored on the answer rather than its formatting.
    """
    start = text.find("{")
    end = text.find("}", start)
    if start == -1 or end == -1:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("is_entry_level"), bool):
        return None
    floor = data.get("years_floor")
    if floor is not None and (not isinstance(floor, int) or isinstance(floor, bool)):
        return None
    return data["is_entry_level"], floor
