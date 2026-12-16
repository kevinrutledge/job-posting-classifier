"""Format job-posting rows into the input text read by the seniority encoder.

Kept free of PyTorch and transformers imports so training, ONNX parity checks,
and the slim serving image share one input format.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["LANE_PREFIX", "MAX_DESCRIPTION", "MAX_LENGTH", "model_text"]

# Matches the description truncation Haiku receives when generating labels.
MAX_DESCRIPTION = 6000

# Token budget covering the lane prefix, title, and truncated 6,000-character description.
MAX_LENGTH = 1536

LANE_PREFIX = {
    "full_time": "Full-time posting.",
    "internship": "Internship posting.",
}


def model_text(row: Mapping[str, Any]) -> str:
    """Return the lane-prefixed title and truncated description for ``row``."""
    return f"{LANE_PREFIX[row['lane']]} {row['title']}\n{row['description'][:MAX_DESCRIPTION]}"
