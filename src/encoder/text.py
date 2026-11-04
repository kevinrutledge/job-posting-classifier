"""The text the encoder reads, shared by training, the export check, and the serving image, which installs no torch."""

from __future__ import annotations

__all__ = ["model_text", "MAX_DESCRIPTION", "MAX_LENGTH", "LANE_PREFIX"]

MAX_DESCRIPTION = 6000
MAX_LENGTH = 1536
LANE_PREFIX = {"full_time": "Full-time posting.", "internship": "Internship posting."}


def model_text(row: dict) -> str:
    return f"{LANE_PREFIX[row['lane']]} {row['title']}\n{row['description'][:MAX_DESCRIPTION]}"
