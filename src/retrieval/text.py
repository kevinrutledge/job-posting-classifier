"""Format job postings and configure the fast tokenizer for retrieval models.

Kept free of PyTorch and transformers imports so ONNX export parity checks,
offline retrieval evaluations, and the serving image share one text format and
truncation policy.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from encoder.text import MAX_DESCRIPTION

__all__ = ["posting_text", "serving_tokenizer"]


def posting_text(posting: Mapping[str, Any]) -> str:
    """Return a posting's title and description truncated to ``MAX_DESCRIPTION`` characters."""
    return f"{posting['title']}\n{posting['description'][:MAX_DESCRIPTION]}"


def serving_tokenizer(path: Path, max_length: int, pad_token: str) -> Tokenizer:
    """Load ``tokenizer.json`` with ``longest_first`` truncation at ``max_length`` and batch padding."""
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.enable_truncation(max_length=max_length, strategy="longest_first")
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id(pad_token), pad_token=pad_token)
    return tokenizer
