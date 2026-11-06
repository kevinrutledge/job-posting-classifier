"""The text the embedder and the reranker read, and the tokenizer that serves them, with no torch import.

A posting is its title and the first 6,000 characters of its description, the budget the encoder reads, about 1,500
tokens. Each model truncates at its own length, so bge-small-en-v1.5 reads the first 512 tokens of it.
"""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer

from encoder.text import MAX_DESCRIPTION

__all__ = ["posting_text", "serving_tokenizer"]


def posting_text(posting: dict) -> str:
    return f"{posting['title']}\n{posting['description'][:MAX_DESCRIPTION]}"


def serving_tokenizer(path: Path, max_length: int, pad_token: str) -> Tokenizer:
    """Load tokenizer.json, truncating at the model's length, a pair from its longer side.

    A batch pads to its longest row.
    """
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.enable_truncation(max_length=max_length, strategy="longest_first")
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id(pad_token), pad_token=pad_token)
    return tokenizer
