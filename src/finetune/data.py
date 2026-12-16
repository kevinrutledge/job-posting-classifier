"""Export frozen train and dev splits to MLX-LM chat JSONL files.

Drops any chat exceeding ``MAX_SEQ_LENGTH`` tokens instead of letting MLX-LM
truncate the assistant answer at the tail, and leaves test splits untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from typing import Any

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from evaluate.report import read_jsonl
from finetune.chat import MODEL, REVISION, messages

__all__ = ["FILES", "MAX_SEQ_LENGTH", "main", "write"]

# MLX-LM truncates from the right where the assistant answer sits, so chats over 2,048 tokens are dropped.
MAX_SEQ_LENGTH = 2048

FILES = (("train", "train.jsonl"), ("dev", "valid.jsonl"))


def write(dataset: Path, out: Path, tokenizer: Any) -> dict[str, dict[str, Any]]:
    """Write ``train.jsonl`` and ``valid.jsonl`` under ``out`` and return per-split token stats."""
    out.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict[str, Any]] = {}

    for split, filename in FILES:
        records = read_jsonl(dataset / f"{split}.jsonl")
        kept: list[list[dict[str, str]]] = []
        lengths: list[int] = []
        for record in records:
            chat = messages(record)
            token_count = len(tokenizer.apply_chat_template(chat, tokenize=True, return_dict=False))
            if token_count > MAX_SEQ_LENGTH:
                continue
            kept.append(chat)
            lengths.append(token_count)

        lines = [json.dumps({"messages": chat}) + "\n" for chat in kept]
        (out / filename).write_text("".join(lines))
        stats[split] = {
            "rows": len(kept),
            "left_out": len(records) - len(kept),
            "tokens_median": median(lengths),
            "tokens_max": max(lengths),
            "tokens": sum(lengths),
        }

    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--out", type=Path, default=Path("data/finetune"))
    args = parser.parse_args(argv)

    tokenizer = AutoTokenizer.from_pretrained(snapshot_download(MODEL, revision=REVISION))
    stats = write(args.dataset, args.out, tokenizer)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
