"""Write the frozen train and dev splits as the chat JSONL MLX-LM's LoRA trainer reads, train.jsonl and valid.jsonl.

MLX-LM cuts a sequence longer than its `max_seq_length` at the end, where the answer sits, so a row whose chat runs
past `MAX_SEQ_LENGTH` tokens is left out rather than trained on a cut answer. In train that is two Gridcare postings
whose descriptions open with a base64 image, about 4,000 tokens each. The splits are read as they were exported, so
every test row stays out of training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import median

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from evaluate.report import read_jsonl
from finetune.chat import MODEL, REVISION, messages

__all__ = ["MAX_SEQ_LENGTH", "FILES", "write", "main"]

MAX_SEQ_LENGTH = 2048
FILES = (("train", "train.jsonl"), ("dev", "valid.jsonl"))


def write(dataset: Path, out: Path, tokenizer) -> dict:
    """Write each split's chats under out and return each one's row count, the rows left out, and its token lengths."""
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split, name in FILES:
        kept = []
        lengths = []
        records = read_jsonl(dataset / f"{split}.jsonl")
        for record in records:
            chat = messages(record)
            length = len(tokenizer.apply_chat_template(chat, tokenize=True, return_dict=False))
            if length > MAX_SEQ_LENGTH:
                continue
            kept.append(chat)
            lengths.append(length)
        (out / name).write_text("".join(json.dumps({"messages": chat}) + "\n" for chat in kept))
        stats[split] = {"rows": len(kept), "left_out": len(records) - len(kept), "tokens_median": median(lengths),
                        "tokens_max": max(lengths), "tokens": sum(lengths)}
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
