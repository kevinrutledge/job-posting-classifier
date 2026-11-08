"""Score Qwen3-1.7B, zero-shot or with LoRA adapters, on the row sets the encoder reports.

Each posting is read once by greedy decoding with thinking off, from the short instruction the training chats end on
or, zero-shot, from the pipeline's own classify prompt. The verdict is the parsed answer, and its score is the
probability of true over true and false at the token after each answer key, `"is_entry_level":`, or the product over
an internship's three answers under the pipeline's prompt, since the pipeline puts one in reach only when all three
are true, so the model reports the ranking metrics the encoder does. An answer that does not parse counts as out of
reach with a score of 0 and is counted under unparsed. A parsed answer missing a key's true or false token, as in a
zero-shot answer written without the space, takes its verdict as its score and is counted under unscored. The
binary metrics are reported twice, on the verdict the model writes and on the score at the F1-best threshold over
dev, the rule the encoder and the baselines report under. Each read is written to a JSONL file beside the result for error analysis, and the result carries the
adapter's size and the seconds a posting takes, prefill included.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from math import prod
from pathlib import Path
from statistics import median, quantiles
from typing import Protocol

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx_lm import load, stream_generate
from mlx_lm.tuner.utils import linear_to_lora_layers

from encoder.text import model_text
from evaluate.metrics import best_threshold
from evaluate.report import HAND_SETS, SPLITS, Row, format_table, read_jsonl, report, split_rows
from finetune.chat import MODEL, REVISION, parse_answer, prompt
from finetune.policy import PolicyPrompt

__all__ = ["VERDICT_KEY", "VERDICT_TOKENS", "Prompting", "Instruction", "Reader", "floor_agreement", "summary", "main"]

VERDICT_KEY = '"is_entry_level":'
VERDICT_TOKENS = {" true": 830, " false": 895}


class Prompting(Protocol):
    max_tokens: int

    def prompt(self, row: Row) -> str: ...

    def keys(self, row: Row) -> tuple[str, ...]: ...

    def parse(self, text: str, row: Row) -> tuple[bool, int | None] | None: ...


class Instruction:
    """The short instruction the LoRA model trains on."""

    max_tokens = 64

    def prompt(self, row: Row) -> str:
        return prompt(row)

    def keys(self, row: Row) -> tuple[str, ...]:
        return (VERDICT_KEY,)

    def parse(self, text: str, row: Row) -> tuple[bool, int | None] | None:
        return parse_answer(text)


def load_model(adapters: Path | None):
    """Load the pinned base, with the LoRA weights in the adapters file when one is named."""
    loaded = load(snapshot_download(MODEL, revision=REVISION))
    model, tokenizer = loaded[0], loaded[1]
    if adapters is not None:
        config = json.loads((adapters.parent / "adapter_config.json").read_text())
        linear_to_lora_layers(model, config["num_layers"], config["lora_parameters"])
        model.load_weights(str(adapters), strict=False)
    model.eval()
    return model, tokenizer


class Reader:
    """Read each posting once and serve the verdicts and scores the report asks for, keyed by the text the model reads."""

    def __init__(self, model, tokenizer, prompting: Prompting) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.prompting = prompting
        self.reads: dict[str, dict] = {}

    def read(self, row: Row) -> dict:
        text = model_text(row)
        if text in self.reads:
            return self.reads[text]
        chat = [{"role": "user", "content": self.prompting.prompt(row)}]
        tokens = self.tokenizer.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False,
                                                    tokenize=True, return_dict=False)
        started = time.perf_counter()
        keys = self.prompting.keys(row)
        answer = ""
        true_at: dict[str, float] = {}
        stream = stream_generate(self.model, self.tokenizer, tokens, max_tokens=self.prompting.max_tokens)
        for response in stream:
            for key in keys:
                at_key = answer.rstrip().endswith(key)
                if key not in true_at and at_key and response.token in VERDICT_TOKENS.values():
                    pair = mx.softmax(response.logprobs[mx.array(list(VERDICT_TOKENS.values()))])
                    true_at[key] = float(pair[0])
            answer += response.text
        seconds = time.perf_counter() - started
        parsed = self.prompting.parse(answer, row)
        score = prod(true_at.values()) if len(true_at) == len(keys) else None
        record = {"job_url": row["job_url"], "lane": row["lane"], "answer": answer, "parsed": parsed is not None,
                  "verdict": parsed[0] if parsed else False, "years_floor": parsed[1] if parsed else None,
                  "score": score, "prompt_tokens": len(tokens), "seconds": seconds}
        if parsed is None:
            record["score"] = 0.0
        elif score is None:
            record["score"] = float(parsed[0])
            record["unscored"] = True
        self.reads[text] = record
        print(json.dumps({key: record[key] for key in ("job_url", "verdict", "years_floor", "score", "seconds")}),
              flush=True)
        return record

    def predict(self, rows: list[Row]) -> list[bool]:
        return [self.read(row)["verdict"] for row in rows]

    def scores(self, rows: list[Row]) -> list[float]:
        return [self.read(row)["score"] for row in rows]


def floor_agreement(reads: dict[str, dict], records: list[dict]) -> dict:
    """Return how often a parsed answer's floor equals the label's, on the full-time records the model read."""
    matched = []
    for record in records:
        read = reads.get(model_text(record))
        if record["lane"] != "full_time" or read is None or not read["parsed"]:
            continue
        matched.append(read["years_floor"] == record["years_floor"])
    return {"rows": len(matched), "agreement": sum(matched) / len(matched) if matched else None}


def summary(reads: dict[str, dict]) -> dict:
    """Return the counts of reads that did not parse or carried no verdict token, and the seconds and prompt tokens."""
    seconds = [read["seconds"] for read in reads.values()]
    return {
        "reads": len(reads),
        "unparsed": sum(not read["parsed"] for read in reads.values()),
        "unscored": sum(read.get("unscored", False) for read in reads.values()),
        "seconds_median": median(seconds),
        "seconds_p95": quantiles(seconds, n=20)[-1] if len(seconds) > 1 else seconds[0],
        "prompt_tokens_median": median(read["prompt_tokens"] for read in reads.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapters", type=Path, default=None, help="an adapters file; the base alone when omitted")
    parser.add_argument("--prompt", choices=("instruction", "policy"), default="instruction",
                        help="the training chats' short instruction, or the pipeline's classify prompt")
    parser.add_argument("--pipeline", type=Path, default=Path("../job-search-automation"))
    parser.add_argument("--splits", nargs="*", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--hand", action="store_true", help="also score the hand-labeled sets")
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    prompting: Prompting = Instruction()
    if args.prompt == "policy":
        prompting = PolicyPrompt(args.pipeline, args.dataset / "manifest.json")
    model, tokenizer = load_model(args.adapters)
    reader = Reader(model, tokenizer, prompting)
    hand_sets = HAND_SETS if args.hand else ()
    dev = split_rows(args.dataset, "dev")
    threshold = best_threshold([row["label"] for row in dev], np.array(reader.scores(dev)))

    def thresholded(rows: list[Row]) -> list[bool]:
        return [value >= threshold for value in reader.scores(rows)]

    results = report(args.dataset, args.evals, reader.predict, reader.scores, splits=args.splits, hand_sets=hand_sets)
    at_threshold = report(args.dataset, args.evals, thresholded, splits=args.splits, hand_sets=hand_sets)
    if isinstance(prompting, PolicyPrompt):
        prompting.close()
    floors = {split: floor_agreement(reader.reads, read_jsonl(args.dataset / f"{split}.jsonl")) for split in args.splits}
    output = {
        "model": MODEL, "revision": REVISION, "prompt": args.prompt,
        "adapters": None if args.adapters is None else str(args.adapters),
        "adapter_bytes": None if args.adapters is None else args.adapters.stat().st_size,
        **summary(reader.reads), "years_floor": floors, "results": results,
        "threshold": threshold, "results_at_threshold": at_threshold,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    reads_path = args.out.with_name(f"{args.out.stem}_reads.jsonl")
    reads_path.write_text("".join(json.dumps(read) + "\n" for read in reader.reads.values()))
    print(format_table(results))
    print(f"at the dev threshold {threshold:.3f}")
    print(format_table(at_threshold))
    return 0


if __name__ == "__main__":
    sys.exit(main())
