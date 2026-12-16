"""Score Qwen3-1.7B zero-shot or with LoRA adapters on dataset splits and hand sets.

Runs greedy decoding with thinking disabled, computes ranking scores from the
``" true"`` vs. ``" false"`` softmax probability at each verdict key, reports
both written-verdict and dev-thresholded metrics, and writes per-read JSONL
records for paired analysis. Training lives in ``finetune.train``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from math import prod
from pathlib import Path
from statistics import median, quantiles
from typing import Any, Protocol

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

__all__ = [
    "Instruction",
    "Prompting",
    "Reader",
    "VERDICT_KEY",
    "VERDICT_TOKENS",
    "floor_agreement",
    "main",
    "summary",
]

VERDICT_KEY = '"is_entry_level":'

# Qwen3 tokenizer IDs for space-prefixed JSON booleans immediately following a colon.
VERDICT_TOKENS = {" true": 830, " false": 895}

# 20-quantile split yields the 95th percentile as its final cut point.
P95_QUANTILE_GROUPS = 20


class Prompting(Protocol):
    max_tokens: int

    def prompt(self, row: Row) -> str: ...

    def keys(self, row: Row) -> tuple[str, ...]: ...

    def parse(self, text: str, row: Row) -> tuple[bool, int | None] | None: ...


class Instruction:
    """Compact instruction prompt used by the LoRA training chats."""

    max_tokens = 64

    def prompt(self, row: Row) -> str:
        return prompt(row)

    def keys(self, row: Row) -> tuple[str, ...]:
        return (VERDICT_KEY,)

    def parse(self, text: str, row: Row) -> tuple[bool, int | None] | None:
        return parse_answer(text)


def load_model(adapters: Path | None) -> tuple[Any, Any]:
    """Load the pinned 4-bit base model and attach LoRA weights when ``adapters`` is given."""
    loaded = load(snapshot_download(MODEL, revision=REVISION))
    model, tokenizer = loaded[0], loaded[1]

    if adapters is not None:
        config = json.loads((adapters.parent / "adapter_config.json").read_text())
        linear_to_lora_layers(model, config["num_layers"], config["lora_parameters"])
        model.load_weights(str(adapters), strict=False)

    model.eval()
    return model, tokenizer


class Reader:
    """Cache one greedy generation per unique posting text and serve verdicts and scores."""

    def __init__(self, model: Any, tokenizer: Any, prompting: Prompting) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.prompting = prompting
        self.reads: dict[str, dict[str, Any]] = {}

    def read(self, row: Row) -> dict[str, Any]:
        """Generate or retrieve the cached verdict, years floor, and probability score for ``row``."""
        text = model_text(row)
        if text in self.reads:
            return self.reads[text]

        chat = [{"role": "user", "content": self.prompting.prompt(row)}]
        tokens = self.tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=False,
        )

        started = time.perf_counter()
        keys = self.prompting.keys(row)
        verdict_token_ids = list(VERDICT_TOKENS.values())
        answer_text = ""
        true_probability_by_key: dict[str, float] = {}

        stream = stream_generate(self.model, self.tokenizer, tokens, max_tokens=self.prompting.max_tokens)
        for response in stream:
            for key in keys:
                at_key = answer_text.rstrip().endswith(key)
                if key not in true_probability_by_key and at_key and response.token in verdict_token_ids:
                    pair_probabilities = mx.softmax(response.logprobs[mx.array(verdict_token_ids)])
                    true_probability_by_key[key] = float(pair_probabilities[0])
            answer_text += response.text
        elapsed_seconds = time.perf_counter() - started

        parsed = self.prompting.parse(answer_text, row)
        if parsed is None:
            verdict = False
            years_floor: int | None = None
            ranking_score = 0.0
            unscored = False
        else:
            verdict, years_floor = parsed
            if len(true_probability_by_key) == len(keys):
                ranking_score = prod(true_probability_by_key.values())
                unscored = False
            else:
                ranking_score = float(verdict)
                unscored = True

        record: dict[str, Any] = {
            "job_url": row["job_url"],
            "lane": row["lane"],
            "answer": answer_text,
            "parsed": parsed is not None,
            "verdict": verdict,
            "years_floor": years_floor,
            "score": ranking_score,
            "prompt_tokens": len(tokens),
            "seconds": elapsed_seconds,
        }
        if unscored:
            record["unscored"] = True

        self.reads[text] = record
        log_entry = {key: record[key] for key in ("job_url", "verdict", "years_floor", "score", "seconds")}
        print(json.dumps(log_entry), flush=True)
        return record

    def predict(self, rows: list[Row]) -> list[bool]:
        return [bool(self.read(row)["verdict"]) for row in rows]

    def scores(self, rows: list[Row]) -> list[float]:
        return [float(self.read(row)["score"]) for row in rows]


def floor_agreement(reads: Mapping[str, Mapping[str, Any]], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return exact years-floor agreement over parsed full-time records present in ``reads``."""
    matched: list[bool] = []
    for record in records:
        read = reads.get(model_text(record))
        if record["lane"] != "full_time" or read is None or not read["parsed"]:
            continue
        matched.append(read["years_floor"] == record["years_floor"])

    if matched:
        agreement: float | None = sum(matched) / len(matched)
    else:
        agreement = None
    return {"rows": len(matched), "agreement": agreement}


def summary(reads: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize read count, parse/score failures, latency percentiles, and median prompt length."""
    seconds = [float(read["seconds"]) for read in reads.values()]
    if len(seconds) > 1:
        p95_seconds = quantiles(seconds, n=P95_QUANTILE_GROUPS)[-1]
    else:
        p95_seconds = seconds[0]

    return {
        "reads": len(reads),
        "unparsed": sum(not read["parsed"] for read in reads.values()),
        "unscored": sum(bool(read.get("unscored", False)) for read in reads.values()),
        "seconds_median": median(seconds),
        "seconds_p95": p95_seconds,
        "prompt_tokens_median": median(read["prompt_tokens"] for read in reads.values()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--adapters", type=Path, default=None, help="an adapters file; the base alone when omitted")
    parser.add_argument(
        "--prompt",
        choices=("instruction", "policy"),
        default="instruction",
        help="the training chats' short instruction, or the pipeline's classify prompt",
    )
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

    try:
        model, tokenizer = load_model(args.adapters)
        reader = Reader(model, tokenizer, prompting)
        hand_sets = HAND_SETS if args.hand else ()
        dev_rows = split_rows(args.dataset, "dev")
        dev_labels = [row["label"] for row in dev_rows]
        threshold = best_threshold(dev_labels, np.array(reader.scores(dev_rows)))

        def thresholded(rows: list[Row]) -> list[bool]:
            return [value >= threshold for value in reader.scores(rows)]

        results = report(args.dataset, args.evals, reader.predict, reader.scores, splits=args.splits, hand_sets=hand_sets)
        at_threshold = report(args.dataset, args.evals, thresholded, splits=args.splits, hand_sets=hand_sets)
    finally:
        if isinstance(prompting, PolicyPrompt):
            prompting.close()

    floors = {split: floor_agreement(reader.reads, read_jsonl(args.dataset / f"{split}.jsonl")) for split in args.splits}
    if args.adapters is None:
        adapters_path: str | None = None
        adapter_bytes: int | None = None
    else:
        adapters_path = str(args.adapters)
        adapter_bytes = args.adapters.stat().st_size

    output = {
        "model": MODEL,
        "revision": REVISION,
        "prompt": args.prompt,
        "adapters": adapters_path,
        "adapter_bytes": adapter_bytes,
        **summary(reader.reads),
        "years_floor": floors,
        "results": results,
        "threshold": threshold,
        "results_at_threshold": at_threshold,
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
