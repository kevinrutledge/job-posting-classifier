"""Fine-tune the ModernBERT encoder (``ettin-encoder-68m``) on MPS and report split metrics.

Selects the best checkpoint by dev PR-AUC and chooses the binary decision
threshold at the dev F1 maximum so test splits never influence training or
thresholding. ONNX export and cascade calibration live in sibling modules.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from encoder.text import MAX_LENGTH, model_text
from evaluate.metrics import best_threshold, ranking_metrics
from evaluate.report import Row, format_table, report, split_rows

__all__ = ["batches", "class_weights", "main"]

MODEL = "jhu-clsp/ettin-encoder-68m"

# Batch 2 in fp32 with 8-step accumulation (effective batch 16) avoids MPS OOM at 1,536 tokens.
BATCH = 2
ACCUMULATE = 8
EPOCHS = 3
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP = 0.06
MAX_GRAD_NORM = 1.0
EVAL_BATCH = 8
LOG_EVERY = 20
SEED = 0
BYTES_PER_GIB = 2**30


def class_weights(rows: list[Row]) -> torch.Tensor:
    """Return inverse-frequency class weights matching the Keras baseline."""
    positives = sum(row["label"] for row in rows)
    negatives = len(rows) - positives
    return torch.tensor([len(rows) / (2 * negatives), len(rows) / (2 * positives)], dtype=torch.float32)


def batches(rows: list[Row], size: int, shuffle: bool, rng: random.Random) -> list[list[Row]]:
    """Partition ``rows`` into chunks of at most ``size``, optionally shuffled via ``rng``."""
    order = list(range(len(rows)))
    if shuffle:
        rng.shuffle(order)
    return [[rows[i] for i in order[start : start + size]] for start in range(0, len(order), size)]


def encode(tokenizer: Any, rows: list[Row], device: torch.device) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        [model_text(row) for row in rows],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt",
    )
    return {key: value.to(device) for key, value in encoded.items()}


@torch.no_grad()
def score(model: Any, tokenizer: Any, rows: list[Row], device: torch.device) -> list[float]:
    """Return positive-class probabilities for ``rows``."""
    model.eval()
    scores: list[float] = []
    for chunk in batches(rows, EVAL_BATCH, shuffle=False, rng=random.Random(SEED)):
        logits = model(**encode(tokenizer, chunk, device)).logits
        scores.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
        # Emptying the MPS cache prevents driver memory from climbing past 12 GB during evaluation.
        torch.mps.empty_cache()
    model.train()
    return scores


def train_epoch(
    *,
    epoch: int,
    model: Any,
    tokenizer: Any,
    train_rows: list[Row],
    device: torch.device,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    rng: random.Random,
    log: TextIO,
    step: int,
    max_steps: int | None,
) -> int:
    window_start = time.perf_counter()
    window_rows = 0

    for chunk in batches(train_rows, BATCH, shuffle=True, rng=rng):
        labels = torch.tensor([int(row["label"]) for row in chunk], device=device)
        logits = model(**encode(tokenizer, chunk, device)).logits
        loss = loss_fn(logits, labels) / ACCUMULATE
        loss.backward()
        step += 1
        window_rows += len(chunk)

        if step % ACCUMULATE == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            # Without explicit cache clearing, the MPS driver allocator grows past 12 GB within 120 steps.
            torch.mps.empty_cache()

        if step % LOG_EVERY == 0:
            torch.mps.synchronize()
            now = time.perf_counter()
            entry = {
                "epoch": epoch,
                "step": step,
                "loss": loss.item() * ACCUMULATE,
                "rows_per_second": window_rows / (now - window_start),
                "allocated_gb": torch.mps.current_allocated_memory() / BYTES_PER_GIB,
                "driver_gb": torch.mps.driver_allocated_memory() / BYTES_PER_GIB,
            }
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(json.dumps(entry), flush=True)
            window_start = now
            window_rows = 0

        if max_steps is not None and step >= max_steps:
            break
    return step


def build_cached_scorer(model: Any, tokenizer: Any, device: torch.device) -> Callable[[list[Row]], list[float]]:
    cache: dict[str, float] = {}

    def cached_scores(rows: list[Row]) -> list[float]:
        missing = [row for row in rows if model_text(row) not in cache]
        if missing:
            for row, value in zip(missing, score(model, tokenizer, missing, device), strict=True):
                cache[model_text(row)] = value
        return [cache[model_text(row)] for row in rows]

    return cached_scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/encoder"))
    parser.add_argument("--out", type=Path, default=Path("data/results/encoder.json"))
    parser.add_argument("--log", type=Path, default=Path("data/results/encoder_steps.jsonl"))
    parser.add_argument("--max-steps", type=int, default=None, help="stop after this many batches, for a timing run")
    parser.add_argument("--seed", type=int, default=SEED, help="seed for head initialization and epoch shuffling")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("mps")

    train_rows = split_rows(args.dataset, "train")
    dev_rows = split_rows(args.dataset, "dev")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights(train_rows).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_updates = math.ceil(len(train_rows) / BATCH / ACCUMULATE) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP * total_updates), total_updates)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    model.train()
    step = 0
    best_pr_auc = -1.0
    epochs_run = 0
    started = time.perf_counter()

    with args.log.open("w") as log:
        for epoch in range(EPOCHS):
            step = train_epoch(
                epoch=epoch,
                model=model,
                tokenizer=tokenizer,
                train_rows=train_rows,
                device=device,
                loss_fn=loss_fn,
                optimizer=optimizer,
                scheduler=scheduler,
                rng=rng,
                log=log,
                step=step,
                max_steps=args.max_steps,
            )
            epochs_run = epoch + 1
            if args.max_steps is not None and step >= args.max_steps:
                break

            dev_scores = score(model, tokenizer, dev_rows, device)
            dev_pr_auc = ranking_metrics([row["label"] for row in dev_rows], dev_scores).pr_auc or 0.0
            print(json.dumps({"epoch": epoch, "dev_pr_auc": dev_pr_auc}), flush=True)
            if dev_pr_auc > best_pr_auc:
                best_pr_auc = dev_pr_auc
                model.save_pretrained(args.model_dir)
                tokenizer.save_pretrained(args.model_dir)

    elapsed = time.perf_counter() - started
    if args.max_steps is not None:
        print(json.dumps({"steps": step, "seconds": elapsed, "rows_per_second": step * BATCH / elapsed}))
        return 0

    best_model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)
    cached_scores = build_cached_scorer(best_model, tokenizer, device)
    threshold = best_threshold([row["label"] for row in dev_rows], np.array(cached_scores(dev_rows)))

    def predict(rows: list[Row]) -> list[bool]:
        return [value >= threshold for value in cached_scores(rows)]

    results = report(args.dataset, args.evals, predict, cached_scores)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    run = {
        "model": MODEL,
        "seed": args.seed,
        "fingerprints": manifest["fingerprints"],
        "cutoff": manifest["cutoff"],
        "epochs_run": epochs_run,
        "train_seconds": elapsed,
        "best_dev_pr_auc": best_pr_auc,
        "threshold": threshold,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run, indent=2) + "\n")
    print(f"threshold {threshold:.3f} after {epochs_run} epochs")
    print(format_table(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
