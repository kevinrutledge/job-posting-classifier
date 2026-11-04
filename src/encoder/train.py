"""Fine-tune an Ettin encoder on the Haiku labels in PyTorch, on the Mac's GPU through MPS, and score it.

The model reads what Haiku read, the title and the first 6,000 characters of the description, behind a lane prefix,
so one model answers both the full-time and the internship question. The 68M model at 1,536 tokens ran out of MPS
memory at batch 8, and batch 4 with gradient checkpointing ran slower than batch 2 without it, so it trains at batch 2
in fp32 with 8 accumulated steps, an effective batch of 16. bf16 autocast ran slower on MPS than fp32. The MPS cache is
emptied after each update and each scored batch, since without it the driver's memory grew past 12 GB in 120 steps
while the live tensors stayed near 1 GB, and the Mac swapped. The loss is class-weighted, the checkpoint kept is the
epoch with the best dev PR-AUC, and the decision threshold is the one that maximizes F1 on dev, so no test row sets
anything.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from evaluate.metrics import best_threshold, ranking_metrics
from evaluate.report import Row, format_table, report, split_rows

__all__ = ["main", "model_text", "class_weights", "batches"]

MODEL = "jhu-clsp/ettin-encoder-68m"
MAX_DESCRIPTION = 6000
MAX_LENGTH = 1536
LANE_PREFIX = {"full_time": "Full-time posting.", "internship": "Internship posting."}
BATCH = 2
ACCUMULATE = 8
EPOCHS = 3
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP = 0.06
EVAL_BATCH = 8
LOG_EVERY = 20
SEED = 0


def model_text(row: Row) -> str:
    return f"{LANE_PREFIX[row['lane']]} {row['title']}\n{row['description'][:MAX_DESCRIPTION]}"


def class_weights(rows: list[Row]) -> torch.Tensor:
    """Weight each class by the inverse of its share of train, as the Keras baseline does."""
    positives = sum(row["label"] for row in rows)
    negatives = len(rows) - positives
    return torch.tensor([len(rows) / (2 * negatives), len(rows) / (2 * positives)], dtype=torch.float32)


def batches(rows: list[Row], size: int, shuffle: bool, rng: random.Random) -> list[list[Row]]:
    order = list(range(len(rows)))
    if shuffle:
        rng.shuffle(order)
    return [[rows[i] for i in order[start:start + size]] for start in range(0, len(order), size)]


def encode(tokenizer, rows: list[Row], device: torch.device) -> dict[str, torch.Tensor]:
    encoded = tokenizer([model_text(row) for row in rows], truncation=True, max_length=MAX_LENGTH, padding=True,
                        return_tensors="pt")
    return {key: value.to(device) for key, value in encoded.items()}


@torch.no_grad()
def score(model, tokenizer, rows: list[Row], device: torch.device) -> list[float]:
    """Return the in-reach probability of each row."""
    model.eval()
    scores: list[float] = []
    for chunk in batches(rows, EVAL_BATCH, shuffle=False, rng=random.Random(SEED)):
        logits = model(**encode(tokenizer, chunk, device)).logits
        scores.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
        torch.mps.empty_cache()
    model.train()
    return scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/encoder"))
    parser.add_argument("--out", type=Path, default=Path("data/results/encoder.json"))
    parser.add_argument("--log", type=Path, default=Path("data/results/encoder_steps.jsonl"))
    parser.add_argument("--max-steps", type=int, default=None, help="stop after this many batches, for a timing run")
    args = parser.parse_args(argv)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    device = torch.device("mps")

    train = split_rows(args.dataset, "train")
    dev = split_rows(args.dataset, "dev")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights(train).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    updates = math.ceil(len(train) / BATCH / ACCUMULATE) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP * updates), updates)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    log = args.log.open("w")
    model.train()
    step = 0
    best_pr_auc = -1.0
    epochs_run = 0
    started = time.perf_counter()
    window_start = started
    window_rows = 0
    for epoch in range(EPOCHS):
        for chunk in batches(train, BATCH, shuffle=True, rng=rng):
            labels = torch.tensor([int(row["label"]) for row in chunk], device=device)
            logits = model(**encode(tokenizer, chunk, device)).logits
            loss = loss_fn(logits, labels) / ACCUMULATE
            loss.backward()
            step += 1
            window_rows += len(chunk)
            if step % ACCUMULATE == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                torch.mps.empty_cache()
            if step % LOG_EVERY == 0:
                torch.mps.synchronize()
                now = time.perf_counter()
                entry = {"epoch": epoch, "step": step, "loss": loss.item() * ACCUMULATE,
                         "rows_per_second": window_rows / (now - window_start),
                         "allocated_gb": torch.mps.current_allocated_memory() / 2**30,
                         "driver_gb": torch.mps.driver_allocated_memory() / 2**30}
                log.write(json.dumps(entry) + "\n")
                log.flush()
                print(json.dumps(entry), flush=True)
                window_start = now
                window_rows = 0
            if args.max_steps is not None and step >= args.max_steps:
                break
        epochs_run = epoch + 1
        if args.max_steps is not None and step >= args.max_steps:
            break
        dev_scores = score(model, tokenizer, dev, device)
        dev_pr_auc = ranking_metrics([row["label"] for row in dev], dev_scores).pr_auc or 0.0
        print(json.dumps({"epoch": epoch, "dev_pr_auc": dev_pr_auc}), flush=True)
        if dev_pr_auc > best_pr_auc:
            best_pr_auc = dev_pr_auc
            model.save_pretrained(args.model_dir)
            tokenizer.save_pretrained(args.model_dir)
    log.close()

    elapsed = time.perf_counter() - started
    if args.max_steps is not None:
        print(json.dumps({"steps": step, "seconds": elapsed, "rows_per_second": step * BATCH / elapsed}))
        return 0

    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)

    cache: dict[str, float] = {}

    def scores(rows: list[Row]) -> list[float]:
        missing = [row for row in rows if model_text(row) not in cache]
        for row, value in zip(missing, score(model, tokenizer, missing, device), strict=True):
            cache[model_text(row)] = value
        return [cache[model_text(row)] for row in rows]

    threshold = best_threshold([row["label"] for row in dev], np.array(scores(dev)))

    def predict(rows: list[Row]) -> list[bool]:
        return [value >= threshold for value in scores(rows)]

    results = report(args.dataset, args.evals, predict, scores)
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    run = {
        "model": MODEL,
        "seed": SEED,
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
