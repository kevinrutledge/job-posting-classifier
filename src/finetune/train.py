"""Fine-tune 4-bit Qwen3-1.7B with QLoRA through MLX-LM on Apple silicon.

Calls ``mlx_lm.lora.train_model`` directly with a JSONL step logger, masking
the prompt so loss covers only the assistant JSON answer, and enabling gradient
checkpointing to fit within 16 GB unified memory. Scoring lives in
``finetune.score``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
from huggingface_hub import snapshot_download
from mlx_lm import load
from mlx_lm.lora import CONFIG_DEFAULTS, train_model
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import load_dataset

from finetune.chat import MODEL, REVISION
from finetune.data import MAX_SEQ_LENGTH

__all__ = ["ACCUMULATE", "BATCH", "EPOCHS", "LEARNING_RATE", "LORA", "SEED", "iterations", "main", "settings"]

# Effective batch size 16 (4 x 4) matches the encoder while staying within 16 GB GPU memory.
BATCH = 4
ACCUMULATE = 4
EPOCHS = 1
LEARNING_RATE = 1e-4
LORA = {"rank": 8, "scale": 20.0, "dropout": 0.0}

# Apply LoRA to every transformer block, matching QLoRA's all-linear-layers recommendation.
EVERY_LAYER = -1
ALL_VAL_BATCHES = -1
SEED = 0


def iterations(rows: int, epochs: int) -> int:
    """Return full-batch training steps across ``epochs`` (MLX-LM drops the trailing partial batch)."""
    return rows // BATCH * epochs


class StepLog(TrainingCallback):
    """Stream each MLX-LM train or validation report to a JSONL file with elapsed seconds."""

    def __init__(self, path: Path) -> None:
        self.file = path.open("w")
        self.started = time.perf_counter()

    def __enter__(self) -> StepLog:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        if not self.file.closed:
            self.file.close()

    def write(self, kind: str, info: dict[str, Any]) -> None:
        entry = {"kind": kind, "seconds": time.perf_counter() - self.started, **info}
        self.file.write(json.dumps(entry) + "\n")
        self.file.flush()
        print(json.dumps(entry), flush=True)

    def on_train_loss_report(self, train_info: dict[str, Any]) -> None:
        self.write("train", train_info)

    def on_val_loss_report(self, val_info: dict[str, Any]) -> None:
        self.write("val", val_info)


def settings(
    model_path: str,
    data: Path,
    adapters: Path,
    iters: int,
    resume: Path | None = None,
) -> types.SimpleNamespace:
    """Build the ``mlx_lm.lora`` configuration namespace with QLoRA defaults overridden."""
    if resume is None:
        resume_adapter_file: str | None = None
    else:
        resume_adapter_file = str(resume)

    return types.SimpleNamespace(
        **{
            **CONFIG_DEFAULTS,
            "model": model_path,
            "data": str(data),
            "adapter_path": str(adapters),
            "train": True,
            "fine_tune_type": "lora",
            "num_layers": EVERY_LAYER,
            "lora_parameters": LORA,
            "mask_prompt": True,
            "batch_size": BATCH,
            "grad_accumulation_steps": ACCUMULATE,
            "learning_rate": LEARNING_RATE,
            "iters": iters,
            "max_seq_length": MAX_SEQ_LENGTH,
            "grad_checkpoint": True,
            "seed": SEED,
            "val_batches": ALL_VAL_BATCHES,
            "resume_adapter_file": resume_adapter_file,
        }
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/finetune"))
    parser.add_argument("--adapters", type=Path, default=Path("models/lora/adapters"))
    parser.add_argument("--log", type=Path, default=Path("data/results/lora_steps.jsonl"))
    parser.add_argument("--resume", type=Path, default=None, help="start from these adapter weights")
    parser.add_argument("--max-steps", type=int, default=None, help="train this many batches rather than the epochs")
    args = parser.parse_args(argv)

    with (args.data / "train.jsonl").open() as train_file:
        row_count = sum(1 for _ in train_file)

    if args.max_steps is not None:
        step_count = args.max_steps
    else:
        step_count = iterations(row_count, EPOCHS)

    model_path = snapshot_download(MODEL, revision=REVISION)
    run = settings(model_path, args.data, args.adapters, step_count, args.resume)
    loaded = load(run.model)
    model, tokenizer = loaded[0], loaded[1]

    # mlx-lm's own lora.run passes the TokenizerWrapper returned by load, which load_dataset's annotation omits.
    train_set, valid_set, _ = load_dataset(run, tokenizer)  # type: ignore[arg-type]

    args.log.parent.mkdir(parents=True, exist_ok=True)
    # Seed NumPy directly because calling train_model bypasses lora.run's batch-shuffling seed.
    np.random.seed(SEED)
    with StepLog(args.log) as log:
        train_model(run, model, train_set, valid_set, log)
        elapsed = time.perf_counter() - log.started

    print(json.dumps({"iters": step_count, "rows": step_count * BATCH, "wall_seconds": elapsed}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
