"""Fine-tune Qwen3-1.7B with LoRA on the chat data through MLX-LM, on the Mac's GPU.

The base is the 4-bit mlx-community checkpoint pinned by revision, so training is QLoRA: the quantized weights stay
frozen and LoRA adapters train on every linear layer of every block, the placement QLoRA found needed to match full
fine-tuning (Dettmers et al., 2023). The loss covers the answer alone, `mask_prompt`, so the model learns to write the
two fields rather than to reproduce postings. The effective batch is 16, the encoder's, as 4 sequences with 4
accumulated steps. Gradient checkpointing stays on, since without it the longest rows run a 16 GB M3 out of GPU memory
at batch 2 and at batch 4. One epoch takes about 11 hours there, and validation reads the whole dev split each time,
so every reported loss is on the same rows.

MLX-LM's `lora.run` builds its own reporting callbacks over the one passed in, so this calls `train_model` directly
with a callback that writes each train and validation report to a JSONL log. `lora.run` also seeds numpy, which orders
the batches, so this seeds it too. A run resumed from saved adapters starts Adam over, since MLX-LM saves no optimizer
state.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from mlx_lm import load
from mlx_lm.lora import CONFIG_DEFAULTS, train_model
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import load_dataset

from finetune.chat import MODEL, REVISION
from finetune.data import MAX_SEQ_LENGTH

__all__ = ["BATCH", "ACCUMULATE", "EPOCHS", "LEARNING_RATE", "LORA", "SEED", "iterations", "settings", "main"]

BATCH = 4
ACCUMULATE = 4
EPOCHS = 1
LEARNING_RATE = 1e-4
LORA = {"rank": 8, "scale": 20.0, "dropout": 0.0}
EVERY_LAYER = -1
SEED = 0


def iterations(rows: int, epochs: int) -> int:
    """Return the batches in the epochs. MLX-LM makes only full batches, so rows % BATCH rows sit out each epoch."""
    return rows // BATCH * epochs


class StepLog(TrainingCallback):
    """Write each MLX-LM report as one JSON line, with the seconds since training started."""

    def __init__(self, path: Path):
        self.file = path.open("w")
        self.started = time.perf_counter()

    def write(self, kind: str, info: dict) -> None:
        entry = {"kind": kind, "seconds": time.perf_counter() - self.started, **info}
        self.file.write(json.dumps(entry) + "\n")
        self.file.flush()
        print(json.dumps(entry), flush=True)

    def on_train_loss_report(self, train_info: dict) -> None:
        self.write("train", train_info)

    def on_val_loss_report(self, val_info: dict) -> None:
        self.write("val", val_info)


def settings(
    model_path: str, data: Path, adapters: Path, iters: int, resume: Path | None = None
) -> types.SimpleNamespace:
    """Return MLX-LM's LoRA arguments, its defaults with this run's settings over them."""
    return types.SimpleNamespace(**{
        **CONFIG_DEFAULTS,
        "model": model_path, "data": str(data), "adapter_path": str(adapters), "train": True,
        "fine_tune_type": "lora", "num_layers": EVERY_LAYER, "lora_parameters": LORA, "mask_prompt": True,
        "batch_size": BATCH, "grad_accumulation_steps": ACCUMULATE, "learning_rate": LEARNING_RATE,
        "iters": iters, "max_seq_length": MAX_SEQ_LENGTH, "grad_checkpoint": True, "seed": SEED,
        "val_batches": -1, "resume_adapter_file": None if resume is None else str(resume),
    })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/finetune"))
    parser.add_argument("--adapters", type=Path, default=Path("models/lora/adapters"))
    parser.add_argument("--log", type=Path, default=Path("data/results/lora_steps.jsonl"))
    parser.add_argument("--resume", type=Path, default=None,
                        help="start from these adapter weights")
    parser.add_argument("--max-steps", type=int, default=None, help="train this many batches rather than the epochs")
    args = parser.parse_args(argv)

    rows = sum(1 for _ in (args.data / "train.jsonl").open())
    iters = args.max_steps if args.max_steps is not None else iterations(rows, EPOCHS)
    run = settings(snapshot_download(MODEL, revision=REVISION), args.data, args.adapters, iters, args.resume)
    loaded = load(run.model)
    model, tokenizer = loaded[0], loaded[1]
    # mlx-lm's own lora.run passes the TokenizerWrapper load returns, which its annotation does not name
    train_set, valid_set, _ = load_dataset(run, tokenizer)  # type: ignore[arg-type]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    log = StepLog(args.log)
    np.random.seed(SEED)
    train_model(run, model, train_set, valid_set, log)
    elapsed = time.perf_counter() - log.started
    print(json.dumps({"iters": iters, "rows": iters * BATCH, "wall_seconds": elapsed}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
