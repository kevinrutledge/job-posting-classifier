"""Test whether the served encoder leans on the employer's name, by changing the name and measuring the margin.

The input carries no company field, so the name reaches the model only where the title or description says it. For
each full-time temporal test posting whose employer also posted in training and whose text names it, the name is
replaced, everywhere it appears, by another training employer's name drawn with a fixed seed, and separately masked
as "the company". As the control, a token the label should also ignore, the posting's city from its dedup key, is
replaced by another posting's city wherever the text names it. The label should move under none of these, so the
report compares the margin shifts of the swap and the mask with the control's, and counts how many decisions cross
the F1 threshold and how many cascade decisions change. It runs the serving ONNX bundle on CPU, so the original margin
is recomputed on the same runtime the swapped ones use.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from encoder.text import model_text
from evaluate.report import read_jsonl
from serve.model import Classifier, decide

__all__ = ["main", "replace_all"]

LANE = "full_time"
SEED = 0
MASK = "the company"


def replace_all(text: str, old: str, new: str) -> str:
    return re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", lambda _: new, text, flags=re.IGNORECASE)


def names(text: str, name: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, flags=re.IGNORECASE) is not None


def shift_summary(original: np.ndarray, changed: np.ndarray, threshold_margin: float, low: float, high: float,
                  temperature: float) -> dict:
    shifts = changed - original
    crossed = int(np.sum((original >= threshold_margin) != (changed >= threshold_margin)))
    before = [decide(float(1 / (1 + np.exp(-m / temperature))), low, high) for m in original]
    after = [decide(float(1 / (1 + np.exp(-m / temperature))), low, high) for m in changed]
    return {
        "rows": len(shifts), "mean_abs_shift": float(np.mean(np.abs(shifts))),
        "median_abs_shift": float(np.median(np.abs(shifts))),
        "p95_abs_shift": float(np.percentile(np.abs(shifts), 95)), "max_abs_shift": float(np.max(np.abs(shifts))),
        "mean_shift": float(np.mean(shifts)), "crossed_threshold": crossed,
        "cascade_changed": sum(a != b for a, b in zip(before, after, strict=True)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--bundle", type=Path, default=Path("models/serving"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--out", type=Path, default=Path("data/results/name_swap.json"))
    args = parser.parse_args(argv)
    classifier = Classifier(args.bundle, args.threads)
    temperature = classifier.config["temperature"]
    low, high = classifier.config["lanes"][LANE]["low"], classifier.config["lanes"][LANE]["high"]
    probability = json.loads((args.results / "encoder.json").read_text())["threshold"]
    threshold_margin = float(np.log(probability / (1 - probability)))

    train_names = sorted({r["company_name"] for r in read_jsonl(args.dataset / "train.jsonl") if r["company_name"]})
    seen = {name.strip().lower() for name in train_names}
    rows = [r for r in read_jsonl(args.dataset / "temporal_test.jsonl") if r["lane"] == LANE]
    cities = sorted({r["dedup_key"].split("|")[2] for r in rows if r["dedup_key"].count("|") >= 2})
    rng = random.Random(SEED)
    candidates: list[dict[str, Any]] = []
    skipped = {"unseen_employer": 0, "name_not_in_text": 0}
    for row in rows:
        name = (row["company_name"] or "").strip()
        if name.lower() not in seen:
            skipped["unseen_employer"] += 1
            continue
        text = model_text(row)
        if not names(text, name):
            skipped["name_not_in_text"] += 1
            continue
        other = rng.choice([n for n in train_names if n.strip().lower() != name.lower()])
        city = row["dedup_key"].split("|")[2] if row["dedup_key"].count("|") >= 2 else ""
        control = None
        if city and city != "remote" and names(text, city):
            control = replace_all(text, city, rng.choice([c for c in cities if c not in (city, "remote")]))
        candidates.append({"row": row, "text": text, "swap": replace_all(text, name, other),
                           "mask": replace_all(text, name, MASK), "control": control})
    print(f"{len(candidates)} postings to score, skipped {skipped}", flush=True)

    original = np.array(classifier.margins([c["text"] for c in candidates]))
    swapped = np.array(classifier.margins([c["swap"] for c in candidates]))
    masked = np.array(classifier.margins([c["mask"] for c in candidates]))
    with_control = [i for i, c in enumerate(candidates) if c["control"] is not None]
    controlled: np.ndarray = np.array(classifier.margins([candidates[i]["control"] for i in with_control]))
    labels = np.array([c["row"]["is_entry_level"] for c in candidates])

    def right(margins: np.ndarray) -> int:
        return int(np.sum((margins >= threshold_margin) == labels))

    report = {
        "skipped": skipped, "postings": len(candidates), "seed": SEED, "threads": args.threads,
        "threshold_margin": threshold_margin,
        "swap": shift_summary(original, swapped, threshold_margin, low, high, temperature),
        "mask": shift_summary(original, masked, threshold_margin, low, high, temperature),
        "control_rows": len(with_control),
        "control": shift_summary(original[with_control], controlled, threshold_margin, low, high, temperature),
        "swap_on_control_rows": shift_summary(original[with_control], swapped[with_control], threshold_margin, low,
                                              high, temperature),
        "right_at_threshold": {"original": right(original), "swap": right(swapped), "mask": right(masked)},
        "largest_swaps": [
            {"title": candidates[i]["row"]["title"], "company": candidates[i]["row"]["company_name"],
             "shift": float(swapped[i] - original[i])}
            for i in np.argsort(-np.abs(swapped - original))[:5]
        ],
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
