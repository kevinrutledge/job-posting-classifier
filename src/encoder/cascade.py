"""Calibrate encoder margins by temperature scaling and select per-lane cascade thresholds.

Fits a single scalar temperature on dev, chooses the widest low/high probability
bands whose dev error stays at or below each target error rate, and evaluates
the resulting cascade on test, temporal_test, and hand-labeled evaluation sets.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from encoder.train import EVAL_BATCH, SEED, batches, encode
from evaluate.metrics import binary_metrics, calibration_error
from evaluate.report import HAND_SETS, Row, hand_rows, split_rows

__all__ = [
    "TARGETS",
    "CascadeResult",
    "cascade_thresholds",
    "fit_temperature",
    "main",
    "read_haiku_verdicts",
    "run_cascade",
]

TARGETS = (0.01, 0.02, 0.05)
ECE_BINS = 15
LANES = ("full_time", "internship")
SCORED_SPLITS = ("dev", "test", "temporal_test")

# Bounded search bracket for scalar temperature scaling and numerical floor for log-loss.
MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 50.0
PROBABILITY_EPS = 1e-12

DIFFERS = re.compile(r"differs: labeled (in reach|out), read (in reach|out), (\S+)")


@dataclass(frozen=True)
class CascadeResult:
    rows: int
    answered: int
    coverage: float
    answered_errors: int
    answered_false_negatives: int
    answered_error_rate: float | None


def probabilities(margins: Sequence[float], temperature: float) -> list[float]:
    scaled = np.asarray(margins, dtype=float) / temperature
    return (1.0 / (1.0 + np.exp(-scaled))).tolist()


def fit_temperature(margins: Sequence[float], labels: Sequence[bool]) -> float:
    """Return the scalar temperature minimizing binary negative log-likelihood on ``margins``."""
    targets = np.asarray(labels, dtype=float)

    def negative_log_likelihood(temperature: float) -> float:
        probs = np.clip(probabilities(margins, temperature), PROBABILITY_EPS, 1.0 - PROBABILITY_EPS)
        return float(-np.mean(targets * np.log(probs) + (1.0 - targets) * np.log(1.0 - probs)))

    result = minimize_scalar(
        negative_log_likelihood,
        bounds=(MIN_TEMPERATURE, MAX_TEMPERATURE),
        method="bounded",
    )
    return float(result.x)


def cascade_thresholds(probs: Sequence[float], labels: Sequence[bool], target: float) -> tuple[float, float]:
    """Return ``(low, high)`` thresholds for the widest bands whose error stays at or below ``target``.

    If no prefix meets ``target``, the corresponding threshold stays at ``-inf``
    or ``+inf`` so the cascade defers every row on that side.
    """
    prob_array = np.asarray(probs, dtype=float)
    label_array = np.asarray(labels, dtype=bool)
    descending = np.argsort(-prob_array, kind="stable")

    high = math.inf
    high_errors = 0
    for count, index in enumerate(descending, start=1):
        high_errors += int(not label_array[index])
        if high_errors / count <= target:
            high = float(prob_array[index])

    low = -math.inf
    low_errors = 0
    for count, index in enumerate(descending[::-1], start=1):
        low_errors += int(label_array[index])
        if low_errors / count <= target:
            low = float(prob_array[index])

    return low, high


def run_cascade(
    probs: Sequence[float],
    labels: Sequence[bool],
    low: float,
    high: float,
    deferred: Sequence[bool] | None = None,
) -> tuple[CascadeResult, list[bool]]:
    """Apply ``(low, high)`` bands to ``probs``, using ``deferred`` (or ``labels``) on deferred rows."""
    predictions: list[bool] = []
    answered = 0
    errors = 0
    false_negatives = 0

    for i, (prob, label) in enumerate(zip(probs, labels, strict=True)):
        if prob >= high:
            prediction = True
        elif prob <= low:
            prediction = False
        else:
            predictions.append(label if deferred is None else deferred[i])
            continue

        answered += 1
        if prediction != label:
            errors += 1
            if label:
                false_negatives += 1
        predictions.append(prediction)

    error_rate = errors / answered if answered > 0 else None
    result = CascadeResult(
        rows=len(labels),
        answered=answered,
        coverage=answered / len(labels),
        answered_errors=errors,
        answered_false_negatives=false_negatives,
        answered_error_rate=error_rate,
    )
    return result, predictions


def read_haiku_verdicts(path: Path, rows: list[Row]) -> list[bool]:
    """Reconstruct per-row Haiku verdicts from a pipeline eval summary, verifying zero unparsed rows."""
    text = path.read_text()
    read_match = re.search(r"read\s+(\d+)", text)
    unparsed_match = re.search(r"unparsed\s+(\d+)", text)
    if (
        read_match is None
        or int(read_match.group(1)) != len(rows)
        or unparsed_match is None
        or int(unparsed_match.group(1)) != 0
    ):
        raise ValueError(f"{path} does not report every row read and none unparsed")
    flipped_urls = {match.group(3) for match in DIFFERS.finditer(text)}
    return [not row["label"] if row["job_url"] in flipped_urls else row["label"] for row in rows]


def score_sets(dataset: Path, evals: Path, model_dir: Path, cache: Path) -> dict[str, list[dict[str, Any]]]:
    """Return cached or freshly computed encoder logit margins for every split and hand-labeled set."""
    if cache.exists():
        return dict(json.loads(cache.read_text()))

    device = torch.device("mps")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    sets: dict[str, list[Row]] = {split: split_rows(dataset, split) for split in SCORED_SPLITS}
    for name, lane in HAND_SETS:
        sets[f"hand/{name.removesuffix('.jsonl')}"] = hand_rows(evals, name, lane)

    scored: dict[str, list[dict[str, Any]]] = {}
    with torch.no_grad():
        for name, rows in sets.items():
            entries: list[dict[str, Any]] = []
            for chunk in batches(rows, EVAL_BATCH, shuffle=False, rng=random.Random(SEED)):
                logits = model(**encode(tokenizer, chunk, device)).logits
                margins = (logits[:, 1] - logits[:, 0]).tolist()
                for row, margin in zip(chunk, margins, strict=True):
                    entries.append(
                        {
                            "job_url": row["job_url"],
                            "lane": row["lane"],
                            "label": row["label"],
                            "margin": margin,
                        }
                    )
                torch.mps.empty_cache()
            scored[name] = entries
            print(f"scored {name} {len(entries)}", flush=True)

    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(scored) + "\n")
    return scored


def evaluate_target_cascade(
    scored: dict[str, list[dict[str, Any]]],
    hand_haiku: dict[str, list[bool]],
    temperature: float,
    target: float,
) -> dict[str, Any]:
    dev_rows = scored["dev"]
    thresholds: dict[str, tuple[float, float]] = {}
    for lane in LANES:
        lane_dev = [row for row in dev_rows if row["lane"] == lane]
        probs = probabilities([row["margin"] for row in lane_dev], temperature)
        thresholds[lane] = cascade_thresholds(probs, [row["label"] for row in lane_dev], target)

    entry: dict[str, Any] = {"thresholds": {lane: list(bounds) for lane, bounds in thresholds.items()}}
    for name in ("test", "temporal_test", *hand_haiku):
        for lane in LANES:
            lane_rows = [row for row in scored[name] if row["lane"] == lane]
            if not lane_rows:
                continue
            probs = probabilities([row["margin"] for row in lane_rows], temperature)
            labels = [row["label"] for row in lane_rows]
            low, high = thresholds[lane]
            if name in hand_haiku:
                haiku = [
                    verdict
                    for row, verdict in zip(scored[name], hand_haiku[name], strict=True)
                    if row["lane"] == lane
                ]
                result, predictions = run_cascade(probs, labels, low, high, haiku)
                entry[f"{name}/{lane}"] = {
                    **asdict(result),
                    "cascade": asdict(binary_metrics(labels, predictions)),
                    "haiku": asdict(binary_metrics(labels, haiku)),
                }
            else:
                result, _ = run_cascade(probs, labels, low, high)
                entry[f"{name}/{lane}"] = asdict(result)
    return entry


def print_cascade_summary(cascades: dict[str, dict[str, Any]]) -> None:
    for target_key, entry in cascades.items():
        print(f"\ntarget {target_key}  thresholds {entry['thresholds']}")
        for name, value in entry.items():
            if name == "thresholds":
                continue
            line = (
                f"  {name:<32} coverage {value['coverage']:.3f}  "
                f"answered {value['answered']:>4}/{value['rows']:<4}  "
                f"errors {value['answered_errors']:>3}  "
                f"missed in reach {value['answered_false_negatives']:>3}"
            )
            if "cascade" in value:
                cascade_metrics, haiku_metrics = value["cascade"], value["haiku"]
                line += (
                    f"  cascade p/r {cascade_metrics['precision']:.3f}/{cascade_metrics['recall']:.3f}"
                    f"  haiku p/r {haiku_metrics['precision']:.3f}/{haiku_metrics['recall']:.3f}"
                )
            print(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/encoder"))
    parser.add_argument("--cache", type=Path, default=Path("data/results/encoder_margins.json"))
    parser.add_argument(
        "--haiku",
        type=Path,
        default=Path("data/results"),
        help="folder containing haiku_eval_<set>.txt from the pipeline eval",
    )
    parser.add_argument("--out", type=Path, default=Path("data/results/cascade.json"))
    args = parser.parse_args(argv)

    scored = score_sets(args.dataset, args.evals, args.model_dir, args.cache)
    dev_rows = scored["dev"]
    temperature = fit_temperature([row["margin"] for row in dev_rows], [row["label"] for row in dev_rows])

    calibration: dict[str, dict[str, float]] = {}
    for name in ("test", "temporal_test"):
        margins = [row["margin"] for row in scored[name]]
        labels = [row["label"] for row in scored[name]]
        calibration[name] = {
            "before": calibration_error(probabilities(margins, 1.0), labels, ECE_BINS),
            "after": calibration_error(probabilities(margins, temperature), labels, ECE_BINS),
        }

    hand_haiku: dict[str, list[bool]] = {}
    for name, lane in HAND_SETS:
        set_name = name.removesuffix(".jsonl")
        verdicts_path = args.haiku / f"haiku_eval_{set_name}.txt"
        hand_haiku[f"hand/{set_name}"] = read_haiku_verdicts(verdicts_path, hand_rows(args.evals, name, lane))

    cascades = {
        str(target): evaluate_target_cascade(scored, hand_haiku, temperature, target)
        for target in TARGETS
    }
    run = {"temperature": temperature, "calibration": calibration, "cascades": cascades}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps({"temperature": temperature, "calibration": calibration}, indent=2))
    print_cascade_summary(cascades)
    return 0


if __name__ == "__main__":
    sys.exit(main())
