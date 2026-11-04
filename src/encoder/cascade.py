"""Calibrate the fine-tuned encoder and choose the thresholds at which it answers a classify read in place of Haiku.

The encoder's logit margin is scaled by one temperature fit on dev, and calibration is reported as the expected
calibration error before and after. A cascade answers a row in reach at or above a high threshold, out of reach at or
below a low one, and sends the rows between to Haiku. For each target error rate the two thresholds are chosen per
lane on dev, as the widest bands whose error on dev stays at or under the target, and the cascade is scored on test,
temporal_test, and the hand-labeled sets. On a Haiku-labeled split a deferred row is Haiku's own answer, so only the
answered rows can err there. On a hand set the deferred rows take Haiku's verdicts from a run of the pipeline's eval
under the current prompt, so the cascade and Haiku alone are scored against the same hand labels.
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

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from encoder.train import EVAL_BATCH, SEED, batches, encode
from evaluate.metrics import binary_metrics
from evaluate.report import HAND_SETS, Row, hand_rows, split_rows

__all__ = [
    "main", "fit_temperature", "calibration_error", "cascade_thresholds", "CascadeResult", "run_cascade",
    "read_haiku_verdicts", "TARGETS",
]

TARGETS = (0.01, 0.02, 0.05)
BINS = 15
LANES = ("full_time", "internship")
SCORED_SPLITS = ("dev", "test", "temporal_test")
DIFFERS = re.compile(r"differs: labeled (in reach|out), read (in reach|out), (\S+)")


def probabilities(margins: Sequence[float], temperature: float) -> list[float]:
    return (1 / (1 + np.exp(-np.asarray(margins, dtype=float) / temperature))).tolist()


def fit_temperature(margins: Sequence[float], labels: Sequence[bool]) -> float:
    """Return the temperature that minimizes the negative log likelihood of the labels."""
    y = np.asarray(labels, dtype=float)

    def nll(temperature: float) -> float:
        p = np.clip(probabilities(margins, temperature), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    return float(minimize_scalar(nll, bounds=(0.05, 50.0), method="bounded").x)


def calibration_error(probs: Sequence[float], labels: Sequence[bool], bins: int = BINS) -> float:
    """Return the expected calibration error over equal-width bins of the in-reach probability."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        if i == bins - 1:
            in_bin = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            in_bin = (p >= edges[i]) & (p < edges[i + 1])
        if in_bin.any():
            total += in_bin.sum() * abs(p[in_bin].mean() - y[in_bin].mean())
    return total / len(p)


def cascade_thresholds(probs: Sequence[float], labels: Sequence[bool], target: float) -> tuple[float, float]:
    """Return the low and high thresholds of the widest bands whose error stays at or under the target.

    The high band is the largest set of top-scored rows whose share of negatives is at or under the target, and the
    low band the largest set of bottom-scored rows whose share of positives is. A band with no qualifying row gets a
    threshold no probability reaches, so the cascade answers nothing on that side.
    """
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=bool)
    order = np.argsort(-p, kind="stable")
    high = math.inf
    errors = 0
    for count, index in enumerate(order, start=1):
        errors += int(not y[index])
        if errors / count <= target:
            high = float(p[index])
    low = -math.inf
    errors = 0
    for count, index in enumerate(order[::-1], start=1):
        errors += int(y[index])
        if errors / count <= target:
            low = float(p[index])
    return low, high


@dataclass(frozen=True)
class CascadeResult:
    rows: int
    answered: int
    coverage: float
    answered_errors: int
    answered_false_negatives: int
    answered_error_rate: float | None


def run_cascade(probs: Sequence[float], labels: Sequence[bool], low: float, high: float,
                deferred: Sequence[bool] | None = None) -> tuple[CascadeResult, list[bool]]:
    """Answer each row from its probability or defer it, and return the tally and the cascade's predictions.

    A deferred row takes its entry in deferred where one is given, and its own label otherwise, which is what Haiku
    answered on a Haiku-labeled split.
    """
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
            if deferred is None:
                predictions.append(label)
            else:
                predictions.append(deferred[i])
            continue
        answered += 1
        if prediction != label:
            errors += 1
            if label:
                false_negatives += 1
        predictions.append(prediction)
    rate = None
    if answered:
        rate = errors / answered
    result = CascadeResult(len(labels), answered, answered / len(labels), errors, false_negatives, rate)
    return result, predictions


def read_haiku_verdicts(path: Path, rows: list[Row]) -> list[bool]:
    """Rebuild Haiku's verdict on each hand-set row from the pipeline eval's output.

    The eval prints a line for every row whose read differs from its label, so a row it does not list was read as
    labeled. The output has to report every row read and none unparsed, or a missing line would pass for agreement.
    """
    text = path.read_text()
    read = re.search(r"read\s+(\d+)", text)
    unparsed = re.search(r"unparsed\s+(\d+)", text)
    if read is None or int(read.group(1)) != len(rows) or unparsed is None or int(unparsed.group(1)) != 0:
        raise ValueError(f"{path} does not report every row read and none unparsed")
    flipped = {match.group(3) for match in DIFFERS.finditer(text)}
    return [not row["label"] if row["job_url"] in flipped else row["label"] for row in rows]


def score_sets(dataset: Path, evals: Path, model_dir: Path, cache: Path) -> dict[str, list[dict]]:
    """Return each scored set's rows with the encoder's logit margin, reading the cache when it exists."""
    if cache.exists():
        return json.loads(cache.read_text())
    device = torch.device("mps")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    sets: dict[str, list[Row]] = {split: split_rows(dataset, split) for split in SCORED_SPLITS}
    for name, lane in HAND_SETS:
        sets[f"hand/{name.removesuffix('.jsonl')}"] = hand_rows(evals, name, lane)
    scored: dict[str, list[dict]] = {}
    with torch.no_grad():
        for name, rows in sets.items():
            out = []
            for chunk in batches(rows, EVAL_BATCH, shuffle=False, rng=random.Random(SEED)):
                logits = model(**encode(tokenizer, chunk, device)).logits
                margins = (logits[:, 1] - logits[:, 0]).tolist()
                for row, margin in zip(chunk, margins, strict=True):
                    out.append({"job_url": row["job_url"], "lane": row["lane"], "label": row["label"],
                                "margin": margin})
                torch.mps.empty_cache()
            scored[name] = out
            print(f"scored {name} {len(out)}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(scored) + "\n")
    return scored


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/encoder"))
    parser.add_argument("--cache", type=Path, default=Path("data/results/encoder_margins.json"))
    parser.add_argument("--haiku", type=Path, default=Path("data/results"),
                        help="the folder holding haiku_eval_<set>.txt from the pipeline's eval")
    parser.add_argument("--out", type=Path, default=Path("data/results/cascade.json"))
    args = parser.parse_args(argv)

    scored = score_sets(args.dataset, args.evals, args.model_dir, args.cache)
    dev = scored["dev"]
    temperature = fit_temperature([r["margin"] for r in dev], [r["label"] for r in dev])

    calibration = {}
    for name in ("test", "temporal_test"):
        margins = [r["margin"] for r in scored[name]]
        labels = [r["label"] for r in scored[name]]
        calibration[name] = {"before": calibration_error(probabilities(margins, 1.0), labels),
                             "after": calibration_error(probabilities(margins, temperature), labels)}

    hand_haiku = {}
    for name, lane in HAND_SETS:
        set_name = name.removesuffix(".jsonl")
        hand_haiku[f"hand/{set_name}"] = read_haiku_verdicts(args.haiku / f"haiku_eval_{set_name}.txt",
                                                             hand_rows(args.evals, name, lane))

    cascades: dict[str, dict] = {}
    for target in TARGETS:
        thresholds = {}
        for lane in LANES:
            lane_dev = [r for r in dev if r["lane"] == lane]
            probs = probabilities([r["margin"] for r in lane_dev], temperature)
            thresholds[lane] = cascade_thresholds(probs, [r["label"] for r in lane_dev], target)
        entry: dict[str, dict] = {"thresholds": {lane: list(pair) for lane, pair in thresholds.items()}}
        for name in ("test", "temporal_test", *hand_haiku):
            for lane in LANES:
                rows = [r for r in scored[name] if r["lane"] == lane]
                if not rows:
                    continue
                probs = probabilities([r["margin"] for r in rows], temperature)
                labels = [r["label"] for r in rows]
                low, high = thresholds[lane]
                if name in hand_haiku:
                    haiku = [v for r, v in zip(scored[name], hand_haiku[name], strict=True) if r["lane"] == lane]
                    result, predictions = run_cascade(probs, labels, low, high, haiku)
                    entry[f"{name}/{lane}"] = {**asdict(result),
                                               "cascade": asdict(binary_metrics(labels, predictions)),
                                               "haiku": asdict(binary_metrics(labels, haiku))}
                else:
                    result, _ = run_cascade(probs, labels, low, high)
                    entry[f"{name}/{lane}"] = asdict(result)
        cascades[str(target)] = entry

    run = {"temperature": temperature, "calibration": calibration, "cascades": cascades}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps({"temperature": temperature, "calibration": calibration}, indent=2))
    for target_key, entry in cascades.items():
        print(f"\ntarget {target_key}  thresholds {entry['thresholds']}")
        for name, value in entry.items():
            if name == "thresholds":
                continue
            line = (f"  {name:<32} coverage {value['coverage']:.3f}  answered {value['answered']:>4}/{value['rows']:<4}"
                    f"  errors {value['answered_errors']:>3}  missed in reach {value['answered_false_negatives']:>3}")
            if "cascade" in value:
                c, h = value["cascade"], value["haiku"]
                line += (f"  cascade p/r {c['precision']:.3f}/{c['recall']:.3f}"
                         f"  haiku p/r {h['precision']:.3f}/{h['recall']:.3f}")
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
