"""Compare the LoRA model and the encoder on the same rows, from their stored reads, with no model run.

lora.json and encoder.json report each model's metrics apart. Two models read on the same postings are compared by the
rows where they split, so this pairs the LoRA model's written verdict and the encoder's thresholded score on the
full-time temporal test, with an exact McNemar test and a Wald interval on the difference. The LoRA reads are stored once
per distinct model text under the first url that carried it, so a row is matched to its read by its text. On the test split's
internships it bootstraps each model's F1 and the paired difference over duplicate groups, and refits each threshold
on the dev internships alone, to show how much of the internship gap a lane threshold closes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from encoder.text import model_text
from evaluate.encoder_intervals import f1_of
from evaluate.intervals import group_bootstrap, mcnemar, paired_difference
from evaluate.metrics import best_threshold
from evaluate.report import HAND_SETS, SPLITS, hand_rows, read_jsonl, split_rows

__all__ = ["main"]

RESAMPLES = 10000


def reads_by_url(path: Path, text_of: dict[str, str]) -> dict[str, dict]:
    """Return the stored read for every url whose model text was read, a twin taking its first copy's read."""
    by_text = {text_of[record["job_url"]]: record for record in read_jsonl(path)}
    return {url: by_text[text] for url, text in text_of.items() if text in by_text}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--out", type=Path, default=Path("data/results/lora_paired.json"))
    args = parser.parse_args(argv)
    margins = json.loads((args.results / "encoder_margins.json").read_text())
    encoder_threshold = json.loads((args.results / "encoder.json").read_text())["threshold"]
    lora_threshold = json.loads((args.results / "lora.json").read_text())["threshold"]
    text_of = {row["job_url"]: model_text(row) for split in SPLITS for row in split_rows(args.dataset, split)}
    for name, lane in HAND_SETS:
        text_of.update({row["job_url"]: model_text(row) for row in hand_rows(args.evals, name, lane)})
    lora = reads_by_url(args.results / "lora_reads.jsonl", text_of)
    dev_lora = reads_by_url(args.results / "lora_dev_0001400_reads.jsonl", text_of)
    report: dict = {"encoder_threshold": encoder_threshold, "lora_threshold": lora_threshold, "resamples": RESAMPLES}

    rows = [r for r in margins["temporal_test"] if r["lane"] == "full_time"]
    labels = np.array([r["label"] for r in rows])
    encoder = 1 / (1 + np.exp(-np.array([r["margin"] for r in rows]))) >= encoder_threshold
    verdict = np.array([bool(lora[r["job_url"]]["verdict"]) for r in rows])
    scored = np.array([lora[r["job_url"]]["score"] for r in rows]) >= lora_threshold
    for name, lora_prediction in (("verdict", verdict), ("at_threshold", scored)):
        test = mcnemar((lora_prediction == labels).tolist(), (encoder == labels).tolist())
        report[f"temporal_full_time_{name}"] = {
            "rows": len(rows), "lora_right": int((lora_prediction == labels).sum()),
            "encoder_right": int((encoder == labels).sum()), **test,
            **paired_difference(test["first_only_right"], test["second_only_right"], len(rows)),
        }
    errors = int((encoder != labels).sum())
    report["independent_overlap"] = errors * int((verdict != labels).sum()) / len(rows)

    groups_of = {r["job_url"]: r["group"] for r in read_jsonl(args.dataset / "test.jsonl")}
    interns = [r for r in margins["test"] if r["lane"] == "internship"]
    intern_labels = np.array([r["label"] for r in interns])
    intern_margin = np.array([r["margin"] for r in interns])
    intern_lora = np.array([lora[r["job_url"]]["score"] for r in interns])
    groups = [groups_of[r["job_url"]] for r in interns]
    lora_pred = intern_lora >= lora_threshold
    encoder_pred = 1 / (1 + np.exp(-intern_margin)) >= encoder_threshold
    report["test_internship"] = {
        "rows": len(interns), "positives": int(intern_labels.sum()),
        "lora": {"called": int(lora_pred.sum()), "right": int((lora_pred & intern_labels).sum()),
                 "f1": group_bootstrap(groups, lambda i: f1_of(intern_labels[i], lora_pred[i]), RESAMPLES)},
        "encoder": {"called": int(encoder_pred.sum()), "right": int((encoder_pred & intern_labels).sum()),
                    "f1": group_bootstrap(groups, lambda i: f1_of(intern_labels[i], encoder_pred[i]), RESAMPLES)},
        "encoder_minus_lora": group_bootstrap(
            groups, lambda i: f1_of(intern_labels[i], encoder_pred[i]) - f1_of(intern_labels[i], lora_pred[i]),
            RESAMPLES),
        "top_verdict_score": float(intern_lora.max()),
    }

    dev_interns = [r for r in margins["dev"] if r["lane"] == "internship"]
    dev_labels = [r["label"] for r in dev_interns]
    lane_encoder = best_threshold(dev_labels, 1 / (1 + np.exp(-np.array([r["margin"] for r in dev_interns]))))
    lane_lora = best_threshold(dev_labels, np.array([dev_lora[r["job_url"]]["score"] for r in dev_interns]))
    lane_lora_pred = intern_lora >= lane_lora
    lane_encoder_pred = 1 / (1 + np.exp(-intern_margin)) >= lane_encoder
    report["lane_thresholds"] = {
        "dev_internships": len(dev_interns),
        "encoder": {"threshold": lane_encoder, "test_f1": f1_of(intern_labels, lane_encoder_pred)},
        "lora": {"threshold": lane_lora, "called": int(lane_lora_pred.sum()),
                 "right": int((lane_lora_pred & intern_labels).sum()), "test_f1": f1_of(intern_labels, lane_lora_pred)},
    }
    report["dev_curve"] = {}
    for name in ("base", "0001000", "0001200", "0001400", "finish"):
        stored = json.loads((args.results / f"lora_dev_{name}.json").read_text())["results"]
        report["dev_curve"][name] = {
            lane: {key: stored[f"dev/{lane}"].get(key) for key in ("accuracy", "recall", "roc_auc")}
            for lane in ("full_time", "internship")
        }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
