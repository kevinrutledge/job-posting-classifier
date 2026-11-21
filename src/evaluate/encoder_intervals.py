"""Put intervals and paired tests on the encoder's full-time numbers, from the cached scores, with no model run.

The encoder's F1 on the temporal test, the title rule's, and the Keras baseline's each get a bootstrap interval over
duplicate groups, with the paired differences on the same draws. The temporal rows split by whether their employer
posted in training, the slice a reader asks about for a model that might lean on the company. The 0.470 threshold is
refit on bootstrap draws of dev, as train.py fits it, to show how far it moves and what the temporal F1 does at each
refit. On the 117 labeled full-time postings the encoder, Haiku's verdicts from the pipeline's eval, and the title rule
are compared on the same rows, overall and on the titles that name no level.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from baselines.title_rule import names_level, predict
from dataset.backlog import wilson_interval
from encoder.cascade import read_haiku_verdicts
from evaluate.intervals import RESAMPLES, SEED, group_bootstrap, mcnemar, paired_difference
from evaluate.metrics import best_threshold, binary_metrics
from evaluate.report import hand_rows, read_jsonl

__all__ = ["main", "f1_of", "company"]

LANE = "full_time"


def company(name: str | None) -> str:
    return (name or "").strip().lower()


def f1_of(labels: np.ndarray, predictions: np.ndarray) -> float:
    true_positives = float(np.sum(labels & predictions))
    if true_positives == 0:
        return 0.0
    return 2 * true_positives / (float(np.sum(labels)) + float(np.sum(predictions)))


def f1_interval(labels: np.ndarray, predictions: np.ndarray, groups: Sequence[int]) -> dict:
    return group_bootstrap(groups, lambda rows: f1_of(labels[rows], predictions[rows]))


def difference_interval(labels: np.ndarray, first: np.ndarray, second: np.ndarray, groups: Sequence[int]) -> dict:
    return group_bootstrap(groups, lambda rows: f1_of(labels[rows], first[rows]) - f1_of(labels[rows], second[rows]))


def slice_difference(labels: np.ndarray, predictions: np.ndarray, inside: np.ndarray,
                     groups: Sequence[int]) -> Callable[[np.ndarray], float]:
    def statistic(rows: np.ndarray) -> float:
        a = rows[inside[rows]]
        b = rows[~inside[rows]]
        return f1_of(labels[a], predictions[a]) - f1_of(labels[b], predictions[b])
    return statistic


def threshold_stability(dev: list[dict], dev_groups: Sequence[int], temporal_labels: np.ndarray,
                        temporal_probs: np.ndarray) -> dict:
    """Refit the F1-best dev threshold on resampled dev groups and score the temporal test at each refit."""
    labels = np.array([row["label"] for row in dev])
    probs = 1 / (1 + np.exp(-np.array([row["margin"] for row in dev])))
    members: dict[int, list[int]] = {}
    for index, group in enumerate(dev_groups):
        members.setdefault(group, []).append(index)
    keys = sorted(members)
    draws = np.random.default_rng(SEED).integers(0, len(keys), size=(RESAMPLES, len(keys)))
    cuts = []
    temporal_f1 = []
    for draw in draws:
        rows = np.concatenate([members[keys[i]] for i in draw])
        cut = best_threshold(labels[rows].tolist(), probs[rows])
        cuts.append(cut)
        temporal_f1.append(f1_of(temporal_labels, temporal_probs >= cut))
    fitted = best_threshold(labels.tolist(), probs)
    low_cut, high_cut = np.percentile(cuts, [2.5, 97.5])
    between = (temporal_probs >= low_cut) & (temporal_probs < high_cut)
    curve = {}
    for cut in (0.2, 0.3, 0.4, 0.47, 0.5, 0.6, 0.7, 0.8):
        curve[str(cut)] = {"dev_f1": f1_of(labels, probs >= cut), "temporal_f1": f1_of(temporal_labels,
                                                                                        temporal_probs >= cut)}
    return {
        "fitted": fitted,
        "cut_percentiles": dict(zip(("2.5", "25", "50", "75", "97.5"),
                                    np.percentile(cuts, [2.5, 25, 50, 75, 97.5]).tolist(), strict=True)),
        "temporal_f1_percentiles": dict(zip(("2.5", "50", "97.5"),
                                            np.percentile(temporal_f1, [2.5, 50, 97.5]).tolist(), strict=True)),
        "f1_at_cut": curve,
        "temporal_rows_between_cuts": int(between.sum()),
        "temporal_rows": len(temporal_probs),
    }


def pr_auc_drop(test: tuple[np.ndarray, np.ndarray, list[int]], temporal: tuple[np.ndarray, np.ndarray, list[int]]
                ) -> dict:
    """Return each split's PR-AUC and the drop's interval from independent group draws of the two splits."""
    rng = np.random.default_rng(SEED)
    sides = []
    for labels, scores, groups in (test, temporal):
        members: dict[int, list[int]] = {}
        for index, group in enumerate(groups):
            members.setdefault(group, []).append(index)
        keys = sorted(members)
        values = []
        for _ in range(RESAMPLES):
            rows = np.concatenate([members[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
            values.append(float(average_precision_score(labels[rows], scores[rows])))
        sides.append((float(average_precision_score(labels, scores)), np.array(values)))
    drops = sides[0][1] - sides[1][1]
    low, high = np.percentile(drops, [2.5, 97.5])
    return {"test": sides[0][0], "temporal_test": sides[1][0], "drop": sides[0][0] - sides[1][0],
            "low": float(low), "high": float(high)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset"))
    parser.add_argument("--evals", type=Path, default=Path("../job-search-automation/evals"))
    parser.add_argument("--results", type=Path, default=Path("data/results"))
    parser.add_argument("--out", type=Path, default=Path("data/results/encoder_intervals.json"))
    args = parser.parse_args(argv)
    margins = json.loads((args.results / "encoder_margins.json").read_text())
    threshold = json.loads((args.results / "encoder.json").read_text())["threshold"]
    keras = json.loads((args.results / "keras_scores.json").read_text())
    report: dict = {"threshold": threshold, "resamples": RESAMPLES, "seed": SEED}

    records = {r["job_url"]: r for r in read_jsonl(args.dataset / "temporal_test.jsonl") if r["lane"] == LANE}
    rows = [r for r in margins["temporal_test"] if r["lane"] == LANE]
    groups = [records[r["job_url"]]["group"] for r in rows]
    labels = np.array([r["label"] for r in rows])
    probs = 1 / (1 + np.exp(-np.array([r["margin"] for r in rows])))
    encoder = probs >= threshold
    rule = np.array([predict(records[r["job_url"]]["title"], LANE) for r in rows])
    keras_score = {r["job_url"]: r["score"] for r in keras["temporal_test"]}
    tfidf = np.array([keras_score[r["job_url"]] >= keras["threshold"] for r in rows])
    report["temporal_full_time"] = {
        "rows": len(rows), "positives": int(labels.sum()), "groups": len(set(groups)),
        "encoder": {**vars(binary_metrics(labels.tolist(), encoder.tolist())),
                    "f1_interval": f1_interval(labels, encoder, groups)},
        "title_rule": {**vars(binary_metrics(labels.tolist(), rule.tolist())),
                       "f1_interval": f1_interval(labels, rule, groups)},
        "keras": {**vars(binary_metrics(labels.tolist(), tfidf.tolist())),
                  "f1_interval": f1_interval(labels, tfidf, groups)},
        "encoder_minus_rule": difference_interval(labels, encoder, rule, groups),
        "encoder_minus_keras": difference_interval(labels, encoder, tfidf, groups),
        "rule_minus_keras": difference_interval(labels, rule, tfidf, groups),
    }

    train_companies = {company(r["company_name"]) for r in read_jsonl(args.dataset / "train.jsonl")}
    seen = np.array([company(records[r["job_url"]]["company_name"]) in train_companies for r in rows])
    unseen = ~seen
    report["employer_slices"] = {
        "seen_rows": int(seen.sum()), "unseen_rows": int(unseen.sum()),
        "seen_positives": int(labels[seen].sum()), "unseen_positives": int(labels[unseen].sum()),
        "seen_f1": f1_of(labels[seen], encoder[seen]), "unseen_f1": f1_of(labels[unseen], encoder[unseen]),
        "unseen_minus_seen": group_bootstrap(groups, slice_difference(labels, encoder, unseen, groups)),
        "rule_seen_f1": f1_of(labels[seen], rule[seen]), "rule_unseen_f1": f1_of(labels[unseen], rule[unseen]),
    }

    dev_records = {r["job_url"]: r for r in read_jsonl(args.dataset / "dev.jsonl")}
    dev = margins["dev"]
    report["threshold_stability"] = threshold_stability(dev, [dev_records[r["job_url"]]["group"] for r in dev],
                                                        labels, probs)

    test_records = {r["job_url"]: r for r in read_jsonl(args.dataset / "test.jsonl")}
    test_rows = [r for r in margins["test"] if r["lane"] == LANE]
    test_side = (np.array([r["label"] for r in test_rows]), np.array([r["margin"] for r in test_rows]),
                 [test_records[r["job_url"]]["group"] for r in test_rows])
    temporal_side = (labels, np.array([r["margin"] for r in rows]), groups)
    keras_test = {r["job_url"]: r["score"] for r in keras["test"]}
    report["pr_auc_drop"] = {
        "encoder": pr_auc_drop(test_side, temporal_side),
        "keras": pr_auc_drop((test_side[0], np.array([keras_test[r["job_url"]] for r in test_rows]), test_side[2]),
                             (labels, np.array([keras_score[r["job_url"]] for r in rows]), groups)),
    }

    hand = hand_rows(args.evals, "full_time.jsonl", LANE)
    hand_margin = {r["job_url"]: r["margin"] for r in margins["hand/full_time"]}
    hand_labels = np.array([r["label"] for r in hand])
    hand_encoder = np.array([1 / (1 + np.exp(-hand_margin[r["job_url"]])) >= threshold for r in hand])
    haiku = np.array(read_haiku_verdicts(args.results / "haiku_eval_full_time.txt", hand))
    hand_rule = np.array([predict(r["title"], LANE) for r in hand])
    encoder_right = hand_encoder == hand_labels
    haiku_right = haiku == hand_labels
    rule_right = hand_rule == hand_labels
    versus = mcnemar(encoder_right.tolist(), haiku_right.tolist())
    no_level = np.array([not names_level(r["title"]) for r in hand])
    negatives = no_level & ~hand_labels
    positives = int(hand_labels.sum())
    report["hand_full_time"] = {
        "rows": len(hand), "positives": positives,
        "right": {"encoder": int(encoder_right.sum()), "haiku": int(haiku_right.sum()), "rule": int(rule_right.sum())},
        "encoder_vs_haiku": {**versus, **paired_difference(versus["first_only_right"], versus["second_only_right"],
                                                            len(hand))},
        "encoder_vs_rule": mcnemar(encoder_right.tolist(), rule_right.tolist()),
        "recall": {
            "encoder": [int((hand_encoder & hand_labels).sum()), positives,
                        wilson_interval(int((hand_encoder & hand_labels).sum()), positives)],
            "haiku": [int((haiku & hand_labels).sum()), positives, wilson_interval(int((haiku & hand_labels).sum()), positives)],
        },
        "errors": {"encoder": int((~encoder_right).sum()), "haiku": int((~haiku_right).sum()),
                   "shared": int((~encoder_right & ~haiku_right).sum())},
        "no_level": {
            "rows": int(no_level.sum()), "positives": int(hand_labels[no_level].sum()),
            "rule_precision": float(hand_labels[no_level].sum() / no_level.sum()),
            "encoder": vars(binary_metrics(hand_labels[no_level].tolist(), hand_encoder[no_level].tolist())),
            "negatives": int(negatives.sum()),
            "negatives_passed": {"rule": int(hand_rule[negatives].sum()), "encoder": int(hand_encoder[negatives].sum()),
                                 "haiku": int(haiku[negatives].sum()),
                                 "haiku_and_encoder": int((haiku & hand_encoder)[negatives].sum())},
        },
    }
    args.out.write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
