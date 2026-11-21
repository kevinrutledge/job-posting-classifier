"""Check whether temperature scaling changes which rows the cascade answers.

The cascade picks each band's threshold on dev from rows sorted by probability, and dividing the margin by a positive
temperature keeps that order, so the bands should cut the same dev rows and answer the same test rows at any
temperature. This reruns the cascade from the cached margins at the fitted temperature and at 1 and compares the
answered rows one by one, with each band's size and errors on dev and on the scored split.
"""

import json
from pathlib import Path

from encoder.cascade import LANES, TARGETS, cascade_thresholds, fit_temperature, probabilities

__all__ = ["main"]

CACHE = Path("data/results/encoder_margins.json")
OUT = Path("data/results/temperature_order.json")


def bands(rows: list[dict], temperature: float, low: float, high: float) -> dict[str, int]:
    probs = probabilities([r["margin"] for r in rows], temperature)
    high_rows = [r for r, p in zip(rows, probs, strict=True) if p >= high]
    low_rows = [r for r, p in zip(rows, probs, strict=True) if p <= low]
    return {"high": len(high_rows), "high_errors": sum(not r["label"] for r in high_rows),
            "low": len(low_rows), "low_errors": sum(r["label"] for r in low_rows)}


def answered(rows: list[dict], temperature: float, low: float, high: float) -> set[str]:
    probs = probabilities([r["margin"] for r in rows], temperature)
    return {r["job_url"] for r, p in zip(rows, probs, strict=True) if p >= high or p <= low}


def main() -> int:
    scored = json.loads(CACHE.read_text())
    dev = scored["dev"]
    fitted = fit_temperature([r["margin"] for r in dev], [r["label"] for r in dev])
    report: dict[str, object] = {"temperature": fitted}
    for target in TARGETS:
        for lane in LANES:
            lane_dev = [r for r in dev if r["lane"] == lane]
            labels = [r["label"] for r in lane_dev]
            cuts = {}
            for name, temperature in (("fitted", fitted), ("one", 1.0)):
                probs = probabilities([r["margin"] for r in lane_dev], temperature)
                cuts[name] = (temperature, *cascade_thresholds(probs, labels, target))
            dev_bands = bands(lane_dev, *cuts["fitted"])
            for split in ("test", "temporal_test"):
                rows = [r for r in scored[split] if r["lane"] == lane]
                if not rows:
                    continue
                sets = {name: answered(rows, *cut) for name, cut in cuts.items()}
                report[f"{target}/{split}/{lane}"] = {
                    "answered_fitted": len(sets["fitted"]),
                    "answered_one": len(sets["one"]),
                    "same_rows": sets["fitted"] == sets["one"],
                    "thresholds_fitted": cuts["fitted"][1:],
                    "thresholds_one": cuts["one"][1:],
                    "dev_bands": dev_bands,
                    "bands": bands(rows, *cuts["fitted"]),
                }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
