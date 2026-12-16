"""Verify that scalar temperature scaling leaves cascade answered-row sets unchanged.

Recomputes cascade thresholds from cached margins at both the fitted dev
temperature and temperature 1.0, then checks per target, split, and lane that
both temperatures answer identical job URLs.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from encoder.cascade import LANES, TARGETS, cascade_thresholds, fit_temperature, probabilities

__all__ = ["main"]

CACHE = Path("data/results/encoder_margins.json")
OUT = Path("data/results/temperature_order.json")
SCORED_SPLITS = ("test", "temporal_test")


def bands(rows: Sequence[Mapping[str, Any]], temperature: float, low: float, high: float) -> dict[str, int]:
    """Count rows and errors falling into the high and low cascade bands."""
    calibrated = probabilities([row["margin"] for row in rows], temperature)
    high_rows: list[Mapping[str, Any]] = []
    low_rows: list[Mapping[str, Any]] = []

    for row, probability in zip(rows, calibrated, strict=True):
        if probability >= high:
            high_rows.append(row)
        elif probability <= low:
            low_rows.append(row)

    return {
        "high": len(high_rows),
        "high_errors": sum(not row["label"] for row in high_rows),
        "low": len(low_rows),
        "low_errors": sum(row["label"] for row in low_rows),
    }


def answered(rows: Sequence[Mapping[str, Any]], temperature: float, low: float, high: float) -> set[str]:
    """Return job URLs answered (not deferred) under ``(low, high)`` at ``temperature``."""
    calibrated = probabilities([row["margin"] for row in rows], temperature)
    answered_urls: set[str] = set()

    for row, probability in zip(rows, calibrated, strict=True):
        if probability >= high or probability <= low:
            answered_urls.add(row["job_url"])

    return answered_urls


def main() -> int:
    scored = json.loads(CACHE.read_text())
    dev_rows = scored["dev"]
    fitted_temperature = fit_temperature([row["margin"] for row in dev_rows], [row["label"] for row in dev_rows])
    report: dict[str, Any] = {"temperature": fitted_temperature}

    for target in TARGETS:
        for lane in LANES:
            lane_dev = [row for row in dev_rows if row["lane"] == lane]
            dev_margins = [row["margin"] for row in lane_dev]
            dev_labels = [row["label"] for row in lane_dev]

            cuts: dict[str, tuple[float, float, float]] = {}
            for name, temperature in (("fitted", fitted_temperature), ("one", 1.0)):
                dev_probabilities = probabilities(dev_margins, temperature)
                low, high = cascade_thresholds(dev_probabilities, dev_labels, target)
                cuts[name] = (temperature, low, high)

            dev_bands = bands(lane_dev, *cuts["fitted"])
            for split in SCORED_SPLITS:
                split_rows = [row for row in scored[split] if row["lane"] == lane]
                if not split_rows:
                    continue

                answered_sets = {name: answered(split_rows, *cut) for name, cut in cuts.items()}
                report[f"{target}/{split}/{lane}"] = {
                    "answered_fitted": len(answered_sets["fitted"]),
                    "answered_one": len(answered_sets["one"]),
                    "same_rows": answered_sets["fitted"] == answered_sets["one"],
                    "thresholds_fitted": cuts["fitted"][1:],
                    "thresholds_one": cuts["one"][1:],
                    "dev_bands": dev_bands,
                    "bands": bands(split_rows, *cuts["fitted"]),
                }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
