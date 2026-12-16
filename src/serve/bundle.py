"""Assemble the serving bundle directory (``model.onnx``, ``tokenizer.json``, and ``serving.json``).

Reads calibrated thresholds from the cascade report and provenance fields from
the dataset manifest. Only the ``full_time`` lane is cascaded because every
tested internship low band dropped in-reach postings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

__all__ = ["CASCADED_LANES", "TARGET", "main", "model_id", "serving_config", "write_bundle"]

# Cascade error target selected on dev and shipped to production shadow serving.
TARGET = "0.01"
CASCADED_LANES = ("full_time",)

# Read ONNX files in 1 MiB blocks and identify bundles by the first 16 SHA-256 hex chars.
HASH_CHUNK_BYTES = 1 << 20
MODEL_ID_HEX_CHARS = 16


def model_id(onnx: Path) -> str:
    """Return the 16-hex-character SHA-256 prefix of ``onnx``."""
    digest = hashlib.sha256()
    with onnx.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()[:MODEL_ID_HEX_CHARS]


def serving_config(model: str, cascade: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """Build the ``serving.json`` payload combining cascade thresholds with dataset provenance."""
    thresholds = cascade["cascades"][TARGET]["thresholds"]
    lanes: dict[str, dict[str, float]] = {}
    for lane in CASCADED_LANES:
        low, high = thresholds[lane]
        lanes[lane] = {"low": low, "high": high}
    return {
        "model": model,
        "temperature": cascade["temperature"],
        "target_error": float(TARGET),
        "lanes": lanes,
        "fingerprints": manifest["fingerprints"],
        "cutoff": manifest["cutoff"],
    }


def write_bundle(onnx: Path, model_dir: Path, cascade: Path, manifest: Path, out: Path) -> dict[str, Any]:
    """Copy ``model.onnx`` and ``tokenizer.json`` into ``out`` and write ``serving.json``."""
    out.mkdir(parents=True, exist_ok=True)
    bundle_onnx = out / "model.onnx"
    shutil.copyfile(onnx, bundle_onnx)
    shutil.copyfile(model_dir / "tokenizer.json", out / "tokenizer.json")
    config = serving_config(
        model=model_id(bundle_onnx),
        cascade=json.loads(cascade.read_text()),
        manifest=json.loads(manifest.read_text()),
    )
    (out / "serving.json").write_text(json.dumps(config, indent=2) + "\n")
    return config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--onnx", type=Path, default=Path("models/encoder.onnx"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/encoder"))
    parser.add_argument("--cascade", type=Path, default=Path("data/results/cascade.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/dataset/manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("models/serving"))
    args = parser.parse_args(argv)
    config = write_bundle(args.onnx, args.model_dir, args.cascade, args.manifest, args.out)
    print(json.dumps(config, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
