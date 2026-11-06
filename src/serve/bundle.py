"""Write the serving bundle the image copies in, the ONNX model, the tokenizer, and serving.json.

serving.json names the model by the first 16 hex characters of model.onnx's SHA-256, and takes the temperature and the
full-time thresholds from the cascade report at the 1% target, and the label fingerprints and the split cutoff from the
dataset manifest, so a served model names the labels it learned from.
Only the full-time lane is cascaded, since at every target the internship low band dropped in-reach postings and its
high band alone answered under a tenth of the rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

__all__ = ["main", "write_bundle", "serving_config", "model_id", "TARGET", "CASCADED_LANES"]

TARGET = "0.01"
CASCADED_LANES = ("full_time",)


def model_id(onnx: Path) -> str:
    digest = hashlib.sha256()
    with onnx.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def serving_config(model: str, cascade: dict, manifest: dict) -> dict:
    thresholds = cascade["cascades"][TARGET]["thresholds"]
    lanes = {}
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


def write_bundle(onnx: Path, model_dir: Path, cascade: Path, manifest: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(onnx, out / "model.onnx")
    shutil.copyfile(model_dir / "tokenizer.json", out / "tokenizer.json")
    config = serving_config(model_id(out / "model.onnx"), json.loads(cascade.read_text()),
                            json.loads(manifest.read_text()))
    (out / "serving.json").write_text(json.dumps(config, indent=2) + "\n")
    return config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--onnx", type=Path, default=Path("models/encoder.onnx"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/encoder"))
    parser.add_argument("--cascade", type=Path, default=Path("data/results/cascade.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/dataset/manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("models/serving"))
    args = parser.parse_args(argv)
    print(json.dumps(write_bundle(args.onnx, args.model_dir, args.cascade, args.manifest, args.out), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
