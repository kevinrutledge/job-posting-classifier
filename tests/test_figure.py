"""Verify the README SVG benchmark figure stays aligned with docs/experiments.md."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


def _load_renderer() -> types.ModuleType:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "render_figure.py"
    spec = importlib.util.spec_from_file_location("render_figure", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_svg_figure_matches_committed_artifact_and_clears_ci_whiskers() -> None:
    renderer = _load_renderer()
    svg = renderer.render_svg()

    for expected in ("0.955", "0.950", "0.917", "0.888", "-1.25", "+0.89"):
        assert expected in svg

    for row in renderer.MODEL_ROWS:
        if row.test_high is not None:
            assert renderer.clear_label_x(row.test_f1, row.test_high) > row.test_high
        if row.temp_high is not None:
            assert renderer.clear_label_x(row.temp_f1, row.temp_high) > row.temp_high

    committed = Path(__file__).resolve().parent.parent / "docs" / "figures" / "benchmark-and-monotonicity.svg"
    assert committed.exists()
    assert committed.read_text(encoding="utf-8") == svg
