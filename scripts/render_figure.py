"""Render the publication-grade SVG summary figure for job-posting-classifier.

Pure Python standard library generator emitting a two-panel figure from the
committed measurements in docs/experiments.md:
  A) Held-out test vs future temporal F1 with 95% bootstrap intervals.
  B) Fitted B-spline years-of-experience log-odds curve exposing the 5->6 yr
     drop (-1.23) and the 9->12 yr teacher-mislabel break (+0.87).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SVG_WIDTH = 960
SVG_HEIGHT = 435
LABEL_CLEARANCE_F1 = 0.008


@dataclass(frozen=True)
class ModelRow:
    name: str
    test_f1: float
    test_low: float | None
    test_high: float | None
    temp_f1: float
    temp_low: float | None
    temp_high: float | None


@dataclass(frozen=True)
class SplinePoint:
    years: int
    log_odds: float


# Committed hard-row measurements from docs/experiments.md (286 test, 1,968 temporal).
MODEL_ROWS: tuple[ModelRow, ...] = (
    ModelRow("Served ONNX bundle", 0.955, 0.934, 0.973, 0.950, 0.941, 0.958),
    ModelRow("Policy logistic", 0.901, None, None, 0.917, None, None),
    ModelRow("TF-IDF logistic", 0.891, None, None, 0.888, None, None),
    ModelRow("Title rule", 0.865, None, None, 0.868, None, None),
)

# Exact decision_function log-odds from saved models/policy_logistic.joblib (neutral flags).
SPLINE_CURVE: tuple[SplinePoint, ...] = (
    SplinePoint(0, 3.140),
    SplinePoint(1, 3.439),
    SplinePoint(2, 3.575),
    SplinePoint(3, 3.467),
    SplinePoint(4, 3.035),
    SplinePoint(5, 2.198),
    SplinePoint(6, 0.949),
    SplinePoint(7, -0.399),
    SplinePoint(8, -1.453),
    SplinePoint(9, -1.917),
    SplinePoint(10, -1.879),
    SplinePoint(11, -1.522),
    SplinePoint(12, -1.031),
)


def clear_label_x(value: float, ci_high: float | None) -> float:
    """Return an F1 x-coordinate strictly past both bar end and upper CI cap."""
    upper = max(value, ci_high) if ci_high is not None else value
    return upper + LABEL_CLEARANCE_F1


def render_svg() -> str:
    """Build the two-panel benchmark + monotonicity probe SVG document."""
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" '
        f'width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" '
        'aria-label="Job posting classifier F1 benchmark and B-spline years monotonicity audit">',
        "  <defs>",
        "    <style>",
        "      .sans { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; }",
        "      .mono { font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "    </style>",
        "  </defs>",
        f'  <rect x="0.5" y="0.5" width="{SVG_WIDTH - 1}" height="{SVG_HEIGHT - 1}" rx="12" '
        'fill="#ffffff" stroke="#e2e8f0" />',
        '  <text x="32" y="34" class="mono" font-size="11" font-weight="600" fill="#1d4ed8">'
        "HARD FULL-TIME ROWS · 286 TEST / 1,968 FUTURE TEMPORAL · MCNEMAR p &lt; 1e-6</text>",
        '  <text x="32" y="59" class="sans" font-size="18" font-weight="700" fill="#0b1220">'
        "Distilled ONNX beats TF-IDF by +0.062 F1; B-spline probe caught teacher mislabels</text>",
    ]

    # Left panel: horizontal F1 bars (x: 162..454, y: 124..340)
    left_x0, left_x1 = 164.0, 456.0
    y_top, y_bottom = 126.0, 338.0
    f1_min, f1_max = 0.78, 1.04

    def map_f1_x(val: float) -> float:
        return left_x0 + ((val - f1_min) / (f1_max - f1_min)) * (left_x1 - left_x0)

    lines.append(
        '  <text x="32" y="92" class="sans" font-size="13" font-weight="700" fill="#0b1220">'
        "A. Hard-row F1 comparison (95% bootstrap CI)</text>"
    )
    lines.extend(
        [
            '  <rect x="32" y="101" width="10" height="10" rx="2" fill="#1d4ed8" />',
            '  <text x="47" y="110" class="sans" font-size="11" fill="#475569">Test (n=286)</text>',
            '  <rect x="132" y="101" width="10" height="10" rx="2" fill="#047857" />',
            '  <text x="147" y="110" class="sans" font-size="11" fill="#475569">Future Temporal (n=1,968)</text>',
        ]
    )

    for tick in (0.80, 0.85, 0.90, 0.95, 1.00):
        tx = map_f1_x(tick)
        lines.append(
            f'  <line x1="{tx:.1f}" y1="{y_top:.1f}" x2="{tx:.1f}" y2="{y_bottom:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3" />'
        )
        lines.append(
            f'  <text x="{tx:.1f}" y="{y_bottom + 16:.1f}" text-anchor="middle" class="mono" font-size="10" fill="#64748b">{tick:.2f}</text>'
        )

    lines.append(
        f'  <line x1="{left_x0:.1f}" y1="{y_top:.1f}" x2="{left_x0:.1f}" y2="{y_bottom:.1f}" stroke="#cbd5e1" />'
    )

    row_step = (y_bottom - y_top) / len(MODEL_ROWS)
    bar_h = 15.0
    gap = 5.0
    for idx, row in enumerate(MODEL_ROWS):
        cy = y_top + row_step * (idx + 0.5)
        lines.append(
            f'  <text x="{left_x0 - 10:.1f}" y="{cy + 4:.1f}" text-anchor="end" class="sans" font-size="11.5" font-weight="600" fill="#0b1220">{row.name}</text>'
        )

        for by, val, low, high, fill in (
            (cy - gap / 2 - bar_h, row.test_f1, row.test_low, row.test_high, "#1d4ed8"),
            (cy + gap / 2, row.temp_f1, row.temp_low, row.temp_high, "#047857"),
        ):
            bx1 = map_f1_x(val)
            lines.append(
                f'  <rect x="{left_x0:.1f}" y="{by:.1f}" width="{bx1 - left_x0:.1f}" height="{bar_h:.1f}" rx="3" fill="{fill}" />'
            )
            mid_y = by + bar_h / 2
            if low is not None and high is not None:
                lx = map_f1_x(low)
                hx = map_f1_x(high)
                lines.append(
                    f'  <line x1="{lx:.1f}" y1="{mid_y:.1f}" x2="{hx:.1f}" y2="{mid_y:.1f}" stroke="#0b1220" stroke-width="1.5" />'
                )
                lines.append(
                    f'  <line x1="{lx:.1f}" y1="{mid_y - 4:.1f}" x2="{lx:.1f}" y2="{mid_y + 4:.1f}" stroke="#0b1220" stroke-width="1.5" />'
                )
                lines.append(
                    f'  <line x1="{hx:.1f}" y1="{mid_y - 4:.1f}" x2="{hx:.1f}" y2="{mid_y + 4:.1f}" stroke="#0b1220" stroke-width="1.5" />'
                )

            label_x = map_f1_x(clear_label_x(val, high))
            lines.append(
                f'  <text x="{label_x:.1f}" y="{mid_y + 3.5:.1f}" text-anchor="start" class="mono" font-size="10.5" font-weight="600" fill="#0b1220">{val:.3f}</text>'
            )

    # Divider
    lines.append('  <line x1="486" y1="86" x2="486" y2="372" stroke="#e2e8f0" />')

    # Right panel: B-spline log-odds curve (x: 546..920, y: 126..338)
    right_x0, right_x1 = 550.0, 918.0
    lo_min, lo_max = -2.4, 4.2

    def map_yr_x(yr: float) -> float:
        return right_x0 + (yr / 12.0) * (right_x1 - right_x0)

    def map_lo_y(lo: float) -> float:
        return y_bottom - ((lo - lo_min) / (lo_max - lo_min)) * (y_bottom - y_top)

    lines.append(
        '  <text x="508" y="92" class="sans" font-size="13" font-weight="700" fill="#0b1220">'
        "B. B-spline years-required log-odds audit</text>"
    )
    lines.append(
        '  <text x="508" y="110" class="sans" font-size="11" fill="#475569">'
        "Red band highlights +0.87 rise from 2/35 teacher mislabels at 11-15 yr</text>"
    )

    # Shaded 9->12 yr anomaly band
    x9 = map_yr_x(9.0)
    x12 = map_yr_x(12.0)
    lines.append(
        f'  <rect x="{x9:.1f}" y="{y_top:.1f}" width="{x12 - x9:.1f}" height="{y_bottom - y_top:.1f}" fill="#dc2626" fill-opacity="0.09" />'
    )

    for tick in (-2.0, 0.0, 2.0, 4.0):
        ty = map_lo_y(tick)
        stroke = "#64748b" if tick == 0.0 else "#e2e8f0"
        dash = ' stroke-dasharray="4 3"' if tick != 0.0 else ' stroke-dasharray="5 3"'
        lines.append(
            f'  <line x1="{right_x0:.1f}" y1="{ty:.1f}" x2="{right_x1:.1f}" y2="{ty:.1f}" stroke="{stroke}"{dash} />'
        )
        lines.append(
            f'  <text x="{right_x0 - 8:.1f}" y="{ty + 4:.1f}" text-anchor="end" class="mono" font-size="10" fill="#64748b">{tick:+.0f}</text>'
        )

    for yr in (0, 2, 4, 6, 8, 10, 12):
        tx = map_yr_x(float(yr))
        lines.append(
            f'  <text x="{tx:.1f}" y="{y_bottom + 16:.1f}" text-anchor="middle" class="mono" font-size="10" fill="#64748b">{yr} yr</text>'
        )

    poly = " ".join(f"{map_yr_x(float(pt.years)):.1f},{map_lo_y(pt.log_odds):.1f}" for pt in SPLINE_CURVE)
    lines.append(f'  <polyline points="{poly}" fill="none" stroke="#1d4ed8" stroke-width="2.5" />')
    for pt in SPLINE_CURVE:
        px = map_yr_x(float(pt.years))
        py = map_lo_y(pt.log_odds)
        fill = "#dc2626" if pt.years >= 9 else "#1d4ed8"
        lines.append(
            f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="3.8" fill="{fill}" stroke="#ffffff" stroke-width="1.2" />'
        )

    # Direct annotations
    lines.append(
        f'  <text x="{map_yr_x(5.6):.1f}" y="{map_lo_y(1.85):.1f}" class="mono" font-size="10.5" font-weight="600" fill="#0b1220">5-&gt;6 yr: -1.25</text>'
    )
    lines.append(
        f'  <text x="{map_yr_x(10.5):.1f}" y="{y_top + 16:.1f}" text-anchor="middle" class="mono" font-size="10" font-weight="600" fill="#dc2626">9-&gt;12 yr</text>'
    )
    lines.append(
        f'  <text x="{map_yr_x(10.5):.1f}" y="{y_top + 29:.1f}" text-anchor="middle" class="mono" font-size="10" font-weight="600" fill="#dc2626">+0.89 noise</text>'
    )
    lines.append(
        f'  <text x="{right_x0 + 4:.1f}" y="{map_lo_y(0.0) - 5:.1f}" class="mono" font-size="9.5" fill="#64748b">50% decision threshold</text>'
    )

    # Bottom method footer
    lines.append(f'  <line x1="32" y1="388" x2="{SVG_WIDTH - 32}" y2="388" stroke="#e2e8f0" />')
    lines.append(
        '  <text x="32" y="411" class="sans" font-size="11.5" fill="#475569">'
        '<tspan font-weight="700" fill="#0b1220">Method: </tspan>'
        "Paired F1 with 95% bootstrap CIs on held-out and future temporal splits (left), "
        "and policy B-spline log-odds across 0-12 yr (right).</text>"
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_path = repo_root / "docs" / "figures" / "benchmark-and-monotonicity.svg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_svg(), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
