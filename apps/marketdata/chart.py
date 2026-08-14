"""Inline SVG line charts — rendered server-side, no charting dependency.

Returned as a trusted SVG string and injected into the page directly (it is our own output, so it
bypasses the nh3 sanitizer that scrubs model text — see apps/chat). Colors come from CSS variables
with sane fallbacks, so the same markup adapts to the page's light/dark theme.

`line_chart` draws one price line (optionally a rebased benchmark overlay) with dots + faint
verticals marking research-report dates — the "price with a marker each time a note dropped" visual.
"""
from __future__ import annotations

import bisect
from datetime import date
from html import escape

_W, _H = 720, 300
_L, _R, _T, _B = 52, 14, 16, 30  # plot padding (left holds y-labels, bottom holds x-labels)
_PLOT_W, _PLOT_H = _W - _L - _R, _H - _T - _B

# Theme-aware colors — CSS vars (defined by the page for light/dark) with static fallbacks.
_LINE = "var(--chart-line,#5b8cff)"
_LINE2 = "var(--chart-line-2,#9aa4b2)"
_MARK = "var(--chart-marker,#e0a100)"
_GRID = "var(--chart-grid,#e2e6ee)"
_AXIS = "var(--chart-axis,#8a94a6)"


def _domain(lo: float, hi: float) -> tuple[float, float]:
    if lo == hi:  # flat series — pad so it doesn't collapse to a line at the edge
        pad = abs(lo) * 0.05 or 1.0
        return lo - pad, hi + pad
    margin = (hi - lo) * 0.08
    return lo - margin, hi + margin


def _fmt(v: float, prefix: str) -> str:
    return f"{prefix}{v:,.0f}" if abs(v) >= 10 else f"{prefix}{v:,.2f}"


def _points(series, x_of, y_of) -> str:
    return " ".join(f"{x_of(d):.1f},{y_of(v):.1f}" for d, v in series)


def line_chart(
    series: list[tuple[date, float]],
    *,
    label: str,
    markers: list[date] | None = None,
    overlay: list[tuple[date, float]] | None = None,
    overlay_label: str | None = None,
    y_prefix: str = "$",
) -> str:
    """Render a line chart to SVG. `overlay` is drawn dashed (already in comparable units)."""
    if not series:
        return '<svg viewBox="0 0 720 60" role="img" aria-label="no data"></svg>'

    dates = [d for d, _ in series]
    o_min, o_max = dates[0].toordinal(), dates[-1].toordinal()
    span = (o_max - o_min) or 1
    vals = [v for _, v in series] + ([v for _, v in overlay] if overlay else [])
    v_lo, v_hi = _domain(min(vals), max(vals))
    v_span = (v_hi - v_lo) or 1

    def x_of(d: date) -> float:
        return _L + (d.toordinal() - o_min) / span * _PLOT_W

    def y_of(v: float) -> float:
        return _T + (v_hi - v) / v_span * _PLOT_H

    parts = [
        f'<svg viewBox="0 0 {_W} {_H}" role="img" aria-label="{escape(label)} price chart" '
        f'style="width:100%;height:auto;display:block;font:11px system-ui,sans-serif" '
        f'xmlns="http://www.w3.org/2000/svg">'
    ]

    # y gridlines + labels
    for i in range(5):
        v = v_lo + (v_hi - v_lo) * i / 4
        y = y_of(v)
        parts.append(
            f'<line x1="{_L}" y1="{y:.1f}" x2="{_W - _R}" y2="{y:.1f}" '
            f'stroke="{_GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{_L - 6}" y="{y + 3:.1f}" text-anchor="end" '
            f'fill="{_AXIS}">{_fmt(v, y_prefix)}</text>'
        )

    # x labels (start / mid / end)
    for d in (dates[0], dates[len(dates) // 2], dates[-1]):
        parts.append(
            f'<text x="{x_of(d):.1f}" y="{_H - 10}" text-anchor="middle" '
            f'fill="{_AXIS}">{d.isoformat()}</text>'
        )

    # report-date markers (faint verticals + dots on the price line)
    for m in markers or []:
        mx = x_of(m)
        i = min(bisect.bisect_left(dates, m), len(series) - 1)
        my = y_of(series[i][1])
        parts.append(
            f'<line x1="{mx:.1f}" y1="{_T}" x2="{mx:.1f}" y2="{_T + _PLOT_H}" '
            f'stroke="{_MARK}" stroke-width="1" opacity="0.35"/>'
        )
        parts.append(
            f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="3" fill="{_MARK}"/>'
        )

    if overlay:
        parts.append(
            f'<polyline points="{_points(overlay, x_of, y_of)}" fill="none" '
            f'stroke="{_LINE2}" stroke-width="1.5" stroke-dasharray="4 3"/>'
        )
    parts.append(
        f'<polyline points="{_points(series, x_of, y_of)}" fill="none" '
        f'stroke="{_LINE}" stroke-width="2"/>'
    )

    # legend
    lx, ly = _L + 4, _T + 12
    parts.append(f'<rect x="{lx}" y="{ly - 8}" width="10" height="3" fill="{_LINE}"/>')
    parts.append(f'<text x="{lx + 14}" y="{ly - 4}" fill="{_AXIS}">{escape(label)}</text>')
    if overlay and overlay_label:
        parts.append(
            f'<rect x="{lx + 90}" y="{ly - 8}" width="10" height="3" fill="{_LINE2}"/>'
        )
        parts.append(
            f'<text x="{lx + 104}" y="{ly - 4}" fill="{_AXIS}">{escape(overlay_label)}</text>'
        )
    if markers:
        parts.append(f'<circle cx="{lx + 200}" cy="{ly - 6}" r="3" fill="{_MARK}"/>')
        parts.append(
            f'<text x="{lx + 208}" y="{ly - 4}" fill="{_AXIS}">research note</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def rebase(series: list[tuple[date, float]], base: float = 100.0) -> list[tuple[date, float]]:
    """Rebase a series to `base` at its first point — for comparable stock-vs-benchmark overlays."""
    if not series:
        return series
    p0 = series[0][1] or 1.0
    return [(d, v / p0 * base) for d, v in series]
