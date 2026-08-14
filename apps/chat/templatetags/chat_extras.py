"""Template helpers for the chat UI.

`render_markdown` turns the synthesizer's markdown answer into HTML so bold, lists, and tables
display properly (instead of literal `**`). The output is sanitized with nh3 before it is marked
safe — the text is our own model's output, but sanitizing it anyway is cheap defense-in-depth and
keeps a stray `<script>` (or a prompt-injected one) from ever reaching the DOM.

`parse_table` reconstructs a real row×column grid from Docling's flattened table serialization
(`"Revenue, FY25A = 130,497. Revenue, FY26E = 206,829. ..."`) so a table source renders as an
actual `<table>` instead of an unreadable run-on string. It is display-only — the stored `content`
is untouched (retrieval still embeds the flattened form); the caller falls back to raw text when a
string doesn't parse as a grid.
"""
from __future__ import annotations

import re

import markdown as md
import nh3
from django import template
from django.utils.html import escape
from django.utils.safestring import mark_safe

register = template.Library()

# Column label = the token just before each ' = ' (after the last ', ' of a "row, col = val" cell).
_COL_RE = re.compile(r",\s*([^,]+?)\s*=")


def _parse_serialized_table(s: str) -> dict | None:
    """Flattened `row, col = value` serialization → {columns, rows} grid, or None if not a grid.

    The columns are a small set that repeats (FY25A/FY26E/FY27E, …); anchoring cell splits on those
    known columns is what lets a row label that itself contains a period ('Adj. EPS') survive. Cell
    values never contain a period-space, so the boundary between a value and the next cell is `. `.
    """
    s = (s or "").strip()
    if not s or "=" not in s:
        return None
    columns: list[str] = []
    for col in (m.strip() for m in _COL_RE.findall(s)):
        if col in columns:  # a repeat means we've cycled back to row 2 → columns are known
            break
        if col:
            columns.append(col)
    if len(columns) < 2:  # 0-1 columns is not a grid worth rendering
        return None
    col_alt = "|".join(re.escape(c) for c in columns)
    cell_re = re.compile(
        r"(.+?),\s*(" + col_alt + r")\s*=\s*(.*?)(?=(?:\.\s+[^=]*?,\s*(?:" + col_alt + r")\s*=)|$)",
        re.S,
    )
    ordered: list[dict] = []
    index: dict[str, int] = {}
    for m in cell_re.finditer(s):
        label = m.group(1).strip().lstrip(". ").strip()
        col = m.group(2).strip()
        val = m.group(3).strip().rstrip(".").strip()
        if not label:
            continue
        if label not in index:
            index[label] = len(ordered)
            ordered.append({"label": label, "by_col": {}})
        ordered[index[label]]["by_col"][col] = val
    if not ordered:
        return None
    rows = []
    for r in ordered:
        cells = [r["by_col"].get(c, "") for c in columns]
        rows.append({"label": r["label"], "cells": cells, "is_header": not any(cells)})
    return {"columns": columns, "rows": rows}


@register.filter(name="parse_table")
def parse_table(content: str):
    """Template filter: {columns, rows} grid for a table `content`, or None to fall back to raw."""
    try:
        return _parse_serialized_table(content)
    except Exception:  # noqa: BLE001 — a parse hiccup must never break message rendering
        return None


def _magnitude(cell: str) -> float | None:
    """A cell as a plain magnitude, or None. Percentages are excluded ON PURPOSE — charting a $
    series and a % series on one axis would mislead. Handles $, thousands commas, (parens)=neg."""
    v = (cell or "").strip()
    if not v or "%" in v or v in {"-", ".", "N/A", "n/a", "NM", "nm"}:
        return None
    neg = v.startswith("(") and v.endswith(")")
    body = re.sub(r"[,$()\s]", "", v)
    try:
        num = float(body)
    except ValueError:
        return None
    return -num if neg else num


def _lead_series(grid: dict) -> tuple[str, list[tuple[str, float]]] | None:
    """The first non-header row with >=2 magnitude cells — the headline metric to chart."""
    for row in grid["rows"]:
        if row.get("is_header"):
            continue
        pts = [(col, m) for col, cell in zip(grid["columns"], row["cells"], strict=False)
               if (m := _magnitude(cell)) is not None]
        if len(pts) >= 2:
            return row["label"], pts[:16]  # cap so a 16-col quarterly table stays legible
    return None


def _bar_chart_svg(title: str, pts: list[tuple[str, float]]) -> str:
    """A compact, theme-aware inline SVG bar chart. Numbers/labels come from our own parsed grid,
    and every text node is escaped — safe to mark_safe (like the market-data charts)."""
    n = len(pts)
    vmax = max((v for _, v in pts), default=1) or 1
    bw, gap, pad_l, pad_r, pad_t, plot_h, pad_b = 40, 14, 8, 8, 20, 116, 40
    width = pad_l + pad_r + n * bw + (n - 1) * gap
    height = pad_t + plot_h + pad_b
    base_y = pad_t + plot_h

    def fmt(v: float) -> str:
        a = abs(v)
        if a >= 1_000_000:
            return f"{v / 1_000_000:.1f}M"
        if a >= 1_000:
            return f"{v / 1000:.1f}k"
        return f"{v:g}"

    parts = [
        f'<svg class="crop-chart" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{escape(title)} bar chart">'
    ]
    x = pad_l
    for label, v in pts:
        bh = max(1, round(plot_h * (v / vmax))) if v > 0 else 1
        y = base_y - bh
        cx = x + bw / 2
        parts.append(
            f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="2" '
            f'fill="var(--accent)" opacity="0.85"/>'
        )
        parts.append(
            f'<text x="{cx}" y="{y - 4}" text-anchor="middle" font-size="9" '
            f'fill="var(--fg)">{escape(fmt(v))}</text>'
        )
        parts.append(
            f'<text x="{cx}" y="{base_y + 12}" text-anchor="end" font-size="8.5" '
            f'fill="var(--muted)" transform="rotate(-35 {cx} {base_y + 12})">{escape(label)}</text>'
        )
        x += bw + gap
    parts.append("</svg>")
    return "".join(parts)


@register.filter(name="table_chart")
def table_chart(content: str):
    """A bar chart of a table's headline numeric row, or "" when nothing chartable is found."""
    try:
        grid = _parse_serialized_table(content)
        series = _lead_series(grid) if grid else None
        if not series:
            return ""
        title, pts = series
        chart = _bar_chart_svg(title, pts)
        return mark_safe(
            f'<figure class="crop-chartwrap"><figcaption class="crop-chartcap">{escape(title)}'
            f'</figcaption>{chart}</figure>'
        )
    except Exception:  # noqa: BLE001 — a chart is a bonus; never break rendering over it
        return ""

# Exactly what a markdown answer needs — nothing that can execute or load remote content.
_ALLOWED_TAGS = {
    "p", "br", "hr", "strong", "em", "b", "i", "u", "s", "code", "pre", "blockquote",
    "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6",
    "table", "thead", "tbody", "tr", "th", "td", "a", "span",
}
_ALLOWED_ATTRS = {"a": {"href", "title"}, "th": {"align"}, "td": {"align"}}


@register.filter(is_safe=True)
def render_markdown(text: str) -> str:
    """Render `text` (markdown) to sanitized HTML, safe to inject into the message body."""
    if not text:
        return ""
    html = md.markdown(str(text), extensions=["extra", "sane_lists"], output_format="html")
    return mark_safe(nh3.clean(html, tags=_ALLOWED_TAGS, attributes=_ALLOWED_ATTRS))
