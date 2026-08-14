"""The deterministic toolbelt — the analysis agent's *entire* capability envelope.

Every tool is pure/DB-backed: the planner may only pick and parameterize these, and the model never
computes a value or draws a pixel itself. Tools return a `Handle` (a labelled, kind-tagged result);
the executor stores handles by step id and resolves `{"$ref": id}` args to `handle.value` before
calling the next tool. Anything not expressible here is declined, not improvised.

Math note: returns are simple (arithmetic) returns off adjusted closes; vol/beta annualize with
√252. Small-N by construction (a few months of one name) — callers state that caveat.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from apps.marketdata.models import PRIMARY_TICKER
from apps.marketdata.prices import adj_series, report_documents
from apps.marketdata.prices import event_study as md_event_study

_ANN = math.sqrt(252)  # trading days/yr → annualization factor for daily vol


@dataclass
class Handle:
    """One tool result. `value` is the machine payload; `summary` is the grounded human string the
    synthesizer quotes; `svg`/`citations` carry chart / corpus provenance."""

    kind: str                                  # series | dates | chunks | scalar | table | chart
    value: Any = None
    label: str = ""
    summary: str = ""
    svg: str | None = None
    citations: list = field(default_factory=list)


# --------------------------------------------------------------------------- helpers (pure math)
def _as_date(x: Any) -> date:
    if isinstance(x, date):
        return x
    if isinstance(x, str):
        return date.fromisoformat(x[:10])
    raise ValueError(f"not a date: {x!r}")


def _one_date(x: Any) -> date:
    """Coerce a date, an ISO string, or a (date, value) row to a date — planners wire all three."""
    return _as_date(x[0] if isinstance(x, (list, tuple)) else x)


def _bound(x: Any, pick) -> date | None:
    """A single start/end bound. Accepts a date-list (e.g. report_dates for 'since the notes') and
    reduces it with `pick` (min for start, max for end) — a common, sensible plan to honor."""
    if x is None:
        return None
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], (list, tuple, date, str)):
        return pick([_one_date(e) for e in x])
    return _one_date(x)


def _pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x * 100:+.{digits}f}%"


def _returns(series: list[tuple[date, float]]) -> list[tuple[date, float]]:
    """Simple daily returns, dated at the later point. Skips zero-price denominators."""
    out = []
    for i in range(1, len(series)):
        p0, (d1, p1) = series[i - 1][1], series[i]
        if p0:
            out.append((d1, p1 / p0 - 1.0))
    return out


def _rvals(series: list[tuple[date, float]]) -> list[float]:
    return [r for _, r in _returns(series)]


# ------------------------------------------------------------------------------- compute op-set
def op_returns(series) -> Handle:
    r = _returns(series)
    return Handle("series", r, "daily returns", f"{len(r)} daily returns")


def op_cumulative_return(series) -> Handle:
    if len(series) < 2:
        return Handle("scalar", None, "cumulative return", "n/a (need ≥2 points)")
    v = series[-1][1] / series[0][1] - 1.0
    return Handle("scalar", v, "cumulative return",
                  f"cumulative return {_pct(v)} ({series[0][0]}→{series[-1][0]})")


def op_drawdown(series) -> Handle:
    peak, under = float("-inf"), []
    for d, p in series:
        peak = max(peak, p)
        under.append((d, p / peak - 1.0 if peak else 0.0))
    max_dd = min((u for _, u in under), default=None)
    cur = under[-1][1] if under else None
    return Handle("series", under, "drawdown (underwater)",
                  f"max drawdown {_pct(max_dd)}, current {_pct(cur)}")


def op_realized_vol(series, window: int = 20) -> Handle:
    rets = _returns(series)
    if len(rets) < window:
        return Handle("series", [], f"{window}d realized vol", f"n/a (need ≥{window} returns)")
    vol = []
    for i in range(window - 1, len(rets)):
        w = [r for _, r in rets[i - window + 1: i + 1]]
        vol.append((rets[i][0], statistics.stdev(w) * _ANN))
    latest = vol[-1][1]
    return Handle("series", vol, f"{window}d realized vol (annualized)",
                  f"latest {window}d realized vol {latest * 100:.1f}%")


def _aligned_returns(series, benchmark_series):
    """Returns of both series over their common trading dates, aligned index-for-index."""
    bm = {d: p for d, p in benchmark_series}
    common = [(d, p) for d, p in series if d in bm]
    ra = _returns(common)
    rb = _returns([(d, bm[d]) for d, _ in common])
    return ra, rb  # same dates, same length


def op_rolling_stat(series, benchmark_series, stat: str = "beta", window: int = 60) -> Handle:
    if stat not in ("beta", "corr"):
        raise ValueError(f"rolling_stat: unknown stat {stat!r}")
    ra, rb = _aligned_returns(series, benchmark_series)
    if len(ra) < window:
        return Handle("series", [], f"rolling {stat}", f"n/a (need ≥{window} common returns)")
    out = []
    for i in range(window - 1, len(ra)):
        a = [r for _, r in ra[i - window + 1: i + 1]]
        b = [r for _, r in rb[i - window + 1: i + 1]]
        cov = statistics.covariance(a, b)
        val = cov / statistics.variance(b) if stat == "beta" else statistics.correlation(a, b)
        out.append((ra[i][0], val))
    return Handle("series", out, f"rolling {window}d {stat} vs benchmark",
                  f"latest {window}d {stat} {out[-1][1]:.2f}")


def op_event_study(ticker, benchmark, dates, windows=(1, 5, 10)) -> Handle:
    dts = [_as_date(d) for d in dates]
    es = md_event_study(str(ticker).upper(), str(benchmark), dts, windows=tuple(windows))
    parts = []
    for w in es["summary"]:
        s = es["summary"][w]
        hit = "n/a" if s["hit_rate"] is None else f"{s['hit_rate'] * 100:.0f}%"
        parts.append(f"+{w}d avg abnormal {_pct(s['avg_abnormal'])} (hit {hit}, n={s['n']})")
    return Handle("table", es, f"event study: {ticker} vs {benchmark}", "; ".join(parts))


def op_extremes(series, n: int = 5, direction: str = "up") -> Handle:
    if direction not in ("up", "down"):
        raise ValueError(f"extremes: direction must be up/down, got {direction!r}")
    rets = _returns(series)
    ranked = sorted(rets, key=lambda dr: dr[1], reverse=(direction == "up"))[:n]
    label = f"{n} biggest {direction}-days"
    body = ", ".join(f"{d} {_pct(r)}" for d, r in ranked)
    return Handle("table", ranked, label, f"{label}: {body}" if ranked else f"{label}: none")


def op_proximity(events, refs, window: int = 2) -> Handle:
    """For each event date, is a reference date within `window` calendar days?"""
    ev_dates = [_as_date(e[0] if isinstance(e, (list, tuple)) else e) for e in events]
    ref_dates = [_as_date(r) for r in refs]
    rows, near = [], 0
    for e in ev_dates:
        gaps = [abs((e - r).days) for r in ref_dates]
        g = min(gaps) if gaps else None
        is_near = g is not None and g <= window
        near += is_near
        rows.append({"date": e.isoformat(), "near": is_near, "gap_days": g})
    return Handle("table", rows, f"proximity (±{window}d)",
                  f"{near}/{len(rows)} events within {window} days of a reference date")


def op_summary_stats(series) -> Handle:
    r = _rvals(series)
    if len(r) < 2:
        return Handle("scalar", {}, "return stats", "n/a (need ≥2 returns)")
    mean, sd = statistics.fmean(r), statistics.stdev(r)
    skew = (statistics.fmean([((x - mean) / sd) ** 3 for x in r]) if sd else 0.0)
    sr = sorted(r)
    p5, p95 = sr[max(0, int(0.05 * len(sr)) - 1)], sr[min(len(sr) - 1, int(0.95 * len(sr)))]
    big = sum(abs(x) > 0.05 for x in r) / len(r)
    stats = {"n": len(r), "ann_vol": sd * _ANN, "skew": skew,
             "worst": min(r), "best": max(r), "p5": p5, "p95": p95, "pct_gt_5pct": big}
    return Handle("scalar", stats, "daily-return stats",
                  f"annualized vol {sd*_ANN*100:.0f}%, {big*100:.0f}% of days moved >±5%, "
                  f"worst {_pct(min(r))}, best {_pct(max(r))}")


def op_range_position(series) -> Handle:
    if not series:
        return Handle("scalar", {}, "range position", "n/a")
    last = series[-1][1]
    lo = min(p for _, p in series)
    hi = max(p for _, p in series)
    pct = (last - lo) / (hi - lo) if hi > lo else None
    return Handle("scalar", {"last": last, "low": lo, "high": hi, "pct_in_range": pct},
                  "position in range",
                  f"last ${last:,.2f}; {'n/a' if pct is None else f'{pct*100:.0f}%'} of the "
                  f"${lo:,.2f}–${hi:,.2f} range")


COMPUTE_OPS = {
    "returns": op_returns, "cumulative_return": op_cumulative_return, "drawdown": op_drawdown,
    "realized_vol": op_realized_vol, "rolling_stat": op_rolling_stat, "event_study": op_event_study,
    "extremes": op_extremes, "proximity": op_proximity, "summary_stats": op_summary_stats,
    "range_position": op_range_position,
}


# ------------------------------------------------------------------------------- worker tools
def compute(op: str, **inputs) -> Handle:
    """Dispatch to a closed op. Unknown op raises (the executor declines gracefully)."""
    if op not in COMPUTE_OPS:
        raise ValueError(f"compute: unknown op {op!r}")
    return COMPUTE_OPS[op](**inputs)


def get_series(ticker: str, start=None, end=None) -> Handle:
    s = adj_series(str(ticker).upper(), _bound(start, min), _bound(end, max))
    label = f"{str(ticker).upper()} adjusted price"
    if not s:
        return Handle("series", [], label, f"no price data for {ticker}")
    return Handle("series", s, label, f"{len(s)} bars, {s[0][0]}→{s[-1][0]}")


def report_dates(publisher=None, doc_type=None) -> Handle:
    docs = report_documents(PRIMARY_TICKER)
    if publisher:
        docs = docs.filter(publisher=publisher)
    if doc_type:
        docs = docs.filter(doc_type=doc_type)
    dates = [d.publication_date for d in docs]
    who = publisher or "all"
    return Handle("dates", dates, f"{who} report dates", f"{len(dates)} research-note dates")


def search_corpus(query: str, publisher=None, doc_type=None, k: int = 6, embedder=None) -> Handle:
    from apps.retrieval.query_analysis import QuerySpec
    from apps.retrieval.tools import search_semantic

    spec = QuerySpec(search_query=query, publisher=publisher, doc_type=doc_type)
    hits = search_semantic(query, spec, final_k=k, embedder=embedder)
    chunks = [{"chunk_id": h.chunk_id, "citation": h.citation, "text": h.content[:600]}
              for h in hits]
    cites = [{"chunk_id": h.chunk_id, "citation": h.citation, "modality": h.modality,
              "page": h.metadata.get("page"), "asset": h.metadata.get("asset")} for h in hits]
    return Handle("chunks", chunks, f"corpus: {query[:40]}", f"{len(chunks)} cited chunks",
                  citations=cites)


def make_chart(series, markers=None, overlay=None, overlay_label=None, rebased=False,
               title=None, y_prefix="$") -> Handle:
    from apps.marketdata.chart import line_chart
    from apps.marketdata.chart import rebase as rebase_series

    if not series:
        return Handle("chart", None, title or "chart", "no data to chart",
                      svg=line_chart([], label=title or "series"))
    # A valid overlay is a price series [(date, value), ...]. If the planner passed bare dates
    # (e.g. report_dates) as the overlay, it meant markers — fold them in, not a second line.
    if overlay and not isinstance(overlay[0], (list, tuple)):
        markers = list(markers or []) + list(overlay)
        overlay = None
    prim = rebase_series(series) if rebased else series
    over = rebase_series(overlay) if (overlay and rebased) else overlay
    # Markers may be bare dates (report_dates) or (date, value) rows (e.g. extremes) — accept both.
    marks = [_one_date(m) for m in markers] if markers else None
    svg = line_chart(prim, label=title or "series", markers=marks, overlay=over,
                     overlay_label=overlay_label, y_prefix=("" if rebased else y_prefix))
    return Handle("chart", None, title or "chart", "chart rendered", svg=svg)


# Registry the executor dispatches through — the agent's whole surface area.
TOOLS = {
    "search_corpus": search_corpus,
    "get_series": get_series,
    "report_dates": report_dates,
    "compute": compute,
    "make_chart": make_chart,
}
