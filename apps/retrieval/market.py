"""Market-data handler — the price side of the read path (sibling of compare.py).

Answers a routed `market_data` query by computing the numbers and chart **deterministically** (the
authoritative source of truth) and letting the LLM only *narrate* them in one grounded sentence. The
displayed figures never come from the model. Prices are Yahoo Finance — a labelled external source,
never conflated with the cited research corpus.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from apps.marketdata.chart import line_chart, rebase
from apps.marketdata.models import BENCHMARKS, DEFAULT_BENCHMARK, PRIMARY_TICKER
from apps.marketdata.prices import adj_series, event_study, report_documents

MARKET_SOURCE = "Yahoo Finance"
_WINDOWS = (1, 5, 10)


@dataclass
class MarketResult:
    text: str
    chart_svg: str | None = None
    citations: list[dict] = field(default_factory=list)
    market_source: str | None = MARKET_SOURCE
    abstained: bool = False


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f}%"


def _narrate(provider, stats_lines: list[str]) -> str:
    """One short, grounded sentence. Uses ONLY the computed figures; empty string on any failure.

    The user's raw request is deliberately NOT passed in — a "show me a chart" phrasing made the
    model disclaim ("I can't draw a chart"), even though the chart is rendered beside this text.
    """
    context = (
        "Computed market figures (use ONLY these; invent no numbers):\n" + "\n".join(stats_lines)
    )
    try:
        lead = provider.answer(
            "A price chart is already shown to the user. In ONE plain sentence for a portfolio "
            "manager, give the key takeaway from these figures. No preamble, no disclaimers, and "
            "do not mention charts or your own capabilities.",
            context,
        )
        return lead.strip()
    except Exception:
        return ""


def _event_study_body(es: dict, publisher: str | None = None) -> tuple[str, list[str]]:
    bench = BENCHMARKS.get(es["benchmark"], es["benchmark"])
    whose = f"{publisher}'s" if publisher else "its"
    # Blank line after the header so python-markdown renders the following "-" lines as a list.
    lines = [f"**NVDA after {whose} research reports — market-adjusted vs {bench}:**", ""]
    stat_lines = []
    for w in _WINDOWS:
        s = es["summary"][w]
        avg, hit, n = _pct(s["avg_abnormal"]), s["hit_rate"], s["n"]
        hit_s = "n/a" if hit is None else f"{hit * 100:.0f}%"
        lines.append(f"- **+{w}d:** avg abnormal {avg}, positive {hit_s} of the time (n={n})")
        stat_lines.append(f"+{w}d abnormal {avg}, hit rate {hit_s}, n={n}")
    return "\n".join(lines), stat_lines


def answer_market(provider, query: str, plan, *, diag: dict | None = None) -> MarketResult:
    """Produce a chart + a grounded, cited market answer, or abstain if there is no price data."""
    ticker = (plan.ticker or PRIMARY_TICKER).upper()
    kind = plan.market_kind or "chart"
    spec = plan.spec

    # Use the publisher / date bounds the router already extracted. Without this the only inputs
    # that vary are ticker and kind — and since the corpus is NVDA-only, EVERY market question
    # rendered a byte-identical chart over all 34 notes, and the event study averaged over all of
    # them no matter which firm was asked about.
    publisher = spec.publisher
    docs = list(report_documents(ticker, publisher=publisher))
    if publisher and not docs:
        publisher = None  # that firm has no dated notes — mark them all rather than none
        docs = list(report_documents(ticker))
    report_dates = [d.publication_date for d in docs]

    default_start = (min(report_dates) - timedelta(days=30)) if report_dates else None
    start, end = (spec.date_from or default_start), spec.date_to
    series = adj_series(ticker, start=start, end=end)
    date_relaxed = False
    if not series and (spec.date_from or spec.date_to):
        # A mis-parsed window must not turn an answerable question into "no price data" — relax the
        # dates only, exactly as the corpus path does (tools.search_semantic).
        date_relaxed = True
        start, end = default_start, None
        series = adj_series(ticker, start=start, end=end)

    if diag is not None:
        diag.update(ticker=ticker, kind=kind, n_bars=len(series), n_reports=len(report_dates),
                    publisher=publisher, date_relaxed=date_relaxed)

    if not series:
        return MarketResult(
            text=(f"I don't have price data for **{ticker}** — the pull covers "
                  f"{', '.join(sorted(BENCHMARKS.values()))} plus the corpus tickers."),
            abstained=True, chart_svg=None,
        )

    span = f"{series[0][0].isoformat()} → {series[-1][0].isoformat()}"
    whose = f"{publisher} " if publisher else ""
    plural = "s" if len(report_dates) != 1 else ""
    provenance = (
        f"*Prices: {MARKET_SOURCE} (adjusted close), {span}."
        + (f" Markers = {len(report_dates)} {whose}research note{plural} "
           f"({report_dates[0]}–{report_dates[-1]})." if report_dates else "")
        + (" Requested date window had no price data, so the full span is shown."
           if date_relaxed else "")
        + "*"
    )

    if kind == "event_study" and report_dates:
        es = event_study(ticker, DEFAULT_BENCHMARK, report_dates, windows=_WINDOWS)
        body, stat_lines = _event_study_body(es, publisher)
        chart = line_chart(series, label=ticker, markers=report_dates)
        lead = _narrate(provider, stat_lines)
        caveat = "\n\n*Small sample (~1 name, 6 months) — read as indicative, not a backtest.*"
        text = "\n\n".join(p for p in (lead, body, provenance + caveat) if p)

    elif kind == "performance":
        bench_series = adj_series(DEFAULT_BENCHMARK, start=start)
        stock_ret = series[-1][1] / series[0][1] - 1
        bench_ret = (bench_series[-1][1] / bench_series[0][1] - 1) if bench_series else None
        bench_name = BENCHMARKS.get(DEFAULT_BENCHMARK, DEFAULT_BENCHMARK)
        excess = None if bench_ret is None else stock_ret - bench_ret
        direction = "out" if (excess or 0) >= 0 else "under"
        gap = _pct(abs(excess) if excess is not None else None)
        body = (
            f"**{ticker} vs {bench_name}** over the window: "
            f"{ticker} {_pct(stock_ret)} vs {bench_name} {_pct(bench_ret)} "
            f"→ {direction}performed by {gap}."
        )
        chart = line_chart(
            rebase(series), label=f"{ticker} (rebased 100)", markers=report_dates,
            overlay=rebase(bench_series) if bench_series else None,
            overlay_label=bench_name, y_prefix="",
        )
        lead = _narrate(provider, [body.replace("**", "")])
        text = "\n\n".join(p for p in (lead, body, provenance) if p)

    else:  # chart
        lo = min(v for _, v in series)
        hi = max(v for _, v in series)
        body = (f"**{ticker}** ranged ${lo:,.2f}–${hi:,.2f} over the window, "
                f"ending ${series[-1][1]:,.2f}.")
        chart = line_chart(series, label=ticker, markers=report_dates)
        lead = _narrate(
            provider,
            [f"{ticker} range ${lo:,.2f}-${hi:,.2f}, last ${series[-1][1]:,.2f}"],
        )
        text = "\n\n".join(p for p in (lead, body, provenance) if p)

    return MarketResult(text=text, chart_svg=chart, citations=[], market_source=MARKET_SOURCE)
