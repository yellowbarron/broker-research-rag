"""Read-side market-data helpers — all offline over the cached `Price` table.

Returns split/dividend-adjusted closes (`adj_close`, falling back to `close`) so a series that spans
a stock split (NVDA's 10:1 in Jun 2024) is continuous, and returns are total-return correct.

The signature capability is `event_study`: for each research-report date, how did the stock move
over the next N trading days *relative to its benchmark* — the market-adjusted **abnormal return**.
That excess-return framing (not raw drift) is why the benchmarks are pulled.
"""
from __future__ import annotations

import bisect
from datetime import date

from apps.ingestion.models import Document

from .models import PRIMARY_TICKER, Price


def adj_series(
    ticker: str, start: date | None = None, end: date | None = None
) -> list[tuple[date, float]]:
    """Adjusted-close series for `ticker`, oldest first: [(date, price), ...]."""
    qs = Price.objects.filter(ticker=ticker)
    if start:
        qs = qs.filter(date__gte=start)
    if end:
        qs = qs.filter(date__lte=end)
    out = []
    for d, adj, close in qs.order_by("date").values_list("date", "adj_close", "close"):
        px = adj if adj is not None else close
        if px is not None:
            out.append((d, float(px)))
    return out


def _series_map(ticker: str) -> tuple[list[date], dict[date, float]]:
    """(sorted trading dates, {date: adj_price}) — the lookup structure event studies walk."""
    series = adj_series(ticker)
    return [d for d, _ in series], {d: p for d, p in series}


def report_documents(ticker: str = PRIMARY_TICKER, publisher: str | None = None):
    """The research documents about `ticker`, oldest first (for report-date markers + citations).

    Corpus is NVDA-only, so NVDA → every dated doc; any other ticker → none (models.PRIMARY_TICKER).

    `publisher`, when given, narrows the set to one firm — so "how did NVDA trade after each
    Barclays note" studies Barclays' 4 notes rather than all 34. Without it every market question
    marked the same 34 dates and the event study averaged over the wrong event set.
    """
    if ticker != PRIMARY_TICKER:
        return Document.objects.none()
    qs = Document.objects.filter(publication_date__isnull=False)
    if publisher:
        qs = qs.filter(publisher=publisher)
    return qs.order_by("publication_date")


def _forward_return(
    dates: list[date], prices: dict[date, float], d0: date, window: int
) -> float | None:
    """Return over `window` trading days starting at the first trading day on/after `d0`."""
    i = bisect.bisect_left(dates, d0)
    if i >= len(dates) or i + window >= len(dates):
        return None  # report date beyond the series, or not enough forward data
    p0, p1 = prices[dates[i]], prices[dates[i + window]]
    return (p1 / p0) - 1.0 if p0 else None


def event_study(
    ticker: str, benchmark: str, event_dates: list[date], windows: tuple[int, ...] = (1, 5, 10)
) -> dict:
    """Market-adjusted post-event returns.

    For each date in `event_dates` and each horizon in `windows`, compute the stock's forward return
    and the benchmark's over the same span; the **abnormal return** is stock − benchmark. Returns
    per-event detail plus, per window, the average abnormal return and hit rate (share positive).
    """
    s_dates, s_px = _series_map(ticker)
    b_dates, b_px = _series_map(benchmark)

    per_event = []
    for d0 in event_dates:
        row = {"date": d0.isoformat(), "windows": {}}
        for w in windows:
            sr = _forward_return(s_dates, s_px, d0, w)
            br = _forward_return(b_dates, b_px, d0, w)
            row["windows"][w] = None if sr is None or br is None else round(sr - br, 4)
        per_event.append(row)

    summary = {}
    for w in windows:
        vals = [e["windows"][w] for e in per_event if e["windows"][w] is not None]
        summary[w] = {
            "n": len(vals),
            "avg_abnormal": round(sum(vals) / len(vals), 4) if vals else None,
            "hit_rate": round(sum(v > 0 for v in vals) / len(vals), 3) if vals else None,
        }
    return {"ticker": ticker, "benchmark": benchmark, "per_event": per_event, "summary": summary}
