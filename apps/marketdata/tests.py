"""Market-data tests — the pull command, the event-study math, and the SVG chart.

All offline: yfinance is mocked, prices are DB fixtures, the chart is pure. The event-study values
are hand-computed so the market-adjusted (abnormal-return) math is pinned, not just exercised.
"""
from __future__ import annotations

import datetime as dt
import xml.dom.minidom as minidom

import pytest

from apps.marketdata.chart import line_chart, rebase
from apps.marketdata.models import Price
from apps.marketdata.prices import adj_series, event_study, report_documents


def _bar(ticker: str, d: dt.date, px: float) -> None:
    Price.objects.create(ticker=ticker, date=d, close=px, adj_close=px, volume=0)


# ------------------------------------------------------------------ event study (DB, hand-computed)
@pytest.mark.django_db
def test_event_study_is_market_adjusted():
    d1, d2, d3 = dt.date(2025, 1, 2), dt.date(2025, 1, 3), dt.date(2025, 1, 6)
    for d, nvda, ixic in [(d1, 100, 100), (d2, 110, 105), (d3, 121, 110)]:
        _bar("NVDA", d, nvda)   # +10% then +10%  → 100 → 110 → 121
        _bar("^IXIC", d, ixic)  # +5%  then ~+4.8% → 100 → 105 → 110
    es = event_study("NVDA", "^IXIC", [d1], windows=(1, 2))
    # +1d: NVDA +10% − IXIC +5%  = +5%
    assert es["summary"][1]["avg_abnormal"] == 0.05
    # +2d: NVDA +21% − IXIC +10% = +11%
    assert es["summary"][2]["avg_abnormal"] == 0.11
    assert es["summary"][1]["hit_rate"] == 1.0 and es["summary"][1]["n"] == 1


@pytest.mark.django_db
def test_event_study_skips_events_without_enough_forward_data():
    d1, d2 = dt.date(2025, 1, 2), dt.date(2025, 1, 3)
    for t in ("NVDA", "^IXIC"):
        _bar(t, d1, 100)
        _bar(t, d2, 101)
    # A +10d window has no data past d2 → that window is None, n=0 (not fabricated).
    es = event_study("NVDA", "^IXIC", [d1], windows=(10,))
    assert es["summary"][10]["n"] == 0 and es["summary"][10]["avg_abnormal"] is None


@pytest.mark.django_db
def test_adj_series_and_report_documents():
    from apps.ingestion.models import Document
    _bar("NVDA", dt.date(2025, 1, 2), 100)
    _bar("NVDA", dt.date(2025, 1, 3), 101)
    assert adj_series("NVDA") == [(dt.date(2025, 1, 2), 100.0), (dt.date(2025, 1, 3), 101.0)]
    Document.objects.create(source_path="x.pdf", sha256="abc", publisher="UBS",
                            doc_type="sell_side", publication_date=dt.date(2025, 6, 1))
    assert [d.publication_date for d in report_documents("NVDA")] == [dt.date(2025, 6, 1)]
    assert list(report_documents("AMD")) == []  # only the primary ticker maps to the corpus


# ------------------------------------------------------------------------------ chart (pure SVG)
def test_line_chart_has_one_line_and_a_marker_per_date():
    series = [(dt.date(2025, 1, i + 1), 100 + i) for i in range(5)]
    svg = line_chart(series, label="NVDA", markers=[dt.date(2025, 1, 2), dt.date(2025, 1, 4)])
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert svg.count("<polyline") == 1
    assert svg.count("<circle") == 3  # 2 report markers + 1 legend dot
    minidom.parseString(svg)  # well-formed XML


def test_line_chart_overlay_adds_a_second_line():
    series = [(dt.date(2025, 1, i + 1), 100 + i) for i in range(4)]
    bench = [(dt.date(2025, 1, i + 1), 50 + i) for i in range(4)]
    svg = line_chart(series, label="NVDA", overlay=rebase(bench), overlay_label="Nasdaq")
    assert svg.count("<polyline") == 2  # primary + dashed overlay


def test_line_chart_empty_series_is_safe():
    svg = line_chart([], label="NVDA")
    assert svg.startswith("<svg") and "no data" in svg


def test_rebase_normalizes_to_base():
    series = [(dt.date(2025, 1, 1), 200.0), (dt.date(2025, 1, 2), 300.0)]
    assert rebase(series) == [(dt.date(2025, 1, 1), 100.0), (dt.date(2025, 1, 2), 150.0)]


# ------------------------------------------------------------------ pull command (mocked yfinance)
@pytest.mark.django_db
def test_pull_prices_upserts_and_is_idempotent(monkeypatch):
    import pandas as pd
    import yfinance
    from django.core.management import call_command

    idx = pd.to_datetime(["2025-01-02", "2025-01-03"])
    df = pd.DataFrame(
        {"Open": [10, 11], "High": [11, 12], "Low": [9, 10], "Close": [10.5, 11.5],
         "Adj Close": [10.4, 11.4], "Volume": [1000, 2000]},
        index=idx,
    )

    class FakeTicker:
        def __init__(self, ticker):
            self.ticker = ticker

        def history(self, **kwargs):
            return df

    monkeypatch.setattr(yfinance, "Ticker", FakeTicker)

    call_command("pull_prices", "--tickers", "NVDA")
    assert Price.objects.filter(ticker="NVDA").count() == 2
    row = Price.objects.get(ticker="NVDA", date=dt.date(2025, 1, 2))
    assert float(row.close) == 10.5 and float(row.adj_close) == 10.4

    call_command("pull_prices", "--tickers", "NVDA")  # re-run
    assert Price.objects.filter(ticker="NVDA").count() == 2  # upsert, no duplicates
