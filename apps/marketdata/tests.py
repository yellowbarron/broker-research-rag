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


# --------------------------------------- publisher-scoped markers (the "always the same chart" bug)
# Live failure this guards: every market question rendered a byte-identical chart over all 34 notes,
# because answer_market never read the publisher/date the router had already extracted. Worse, an
# event study asked about one firm averaged over every firm's notes.
@pytest.mark.django_db
def test_report_documents_can_narrow_to_one_publisher():
    from apps.ingestion.models import Document

    for i, (pub, day) in enumerate([("UBS", 1), ("Barclays", 2), ("Barclays", 3)]):
        Document.objects.create(source_path=f"{i}.pdf", sha256=f"sha{i}", publisher=pub,
                                doc_type="sell_side", publication_date=dt.date(2025, 6, day))
    assert len(report_documents("NVDA")) == 3                       # unfiltered: every dated doc
    assert len(report_documents("NVDA", publisher="Barclays")) == 2  # narrowed to one firm
    assert [d.publication_date for d in report_documents("NVDA", publisher="UBS")] == [
        dt.date(2025, 6, 1)]
    # an unknown firm yields an empty set rather than an error
    assert list(report_documents("NVDA", publisher="Nobody")) == []


@pytest.mark.django_db
def test_market_route_uses_the_publisher_and_dates_the_router_extracted():
    from dataclasses import replace

    from apps.ingestion.models import Document
    from apps.retrieval.market import answer_market
    from apps.retrieval.query_analysis import QuerySpec
    from apps.retrieval.router import QueryPlan

    for i in range(6):
        _bar("NVDA", dt.date(2025, 6, 1) + dt.timedelta(days=i), 100 + i)
    for i, pub in enumerate(["UBS", "Barclays", "Barclays"]):
        Document.objects.create(source_path=f"m{i}.pdf", sha256=f"msha{i}", publisher=pub,
                                doc_type="sell_side", publication_date=dt.date(2025, 6, 2 + i))

    class _Quiet:  # the narration LLM is not under test here
        def answer(self, query, context=""):
            return "narration"

    base = QueryPlan(intent="market_data", spec=QuerySpec(search_query="nvda chart"),
                     ticker="NVDA", market_kind="chart")

    unfiltered, barclays = {}, {}
    answer_market(_Quiet(), "chart nvda", base, diag=unfiltered)
    answer_market(_Quiet(), "chart nvda from barclays",
                  replace(base, spec=replace(base.spec, publisher="Barclays")), diag=barclays)

    assert unfiltered["n_reports"] == 3 and unfiltered["publisher"] is None
    assert barclays["n_reports"] == 2 and barclays["publisher"] == "Barclays"


@pytest.mark.django_db
def test_market_route_relaxes_a_date_window_that_has_no_prices():
    from apps.retrieval.market import answer_market
    from apps.retrieval.query_analysis import QuerySpec
    from apps.retrieval.router import QueryPlan

    for i in range(4):
        _bar("NVDA", dt.date(2025, 6, 1) + dt.timedelta(days=i), 100 + i)

    class _Quiet:
        def answer(self, query, context=""):
            return "narration"

    # A window far outside the price history must NOT turn an answerable question into "no data".
    plan = QueryPlan(intent="market_data", ticker="NVDA", market_kind="chart",
                     spec=QuerySpec(search_query="nvda chart", date_from=dt.date(2030, 1, 1)))
    diag = {}
    result = answer_market(_Quiet(), "chart nvda in 2030", plan, diag=diag)
    assert diag["date_relaxed"] is True and diag["n_bars"] == 4
    assert not result.abstained and result.chart_svg
    assert "no price data" in result.text.lower()  # the caption says the window was widened
