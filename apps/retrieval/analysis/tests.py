"""Analysis-agent tests.

Increment 1 covers the deterministic toolbelt: compute ops are hand-computed (values pinned, not
just exercised); DB-backed tools use Price/Document fixtures. Planner/executor/synth/e2e tests live
alongside. Offline: no network, FakeLLM for any model calls.
"""
from __future__ import annotations

import datetime as dt

import pytest

from apps.retrieval.analysis import tools as T

D = dt.date


# ----------------------------------------------------------- compute ops (pure, hand-computed)
def test_cumulative_return():
    s = [(D(2025, 1, 1), 100.0), (D(2025, 1, 2), 121.0)]
    assert T.op_cumulative_return(s).value == pytest.approx(0.21)


def test_returns():
    s = [(D(2025, 1, 1), 100.0), (D(2025, 1, 2), 110.0), (D(2025, 1, 3), 121.0)]
    out = T.op_returns(s).value
    assert out == [(D(2025, 1, 2), pytest.approx(0.10)), (D(2025, 1, 3), pytest.approx(0.10))]


def test_drawdown_max_and_current():
    s = [(D(2025, 1, i + 1), p) for i, p in enumerate([100, 120, 90, 108])]
    h = T.op_drawdown(s)
    under = dict(h.value)
    assert under[D(2025, 1, 3)] == pytest.approx(-0.25)   # 90/120 - 1
    assert under[D(2025, 1, 4)] == pytest.approx(-0.10)   # 108/120 - 1
    assert "max drawdown -25.0%" in h.summary


def test_extremes_up_and_down():
    s = [(D(2025, 1, i + 1), p) for i, p in enumerate([100, 110, 99, 108.9])]  # +10%, -10%, +10%
    up = T.op_extremes(s, n=2, direction="up").value
    assert [d for d, _ in up] == [D(2025, 1, 2), D(2025, 1, 4)]
    down = T.op_extremes(s, n=1, direction="down").value
    assert down[0][0] == D(2025, 1, 3) and down[0][1] == pytest.approx(-0.10)


def test_proximity_flags_within_window():
    h = T.op_proximity(events=[D(2025, 6, 16), D(2025, 1, 1)], refs=[D(2025, 6, 17)], window=2)
    rows = {r["date"]: r for r in h.value}
    assert rows["2025-06-16"]["near"] is True and rows["2025-06-16"]["gap_days"] == 1
    assert rows["2025-01-01"]["near"] is False
    assert "1/2 events" in h.summary


def test_range_position():
    s = [(D(2025, 1, i + 1), p) for i, p in enumerate([100, 120, 90, 110])]
    v = T.op_range_position(s).value
    assert v["low"] == 90 and v["high"] == 120
    assert v["pct_in_range"] == pytest.approx(0.6667, abs=1e-3)


def test_realized_vol_latest_is_annualized_stdev():
    import math
    import statistics
    s = [(D(2025, 1, i + 1), p) for i, p in enumerate([100, 110, 121, 108.9])]  # rets +.1,+.1,-.1
    h = T.op_realized_vol(s, window=2)
    expected = statistics.stdev([0.10, -0.10]) * math.sqrt(252)
    assert h.value[-1][1] == pytest.approx(expected)


def test_rolling_corr_is_one_for_proportional_series():
    # series and benchmark share identical returns → correlation 1.0
    s = [(D(2025, 1, i + 1), p) for i, p in enumerate([100, 110, 121, 133.1])]
    b = [(D(2025, 1, i + 1), p) for i, p in enumerate([50, 55, 60.5, 66.55])]
    h = T.op_rolling_stat(s, b, stat="corr", window=3)
    assert h.value[-1][1] == pytest.approx(1.0)


def test_summary_stats_keys_and_tail():
    s = [(D(2025, 1, i + 1), p) for i, p in enumerate([100, 110, 99, 108.9])]
    v = T.op_summary_stats(s).value
    assert set(v) >= {"n", "ann_vol", "skew", "worst", "best", "pct_gt_5pct"}
    assert v["pct_gt_5pct"] == pytest.approx(1.0)  # every move here is >5%


def test_compute_unknown_op_raises():
    with pytest.raises(ValueError):
        T.compute("nope", series=[])


def test_make_chart_returns_svg():
    s = [(D(2025, 1, i + 1), 100 + i) for i in range(4)]
    h = T.make_chart(s, markers=[D(2025, 1, 2)], title="NVDA")
    assert h.kind == "chart" and h.svg.startswith("<svg")


def test_make_chart_accepts_tuple_markers_from_extremes():
    # A planner naturally wires extremes output [(date, return), ...] straight into markers.
    s = [(D(2025, 1, i + 1), 100 + i) for i in range(4)]
    h = T.make_chart(s, markers=[(D(2025, 1, 2), 0.1), (D(2025, 1, 3), -0.05)], title="NVDA")
    assert h.kind == "chart" and h.svg.count("<circle") >= 2  # both marked, no crash


def test_make_chart_folds_bare_date_overlay_into_markers():
    # A planner wiring report_dates (bare dates) as `overlay` meant markers — don't plot a 2nd line.
    s = [(D(2025, 1, i + 1), 100 + i) for i in range(4)]
    h = T.make_chart(s, overlay=[D(2025, 1, 2), D(2025, 1, 3)], overlay_label="notes", title="NVDA")
    assert h.svg.count("<polyline") == 1  # one line (the price); dates became markers, not a line


# ------------------------------------------------------------------ DB-backed tools
@pytest.mark.django_db
def test_get_series_and_report_dates():
    from apps.ingestion.models import Document
    from apps.marketdata.models import Price
    Price.objects.create(ticker="NVDA", date=D(2025, 1, 2), close=100, adj_close=100, volume=0)
    Price.objects.create(ticker="NVDA", date=D(2025, 1, 3), close=101, adj_close=101, volume=0)
    assert T.get_series("nvda").value == [(D(2025, 1, 2), 100.0), (D(2025, 1, 3), 101.0)]

    Document.objects.create(source_path="x", sha256="s1", publisher="UBS", doc_type="sell_side",
                            publication_date=D(2025, 6, 1))
    assert T.report_dates().value == [D(2025, 6, 1)]
    assert T.report_dates(publisher="Barclays").value == []


@pytest.mark.django_db
def test_get_series_start_reduces_a_date_list():
    from apps.marketdata.models import Price
    for i, p in enumerate([100, 101, 102, 103]):
        Price.objects.create(ticker="NVDA", date=D(2025, 1, i + 2), close=p, adj_close=p, volume=0)
    # A planner wiring report_dates (a list) as `start` means "since the notes" → reduce to min.
    s = T.get_series("NVDA", start=[D(2025, 1, 3), D(2025, 1, 5)]).value
    assert s[0][0] == D(2025, 1, 3)  # earliest of the list, not a crash


# ----------------------------------------------------------------------- planner + executor
class FakeLLM:
    def __init__(self, returns=None, raises=False):
        self.returns, self.raises = returns or {}, raises
        self.last_usage = {"input_tokens": 2, "output_tokens": 3}

    def answer(self, query, context=""):
        return "narration"

    def extract(self, *, tool, content, model=None):
        if self.raises:
            raise RuntimeError("boom")
        return dict(self.returns.get(tool["name"], {}))


from apps.retrieval.analysis.executor import run, validate  # noqa: E402
from apps.retrieval.analysis.planner import plan_query  # noqa: E402

_GOOD_PLAN = {"decline": "", "steps": [
    {"id": "s1", "tool": "get_series", "args": {"ticker": "NVDA"}},
    {"id": "s2", "tool": "compute", "args": {"op": "cumulative_return", "series": {"$ref": "s1"}}},
]}


def test_plan_query_passes_plan_through():
    llm = FakeLLM({"make_analysis_plan": _GOOD_PLAN})
    plan = plan_query(llm, "how did NVDA do")
    assert plan["decline"] == "" and len(plan["steps"]) == 2


def test_plan_query_degrades_to_decline_on_failure():
    plan = plan_query(FakeLLM(raises=True), "anything")
    assert plan["steps"] == [] and plan["decline"]


def test_validate_accepts_good_plan():
    assert validate(_GOOD_PLAN, max_steps=8) == (True, "")


@pytest.mark.parametrize("plan,frag", [
    ({"decline": "needs options data", "steps": []}, "options"),
    ({"decline": "", "steps": []}, "no steps"),
    ({"decline": "", "steps": [{"id": "s1", "tool": "bogus", "args": {}}]}, "Unknown tool"),
    ({"decline": "", "steps": [{"id": "a", "tool": "compute", "args": {"op": "x"}}]}, "compute op"),
    ({"decline": "", "steps": [  # forward ref: s1 references s2 which is later
        {"id": "s1", "tool": "make_chart", "args": {"series": {"$ref": "s2"}}},
        {"id": "s2", "tool": "get_series", "args": {"ticker": "NVDA"}}]}, "forward"),
])
def test_validate_rejects_bad_plans(plan, frag):
    ok, msg = validate(plan, max_steps=8)
    assert ok is False and frag in msg


def test_validate_rejects_over_long_plan():
    steps = [{"id": f"s{i}", "tool": "report_dates", "args": {}} for i in range(9)]
    ok, msg = validate({"decline": "", "steps": steps}, max_steps=8)
    assert ok is False and "too long" in msg


@pytest.mark.django_db
def test_run_executes_and_chains_refs():
    from apps.marketdata.models import Price
    for i, p in enumerate([100, 110, 121]):
        Price.objects.create(ticker="NVDA", date=D(2025, 1, i + 2), close=p, adj_close=p, volume=0)
    out = run(_GOOD_PLAN)
    assert out["handles"]["s2"].value == pytest.approx(0.21)  # 121/100 - 1, chained off s1
    assert all(r["ok"] for r in out["records"])


@pytest.mark.django_db
def test_run_skips_dependents_of_a_failed_step():
    from apps.marketdata.models import Price
    Price.objects.create(ticker="NVDA", date=D(2025, 1, 2), close=100, adj_close=100, volume=0)
    Price.objects.create(ticker="NVDA", date=D(2025, 1, 3), close=110, adj_close=110, volume=0)
    plan = {"decline": "", "steps": [
        {"id": "s1", "tool": "get_series", "args": {"ticker": "NVDA"}},
        {"id": "s2", "tool": "compute",  # bad direction → op raises at runtime
         "args": {"op": "extremes", "series": {"$ref": "s1"}, "direction": "sideways"}},
        {"id": "s3", "tool": "make_chart", "args": {"series": {"$ref": "s2"}}},
    ]}
    recs = {r["id"]: r for r in run(plan)["records"]}
    assert recs["s1"]["ok"] and not recs["s2"]["ok"] and "error" in recs["s2"]["summary"]
    assert not recs["s3"]["ok"] and "dependency failed" in recs["s3"]["summary"]


# ----------------------------------------------------------------------- synthesizer (grounded)
from apps.retrieval.analysis.synthesize import synthesize_analysis  # noqa: E402


def _exec_out(with_chart=True):
    chunks = T.Handle("chunks", [
        {"chunk_id": "A", "citation": "UBS, Jul 2025, p.1", "text": "bullish"},
        {"chunk_id": "B", "citation": "UBS, Jul 2025, p.2", "text": "risks"}], "corpus")
    figure = T.Handle("scalar", 0.98, "NVDA cumulative return", "cumulative return +98.0%")
    chart = T.Handle("chart", None, "chart", "chart", svg="<svg>x</svg>")
    handles = {"s1": chunks, "s2": figure, "s3": chart}
    records = [{"id": i, "ok": True} for i in ("s1", "s2", "s3")]
    return {"handles": handles, "records": records,
            "artifacts": [chart] if with_chart else [], "ok": True}


def test_synth_grounds_claims_and_drops_hallucinated_labels():
    # sources: [1]=chunk A, [2]=chunk B, [3]=figure. Claims cite 3 (figure) and 1 (chunk)+9 (bogus).
    llm = FakeLLM({"answer_from_sources": {
        "claims": [{"text": "NVDA nearly doubled", "sources": [3]},
                   {"text": "UBS stayed bullish", "sources": [1, 9]}],
        "limitations": "One name, ~1yr.", "sufficient_context": True}})
    r = synthesize_analysis(llm, "how did NVDA do and what did UBS say", _exec_out())
    assert not r.abstained and r.chart_svg == "<svg>x</svg>"
    assert [c["chunk_id"] for c in r.citations] == ["A"]     # figure isn't a card; bogus 9 dropped
    assert "**NVDA nearly doubled**" in r.text and "UBS, Jul 2025, p.1" in r.text
    assert r.market_source == "Analysis · Yahoo Finance + corpus"


def test_synth_shows_chart_when_no_claim_grounds():
    llm = FakeLLM({"answer_from_sources": {
        "claims": [{"text": "uncited", "sources": []}],
        "limitations": "", "sufficient_context": True}})
    r = synthesize_analysis(llm, "q", _exec_out())
    assert r.abstained and r.chart_svg == "<svg>x</svg>" and r.citations == []


def test_synth_refuses_when_no_sources_at_all():
    empty = {"handles": {}, "records": [], "artifacts": [], "ok": False}
    r = synthesize_analysis(FakeLLM(), "q", empty)
    assert r.abstained and r.chart_svg is None


# ----------------------------------------------------------------------- routing gate + end-to-end
def _route_analysis():
    return {"route_query": {
        "intent": "analysis", "search_query": "nvda", "publisher": "", "doc_type": "any",
        "date_from": "", "date_to": "", "comparison_axis": "none", "entities": [],
        "ticker": "", "market_kind": "none"}}


def test_route_offers_analysis_only_when_allowed():
    from apps.retrieval.router import route_query
    llm = FakeLLM(_route_analysis())
    assert route_query(llm, "q", allow_analysis=False).intent == "factual"  # gated off
    assert route_query(llm, "q", allow_analysis=True).intent == "analysis"


@pytest.mark.django_db
def test_answer_query_analysis_path_traces_and_charts(monkeypatch, settings):
    from apps.marketdata.models import Price
    from apps.observability.models import QueryTrace
    from apps.retrieval import orchestrator

    settings.ANALYSIS_AGENT_ENABLED = True
    for i, p in enumerate([100, 110, 121]):
        Price.objects.create(ticker="NVDA", date=D(2025, 1, i + 2), close=p, adj_close=p, volume=0)

    llm = FakeLLM({
        **_route_analysis(),
        "make_analysis_plan": {"decline": "", "steps": [
            {"id": "s1", "tool": "get_series", "args": {"ticker": "NVDA"}},
            {"id": "s2", "tool": "compute",
             "args": {"op": "cumulative_return", "series": {"$ref": "s1"}}},
            {"id": "s3", "tool": "make_chart", "args": {"series": {"$ref": "s1"}}}]},
        "answer_from_sources": {"claims": [{"text": "NVDA rose 21%", "sources": [1]}],
                                "limitations": "", "sufficient_context": True},
    })
    monkeypatch.setattr(orchestrator, "get_llm_provider", lambda: llm)

    ans = orchestrator.answer_query("chart NVDA and tell me the return", analysis=True)
    assert ans.route == "analysis" and not ans.abstained and ans.chart_svg.startswith("<svg")

    trace = QueryTrace.objects.get(id=ans.trace_id)
    tools_used = [tc.tool for tc in trace.tool_calls.all()]
    assert tools_used[0] == "router" and "planner" in tools_used
    assert any(t.startswith("get_series") for t in tools_used) and tools_used[-1] == "synthesize"


@pytest.mark.django_db
def test_answer_query_toggle_off_never_runs_analysis(monkeypatch, settings):
    from apps.retrieval import orchestrator, tools
    settings.ANALYSIS_AGENT_ENABLED = False
    settings.EMBEDDING_PROVIDER = "stub"
    from apps.core.providers.embeddings import StubEmbeddingProvider
    monkeypatch.setattr(tools, "get_embedding_provider", lambda: StubEmbeddingProvider(1024))
    # Router (gated off) can't return analysis; the FakeLLM's analysis vote is ignored → factual.
    llm = FakeLLM({**_route_analysis(),
                   "answer_from_sources": {"claims": [], "limitations": "",
                                           "sufficient_context": False}})
    monkeypatch.setattr(orchestrator, "get_llm_provider", lambda: llm)
    ans = orchestrator.answer_query("chart NVDA", analysis=True)  # requested, globally disabled
    assert ans.route == "fast_path"
