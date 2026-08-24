"""The read-path entry point.

Routes each query and records it for audit:

    query → route ─┬─ factual     → search_semantic (dense+BM25→RRF→rerank) → synth
                   └─ comparative → per-entity search_semantic ×N → merge → synth

Every call writes one `QueryTrace` plus a `ToolCall` per stage, so latency, tokens, cost, and the
abstain decision are inspectable in the admin — the trust story for an agentic-adjacent system is
that its steps are auditable, not that they are clever. Both paths are deterministic (no agent
loop); the router only picks which one runs. See router.py / compare.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from time import perf_counter

from django.conf import settings

from apps.core.providers import get_llm_provider
from apps.observability.models import QueryTrace, ToolCall

from .compare import retrieve_comparative
from .condense import condense_query
from .market import answer_market
from .router import QueryPlan, route_query
from .synthesize import synthesize
from .system import answer_system
from .tools import search_semantic

# Approximate list prices (USD per 1M tokens) for read-path cost estimation — feeds
# QueryTrace.cost_usd for observability, not billing. Update if pricing changes.
_MODEL_PRICES = {
    "haiku": (Decimal("1.00"), Decimal("5.00")),    # query-analysis pass
    "sonnet": (Decimal("3.00"), Decimal("15.00")),  # synthesis
}

_ERROR_TEXT = (
    "Something went wrong while answering (the error was logged for review). Please try again."
)


@dataclass
class Answer:
    text: str
    citations: list[dict] = field(default_factory=list)
    abstained: bool = False
    route: str = "fast_path"
    trace_id: str | None = None
    structured: dict | None = None  # validated claims object (kept in-memory)
    chart_svg: str | None = None    # market_data: trusted server SVG (rendered outside nh3)
    market_source: str | None = None  # market_data: e.g. "Yahoo Finance"


def _cost(tier: str, usage: dict) -> Decimal:
    price_in, price_out = _MODEL_PRICES[tier]
    total = (
        Decimal(usage.get("input_tokens", 0)) * price_in
        + Decimal(usage.get("output_tokens", 0)) * price_out
    )
    return total / Decimal(1_000_000)


def _plan_args(plan: QueryPlan) -> dict:
    s = plan.spec
    return {
        "intent": plan.intent,
        "axis": plan.axis,
        "entities": plan.entities,
        "search_query": s.search_query,
        "publisher": s.publisher,
        "doc_type": s.doc_type,
        "date_from": s.date_from.isoformat() if s.date_from else None,
        "date_to": s.date_to.isoformat() if s.date_to else None,
    }


def _router_summary(plan: QueryPlan) -> str:
    if plan.intent == "comparative":
        return f"comparative · {plan.axis} · {plan.entities}"
    if plan.intent == "market_data":
        return f"market_data · {plan.ticker} · {plan.market_kind}"
    if plan.intent == "system":
        return "system / help (guide)"
    if plan.intent == "analysis":
        return "analysis (grounded agent)"
    s = plan.spec
    return f"factual · filters: pub={s.publisher} type={s.doc_type} date={s.date_from}..{s.date_to}"


def _ms(t0: float) -> int:
    return int((perf_counter() - t0) * 1000)


def _retrieve_factual(plan: QueryPlan, steps: list[ToolCall]) -> tuple[list, int]:
    """Today's path: one hybrid retrieval, logged per channel (+rerank). Returns (hits, step)."""
    diag: dict = {}
    hits = search_semantic(plan.spec.search_query, plan.spec, diag=diag)
    steps.append(ToolCall(
        step=2, tool="dense", args={"pool": diag.get("dense_n", 0)},
        n_results=diag.get("dense_n", 0), result_summary=f"{diag.get('dense_n', 0)} candidates",
        latency_ms=diag.get("dense_ms", 0),
    ))
    steps.append(ToolCall(
        step=3, tool="bm25", args={"pool": diag.get("bm25_n", 0)},
        n_results=diag.get("bm25_n", 0), result_summary=f"{diag.get('bm25_n', 0)} candidates",
        latency_ms=diag.get("bm25_ms", 0),
    ))
    step = 4
    if diag.get("reranked"):
        rr_summary = (
            "degraded to RRF order (reranker error)" if diag.get("rerank_error")
            else f"{diag.get('rerank_model')} · {diag.get('rerank_pool')}→{diag.get('rerank_n')}"
        )
        steps.append(ToolCall(
            step=4, tool="rerank", args={"pool": diag.get("rerank_pool", 0)},
            n_results=diag.get("rerank_n", 0), result_summary=rr_summary,
            latency_ms=diag.get("rerank_ms", 0),
        ))
        step = 5
    return hits, step


def _retrieve_comparative(plan: QueryPlan, steps: list[ToolCall]) -> tuple[list, int]:
    """Per-entity fan-out: one retrieve ToolCall per entity. Returns (merged_hits, next_step)."""
    sub_diags: list[dict] = []
    hits = retrieve_comparative(plan, sub_diags=sub_diags)
    step = 2
    for sd in sub_diags:
        latency = sd.get("dense_ms", 0) + sd.get("bm25_ms", 0) + sd.get("rerank_ms", 0)
        rr = ""
        if sd.get("reranked"):
            rr = " · rerank degraded" if sd.get("rerank_error") else " · reranked"
        steps.append(ToolCall(
            step=step, tool=f"retrieve:{sd['entity']}", args={"entity": sd["entity"]},
            n_results=sd["n"],
            result_summary=f"{sd['n']} hits ({sd.get('dense_n', 0)}d/{sd.get('bm25_n', 0)}b){rr}",
            latency_ms=latency,
        ))
        step += 1
    return hits, step


def _handle_market(plan: QueryPlan, provider, query: str, steps: list[ToolCall]):
    """Market path: prices computed deterministically, LLM narrates. Returns (result, usage)."""
    ts = perf_counter()
    provider.last_usage = {"input_tokens": 0, "output_tokens": 0}  # only the narration LLM call
    diag: dict = {}
    result = answer_market(provider, query, plan, diag=diag)
    usage = dict(provider.last_usage)
    # Surface the publisher/date scoping in the trace — without it the panel showed "34 reports"
    # for a question that named one firm, and there was no way to see the filter had been dropped.
    who = f" · {diag['publisher']} notes" if diag.get("publisher") else ""
    summary = (
        f"{diag.get('ticker')} · {diag.get('kind')} · {diag.get('n_bars', 0)} bars · "
        f"{diag.get('n_reports', 0)} reports{who}"
        + (" · dates relaxed" if diag.get("date_relaxed") else "")
        + (" · abstained" if result.abstained else "")
    )
    steps.append(ToolCall(
        step=2, tool="market_data",
        args={"ticker": diag.get("ticker"), "kind": diag.get("kind"),
              "publisher": diag.get("publisher")},
        n_results=diag.get("n_bars", 0), result_summary=summary, latency_ms=_ms(ts),
    ))
    return result, usage


def _handle_system(plan: QueryPlan, provider, query: str, steps: list[ToolCall]):
    """System path: answer a meta question from the SYSTEM_GUIDE (one LLM call, no retrieval, no
    citation gate). Returns (result, usage). Fail-soft to a static fallback inside answer_system."""
    ts = perf_counter()
    provider.last_usage = {"input_tokens": 0, "output_tokens": 0}  # only the guide LLM call
    result = answer_system(provider, query)
    usage = dict(provider.last_usage)
    steps.append(ToolCall(
        step=2, tool="system_guide",
        result_summary=("guide answer" if result.ok else "static fallback (LLM error)"),
        latency_ms=_ms(ts),
    ))
    return result, usage


def _handle_analysis(plan, provider, query: str, steps: list[ToolCall]):
    """Grounded agent: plan → deterministic steps → synth. Returns (result, usage). Fully traced."""
    from .analysis.agent import run_analysis

    diag: dict = {}
    result = run_analysis(provider, query, diag=diag)
    plan_steps = (diag.get("plan") or {}).get("steps", [])
    ok = diag.get("plan_ok", True)
    steps.append(ToolCall(
        step=2, tool="planner", args={"steps": plan_steps[:12]},
        result_summary=(f"declined: {diag.get('plan_msg', '')[:80]}" if not ok
                        else f"{len(plan_steps)} steps"),
        latency_ms=diag.get("plan_ms", 0),
    ))
    step = 3
    for rec in diag.get("records", []):
        mark = "✓" if rec.get("ok") else "✗"
        steps.append(ToolCall(
            step=step, tool=f"{rec['tool']}:{rec['id']}",
            result_summary=f"{mark} {rec.get('summary', '')[:90]}", latency_ms=rec.get("ms", 0),
        ))
        step += 1
    steps.append(ToolCall(
        step=step, tool="synthesize", n_results=len(result.citations),
        result_summary="abstained" if result.abstained else f"{len(result.citations)} citations",
        latency_ms=diag.get("synth_ms", 0),
    ))
    return result, diag.get("usage", {"input_tokens": 0, "output_tokens": 0})


def answer_query(query: str, history: list[dict] | None = None, analysis: bool = False) -> Answer:
    """Answer a query with cited synthesis or an honest refusal, recording a full trace.

    `history` (prior turns of THIS session, oldest→newest) powers in-session memory: a follow-up is
    first condensed into a standalone query — memory shapes the QUERY, never the facts.
    `analysis=True` (AND `settings.ANALYSIS_AGENT_ENABLED`) offers the grounded analysis agent.
    """
    llm = get_llm_provider()
    allow_analysis = settings.ANALYSIS_AGENT_ENABLED and analysis
    t0 = perf_counter()
    steps: list[ToolCall] = []
    in_tok = out_tok = 0
    cost = Decimal("0")
    error = ""
    text, citations, abstained = _ERROR_TEXT, [], True
    structured: dict | None = None
    chart_svg: str | None = None
    market_source: str | None = None

    route = QueryTrace.Route.FAST_PATH
    try:
        # 0) Condense a follow-up into a standalone query using the session transcript. No LLM call
        #    when there's no history; degrades to the raw query on any failure. Memory shapes the
        #    QUERY only — the answer's facts still come solely from retrieved, cited chunks.
        ts = perf_counter()
        condensed = condense_query(llm, query, history)
        query_std = condensed.standalone_query
        if condensed.ran:
            usage = dict(llm.last_usage)  # condense's extract set usage; capture pre-routing
            in_tok += usage["input_tokens"]
            out_tok += usage["output_tokens"]
            cost += _cost("haiku", usage)
            steps.append(ToolCall(
                step=0, tool="condense", args={"new_topic": condensed.new_topic},
                result_summary=f'"{query[:40]}" → "{query_std[:70]}"', latency_ms=_ms(ts),
            ))

        # 1) Route the standalone query (cheap Haiku pass; degrades to a factual plan on failure).
        ts = perf_counter()
        plan = route_query(llm, query_std, allow_analysis=allow_analysis)
        usage = dict(llm.last_usage)
        in_tok += usage["input_tokens"]
        out_tok += usage["output_tokens"]
        cost += _cost("haiku", usage)
        steps.append(ToolCall(
            step=1, tool="router", args=_plan_args(plan),
            result_summary=_router_summary(plan), latency_ms=_ms(ts),
        ))

        if plan.intent == "analysis":
            # 2..) Grounded agent — planner + deterministic steps + synth (both LLM calls = sonnet).
            route = QueryTrace.Route.ANALYSIS
            result, usage = _handle_analysis(plan, llm, query_std, steps)
            in_tok += usage["input_tokens"]
            out_tok += usage["output_tokens"]
            cost += _cost("sonnet", usage)
            text, citations, abstained = result.text, result.citations, result.abstained
            chart_svg, market_source = result.chart_svg, result.market_source
        elif plan.intent == "market_data":
            # 2) Market path — deterministic prices + chart, LLM narrates only (no synthesize).
            route = QueryTrace.Route.MARKET
            result, usage = _handle_market(plan, llm, query_std, steps)
            in_tok += usage["input_tokens"]
            out_tok += usage["output_tokens"]
            cost += _cost("sonnet", usage)
            text, citations, abstained = result.text, result.citations, result.abstained
            chart_svg, market_source = result.chart_svg, result.market_source
        elif plan.intent == "system":
            # 2) System path — one guide-grounded LLM call; no retrieval, no citation gate, no
            # chart. Prices/corpus are irrelevant here, so citations stay empty.
            route = QueryTrace.Route.SYSTEM
            result, usage = _handle_system(plan, llm, query_std, steps)
            in_tok += usage["input_tokens"]
            out_tok += usage["output_tokens"]
            cost += _cost("sonnet", usage)  # answer() uses the smart model (see providers/llm.py)
            text, citations, abstained = result.text, result.citations, result.abstained
        else:
            # 2..) Retrieve — factual or comparative — then the shared synthesize call.
            if plan.intent == "comparative":
                route = QueryTrace.Route.COMPARATIVE
                hits, next_step = _retrieve_comparative(plan, steps)
            else:
                hits, next_step = _retrieve_factual(plan, steps)
            top = hits[0].citation if hits else "—"

            ts = perf_counter()
            llm.last_usage = {"input_tokens": 0, "output_tokens": 0}  # reset; early abstain adds 0
            synth_history = history if settings.CONVERSATION_MEMORY_SYNTHESIS else None
            synth = synthesize(llm, query_std, hits, history=synth_history)
            usage = dict(llm.last_usage)
            in_tok += usage["input_tokens"]
            out_tok += usage["output_tokens"]
            cost += _cost("sonnet", usage)
            n_cited = len(synth.citations)
            summary = "abstained" if synth.abstained else f"{n_cited} citations; top: {top}"
            steps.append(ToolCall(
                step=next_step, tool="synthesize", n_results=len(synth.citations),
                result_summary=summary, latency_ms=_ms(ts),
            ))
            text, citations, abstained = synth.text, synth.citations, synth.abstained
            structured = synth.structured
    except Exception as exc:  # noqa: BLE001 — never surface a stack trace as an answer
        error = f"{type(exc).__name__}: {exc}"

    trace = QueryTrace.objects.create(
        query=query, route=route, answer=text, abstained=abstained,
        n_steps=len(steps), latency_ms=_ms(t0), input_tokens=in_tok, output_tokens=out_tok,
        cost_usd=cost, error=error,
    )
    for tc in steps:
        tc.trace = trace
    ToolCall.objects.bulk_create(steps)

    return Answer(text=text, citations=citations, abstained=abstained,
                  route=route, trace_id=str(trace.id), structured=structured,
                  chart_svg=chart_svg, market_source=market_source)
