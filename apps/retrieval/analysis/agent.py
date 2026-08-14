"""The analysis agent entry point: plan → validate → execute → synthesize.

Returns a `MarketResult` (the market route's shape), so the orchestrator and chat render it
through the existing `chart_svg` path with no new UI. `diag`, if given, is filled with the plan, the
per-step records, timings, and summed token usage for the QueryTrace. Two LLM calls total (plan +
synth); everything between is deterministic. Any decline/invalid plan returns a graceful message.
"""
from __future__ import annotations

from time import perf_counter

from django.conf import settings

from apps.retrieval.market import MarketResult

from .executor import run, validate
from .planner import plan_query
from .synthesize import ANALYSIS_SOURCE, synthesize_analysis


def _ms(t: float) -> int:
    return int((perf_counter() - t) * 1000)


def run_analysis(provider, query: str, *, diag: dict | None = None) -> MarketResult:
    diag = diag if diag is not None else {}

    t = perf_counter()
    plan = plan_query(provider, query)
    usage_plan = dict(provider.last_usage)
    diag.update(plan=plan, plan_ms=_ms(t))

    ok, message = validate(plan, settings.ANALYSIS_MAX_STEPS)
    diag.update(plan_ok=ok, plan_msg=message, records=[])
    if not ok:
        diag["usage"] = usage_plan
        return MarketResult(text=f"I can't run that analysis — {message}", abstained=True,
                            market_source=ANALYSIS_SOURCE)

    exec_out = run(plan)
    diag["records"] = exec_out["records"]

    provider.last_usage = {"input_tokens": 0, "output_tokens": 0}  # isolate the synth call's usage
    t = perf_counter()
    result = synthesize_analysis(provider, query, exec_out)
    usage_synth = dict(provider.last_usage)
    diag["synth_ms"] = _ms(t)
    diag["usage"] = {
        "input_tokens": usage_plan["input_tokens"] + usage_synth["input_tokens"],
        "output_tokens": usage_plan["output_tokens"] + usage_synth["output_tokens"],
    }
    return result
