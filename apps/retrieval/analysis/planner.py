"""Planner — the one place the model decides *methodology* (and the only un-grounded step).

`plan_query` asks the model to decompose the request into a plan of deterministic tool calls (or to
decline), via forced tool use. It never computes; it only chooses tools, arguments, and the wiring
between steps. Sane defaults live in the prompt (benchmark = Nasdaq, vol window 20, event windows
1/5/10, extremes n=5) so the methodology is predictable, and the full plan is surfaced in the trace
so a PM can audit it. Any failure degrades to a decline — never a crash.
"""
from __future__ import annotations

_TOOLNAMES = ["search_corpus", "get_series", "report_dates", "compute", "make_chart"]

TOOL_PLAN = {
    "name": "make_analysis_plan",
    "description": (
        "Decompose a portfolio manager's analytical request into an ordered plan of deterministic "
        "tool calls over NVDA-and-peer prices and the corpus — or decline if the toolbelt lacks "
        "the data."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "decline": {
                "type": "string",
                "description": (
                    "Empty string if you can plan the request. Otherwise a one-sentence reason — "
                    "decline when it needs options/implied-vol/greeks (we hold only underlying "
                    "prices), extracted research numbers like price targets or EPS (not available "
                    "as data), or a ticker with no prices."
                ),
            },
            "steps": {
                "type": "array",
                "description": "Ordered steps. Reference an earlier step with {\"$ref\":\"<id>\"}.",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "description": "short unique id, e.g. s1"},
                        "tool": {"type": "string", "enum": _TOOLNAMES},
                        "args": {
                            "type": "object",
                            "description": "Tool args; literals or {\"$ref\":\"<id>\"}.",
                        },
                    },
                    "required": ["id", "tool", "args"],
                },
            },
        },
        "required": ["decline", "steps"],
    },
}

_PROMPT = """You plan analytical requests for a portfolio manager over daily prices (NVDA + peers \
AMD, AVGO, MU, TSM, INTC, and benchmarks ^IXIC, ^GSPC) and a corpus of NVDA research \
notes. Output an ordered plan of tool calls, or decline.

TOOLS (use ONLY these):
- get_series(ticker, start?, end?) -> a daily adjusted-price series.
- report_dates(publisher?, doc_type?) -> the dates NVDA research notes were published.
- search_corpus(query, publisher?, doc_type?, k?) -> cited research chunks (qualitative context).
- compute(op, ...) -> a number/series from a CLOSED set of ops:
    returns(series) · cumulative_return(series) · drawdown(series) · realized_vol(series, window=20)
    · rolling_stat(series, benchmark_series, stat="beta"|"corr", window=60)
    · event_study(ticker, benchmark, dates, windows=[1,5,10])  (market-adjusted post-note drift)
    · extremes(series, n=5, direction="up"|"down")  (biggest daily moves)
    · proximity(events, refs, window=2)  (are event dates near reference dates?)
    · summary_stats(series) · range_position(series)
- make_chart(series, markers?, overlay?, overlay_label?, rebased?, title?) -> a chart. Pass a price
    series; markers/overlay may be {"$ref": id}. Use rebased=true to compare two names on one axis.

RULES:
- Chain steps with {"$ref":"<id>"}. A step may only reference EARLIER steps.
- Prefer defaults: benchmark ^IXIC, vol window 20, event windows [1,5,10], extremes n=5, prox ±2d.
- Always end a visual request with a make_chart step.
- DECLINE (set `decline`, empty `steps`) when the request needs options/implied-vol/greeks,
  extracted research numbers (price targets, EPS), or a ticker we don't price. Don't guess those.

EXAMPLE — "chart NVDA vs AMD rebased since the last research note, which held up better?":
  s1 report_dates()                          # note dates
  s2 get_series NVDA {start:{"$ref":... }}    # (use a literal recent start if simpler)
  s3 get_series AMD
  s4 compute cumulative_return {series:{"$ref":"s2"}}
  s5 compute cumulative_return {series:{"$ref":"s3"}}
  s6 make_chart {series:{"$ref":"s2"}, overlay:{"$ref":"s3"}, overlay_label:"AMD", rebased:true,
                 markers:{"$ref":"s1"}, title:"NVDA vs AMD"}

REQUEST: """


def plan_query(provider, query: str) -> dict:
    """Return a validated-shape plan dict {decline, steps}. Degrades to a decline on any failure."""
    try:
        raw = provider.extract(
            tool=TOOL_PLAN, content=[{"type": "text", "text": _PROMPT + query}]
        )
    except Exception:
        return {"decline": "I couldn't turn that into an analysis plan.", "steps": []}
    if not isinstance(raw, dict):
        return {"decline": "I couldn't turn that into an analysis plan.", "steps": []}
    return {"decline": (raw.get("decline") or "").strip(), "steps": raw.get("steps") or []}
