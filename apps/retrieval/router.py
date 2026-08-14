"""Query router — the read path's dispatcher.

Promotes the single `analyze_query` front into an intent classifier. One cheap Haiku pass returns a
`QueryPlan`: the intent (`factual` | `comparative`), the base `QuerySpec` (filters), and — for a
comparison — the *axis* and *entities* being compared. The orchestrator dispatches on the intent.

Why a comparison needs its own path: a single fused top-k can't hold two entities well — whichever
side matches hardest crowds the other out (the "UBS vs Barclays" benchmark failure). The comparative
handler retrieves each entity *separately* (see compare.py), so the router must surface the entities
and the axis rather than fold them into one search.

Same discipline as `analyze_query`: the LLM only classifies/extracts; CODE decides. Any failure —
API error, garbled output, a comparison naming unknown firms — **degrades to a plain factual
query**, never an error. Determinism from the fixed schema, not temperature.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

from django.conf import settings

from apps.ingestion.pipeline.classify import canonicalize_publisher
from apps.marketdata.models import PRIMARY_TICKER

from .query_analysis import CHEAP_MODEL, TOOL_ANALYZE, QuerySpec, finalize_spec

_AXES = {"publisher", "subject"}
_MARKET_KINDS = {"chart", "event_study", "performance"}
_shared = TOOL_ANALYZE["input_schema"]["properties"]  # reuse the exact field descriptions


@dataclass
class QueryPlan:
    """The routed intent of a query.

    `spec` is the full filter spec for a factual query; for a comparison it is the BASE spec whose
    filters (doc_type/date, and a publisher only on the *subject* axis) apply to every sub-query.
    For a market_data query, `ticker` + `market_kind` drive the price handler (see market.py).
    """

    intent: str                       # "factual" | "comparative" | "market_data"
    spec: QuerySpec
    axis: str | None = None           # comparative: "publisher" | "subject"
    entities: list[str] = field(default_factory=list)
    ticker: str | None = None         # market_data: the stock
    market_kind: str | None = None    # market_data: "chart" | "event_study" | "performance"


TOOL_ROUTE = {
    "name": "route_query",
    "description": (
        "Classify a user's question and extract a retrieval plan over a corpus of broker research "
        "and corporate documents."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "intent": {
                "type": "string",
                "enum": ["factual", "comparative", "market_data", "system"],
                "description": (
                    "comparative = the user asks to COMPARE / contrast / find the difference "
                    "between TWO OR MORE named things (research firms, or companies/tickers). "
                    "market_data = the user asks about PRICE, a price CHART, price MOVEMENT, "
                    "performance vs a benchmark, or how a stock traded AFTER research came out. "
                    "system = a question about THIS assistant/tool ITSELF — its capabilities, how "
                    "to use it, whether it remembers past turns, whether it stores YOUR data, or "
                    "its overall scope — NOT the research CONTENT. A question about what a "
                    "specific DOCUMENT, REPORT, or FILING in the library CONTAINS (its financials, "
                    "figures, sections, estimates) is a research question → factual, NOT system. "
                    "factual = a single-target research question (the default)."
                ),
            },
            "search_query": _shared["search_query"],
            "publisher": _shared["publisher"],
            "doc_type": _shared["doc_type"],
            "date_from": _shared["date_from"],
            "date_to": _shared["date_to"],
            "comparison_axis": {
                "type": "string",
                "enum": ["publisher", "subject", "none"],
                "description": (
                    "For a comparative question: 'publisher' when comparing the views of different "
                    "research FIRMS/brokers (e.g. UBS vs Barclays) — this ALSO covers contrasting "
                    "the COMPANY'S OWN figures/guidance/results with broker estimates (the issuer, "
                    "e.g. NVIDIA, counts as a publisher); 'subject' when comparing different "
                    "COMPANIES/tickers/products (e.g. NVDA vs AMD). 'none' for factual."
                ),
            },
            "entities": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "For a comparative question: the 2+ things being compared, as named — firm "
                    "names on the publisher axis (['UBS','Barclays']), tickers/companies on the "
                    "subject axis (['NVDA','AMD']). On the publisher axis, INCLUDE the issuer "
                    "itself (e.g. 'NVIDIA') as a party when the company's OWN projection/guidance "
                    "is compared to brokers → ['NVIDIA','BofA','JPMorgan']. But when the company "
                    "is only the SUBJECT of a broker-vs-broker comparison ('UBS vs Barclays on "
                    "NVDA'), it is NOT a party. Empty for a factual question."
                ),
            },
            "ticker": {
                "type": "string",
                "description": (
                    "For a market_data question: the stock ticker (e.g. NVDA, AMD). Empty if none "
                    "is named (defaults to the corpus's primary name)."
                ),
            },
            "market_kind": {
                "type": "string",
                "enum": ["chart", "event_study", "performance", "none"],
                "description": (
                    "For market_data: 'chart' = the price line (with research-report markers); "
                    "'event_study' = how the stock moved AFTER reports were published; "
                    "'performance' = price vs a benchmark index. 'none' for non-market questions."
                ),
            },
        },
        "required": [
            "intent", "search_query", "publisher", "doc_type",
            "date_from", "date_to", "comparison_axis", "entities", "ticker", "market_kind",
        ],
    },
}


def _clean_entities(raw_entities) -> list[str]:
    """Strings only, stripped, de-duplicated case-insensitively, capped — order preserved."""
    out: list[str] = []
    seen: set[str] = set()
    for entity in raw_entities or []:
        if not isinstance(entity, str):
            continue
        entity = entity.strip()
        key = entity.lower()
        if entity and key not in seen:
            seen.add(key)
            out.append(entity)
    return out[: settings.COMPARE_MAX_ENTITIES]


def _recognized_publishers(entities: list[str]) -> list[str]:
    """Canonical names for entities that resolve to a KNOWN firm (others can't be hard-isolated)."""
    out: list[str] = []
    seen: set[str] = set()
    for entity in entities:
        canon, recognized = canonicalize_publisher(entity)
        if recognized and canon not in seen:
            seen.add(canon)
            out.append(canon)
    return out


def _route_tool(allow_analysis: bool) -> dict:
    """The router tool, optionally offering the `analysis` intent (when the beta is on)."""
    if not allow_analysis:
        return TOOL_ROUTE
    tool = copy.deepcopy(TOOL_ROUTE)
    intent = tool["input_schema"]["properties"]["intent"]
    intent["enum"] = [*intent["enum"], "analysis"]
    intent["description"] += (
        " analysis = a COMPLEX or MULTI-STEP analytical/visualization request needing computed "
        "charts, statistics, or reasoning over several data pulls (e.g. 'chart NVDA vs AMD rebased "
        "since the last note', 'were NVDA's biggest up-days near research notes?')."
    )
    return tool


def route_query(provider, query: str, allow_analysis: bool = False) -> QueryPlan:
    """Classify `query` into a QueryPlan. Degrades to a factual plan on ANY failure.

    `allow_analysis` offers the `analysis` intent (the opt-in agent) — off, it's not even in the
    schema, so behaviour is exactly the deterministic routes.
    """
    factual = QueryPlan(intent="factual", spec=QuerySpec(search_query=query))
    try:
        raw = provider.extract(
            tool=_route_tool(allow_analysis), content=[{"type": "text", "text": query}],
            model=CHEAP_MODEL,
        )
    except Exception:
        return factual
    if not isinstance(raw, dict):
        return factual

    spec = finalize_spec(raw, query)
    intent = raw.get("intent")

    if allow_analysis and intent == "analysis":
        return QueryPlan(intent="analysis", spec=spec)

    # Meta / how-to-use question → answered from the SYSTEM_GUIDE, not the corpus (see system.py).
    # Guard: if the analyzer pulled a CONTENT filter (publisher or doc_type), the question is about
    # the corpus, not the assistant — fall through to factual so a content question is never stolen
    # (seen live: a doc-content question mis-tagged system while extracting doc_type=corporate).
    if intent == "system" and not spec.has_filter():
        return QueryPlan(intent="system", spec=spec)

    if intent == "market_data":
        ticker = (raw.get("ticker") or "").strip().upper() or PRIMARY_TICKER
        kind = raw.get("market_kind")
        kind = kind if kind in _MARKET_KINDS else "chart"
        return QueryPlan(intent="market_data", spec=spec, ticker=ticker, market_kind=kind)

    axis = raw.get("comparison_axis")
    entities = _clean_entities(raw.get("entities"))

    if intent == "comparative" and axis in _AXES and len(entities) >= 2:
        if axis == "publisher":
            entities = _recognized_publishers(entities)
            if len(entities) < 2:
                return QueryPlan(intent="factual", spec=spec)  # can't isolate unknown firms
            # The publisher IS the axis, so the base spec must not pin one firm — and must not pin
            # doc_type either: each publisher is single-type (bank → sell_side, NVIDIA → corporate),
            # so a doc_type filter can only exclude one side of a mixed issuer-vs-sell-side compare.
            return QueryPlan(
                intent="comparative", spec=replace(spec, publisher=None, doc_type=None),
                axis=axis, entities=entities)
        # subject axis: keep the base filters (a publisher/date here applies to every subject)
        return QueryPlan(intent="comparative", spec=spec, axis=axis, entities=entities)

    return QueryPlan(intent="factual", spec=spec)
