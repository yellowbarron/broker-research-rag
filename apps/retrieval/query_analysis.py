"""Query analysis — the cheap front of the read path.

A single Haiku pass parses a user question into a `QuerySpec`: a cleaned search string plus the
descriptive filters (publisher / doc_type / date range) the query *explicitly* asks for. Those
filters are then applied as HARD constraints (see filters.py). Two rules keep this honest:

1. **Degrade, never abort.** Any failure — API error, malformed output, an unrecognized firm —
   collapses to `QuerySpec(search_query=<raw query>)` with no filters. A flaky cheap pass must
   never turn a good question into an empty result set.
2. **Only EXPLICIT absolute dates become a date filter.** Relative horizons ("past two years",
   "recent", "latest") are deliberately NOT parsed into dates. The corpus spans Apr–Oct 2025; a
   hard `date_from=2023` on the benchmark query would empty the candidate set and force a *wrong*
   refusal. Coverage bounds are the synthesizer's job to state, not the filter's job to enforce.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from apps.ingestion.pipeline.classify import KNOWN_PUBLISHERS, canonicalize_publisher

# Haiku — same cheap tier used for page-1 classification (doc/decisions.md). Determinism comes from
# forced tool use + a fixed schema, not temperature.
CHEAP_MODEL = "claude-haiku-4-5-20251001"

_DOC_TYPES = {"sell_side", "corporate"}  # never filter *on* "unknown" (doc/decisions.md)


@dataclass
class QuerySpec:
    """The parsed intent of a query. `None` on a filter field means "do not constrain it."""

    search_query: str
    publisher: str | None = None      # canonical firm, or None (absent/unrecognized/a comparison)
    doc_type: str | None = None       # "sell_side" | "corporate" | None
    date_from: date | None = None     # only from an EXPLICIT absolute date
    date_to: date | None = None

    def has_filter(self) -> bool:
        return any(
            v is not None for v in (self.publisher, self.doc_type, self.date_from, self.date_to)
        )


TOOL_ANALYZE = {
    "name": "analyze_query",
    "description": (
        "Extract retrieval filters and a cleaned search query from a user's question about a "
        "corpus of broker research and corporate documents."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "search_query": {
                "type": "string",
                "description": (
                    "The question rewritten as a concise search query for a retrieval engine. "
                    "Strip source-attribution phrases ('according to UBS', 'in Barclays' note') "
                    "and date phrases — those become filters below. Keep the substance: tickers, "
                    "metrics, themes. If unsure, echo the original question."
                ),
            },
            "publisher": {
                "type": "string",
                "description": (
                    "If the user restricts the answer to research from ONE specific firm, its "
                    "name (preferably one of: " + ", ".join(KNOWN_PUBLISHERS) + "). Empty string "
                    "if no single firm is named. IMPORTANT: if the user COMPARES firms (e.g. 'UBS "
                    "vs Barclays'), leave this empty — a comparison must search all of them."
                ),
            },
            "doc_type": {
                "type": "string",
                "enum": ["sell_side", "corporate", "any"],
                "description": (
                    "sell_side = the user specifically wants bank/broker analyst research. "
                    "corporate = specifically company-issued material (NVIDIA decks, earnings, CFO "
                    "commentary). any = unspecified (the default; do not force a type)."
                ),
            },
            "date_from": {
                "type": "string",
                "description": (
                    "Start date as YYYY-MM-DD, ONLY when the user names an explicit PUBLICATION "
                    "date that INCLUDES A YEAR (e.g. 'since August 2025' -> 2025-08-01). Leave "
                    "EMPTY for: a bare month with no year ('the September note'); a day with no "
                    "year ('the Sep 22 note'); a relative horizon ('past two years', 'recent', "
                    "'latest'); OR a date that describes a METRIC, not the document (a 'Dec-2026 "
                    "price target' is the target's horizon, NOT the document date). When unsure, "
                    "leave empty — a wrong date filter hides the real answer."
                ),
            },
            "date_to": {
                "type": "string",
                "description": (
                    "End date as YYYY-MM-DD, under the SAME strict rule as date_from (explicit "
                    "publication date with a year only). Empty string otherwise."
                ),
            },
        },
        "required": ["search_query", "publisher", "doc_type", "date_from", "date_to"],
    },
}


def _parse_date(raw: str) -> date | None:
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return None  # a partial/garbled date is dropped, not guessed at


def finalize_spec(raw: dict, query: str) -> QuerySpec:
    """Build a validated `QuerySpec` from a raw LLM dict. Shared by `analyze_query` and the router.

    Publisher is kept only if RECOGNIZED (an unknown firm drops the filter, never hides docs —
    doc/decisions.md); doc_type is enum-guarded; only explicit absolute dates survive.
    """
    publisher, recognized = canonicalize_publisher(raw.get("publisher", ""))
    doc_type = raw.get("doc_type", "any")
    return QuerySpec(
        search_query=(raw.get("search_query") or "").strip() or query,
        publisher=publisher if recognized else None,
        doc_type=doc_type if doc_type in _DOC_TYPES else None,
        date_from=_parse_date(raw.get("date_from", "")),
        date_to=_parse_date(raw.get("date_to", "")),
    )


def analyze_query(provider, query: str) -> QuerySpec:
    """Parse `query` into a QuerySpec via one cheap structured LLM call.

    Degrades to `QuerySpec(search_query=query)` (no filters) on ANY failure — the read path must
    stay answerable even when the analysis pass misbehaves.
    """
    try:
        raw = provider.extract(
            tool=TOOL_ANALYZE,
            content=[{"type": "text", "text": query}],
            model=CHEAP_MODEL,
        )
    except Exception:
        return QuerySpec(search_query=query)
    if not isinstance(raw, dict):
        return QuerySpec(search_query=query)
    return finalize_spec(raw, query)
