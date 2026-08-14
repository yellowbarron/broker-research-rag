"""Query condensation — the in-session memory front of the read path.

A follow-up like "…and Barclays?" means nothing to the retriever on its own. This rewrites the
LATEST user message into a STANDALONE query using the recent transcript, so the existing router +
hybrid search work unchanged. Memory shapes the QUERY here; it never supplies facts — answers still
come only from freshly retrieved, cited chunks (see synthesize.py / orchestrator.py).

Degrade, never abort: no history, an API error, or garbled output all collapse to the raw query, so
a flaky condense pass can never turn a good question into a bad retrieval. No LLM call is made when
there is no history (the first turn and single-shot users pay nothing).
"""
from __future__ import annotations

from dataclasses import dataclass

from .history import format_history
from .query_analysis import CHEAP_MODEL

TOOL_CONDENSE = {
    "name": "condense_query",
    "description": (
        "Rewrite the user's latest message into a standalone search query, using the prior "
        "conversation only to resolve references."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "standalone_query": {
                "type": "string",
                "description": (
                    "The user's LATEST message rewritten to stand on its own: resolve references "
                    "('it', 'that broker', 'the same period') and make explicit any ticker, firm, "
                    "metric, or timeframe that only appears in earlier turns. Keep it a concise "
                    "retrieval query. If the latest message starts a NEW topic unrelated to the "
                    "earlier turns, return it UNCHANGED."
                ),
            },
            "is_follow_up": {
                "type": "boolean",
                "description": "True if the latest message depends on earlier turns.",
            },
            "new_topic": {
                "type": "boolean",
                "description": (
                    "True if the latest message begins a topic unrelated to the earlier turns — "
                    "then standalone_query is the message unchanged (do not inject stale context)."
                ),
            },
        },
        "required": ["standalone_query", "is_follow_up", "new_topic"],
    },
}

_PROMPT = (
    "You rewrite the user's LATEST message into a standalone query for a document retrieval "
    "system. Use the CONVERSATION SO FAR only to resolve what the latest message refers to — "
    "pronouns, 'that broker', 'the same period', or an omitted ticker/firm/metric/timeframe — and "
    "make those explicit in the rewrite. If the user compares the company's OWN figure/guidance to "
    "one or more brokers/analysts, keep the company AND each named firm as DISTINCT compared "
    "parties — do not collapse them. If the latest message starts a NEW topic unrelated to the "
    "earlier turns, set new_topic=true and return it UNCHANGED. Do NOT answer the question; only "
    "rewrite it. Invent nothing that is not in the conversation."
)


@dataclass
class CondenseResult:
    standalone_query: str
    ran: bool = False        # did an LLM call happen (False on the first turn / no history)
    new_topic: bool = False


def condense_query(provider, query: str, history) -> CondenseResult:
    """Rewrite `query` into a standalone query using `history`. Degrades to the raw query on ANY
    failure; makes no LLM call when there is no history."""
    if not history:
        return CondenseResult(standalone_query=query)

    body = f"CONVERSATION SO FAR:\n{format_history(history)}\n\nLATEST MESSAGE: {query}"
    try:
        raw = provider.extract(
            tool=TOOL_CONDENSE,
            content=[{"type": "text", "text": f"{_PROMPT}\n\n{body}"}],
            model=CHEAP_MODEL,
        )
    except Exception:
        return CondenseResult(standalone_query=query)
    if not isinstance(raw, dict):
        return CondenseResult(standalone_query=query)

    standalone = (raw.get("standalone_query") or "").strip() or query
    return CondenseResult(
        standalone_query=standalone, ran=True, new_topic=bool(raw.get("new_topic", False)),
    )
