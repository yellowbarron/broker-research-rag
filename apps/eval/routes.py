"""Freeze the router's decisions to a file, and replay them — so an A/B is actually paired.

The router is an LLM call, so the same question can be rewritten into a different `search_query` on
a different run, which changes the candidate pool underneath the thing being measured. Two runs of
an **identical** config eleven days apart moved the metrics on **7 of 21** questions, and on 5 of
those the route label was unchanged — the drift lives in the rewritten query, which the reports
never recorded. A reranker A/B that routes each arm separately is therefore confounded: "reranker on
vs off" is entangled with "the router phrased it differently."

Freezing the plan once and replaying it for every arm removes that, so the only difference between
arms is the thing under test. It also makes a run reproducible and skips one LLM call per question.

Only the scalar fields of `QueryPlan`/`QuerySpec` are serialized — enough to rebuild the plan
exactly; dates round-trip as ISO strings.
"""
from __future__ import annotations

from datetime import date

from apps.retrieval.query_analysis import QuerySpec
from apps.retrieval.router import QueryPlan


def plan_to_dict(plan: QueryPlan) -> dict:
    """Serialize a routing plan to JSON-safe primitives."""
    spec = plan.spec
    return {
        "intent": plan.intent,
        "axis": plan.axis,
        "entities": list(plan.entities),
        "ticker": plan.ticker,
        "market_kind": plan.market_kind,
        "spec": {
            "search_query": spec.search_query,
            "publisher": spec.publisher,
            "doc_type": spec.doc_type,
            "date_from": spec.date_from.isoformat() if spec.date_from else None,
            "date_to": spec.date_to.isoformat() if spec.date_to else None,
        },
    }


def plan_from_dict(payload: dict) -> QueryPlan:
    """Rebuild a routing plan from `plan_to_dict` output (round-trips exactly)."""
    raw = payload["spec"]
    spec = QuerySpec(
        search_query=raw["search_query"],
        publisher=raw.get("publisher"),
        doc_type=raw.get("doc_type"),
        date_from=date.fromisoformat(raw["date_from"]) if raw.get("date_from") else None,
        date_to=date.fromisoformat(raw["date_to"]) if raw.get("date_to") else None,
    )
    return QueryPlan(
        intent=payload["intent"],
        spec=spec,
        axis=payload.get("axis"),
        entities=list(payload.get("entities") or []),
        ticker=payload.get("ticker"),
        market_kind=payload.get("market_kind"),
    )
