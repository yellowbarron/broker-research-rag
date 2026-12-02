"""Comparative retrieval — the fix for the multi-entity benchmark.

"Compare NVDA's price target, UBS vs Barclays" fails under one fused top-k: whichever firm's chunks
match hardest crowd the other out, so the synthesizer never sees both and abstains. Here we retrieve
each entity **separately**, with a **guaranteed per-entity budget**, then merge — so every entity is
represented in the synthesis context. Each sub-retrieval is a normal `search_semantic` call (hard
filter + hybrid + rerank all reused), differing only in how its `QuerySpec` is built:

- **publisher axis** ("UBS vs Barclays") → each sub-query hard-filters to one firm, so filters flip
  from a liability into the asset that isolates each side. The firms' NAMES are then stripped from
  the search text (see `_strip_entities`) — once the publisher is a hard filter the name carries no
  information, and leaving it in actively hurts.
- **subject axis** ("NVDA vs AMD") → the subject is content-match, not a metadata filter (mvp §2),
  so the entity is prepended to the search text; the base filters (doc_type/date/publisher) still
  apply to every subject.
"""
from __future__ import annotations

import math
import re
from dataclasses import replace

from django.conf import settings

from .query_analysis import QuerySpec
from .router import QueryPlan
from .tools import RetrievalHit, search_semantic


def _strip_entities(text: str, entities: list[str]) -> str:
    """Drop the compared firms' names from a publisher-axis sub-query.

    That sub-query is ALREADY hard-filtered to one publisher, so the firm's name carries no
    information — and it actively hurts, because the chunks densest in "UBS" are the disclaimer and
    source-attribution boilerplate ("This report has been prepared by UBS Securities LLC...",
    "Source: Company accounts, UBS estimates"), which then crowd out the page-1 table holding the
    actual price target.

    Measured on the benchmark question ("compare NVDA price target, UBS vs Barclays"): with the
    names left in, the one UBS chunk containing $175 fell OUTSIDE the top 5; stripped, it ranked
    1st-2nd across three phrasings. The router is supposed to strip source-attribution phrases
    itself (see query_analysis.TOOL_ANALYZE) but does not do so reliably, so we enforce it here.

    Returns the original text if stripping would leave nothing to search on.
    """
    stripped = text
    for entity in entities:
        stripped = re.sub(rf"\b{re.escape(entity)}\b", " ", stripped, flags=re.IGNORECASE)
    stripped = " ".join(stripped.split())
    return stripped or text


def _subspec(plan: QueryPlan, entity: str) -> QuerySpec:
    """The per-entity QuerySpec: a publisher hard-filter, or the entity folded into search text."""
    if plan.axis == "publisher":
        return replace(plan.spec, publisher=entity,
                       search_query=_strip_entities(plan.spec.search_query, plan.entities))
    # Subject axis does the OPPOSITE on purpose: the subject is content-match, not a filter
    # (doc/decisions.md), so the entity must be IN the search text to select anything.
    return replace(plan.spec, search_query=f"{entity} {plan.spec.search_query}".strip())


def retrieve_comparative(
    plan: QueryPlan, *, embedder=None, reranker=None, sub_diags: list | None = None,
    final_k: int | None = None, rerank: bool | None = None,
) -> list[RetrievalHit]:
    """Retrieve each entity separately with a guaranteed budget, then merge (deduped, tagged).

    `per_k = max(4, ceil(FINAL_K / n))` guarantees each entity reaches synthesis (e.g. 5+5, never
    10+0) — the whole point. `sub_diags`, if given, collects a per-entity record for the trace.
    `final_k` overrides the total budget (the eval harness passes a deeper pool for recall@50).
    """
    n = len(plan.entities)
    budget = final_k or settings.FINAL_K
    per_k = max(4, math.ceil(budget / n)) if n else budget

    merged: list[RetrievalHit] = []
    seen: set[str] = set()
    for entity in plan.entities:
        spec = _subspec(plan, entity)
        diag: dict = {}
        hits = search_semantic(
            spec.search_query, spec, final_k=per_k,
            embedder=embedder, reranker=reranker, diag=diag, rerank=rerank,
        )
        if sub_diags is not None:
            sub_diags.append({"entity": entity, "n": len(hits), **diag})
        for hit in hits:
            if hit.chunk_id in seen:
                continue  # subject-axis pools can overlap; publisher-axis pools are disjoint
            seen.add(hit.chunk_id)
            hit.metadata["compare_entity"] = entity  # provenance: which side this chunk supports
            merged.append(hit)
    return merged
