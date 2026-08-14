"""Comparative retrieval — the fix for the multi-entity benchmark.

"Compare NVDA's price target, UBS vs Barclays" fails under one fused top-k: whichever firm's chunks
match hardest crowd the other out, so the synthesizer never sees both and abstains. Here we retrieve
each entity **separately**, with a **guaranteed per-entity budget**, then merge — so every entity is
represented in the synthesis context. Each sub-retrieval is a normal `search_semantic` call (hard
filter + hybrid + rerank all reused), differing only in how its `QuerySpec` is built:

- **publisher axis** ("UBS vs Barclays") → each sub-query hard-filters to one firm, so filters flip
  from a liability into the asset that isolates each side.
- **subject axis** ("NVDA vs AMD") → the subject is content-match, not a metadata filter (mvp §2),
  so the entity is prepended to the search text; the base filters (doc_type/date/publisher) still
  apply to every subject.
"""
from __future__ import annotations

import math
from dataclasses import replace

from django.conf import settings

from .query_analysis import QuerySpec
from .router import QueryPlan
from .tools import RetrievalHit, search_semantic


def _subspec(plan: QueryPlan, entity: str) -> QuerySpec:
    """The per-entity QuerySpec: a publisher hard-filter, or the entity folded into search text."""
    if plan.axis == "publisher":
        return replace(plan.spec, publisher=entity)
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
