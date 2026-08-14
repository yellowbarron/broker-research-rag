"""Rerank the fused candidate pool before synthesis (doc/mvp.md §6, Task 8).

`apply_rerank` re-scores the RRF-fused hits against the query with a cross-encoder and keeps the top
`final_k`, so the synthesizer reads the most RELEVANT chunks, not just the most retrievable.
First-stage retrieval (bi-encoder + BM25) ranks by generic similarity; a reranker reads the query
and each passage together, which is materially better at putting the right chunk on top.

It **fails soft**: any reranker error degrades to the first-stage (RRF) order and keeps going — a
Voyage timeout must never turn a good retrieval into an error. That try/except is load-bearing.
"""
from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid a circular import — tools imports this module
    from .tools import RetrievalHit

_RERANK_TEXT_CHARS = 1500  # tighter than synthesis (2500) to bound rerank latency/cost


def _rerank_text(hit: RetrievalHit) -> str:
    """What the reranker scores for one hit: the clean summary then the raw content."""
    summary = hit.metadata.get("summary") or ""
    body = f"{summary}\n{hit.content}" if summary else hit.content
    return body[:_RERANK_TEXT_CHARS]


def apply_rerank(
    hits: list[RetrievalHit], query: str, *, reranker, final_k: int, diag: dict | None = None
) -> list[RetrievalHit]:
    """Reorder `hits` by cross-encoder relevance and keep the top `final_k`.

    Degrades to `hits[:final_k]` (RRF order) on any reranker failure. `diag`, if given, records the
    stage for the trace. The reranker returns indices relative to the `documents` list we pass, so
    `docs` MUST be built in `hits` order — the index→hit mapping depends on it.
    """
    if not hits:
        return hits
    docs = [_rerank_text(h) for h in hits]
    t = perf_counter()
    try:
        ranked = reranker.rerank(query, docs, top_k=final_k)
    except Exception:
        if diag is not None:
            diag.update(
                reranked=True, rerank_error=True, rerank_pool=len(hits),
                rerank_n=min(final_k, len(hits)), rerank_ms=int((perf_counter() - t) * 1000),
                rerank_model=getattr(reranker, "model", "stub"),
            )
        return hits[:final_k]

    out: list[RetrievalHit] = []
    for idx, score in ranked:
        if 0 <= idx < len(hits):  # defensive: ignore an out-of-range index
            hit = hits[idx]
            hit.metadata["rrf_score"] = hit.score  # preserve the first-stage score for audit
            hit.score = float(score)
            out.append(hit)
    if diag is not None:
        diag.update(
            reranked=True, rerank_pool=len(hits), rerank_n=len(out),
            rerank_ms=int((perf_counter() - t) * 1000),
            rerank_model=getattr(reranker, "model", "stub"),
        )
    return out
