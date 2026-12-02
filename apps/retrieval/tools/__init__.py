"""Retrieval tools — the read path's search primitive.

`search_semantic` is the one composed retrieval call: embed the query, run the dense + BM25 channels
over the pre-filtered candidate universe, fuse with RRF, and hydrate the top-k into `RetrievalHit`s
carrying everything needed to cite and to surface the original asset. It is deliberately reusable —
the orchestrator calls it today; the eval harness (doc/decisions.md) will reuse it unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any

from django.conf import settings

from apps.core.providers import get_embedding_provider, get_rerank_provider
from apps.ingestion.models import Chunk

from ..channels.bm25 import bm25_search
from ..channels.dense import dense_search
from ..filters import allowed_chunks, allowed_ids
from ..fusion import rrf_fuse
from ..query_analysis import QuerySpec
from ..rerank import apply_rerank


@dataclass
class RetrievalHit:
    """One retrieved unit with the provenance needed to cite it."""

    chunk_id: str
    score: float
    citation: str
    content: str
    modality: str = "text"
    metadata: dict[str, Any] = field(default_factory=dict)


def _asset_ref(chunk: Chunk) -> dict | None:
    """The original visual crop for a figure/table chunk, so the UI can show it alongside the text
    (case-study requirement: surface the textual summary AND the original asset)."""
    asset = next(iter(chunk.assets.all()), None)  # prefetched; figures carry one chart crop
    if asset is None or not asset.image:
        return None
    return {
        "asset_id": str(asset.id),
        "image_url": asset.image.url,
        "figure_label": asset.figure_label,
        "kind": asset.asset_kind,
        "page": asset.page,
    }


def _hydrate(fused: list[tuple[str, float]]) -> list[RetrievalHit]:
    """Turn fused `(chunk_id, score)` pairs into RetrievalHits, preserving fused order.

    One batched query (select_related document, prefetch_related assets) avoids N+1 over the ~k
    survivors; a dict restores the RRF ranking that the DB does not preserve.
    """
    ids = [cid for cid, _ in fused]
    if not ids:
        return []
    by_id = {
        str(c.id): c
        for c in Chunk.objects.filter(id__in=ids)
        .select_related("document")
        .prefetch_related("assets")
    }
    hits: list[RetrievalHit] = []
    for cid, score in fused:
        chunk = by_id.get(cid)
        if chunk is None:
            continue  # a candidate id with no surviving row (e.g. deleted mid-flight) — skip
        doc = chunk.document
        hits.append(
            RetrievalHit(
                chunk_id=cid,
                score=score,
                citation=chunk.citation(),
                content=chunk.content,
                modality=chunk.modality,
                metadata={
                    "page": chunk.page,
                    "sha256": doc.sha256,  # doc identity; eval gold keys on (sha256, page)
                    # The subject company often appears ONLY here: a chunk can state a figure
                    # without naming the company, while its document does. See synthesize.py.
                    "document": doc.display_name,
                    "publisher": doc.publisher,
                    "doc_type": doc.doc_type,
                    "publication_date": (
                        doc.publication_date.isoformat() if doc.publication_date else None
                    ),
                    "section_headings": chunk.section_headings,
                    "element_type": chunk.element_type,
                    "summary": chunk.summary,  # tables/figures: the clean LLM proxy
                    "asset": _asset_ref(chunk),
                },
            )
        )
    return hits


def search_semantic(
    query: str,
    spec: QuerySpec,
    final_k: int | None = None,
    embedder=None,
    reranker=None,
    diag: dict | None = None,
    rerank: bool | None = None,
) -> list[RetrievalHit]:
    """Hybrid retrieval: dense + BM25 over the hard-filtered corpus, RRF-fused, [reranked], top-k.

    `spec` holds the hard filters (applied pre-fusion, per doc/decisions.md). When reranking is on, the
    top `RERANK_POOL` fused hits are cross-encoder re-scored and cut to `final_k`; otherwise the
    fused top-`final_k` is returned unchanged. `embedder`/`reranker` are injectable in tests;
    `rerank` overrides the global flag (the eval harness measures pre- vs post-rerank). `diag`, if
    given, is populated with per-stage counts + latency for the orchestrator's trace.
    """
    final_k = final_k or settings.FINAL_K
    embedder = embedder or get_embedding_provider()
    do_rerank = settings.RETRIEVAL_RERANKER if rerank is None else rerank

    base_qs = allowed_chunks(spec)
    # A hard DATE filter that leaves zero candidates is a wrong refusal, not a real constraint
    # (the corpus's own dates are narrow, and the query router sometimes mis-parses a bare month
    # or a metric's horizon into a date). Relax ONLY the date — publisher/doc_type stay hard, since
    # their empties are accepted misses (doc/decisions.md). The synthesizer states coverage bounds.
    if (spec.date_from or spec.date_to) and not base_qs.exists():
        spec = replace(spec, date_from=None, date_to=None)
        base_qs = allowed_chunks(spec)
        if diag is not None:
            diag["date_relaxed"] = True

    qvec = embedder.embed_texts([query], input_type="query")[0]

    t = perf_counter()
    dense = dense_search(qvec, base_qs, settings.DENSE_POOL)
    dense_ms = int((perf_counter() - t) * 1000)

    t = perf_counter()
    bm25 = bm25_search(query, allowed_ids(spec), settings.BM25_POOL)
    bm25_ms = int((perf_counter() - t) * 1000)

    fused = rrf_fuse([[cid for cid, _ in dense], [cid for cid, _ in bm25]], k=settings.RRF_K)
    if diag is not None:
        diag.update(
            dense_n=len(dense), bm25_n=len(bm25), fused_n=len(fused),
            dense_ms=dense_ms, bm25_ms=bm25_ms,
        )

    # Rerank the fused pool (a larger slice) down to final_k; else take the fused top-k directly.
    pool = max(settings.RERANK_POOL, final_k) if do_rerank else final_k
    hits = _hydrate(fused[:pool])
    if do_rerank:
        reranker = reranker or get_rerank_provider()
        hits = apply_rerank(hits, query, reranker=reranker, final_k=final_k, diag=diag)
    return hits


__all__ = ["RetrievalHit", "search_semantic"]
