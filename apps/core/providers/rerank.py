"""Reranking providers.

A reranker (cross-encoder) re-scores a shortlist of candidate passages against the query directly,
which is more precise than the bi-encoder similarity used for first-stage retrieval — it reads the
query and each passage *together*. We run it over the RRF-fused pool so the chunks the synthesizer
sees (and cites from) are the most relevant, not just the most retrievable.

Kept behind this seam like the LLM/embedding providers: the `Stub` returns identity order so the
read path and tests run offline and deterministically; `Voyage` is the real implementation.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from django.conf import settings


@runtime_checkable
class RerankProvider(Protocol):
    def rerank(
        self, query: str, documents: list[str], top_k: int | None = None
    ) -> list[tuple[int, float]]: ...


class StubRerankProvider:
    """Offline reranker: returns the documents in their INPUT order with descending scores.

    Identity order matters — with the reranker flag on but this stub selected, reranking the fused
    pool and cutting to top-k yields exactly the first-stage (RRF) ordering, so enabling the flag
    offline is a provable no-op and tests stay deterministic.
    """

    def rerank(
        self, query: str, documents: list[str], top_k: int | None = None
    ) -> list[tuple[int, float]]:
        pairs = [(i, float(len(documents) - i)) for i in range(len(documents))]
        return pairs[:top_k] if top_k else pairs


class VoyageRerankProvider:
    """Real Voyage cross-encoder rerank (rerank-2-lite by default)."""

    def __init__(self, api_key: str, model: str) -> None:
        if not api_key:
            raise RuntimeError("VOYAGE_API_KEY empty; set RERANK_PROVIDER=stub to run offline.")
        self.model = model
        self._api_key = api_key
        self._client = None

    def _voyage(self):
        if self._client is None:
            import voyageai

            self._client = voyageai.Client(api_key=self._api_key)
        return self._client

    def rerank(
        self, query: str, documents: list[str], top_k: int | None = None
    ) -> list[tuple[int, float]]:
        resp = self._voyage().rerank(query, documents, model=self.model, top_k=top_k)
        # r.index is relative to the `documents` list we passed, in that exact order.
        return [(r.index, r.relevance_score) for r in resp.results]


def get_rerank_provider() -> RerankProvider:
    """Factory: pick the provider named by settings.RERANK_PROVIDER (stub | voyage)."""
    if settings.RERANK_PROVIDER == "voyage":
        return VoyageRerankProvider(settings.VOYAGE_API_KEY, settings.RERANK_MODEL)
    return StubRerankProvider()
