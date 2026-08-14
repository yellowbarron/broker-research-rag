"""Embedding providers.

`StubEmbeddingProvider` produces deterministic, hash-derived vectors so the ingestion
and retrieval code can be built and unit-tested offline (no keys, reproducible).
`VoyageEmbeddingProvider` is the real implementation, finalized in the ingestion phase
once keys are available (voyage-3-large for text, voyage-multimodal-3 for images).
"""
from __future__ import annotations

import hashlib
from typing import Protocol, runtime_checkable

from django.conf import settings


@runtime_checkable
class EmbeddingProvider(Protocol):
    dim: int

    def embed_texts(
        self, texts: list[str], input_type: str = "document"
    ) -> list[list[float]]: ...

    def embed_images(self, image_paths: list[str]) -> list[list[float]]: ...


class StubEmbeddingProvider:
    """Deterministic pseudo-embeddings — semantically meaningless but stable.

    Same input always yields the same vector, so retrieval wiring and tests are
    reproducible without any network/API dependency.
    """

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        repeated = (digest * (self.dim // len(digest) + 1))[: self.dim]
        # Map bytes (0..255) into roughly [-1, 1].
        return [(b / 127.5) - 1.0 for b in repeated]

    def embed_texts(
        self, texts: list[str], input_type: str = "document"
    ) -> list[list[float]]:
        # input_type is ignored: same text → same vector regardless, so a query that equals a
        # chunk's text lands at cosine distance 0 — which the retrieval wiring tests rely on.
        return [self._vec(t) for t in texts]

    def embed_images(self, image_paths: list[str]) -> list[list[float]]:
        return [self._vec("img:" + p) for p in image_paths]


class VoyageEmbeddingProvider:
    """Real Voyage embeddings (voyage-3-large for text; voyage-multimodal-3 for images later)."""

    TEXT_MODEL = "voyage-3-large"  # 1024-d default → matches EMBED_DIM

    def __init__(self, api_key: str, dim: int) -> None:
        if not api_key:
            raise RuntimeError("VOYAGE_API_KEY empty; set EMBEDDING_PROVIDER=stub to run offline.")
        self.dim = dim
        self._api_key = api_key
        self._client = None

    def _voyage(self):
        if self._client is None:
            import voyageai

            self._client = voyageai.Client(api_key=self._api_key)
        return self._client

    def embed_texts(
        self, texts: list[str], input_type: str = "document"
    ) -> list[list[float]]:
        # voyage-3-large is an asymmetric model: documents are embedded with input_type="document"
        # at ingestion, queries with input_type="query". Matching the query side improves recall —
        # the read path passes "query"; ingestion keeps the "document" default.
        resp = self._voyage().embed(texts, model=self.TEXT_MODEL, input_type=input_type)
        return resp.embeddings

    def embed_images(self, image_paths: list[str]) -> list[list[float]]:
        raise NotImplementedError("voyage-multimodal-3 — wired in the multimodal phase.")


def get_embedding_provider() -> EmbeddingProvider:
    """Factory: pick the provider named by settings.EMBEDDING_PROVIDER."""
    dim = settings.EMBED_DIM
    if settings.EMBEDDING_PROVIDER == "voyage":
        return VoyageEmbeddingProvider(settings.VOYAGE_API_KEY, dim)
    return StubEmbeddingProvider(dim)
