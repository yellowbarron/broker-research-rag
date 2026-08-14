"""Provider interfaces + factories.

The rest of the system depends on the *interfaces* (Protocols) here, never on a
concrete vendor. That keeps Claude/Voyage swappable and lets everything run offline
against deterministic stubs (no API keys) during development and tests.
"""
from .embeddings import EmbeddingProvider, get_embedding_provider
from .llm import LLMProvider, get_llm_provider
from .rerank import RerankProvider, get_rerank_provider

__all__ = [
    "EmbeddingProvider",
    "get_embedding_provider",
    "LLMProvider",
    "get_llm_provider",
    "RerankProvider",
    "get_rerank_provider",
]
