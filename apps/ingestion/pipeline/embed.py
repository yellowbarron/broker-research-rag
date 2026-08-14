"""Embed chunks with Voyage (batched).

Embeds the CONTEXTUALIZED text = heading breadcrumb + the retrieval body, where the body is a
table's LLM summary if present, else the chunk content (prose, or a chart caption). The raw content
is kept on the chunk for display + BM25. See doc/mvp.md §6a, §6b.
"""
from __future__ import annotations

from apps.core.providers import get_embedding_provider

BATCH = 32


def embed_text(chunk) -> str:
    body = chunk.summary or chunk.content
    heads = " / ".join(chunk.section_headings) if chunk.section_headings else ""
    return f"{heads}\n\n{body}" if heads else body


def embed_chunks(chunks) -> int:
    provider = get_embedding_provider()
    targets = [c for c in chunks if (c.summary or c.content)]
    for i in range(0, len(targets), BATCH):
        batch = targets[i:i + BATCH]
        vectors = provider.embed_texts([embed_text(c)[:8000] for c in batch])
        for chunk, vec in zip(batch, vectors):
            chunk.embedding = vec
            chunk.save(update_fields=["embedding"])
    return len(targets)
