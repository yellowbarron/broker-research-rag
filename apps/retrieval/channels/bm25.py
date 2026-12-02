"""BM25 (keyword) channel — true Okapi BM25 over the chunk corpus.

Chosen over Postgres full-text (`ts_rank`, not real BM25) for correctness at this scale (doc/decisions.md
§6). The index is built once per process from the chunk table and cached in memory; 1,407 chunks is
a few MB. The document text is the UNION of heading breadcrumb + LLM summary + raw content, so BM25
matches exact tokens in serialized tables that the dense channel (which sees only the summary) never
indexed.

Production caveat: this in-memory index is per-process — under gunicorn/Celery each worker holds its
own copy, and none sees a newly ingested doc until `refresh_bm25()` is called in that process. Fine
for a static demo corpus; past RAM, move keyword search to a shared/rebuilt index (doc/decisions.md:
"Revisit if the corpus outgrows memory").
"""
from __future__ import annotations

import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from apps.ingestion.models import Chunk

# Finance tokens survive whole: an optional leading '$', an alphanumeric core with internal '.'/'-',
# and an optional trailing '%' — so $175.00, nvda.o, c2027e, 30% stay single tokens. Lowercased, no
# stemming (these tokens are literal). The SAME tokenizer runs on corpus and query — any divergence
# silently tanks recall. (A bare leading minus, as in "-3%", is not kept as sign; it reads as "3%".)
_TOKEN = re.compile(r"\$?[a-z0-9]+(?:[.\-][a-z0-9]+)*%?")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def _doc_text(headings, summary: str, content: str) -> str:
    parts = list(headings or [])
    if summary:
        parts.append(summary)
    parts.append(content or "")
    return "\n".join(parts)


def bm25_text(chunk: Chunk) -> str:
    """The text BM25 indexes for one chunk (exposed for tests / inspection)."""
    return _doc_text(chunk.section_headings, chunk.summary, chunk.content)


@lru_cache(maxsize=1)
def _index() -> tuple[BM25Okapi | None, list[str]]:
    """Build and cache the BM25 index + its parallel chunk-id list from the DB (one per process).

    Returns `(None, [])` on an empty corpus — `BM25Okapi([])` divides by zero, and "nothing indexed
    yet" is a legitimate state (a fresh DB before ingestion).
    """
    ids: list[str] = []
    corpus: list[list[str]] = []
    rows = Chunk.objects.filter(embedding__isnull=False).values_list(
        "id", "section_headings", "summary", "content"
    )
    for cid, headings, summary, content in rows.iterator():
        ids.append(str(cid))
        corpus.append(_tokenize(_doc_text(headings, summary, content)))
    if not corpus:
        return None, []
    return BM25Okapi(corpus), ids


def refresh_bm25() -> None:
    """Drop the cached index so the next search rebuilds it (call after ingesting new chunks)."""
    _index.cache_clear()


def bm25_search(query: str, allowed: set[str] | None, pool: int) -> list[tuple[str, float]]:
    """Return up to `pool` `(chunk_id, bm25_score)` pairs, best first.

    `allowed` is the pre-filtered id set (or `None` to search the whole corpus). We score globally
    (global IDF is more meaningful than per-subset IDF) then keep only allowed ids — that is
    "pre-fusion" in the only sense that matters: RRF sees only admissible candidates. Zero-score
    chunks (no query-term overlap) are dropped so they never pollute the fused ranking.
    """
    tokens = _tokenize(query)
    if not tokens:
        return []
    index, ids = _index()
    if index is None:  # empty corpus (nothing ingested yet)
        return []
    scores = index.get_scores(tokens)
    ranked = sorted(zip(ids, scores, strict=True), key=lambda p: p[1], reverse=True)

    out: list[tuple[str, float]] = []
    for cid, score in ranked:
        if score <= 0:
            break  # ranked descending → everything after here is also ≤ 0
        if allowed is not None and cid not in allowed:
            continue
        out.append((cid, float(score)))
        if len(out) >= pool:
            break
    return out
