"""Dense (vector) channel — meaning-based nearest-neighbour over pgvector.

The query is embedded once (with `input_type="query"` — voyage-3-large is asymmetric) and ranked
against the chunk embeddings by cosine distance, using pgvector's HNSW index. The hard metadata
filter is pushed into the SQL `WHERE` (via `base_qs`), not applied in Python, so the database does
the selection.
"""
from __future__ import annotations

from pgvector.django import CosineDistance


def dense_search(qvec: list[float], base_qs, pool: int) -> list[tuple[str, float]]:
    """Return up to `pool` `(chunk_id, cosine_distance)` pairs, nearest first.

    `base_qs` is the pre-filtered `allowed_chunks(spec)` queryset — the hard filter is already
    baked in. Smaller distance = more similar.

    Note (production): pgvector post-filters HNSW results against the WHERE clause, so a very
    selective filter can yield fewer than `pool` rows; negligible at this corpus size, tunable via
    a larger `ef_search` or a partial index if it ever matters.
    """
    rows = (
        base_qs.annotate(distance=CosineDistance("embedding", qvec))
        .order_by("distance")
        .values_list("id", "distance")[:pool]
    )
    return [(str(cid), float(dist)) for cid, dist in rows]
