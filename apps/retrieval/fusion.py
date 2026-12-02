"""Reciprocal Rank Fusion (RRF).

Merges the dense and BM25 rankings without normalizing their (incomparable) score scales — RRF uses
only each item's *rank* per list. A chunk's fused score sums `1/(k+rank)` across the two channels,
so a chunk ranked highly by *both* channels floats to the top (agreement is rewarded). Parameter-
light and robust; the canonical `k=60` dampens the influence of any single low rank. See doc/decisions.md
§6.
"""
from __future__ import annotations


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse per-channel rankings (each a best-first list of chunk_ids) into one ranked list.

    Args:
        rankings: one list of chunk_ids per channel, ordered best-first.
        k: RRF constant; larger flattens the contribution of rank position.

    Returns `(chunk_id, fused_score)` sorted by score descending, with a deterministic chunk_id
    tie-break so identical inputs always produce identical output (reproducibility).
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
