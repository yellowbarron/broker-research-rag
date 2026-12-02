"""The HARD metadata filter (doc/decisions.md).

For a risk-first PM a false positive is worse than a miss, so a named `publisher` / `doc_type` /
date range is applied as a **hard constraint** — and, crucially, **pre-fusion**: it restricts each
channel's candidates *before* Reciprocal Rank Fusion, so fusion only ever ranks admissible chunks
(fusing first and filtering second could leave fewer than `final_k` survivors).

The unknown-bucket rule (doc/decisions.md): a `WHERE` clause is added **only** for an attribute the
query actually constrained. An unconstrained query searches everything, `unknown`/unattributed docs
included. When an attribute *is* constrained, unattributed docs fall out for free:
  - `publisher = "UBS"` can't match `publisher = ""` or an unrecognized firm name;
  - `doc_type = "sell_side"` can't match `"unknown"`;
  - a `publication_date` range can't match a NULL date (SQL NULL comparisons are false).
So misclassification only ever costs recall on a *filtered* query — it never fabricates an answer,
and the doc stays fully visible to unfiltered search.
"""
from __future__ import annotations

from django.db.models import QuerySet

from apps.ingestion.models import Chunk

from .query_analysis import QuerySpec


def allowed_chunks(spec: QuerySpec) -> QuerySet:
    """Chunks admissible under `spec`'s hard filters — the pre-fusion candidate universe.

    Base set is every embedded chunk; a clause is added only per constrained attribute.
    """
    qs = Chunk.objects.filter(embedding__isnull=False)
    if spec.publisher is not None:
        qs = qs.filter(document__publisher=spec.publisher)
    if spec.doc_type is not None:
        qs = qs.filter(document__doc_type=spec.doc_type)
    if spec.date_from is not None:
        qs = qs.filter(document__publication_date__gte=spec.date_from)
    if spec.date_to is not None:
        qs = qs.filter(document__publication_date__lte=spec.date_to)
    return qs


def allowed_ids(spec: QuerySpec) -> set[str] | None:
    """The admissible chunk-id set for the in-memory BM25 channel.

    Returns `None` when the query has no filters — the signal for BM25 to skip the intersection and
    score the whole corpus. Ids are strings so they line up with the BM25 index and RRF keys.
    """
    if not spec.has_filter():
        return None
    return {str(cid) for cid in allowed_chunks(spec).values_list("id", flat=True)}
