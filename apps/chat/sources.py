"""Views for the citation "open source page" drawer (kept separate from the main chat views).

Resolves a citation's source PDF page by UUID and serves it as a rendered image so a PM can verify a
citation against the original document. Keyed strictly on model UUID PKs — never a client-supplied
path — and page indices are bounds-checked before anything is rasterised.
"""
from __future__ import annotations

from django.http import FileResponse, Http404, JsonResponse

from apps.ingestion.models import Chunk, Document
from apps.ingestion.pageimages import page_sizes, render_page


def source_manifest(request, chunk_id):
    """What the drawer needs to lay out a citation's document: which doc, the cited page, the page
    count, and per-page point sizes (so image placeholders reserve the right aspect ratio)."""
    try:
        chunk = Chunk.objects.select_related("document").get(id=chunk_id)
    except Chunk.DoesNotExist as exc:
        raise Http404("unknown citation") from exc
    document = chunk.document
    try:
        sizes = page_sizes(document)
    except FileNotFoundError:
        return JsonResponse({"error": "source PDF unavailable"}, status=404)
    return JsonResponse({
        "doc_id": str(document.id),
        "title": document.display_name,
        "page": chunk.page,
        "page_count": len(sizes),
        "sizes": sizes,
    })


def source_page(request, doc_id, page):
    """Serve one page of a document as a PNG (rendered on first request, cached thereafter)."""
    try:
        document = Document.objects.get(id=doc_id)
    except Document.DoesNotExist as exc:
        raise Http404("unknown document") from exc
    try:
        path = render_page(document, page)
    except FileNotFoundError as exc:
        raise Http404("source PDF unavailable") from exc
    except ValueError as exc:  # page out of range
        raise Http404("page out of range") from exc
    response = FileResponse(open(path, "rb"), content_type="image/png")
    response["Cache-Control"] = "private, max-age=86400"
    return response
