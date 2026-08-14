"""Ingestion Center — the write-path UI (upload + corpus browser).

Execution model (demo): an uploaded PDF is saved, a `pending` Document row is created so the
monitor has something to poll immediately, and the heavy pipeline (`run_ingest`) runs in a
**background thread inside the web process** — no Celery worker needed. The request returns at
once; the page polls `status()` and shows the stages the pipeline already writes to the row
(Parsing → Chunking → Embedding → Done). Celery stays wired as the production path
(`apps.ingestion.tasks.ingest_document`); this UI just doesn't require it.

Docling must be importable, so launch the server with `--group ingestion`. If it isn't, the
background thread catches the ImportError and marks the row `error` with a clear message rather
than crashing — the failure is visible on the card, never silent.
"""
from __future__ import annotations

import hashlib
import threading
import uuid
from pathlib import Path

from django.conf import settings
from django.db import connection
from django.db.models import Count, Q
from django.http import JsonResponse
from django.shortcuts import render
from django.utils.dateparse import parse_date
from django.views.decorators.http import require_POST

from .models import Document, IngestStatus

UPLOAD_SUBDIR = "uploads"  # under MEDIA_ROOT
MONITOR_RECENT = 12        # docs shown when the monitor polls without an explicit id list


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def _run_pipeline(doc_id: str, path: str) -> None:
    """Background-thread entrypoint. Isolates *every* failure onto the Document row so a bad
    PDF (or a missing Docling install) surfaces on the card instead of dying in a daemon thread."""
    try:
        from apps.ingestion.pipeline.orchestrator import run_ingest  # lazy: needs Docling

        run_ingest(path)
    except Exception as exc:  # noqa: BLE001 — ImportError, parse failure, provider error, …
        Document.objects.filter(pk=doc_id).update(
            ingest_status=IngestStatus.ERROR,
            ingest_error=f"{type(exc).__name__}: {exc}"[:2000],
        )
    finally:
        connection.close()  # this thread owns its own DB connection — don't leak it


def _kickoff(doc_id: str, path: str) -> None:
    """Injection seam: tests monkeypatch this to a no-op so the heavy pipeline never runs."""
    threading.Thread(target=_run_pipeline, args=(doc_id, path), daemon=True).start()


def _filtered_docs(request):
    """Apply the corpus-browser filters (keyword, publisher, publication-date range)."""
    q = (request.GET.get("q") or "").strip()
    publisher = (request.GET.get("publisher") or "").strip()
    date_from = parse_date(request.GET.get("from") or "")
    date_to = parse_date(request.GET.get("to") or "")

    docs = Document.objects.all()
    if q:
        docs = docs.filter(
            Q(title__icontains=q) | Q(publisher__icontains=q) | Q(source_path__icontains=q)
        )
    if publisher:
        docs = docs.filter(publisher=publisher)
    if date_from:  # publication_date; undated docs never match a date bound (documented, honest)
        docs = docs.filter(publication_date__gte=date_from)
    if date_to:
        docs = docs.filter(publication_date__lte=date_to)
    return docs.annotate(n_chunks=Count("chunks")).order_by("-publication_date", "-created_at")


def center(request):
    """The Ingestion Center page. `X-Partial: 1` returns just the corpus rows (live filtering)."""
    docs = _filtered_docs(request)
    context = {
        "docs": docs,
        "q": request.GET.get("q") or "",
        "publisher": request.GET.get("publisher") or "",
        "date_from": request.GET.get("from") or "",
        "date_to": request.GET.get("to") or "",
        "publishers": (
            Document.objects.exclude(publisher="")
            .values_list("publisher", flat=True)
            .distinct()
            .order_by("publisher")
        ),
        "total": Document.objects.count(),
    }
    if request.headers.get("X-Partial") == "1":
        return render(request, "ingestion/_doc_rows.html", context)
    return render(request, "ingestion/center.html", context)


@require_POST
def upload(request):
    """Save the uploaded PDF(s), create a `pending` row each, and kick off the pipeline."""
    files = request.FILES.getlist("files")
    if not files and "file" in request.FILES:
        files = [request.FILES["file"]]
    if not files:
        return JsonResponse({"error": "No file provided."}, status=400)

    upload_dir = Path(settings.MEDIA_ROOT) / UPLOAD_SUBDIR
    upload_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for f in files:
        if not f.name.lower().endswith(".pdf"):
            results.append({"filename": f.name, "status": "rejected", "error": "Not a PDF."})
            continue

        dest = upload_dir / f"{uuid.uuid4().hex}_{Path(f.name).name}"
        with open(dest, "wb") as out:
            for block in f.chunks():
                out.write(block)

        sha = _sha256(dest)
        existing = Document.objects.filter(sha256=sha).first()
        if existing and existing.ingest_status == IngestStatus.DONE:
            dest.unlink(missing_ok=True)  # already in the corpus — drop the duplicate upload
            results.append(
                {"id": str(existing.id), "filename": f.name, "status": "done", "duplicate": True}
            )
            continue

        doc = existing or Document(sha256=sha)  # reuse a prior failed/partial row, else create
        doc.source_path = str(dest)
        doc.title = doc.title or Path(f.name).stem
        doc.ingest_status = IngestStatus.PENDING
        doc.ingest_error = ""
        doc.save()

        _kickoff(str(doc.id), str(dest))
        results.append({"id": str(doc.id), "filename": f.name, "status": "pending"})

    return JsonResponse({"results": results})


def status(request):
    """JSON snapshot for the monitor. `?ids=a,b` scopes to specific docs; otherwise the most
    recently-touched docs (so any in-flight ingestion shows, not only this browser's uploads)."""
    ids = [i for i in (request.GET.get("ids") or "").split(",") if i]
    qs = Document.objects.annotate(n_chunks=Count("chunks"))
    qs = qs.filter(id__in=ids) if ids else qs.order_by("-updated_at")[:MONITOR_RECENT]

    docs = [
        {
            "id": str(d.id),
            "title": d.display_name,
            "publisher": d.publisher,
            "doc_type": d.doc_type,
            "status": d.ingest_status,
            "error": d.ingest_error,
            "pages": d.page_count,
            "chunks": d.n_chunks,
        }
        for d in qs
    ]
    return JsonResponse({"docs": docs})
