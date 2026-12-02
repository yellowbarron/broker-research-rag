"""run_ingest(path): one PDF → Document + Chunks + chart Assets (vector + metadata pipeline).

parse → page-1 classify (+ audit JSON) → two-stage chunk (with table summaries + chart captions)
→ embed. Idempotent (sha256 dedup), error-isolated (one bad PDF sets status=error, never breaks a
batch). See doc/decisions.md.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from django.db import transaction
from django.utils.dateparse import parse_date

from apps.core.providers import get_llm_provider
from apps.ingestion.models import Document, IngestStatus

from . import chunk as chunk_mod
from . import classify, embed, parse


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def run_ingest(path, force: bool = False) -> Document:
    path = str(path)
    sha = _sha256(path)
    existing = Document.objects.filter(sha256=sha).first()
    if existing and existing.ingest_status == IngestStatus.DONE and not force:
        return existing  # skip only COMPLETED docs; error/partial docs are retried on resume

    provider = get_llm_provider()
    doc = existing or Document(sha256=sha)
    doc.source_path = path
    doc.ingest_status = IngestStatus.PARSING
    doc.ingest_error = ""
    doc.save()

    try:
        with transaction.atomic():
            if existing is not None:  # re-ingest: clear any partial rows from a prior attempt
                doc.chunks.all().delete()
                doc.assets.all().delete()

            ddoc = parse.parse_pdf(path)
            doc.page_count = len(ddoc.pages)

            raw = classify.classify_page1(provider, parse.page_text(ddoc, 1), Path(path).name)
            final, flags = classify.resolve(
                raw, parse.pdf_creation_date(path), full_text=parse.full_text(ddoc)
            )
            classify.write_scan_audit(
                sha256=sha, source_path=path, page_count=doc.page_count,
                raw=raw, final=final, flags=flags,
            )
            doc.publisher = (final["publisher"] or "")[:128]
            doc.doc_type = final["doc_type"]
            doc.publication_date = (
                parse_date(final["publication_date"]) if final["publication_date"] else None
            )
            doc.classification = {"raw": raw, "final": final, "flags": flags}
            doc.ingest_status = IngestStatus.CHUNKING
            doc.save()

            chunks = chunk_mod.build_chunks(ddoc, doc, provider)

            doc.ingest_status = IngestStatus.EMBEDDING
            doc.save()
            embed.embed_chunks(chunks)

            doc.ingest_status = IngestStatus.DONE
            doc.save()
    except Exception as exc:  # noqa: BLE001
        Document.objects.filter(pk=doc.pk).update(
            ingest_status=IngestStatus.ERROR,
            ingest_error=f"{type(exc).__name__}: {exc}"[:2000],
        )
        raise
    return doc
