"""Tests for the citation "open source page" endpoints (apps/chat/sources.py)."""
from __future__ import annotations

import uuid

import pytest

from apps.ingestion.models import Chunk, Document


def _doc(sample_pdf, **kwargs) -> Document:
    return Document.objects.create(
        source_path=str(sample_pdf), sha256=uuid.uuid4().hex,
        page_count=2, ingest_status="done", **kwargs,
    )


@pytest.mark.django_db
def test_source_manifest_resolves_chunk(client, sample_pdf):
    doc = _doc(sample_pdf, publisher="UBS")
    chunk = Chunk.objects.create(document=doc, page=2, content="body", modality="text")
    resp = client.get(f"/source/{chunk.id}/manifest/")
    assert resp.status_code == 200
    data = resp.json()
    assert data["doc_id"] == str(doc.id)
    assert data["page"] == 2 and data["page_count"] == 2
    assert data["sizes"] == [[612.0, 792.0], [800.0, 600.0]]  # per-page dims for placeholders


@pytest.mark.django_db
def test_source_manifest_404_on_unknown_chunk(client):
    resp = client.get(f"/source/{uuid.uuid4()}/manifest/")
    assert resp.status_code == 404


@pytest.mark.django_db
def test_source_page_renders_png(client, sample_pdf, tmp_path, settings):
    settings.MEDIA_ROOT = str(tmp_path)
    doc = _doc(sample_pdf)
    resp = client.get(f"/source/{doc.id}/page/1.png")
    assert resp.status_code == 200
    assert resp["Content-Type"] == "image/png"


@pytest.mark.django_db
def test_source_page_404_on_out_of_range(client, sample_pdf, tmp_path, settings):
    settings.MEDIA_ROOT = str(tmp_path)
    doc = _doc(sample_pdf)
    resp = client.get(f"/source/{doc.id}/page/99.png")
    assert resp.status_code == 404


@pytest.mark.django_db
def test_source_page_404_on_unknown_doc(client):
    resp = client.get(f"/source/{uuid.uuid4()}/page/1.png")
    assert resp.status_code == 404
