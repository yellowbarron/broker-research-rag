"""Ingestion unit tests (offline — mocked/seeded, no API calls)."""
import datetime
import hashlib
from pathlib import Path

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse

from apps.ingestion.models import Document, DocType, IngestStatus
from apps.ingestion.pipeline import classify
from apps.ingestion.pipeline.grounding import verify
from apps.ingestion.pipeline.tickers import normalize_ticker, refresh_universe


def test_grounding_accepts_matching_quote_and_value_rejects_absent():
    pages = {1: "12-month price target US$175.00  rating Buy"}
    ok, conf = verify(
        {"source_page": 1, "source_quote": "price target US$175.00", "confidence": 0.9}, pages
    )
    assert ok and conf == 0.9
    # quote misses but the numeric value is on the page → grounded, capped confidence
    ok, conf = verify(
        {"source_page": 1, "source_quote": "somewhere else", "value_num": 175, "confidence": 0.9},
        pages,
    )
    assert ok and conf == 0.7
    # absent → rejected
    ok, conf = verify(
        {"source_page": 1, "source_quote": "target of $999", "value_num": 999, "confidence": 0.9},
        pages,
    )
    assert not ok and conf <= 0.3


@pytest.mark.django_db
def test_normalize_ticker_resolves_common_formats():
    refresh_universe()  # pick up the seeded Security universe
    # plain / Bloomberg / RIC / name → canonical
    assert normalize_ticker("NVDA") == "NVDA"
    assert normalize_ticker("NVDA US") == "NVDA"
    assert normalize_ticker("NVDA UN") == "NVDA"
    assert normalize_ticker("NVDA.O") == "NVDA"
    assert normalize_ticker("nvda.oq") == "NVDA"
    assert normalize_ticker("NVIDIA Corporation") == "NVDA"
    assert normalize_ticker("Microsoft Corp") == "MSFT"
    # share classes stay distinct
    assert normalize_ticker("GOOGL US") == "GOOGL"
    assert normalize_ticker("GOOG") == "GOOG"


@pytest.mark.django_db
def test_normalize_ticker_rejects_unknown_and_empty():
    refresh_universe()
    assert normalize_ticker("ZZZZ") is None
    assert normalize_ticker("not a ticker") is None
    assert normalize_ticker("") is None
    assert normalize_ticker(None) is None


# --- Plan-C: full-text publisher fallback when the page-1 scan yields no publisher ---
def test_fulltext_fallback_recovers_publisher_from_copyright():
    # Real footer from NVIDIA's CFO commentary — © marks the producer.
    txt = "Financial tables ...\n© 2025 NVIDIA Corporation. All rights reserved. NVIDIA and the NVIDIA logo are trademarks."
    assert classify.scan_fulltext_publisher(txt) == "NVIDIA"


def test_fulltext_fallback_recovers_publisher_from_broker_disclaimer():
    # Real disclaimer line from a BofA note.
    txt = "BofA Securities does and seeks to do business with issuers covered in its research reports."
    assert classify.scan_fulltext_publisher(txt) == "BofA"


def test_fulltext_fallback_abstains_when_ambiguous_or_absent():
    # A cross-broker comparison note names two publishers → do not guess.
    assert classify.scan_fulltext_publisher("Comparing UBS and Barclays price targets on NVDA.") == ""
    # Nothing attributable → abstain.
    assert classify.scan_fulltext_publisher("A short note with no attributable source.") == ""


def test_resolve_uses_fulltext_fallback_when_page1_publisher_missing():
    raw = {"publisher": "unknown", "doc_type": "corporate", "publication_date": "2025-05-28", "description": "d"}
    final, flags = classify.resolve(raw, None, full_text="© 2025 NVIDIA Corporation. All rights reserved.")
    assert final["publisher"] == "NVIDIA"
    assert final["publisher_source"] == "fulltext_fallback"
    assert "publisher_unknown" not in flags


def test_resolve_keeps_page1_publisher_and_skips_fallback():
    raw = {"publisher": "BofA Securities", "doc_type": "sell_side", "publication_date": "2025-09-22", "description": "d"}
    final, flags = classify.resolve(raw, None, full_text="irrelevant © 2025 NVIDIA Corporation text")
    assert final["publisher"] == "BofA"
    assert final["publisher_source"] == "page1"


# --- Ingestion Center (upload + corpus browser) views ---
# The heavy Docling pipeline is never invoked here: `_kickoff` (the background-thread launcher) is
# the injection seam, monkeypatched to a no-op so we test the *view* behaviour, not the parser.
@pytest.mark.django_db
def test_upload_saves_file_creates_pending_doc_and_kicks_off(
    client, settings, tmp_path, monkeypatch
):
    settings.MEDIA_ROOT = tmp_path
    kicked = []
    monkeypatch.setattr(
        "apps.ingestion.views._kickoff", lambda doc_id, path: kicked.append((doc_id, path))
    )

    pdf = SimpleUploadedFile(
        "ubs_nvda.pdf", b"%PDF-1.4 fake pdf bytes", content_type="application/pdf"
    )
    resp = client.post(reverse("ingestion:upload"), {"files": pdf})

    assert resp.status_code == 200
    res = resp.json()["results"][0]
    assert res["status"] == "pending" and res["filename"] == "ubs_nvda.pdf"

    doc = Document.objects.get(id=res["id"])
    assert doc.ingest_status == IngestStatus.PENDING
    assert doc.title == "ubs_nvda"                       # filename stem is the default title
    assert Path(doc.source_path).exists()                # bytes landed under MEDIA_ROOT/uploads
    assert kicked == [(res["id"], doc.source_path)]      # the pipeline was handed this row + path


@pytest.mark.django_db
def test_upload_rejects_non_pdf(client, settings, tmp_path, monkeypatch):
    settings.MEDIA_ROOT = tmp_path
    monkeypatch.setattr("apps.ingestion.views._kickoff", lambda *a: None)

    bad = SimpleUploadedFile("notes.txt", b"hello", content_type="text/plain")
    resp = client.post(reverse("ingestion:upload"), {"files": bad})

    assert resp.json()["results"][0]["status"] == "rejected"
    assert Document.objects.count() == 0                 # nothing indexed for a non-PDF


@pytest.mark.django_db
def test_upload_skips_document_already_ingested(client, settings, tmp_path, monkeypatch):
    settings.MEDIA_ROOT = tmp_path
    kicked = []
    monkeypatch.setattr("apps.ingestion.views._kickoff", lambda *a: kicked.append(a))

    data = b"%PDF-1.4 already in the corpus"
    Document.objects.create(
        sha256=hashlib.sha256(data).hexdigest(), source_path="orig.pdf",
        ingest_status=IngestStatus.DONE,
    )
    dup = SimpleUploadedFile("dup.pdf", data, content_type="application/pdf")
    resp = client.post(reverse("ingestion:upload"), {"files": dup})

    res = resp.json()["results"][0]
    assert res["status"] == "done" and res["duplicate"] is True
    assert not kicked                                    # SHA-256 match → no re-processing
    assert Document.objects.count() == 1


@pytest.mark.django_db
def test_status_endpoint_reports_docs(client):
    d = Document.objects.create(
        sha256="a" * 64, source_path="/x/report.pdf", title="report", publisher="UBS",
        ingest_status=IngestStatus.EMBEDDING, page_count=12,
    )
    docs = client.get(reverse("ingestion:status")).json()["docs"]
    match = next(x for x in docs if x["id"] == str(d.id))
    assert match["status"] == "embedding" and match["publisher"] == "UBS" and match["pages"] == 12


@pytest.mark.django_db
def test_center_filters_by_publisher_keyword_and_date(client):
    Document.objects.create(
        sha256="1" * 64, source_path="a.pdf", title="UBS NVDA note", publisher="UBS",
        doc_type=DocType.SELL_SIDE, publication_date=datetime.date(2025, 7, 10),
        ingest_status=IngestStatus.DONE,
    )
    Document.objects.create(
        sha256="2" * 64, source_path="b.pdf", title="Barclays AMD note", publisher="Barclays",
        doc_type=DocType.SELL_SIDE, publication_date=datetime.date(2025, 8, 20),
        ingest_status=IngestStatus.DONE,
    )
    url = reverse("ingestion:center")

    body = client.get(url, {"publisher": "UBS"}).content.decode()
    assert "UBS NVDA note" in body and "Barclays AMD note" not in body

    body = client.get(url, {"q": "amd"}).content.decode()          # keyword (title icontains)
    assert "Barclays AMD note" in body and "UBS NVDA note" not in body

    body = client.get(url, {"from": "2025-08-01"}).content.decode()  # publication-date lower bound
    assert "Barclays AMD note" in body and "UBS NVDA note" not in body

    # partial render returns rows only — no full-page chrome
    partial = client.get(url, {"publisher": "UBS"}, HTTP_X_PARTIAL="1").content.decode()
    assert "UBS NVDA note" in partial and "<html" not in partial.lower()
