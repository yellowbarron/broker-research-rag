"""Tests for on-demand PDF page rendering (apps/ingestion/pageimages.py).

Uses the hermetic `sample_pdf` fixture (conftest.py). `render_page`/`page_sizes` read only
`Document.source_path` + `.sha256`, so the Document can be an UNSAVED instance — no DB needed.
"""
from __future__ import annotations

import pytest

from apps.ingestion.models import Document
from apps.ingestion.pageimages import page_sizes, render_page


def _doc(path, sha256="deadbeefcafe") -> Document:
    return Document(source_path=str(path), sha256=sha256)  # unsaved; no DB access in these funcs


def test_render_page_writes_cached_png(sample_pdf, tmp_path, settings):
    settings.MEDIA_ROOT = str(tmp_path)
    doc = _doc(sample_pdf)
    out = render_page(doc, 1)
    assert out.exists()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"   # a real PNG
    assert render_page(doc, 1) == out                     # cache-once: same path, no re-render


def test_render_page_out_of_range_raises(sample_pdf, tmp_path, settings):
    settings.MEDIA_ROOT = str(tmp_path)
    with pytest.raises(ValueError):
        render_page(_doc(sample_pdf), 99)                         # only 2 pages exist


def test_render_page_missing_pdf_raises(tmp_path, settings):
    settings.MEDIA_ROOT = str(tmp_path)
    with pytest.raises(FileNotFoundError):
        render_page(_doc(tmp_path / "does-not-exist.pdf"), 1)


def test_page_sizes_returns_per_page_dims(sample_pdf):
    assert page_sizes(_doc(sample_pdf)) == [[612.0, 792.0], [800.0, 600.0]]


def test_render_page_is_thread_safe(sample_pdf, tmp_path, settings):
    # PDFium is not thread-safe; the browser eager-loads several pages at once and crashed the dev
    # server. Concurrent renders must now all succeed (serialised by the module lock).
    import threading

    settings.MEDIA_ROOT = str(tmp_path)
    doc = _doc(sample_pdf)
    errors: list[Exception] = []

    def worker(pg):
        try:
            assert render_page(doc, pg, target_width_px=400).read_bytes()[:4] == b"\x89PNG"
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=((i % 2) + 1,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
