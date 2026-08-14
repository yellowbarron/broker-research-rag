"""Docling parse + content helpers (write path).

Wraps a cached DocumentConverter and exposes what the pipeline needs: parse a PDF, page-1 text
(for classification), and a best-effort PDF `CreationDate` (the publication-date fallback).
Picture images are generated so the chunker can crop chart Assets. See doc/mvp.md §2a, §6a, §6b.
"""
from __future__ import annotations

import re
from functools import lru_cache


@lru_cache(maxsize=1)
def _converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(
        generate_picture_images=True,   # needed to crop chart Assets
        images_scale=2.0,
        do_ocr=False,                   # digital PDFs: text comes from the PDF text layer
        do_table_structure=True,        # TableFormer
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def parse_pdf(path: str):
    """Parse a PDF into a DoclingDocument."""
    return _converter().convert(source=str(path)).document


def page_text(doc, page_no: int) -> str:
    """All text on a single page (for the page-1 classification call)."""
    from docling_core.types.doc import TextItem

    parts = []
    for item, _lvl in doc.iterate_items():
        prov = getattr(item, "prov", None)
        if isinstance(item, TextItem) and prov and prov[0].page_no == page_no:
            t = (item.text or "").strip()
            if t:
                parts.append(t)
    return "\n".join(parts)


def full_text(doc, max_chars: int = 200_000) -> str:
    """All text in the document (for the Plan-C full-text publisher fallback)."""
    from docling_core.types.doc import TextItem

    parts = []
    for item, _lvl in doc.iterate_items():
        if isinstance(item, TextItem):
            t = (item.text or "").strip()
            if t:
                parts.append(t)
    return "\n".join(parts)[:max_chars]


def pdf_creation_date(path: str) -> str | None:
    """Best-effort YYYY-MM-DD from the PDF's CreationDate metadata (`D:YYYYMMDD...`), or None."""
    try:
        import pypdfium2 as pdfium

        raw = pdfium.PdfDocument(str(path)).get_metadata_value("CreationDate") or ""
    except Exception:  # noqa: BLE001
        return None
    m = re.search(r"(\d{4})(\d{2})(\d{2})", raw)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None
