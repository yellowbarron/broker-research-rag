"""On-demand PDF page rasterisation for the citation "open source page" drawer.

The read path already keeps figure/table *crops* as `Asset`s; this renders the WHOLE page of a
source PDF so a PM can verify a citation against the original document. Rendered with pypdfium2
(Google's PDFium — permissive licence, no system libraries), **cached once** under
`MEDIA_ROOT/pages/<sha256>/`.

Kept in `apps.ingestion` (rasterisation is a corpus/write-path concern) so the same `render_page`
can later be called at ingest time to pre-render pages for scale — no code moves, just a new caller.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import pypdfium2 as pdfium
from django.conf import settings

from .models import Document

# A target on-screen WIDTH in pixels — deliberately not a fixed DPI. Corpus pages span letter
# (612 pt) to 40-inch decks (2880 pt); a fixed DPI would make deck PNGs enormous. Scaling to a
# target width bounds file size while keeping text crisp. Clamped so tiny/huge pages stay sane.
TARGET_WIDTH_PX = 1500
_MIN_SCALE, _MAX_SCALE = 0.5, 3.0

# PDFium is NOT thread-safe: two threads rendering at once segfault the whole process (seen live —
# the browser eager-loads several pages in parallel and the dev server died). Serialise every
# pypdfium2 call behind one lock. Renders are cached, so this one-at-a-time cost is paid only once
# per page; a heavily-concurrent deployment would move to a render pool/worker instead.
_PDFIUM_LOCK = threading.Lock()


def _pdf_path(document: Document) -> Path:
    """Absolute path to the source PDF (`source_path` is stored repo-relative to BASE_DIR)."""
    path = Path(document.source_path)
    if not path.is_absolute():
        path = Path(settings.BASE_DIR) / path
    return path


def _scale_for(width_pt: float, target_width_px: int) -> float:
    if width_pt <= 0:
        return 1.0
    return max(_MIN_SCALE, min(_MAX_SCALE, target_width_px / width_pt))


def page_sizes(document: Document) -> list[list[float]]:
    """`[[w_pt, h_pt], ...]` for every page — lets the drawer reserve correct aspect-ratio
    placeholders so lazy-loading images never shifts the scroll target. Raises FileNotFoundError
    if the source PDF is not on disk (only crops are copied into media, never the source)."""
    path = _pdf_path(document)
    if not path.exists():
        raise FileNotFoundError(path)
    with _PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(str(path))
        try:
            return [[float(w), float(h)] for w, h in map(pdf.get_page_size, range(len(pdf)))]
        finally:
            pdf.close()


def render_page(document: Document, page: int, target_width_px: int = TARGET_WIDTH_PX) -> Path:
    """Render 1-indexed `page` of `document` to a cached PNG; return its path (render-once).

    Raises FileNotFoundError if the source PDF is missing, ValueError if `page` is out of range.
    """
    cache_dir = Path(settings.MEDIA_ROOT) / "pages" / document.sha256
    out = cache_dir / f"w{target_width_px}_p{page}.png"
    if out.exists():
        return out

    path = _pdf_path(document)
    if not path.exists():
        raise FileNotFoundError(path)

    with _PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(str(path))
        try:
            n = len(pdf)
            if not 1 <= page <= n:
                raise ValueError(f"page {page} out of range (1..{n})")
            pdf_page = pdf.get_page(page - 1)  # stored page is 1-based; pypdfium2 is 0-based
            width_pt, _ = pdf_page.get_size()
            scale = _scale_for(width_pt, target_width_px)
            image = pdf_page.render(scale=scale).to_pil().convert("RGB")
        finally:
            pdf.close()

    # Atomic write: render to a per-thread temp file, then os.replace. Two requests can race on the
    # same uncached page; without this the `out.exists()` check above could return a half-written
    # file and a caller would read a truncated PNG (seen live under concurrent page loads).
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f"w{target_width_px}_p{page}.{os.getpid()}.{threading.get_ident()}.tmp"
    image.save(tmp, format="PNG")
    os.replace(tmp, out)
    return out
