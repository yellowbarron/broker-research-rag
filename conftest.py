"""Shared pytest fixtures."""
from __future__ import annotations

import pytest


def _make_pdf(pages: list[tuple[int, int]]) -> bytes:
    """A minimal valid multi-page PDF (blank pages of the given (w, h) point sizes).

    Hand-built so page-render tests need no committed binary and no PDF-writer dependency. Objects:
    1=Catalog, 2=Pages, 3..=one blank Page each; xref offsets computed as bytes accumulate.
    """
    kids = " ".join(f"{3 + i} 0 R" for i in range(len(pages)))
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
    ]
    for w, h in pages:
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] >>".encode())

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_pos = len(out)
    n_obj = len(objs) + 1
    out += f"xref\n0 {n_obj}\n".encode() + b"0000000000 65535 f \n"
    for off in offsets[1:]:
        out += f"{off:010d} 00000 n \n".encode()
    # `%%EOF` is a literal PDF marker here (plain string, not a % format op).
    out += f"trailer\n<< /Size {n_obj} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    return bytes(out)


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory):
    """A hermetic 2-page PDF (letter + landscape) — deliberately distinct page sizes so tests can
    assert the per-page size list."""
    path = tmp_path_factory.mktemp("pdfs") / "sample.pdf"
    path.write_bytes(_make_pdf([(612, 792), (800, 600)]))
    return path
