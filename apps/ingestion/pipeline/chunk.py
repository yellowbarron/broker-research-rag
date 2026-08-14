"""Docling document → Chunk rows (+ chart Assets), redesigned. See doc/mvp.md §6a, §6b.

Structure comes from HybridChunker with merge_peers=FALSE — so it never glues siblings together;
tables arrive individual and whole, and each text element arrives on its own. WE own the merge:
consecutive same-heading text is concatenated, then semantic-split to the target. Tables keep their
raw serialization as content + get an LLM summary (embedded). Charts become figure chunks whose
content is an LLM vision caption, each linked to its original crop Asset.

`plan_chunks` / `plan_figures` are pure structure (no LLM) so chunking can be inspected on one doc;
`build_chunks` adds the LLM enrichment and persists.
"""
from __future__ import annotations

import base64
import io
from functools import lru_cache

from django.core.files.base import ContentFile

from apps.ingestion.models import Asset, AssetKind, Chunk, Modality

from . import captions, semantic

TARGET_TOKENS = 512   # text-merge + semantic-split target
SPLIT_CAP = 8192      # structural cap (no merge): only splits a single element larger than this
MIN_TOKENS = 5        # floor: drop sub-fragment text (e.g. a stray one-word line)
INDEXABLE_FIGURE_KINDS = {"chart", "table", "diagram"}  # LLM kind → embed as a figure chunk
_KIND_TO_ASSET = {"chart": "chart", "table": "table", "diagram": "chart"}


@lru_cache(maxsize=1)
def _cached_chunker():
    from docling.chunking import HybridChunker
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from transformers import AutoTokenizer

    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(semantic.MODEL), max_tokens=SPLIT_CAP
    )
    return HybridChunker(tokenizer=tokenizer, merge_peers=False), tokenizer


def _count_tokens(text: str) -> int:
    _, tokenizer = _cached_chunker()
    return tokenizer.count_tokens(text)


def _item_label(item) -> str:
    return getattr(getattr(item, "label", None), "value", "") or ""


def _is_table(dc) -> bool:
    """Docling returns base DocItem objects here, so key off the label, never isinstance."""
    return any(_item_label(it) == "table" for it in (dc.meta.doc_items or []))


def _page_and_bbox(item, doc):
    prov = getattr(item, "prov", None)
    if not prov:
        return None, None
    p = prov[0]
    page = p.page_no
    try:
        h = doc.pages.get(page).size.height
        tl = p.bbox.to_top_left_origin(page_height=h)
        bbox = [round(tl.l, 1), round(tl.t, 1), round(tl.r, 1), round(tl.b, 1)]
    except Exception:  # noqa: BLE001
        bbox = None
    return page, bbox


def _safe(fn, default):
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return default


def plan_chunks(doc) -> list[dict]:
    """Structural text + table specs — no LLM. Tables individual + whole; text merged by heading
    then semantic-split. Each spec maps 1:1 to Chunk fields."""
    chunker, _ = _cached_chunker()
    specs: list[dict] = []
    order = 0
    buf: list[str] = []
    buf_head: tuple = ()
    buf_page = None
    buf_bbox = None

    def flush():
        nonlocal order, buf, buf_head, buf_page, buf_bbox
        if not buf:
            return
        for piece in semantic.split_text("\n".join(buf), _count_tokens, TARGET_TOKENS):
            tok = _count_tokens(piece)
            if tok < MIN_TOKENS:
                continue
            specs.append({
                "modality": Modality.TEXT, "element_type": "text",
                "section_headings": list(buf_head), "page": buf_page, "bbox": buf_bbox,
                "content": piece, "summary": "", "token_count": tok, "order": order,
            })
            order += 1
        buf = []

    for dc in chunker.chunk(dl_doc=doc):
        text = (dc.text or "").strip()
        if not text:
            continue
        first = (dc.meta.doc_items or [None])[0]
        if first is None:
            continue
        page, bbox = _page_and_bbox(first, doc)
        if page is None:
            continue
        heads = tuple(dc.meta.headings or [])

        if _is_table(dc):
            flush()
            specs.append({
                "modality": Modality.TABLE, "element_type": "table",
                "section_headings": list(heads), "page": page, "bbox": bbox,
                "content": text, "summary": "", "token_count": _count_tokens(text), "order": order,
            })
            order += 1
        else:
            if buf and buf_head != heads:
                flush()
            if not buf:
                buf_head, buf_page, buf_bbox = heads, page, bbox
            buf.append(text)
    flush()
    return specs


def _looks_like_logo(img) -> bool:
    """Cheap geometry pre-filter: tiny or extreme-aspect crops are almost always logos/rules.
    The LLM `kind` classification (build_chunks) is the real filter for what this misses."""
    w, h = img.size
    if w < 140 or h < 55:
        return True
    ar = w / max(h, 1)
    return ar > 5 or ar < 0.2


def plan_figures(doc) -> list[dict]:
    """Non-logo pictures → crop specs (no LLM). Logos are dropped entirely (noise)."""
    from docling_core.types.doc import PictureItem

    figs: list[dict] = []
    for item, _lvl in doc.iterate_items():
        if not isinstance(item, PictureItem):
            continue
        img = _safe(lambda it=item: it.get_image(doc), None)
        if img is None or _looks_like_logo(img):
            continue
        page, bbox = _page_and_bbox(item, doc)
        docling_caption = _safe(lambda it=item: it.caption_text(doc), "") or ""
        figs.append({"image": img, "page": page, "bbox": bbox, "docling_caption": docling_caption})
    return figs


def _png_b64(img) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


def _save_asset(document, chunk, kind, page, bbox, img, caption) -> None:
    asset = Asset(document=document, chunk=chunk, asset_kind=kind, page=page, bbox=bbox, caption=caption)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    asset.image.save(f"{asset.id}.png", ContentFile(buf.getvalue()), save=False)
    asset.save()


def build_chunks(doc, document, provider) -> list[Chunk]:
    """Persist the structural plan + LLM enrichment: table summaries, chart vision captions."""
    description = (document.classification or {}).get("final", {}).get("description", "")
    chunks: list[Chunk] = []

    specs = plan_chunks(doc)
    for spec in specs:
        if spec["modality"] == Modality.TABLE:
            spec["summary"] = _safe(
                lambda s=spec: captions.summarize_table(
                    provider, s["content"], s["section_headings"], description), "")
        chunk = Chunk(document=document, **spec)
        chunk.save()
        chunks.append(chunk)

    order = len(specs)
    for fig in plan_figures(doc):
        b64 = _png_b64(fig["image"])
        res = _safe(lambda b=b64, f=fig: captions.caption_figure(
            provider, b, f["docling_caption"], description), {"kind": "other", "caption": ""})
        kind, caption = res.get("kind", "other"), res.get("caption", "")
        if kind not in INDEXABLE_FIGURE_KINDS or not caption:
            continue  # logo/photo/other that geometry missed → drop, no chunk, no asset
        chunk = Chunk(
            document=document, modality=Modality.FIGURE, element_type="picture",
            section_headings=[], page=fig["page"] or 0, bbox=fig["bbox"],
            content=caption, summary="", token_count=_count_tokens(caption), order=order,
        )
        chunk.save()
        chunks.append(chunk)
        order += 1
        _save_asset(document, chunk, _KIND_TO_ASSET.get(kind, AssetKind.CHART.value),
                    fig["page"] or 0, fig["bbox"], fig["image"], caption)

    return chunks
