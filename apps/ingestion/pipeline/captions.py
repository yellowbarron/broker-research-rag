"""LLM enrichment for non-text chunks: table summaries + chart vision captions. See doc/decisions.md.

Both outputs are RETRIEVAL PROXIES embedded for findability — the original table serialization and
the chart crop remain the citation, so a caption error hurts recall, not the displayed truth. Both
use structured output (forced tool use) + stable prompts for determinism. Haiku by default (cost:
one call per table/chart); charts can be upgraded to the smart model if reading quality is short.
"""
from __future__ import annotations

CHEAP = "claude-haiku-4-5-20251001"

TOOL_TABLE_SUMMARY = {
    "name": "summarize_table",
    "description": "Summarize what a table shows, in 1-2 sentences, for retrieval.",
    "input_schema": {
        "type": "object",
        "properties": {"summary": {"type": "string",
            "description": "1-2 sentences: what the table reports and the key figures/trend."}},
        "required": ["summary"],
    },
}

TOOL_FIGURE_CAPTION = {
    "name": "caption_figure",
    "description": "Classify and caption a figure/image for retrieval.",
    "input_schema": {
        "type": "object",
        "properties": {
            "kind": {"type": "string",
                     "enum": ["chart", "table", "diagram", "photo", "logo", "other"],
                     "description": "What the image actually is."},
            "caption": {"type": "string",
                "description": "1-2 sentences. For a chart/table/diagram: what it shows (metric + "
                "axes) and the key takeaway, specific about numbers/trend. For logo/photo/other: a brief note."},
        },
        "required": ["kind", "caption"],
    },
}


def _context(description: str, headings, extra: str = "") -> str:
    parts = []
    if description:
        parts.append(f"Document: {description}")
    if headings:
        parts.append(f"Section: {' / '.join(headings)}")
    if extra:
        parts.append(extra)
    return "\n".join(parts)


def summarize_table(provider, table_text: str, headings, description: str) -> str:
    ctx = _context(description, headings)
    content = [{"type": "text", "text":
        f"{ctx}\n\nTable:\n{table_text[:6000]}\n\nSummarize what this table shows."}]
    return provider.extract(tool=TOOL_TABLE_SUMMARY, content=content, model=CHEAP).get("summary", "")


def caption_figure(provider, image_b64: str, docling_caption: str, description: str) -> dict:
    """Return {"kind", "caption"}. The kind lets us drop logos/photos that the geometry
    pre-filter missed — only chart/table/diagram become embedded figure chunks."""
    ctx = _context(description, None,
                   f"Nearby caption: {docling_caption}" if docling_caption else "")
    content = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_b64}},
        {"type": "text", "text":
            f"{ctx}\n\nClassify this image and caption it. If it is a chart/table/diagram, state the "
            "metric/axes and the key takeaway, specific about the numbers and trend."},
    ]
    return provider.extract(tool=TOOL_FIGURE_CAPTION, content=content, model=CHEAP)
