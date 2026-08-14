"""SHELVED (doc/tasks.md D13). The observation-era extraction tools.

Not imported by the active pipeline: doc metadata now comes from `classify.py`, table summaries /
chart captions from `captions.py`. Kept in the tree for the design-journal record. Do not build on
this without re-opening the metric-ontology work (doc/mvp.md §1, §8).
"""
from __future__ import annotations

CHEAP = "claude-haiku-4-5-20251001"  # smart = provider default (Sonnet)


TOOL_METADATA = {
    "name": "record_document_metadata",
    "description": "Record the identity/metadata of this financial document from its first page.",
    "input_schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "Document title/headline"},
            "publisher": {"type": "string", "description": "Publishing firm, e.g. UBS, Barclays, NVIDIA"},
            "publisher_type": {"type": "string", "enum": ["sellside", "issuer"]},
            "doc_type": {"type": "string", "enum": [
                "sellside_research", "issuer_presentation", "issuer_earnings",
                "issuer_transcript", "issuer_event", "other"]},
            "report_scope": {"type": "string", "enum": [
                "single_name", "sector", "thematic", "macro", "na"]},
            "research_group": {"type": "string", "description": "Desk/team e.g. 'US Semiconductors'; '' if unknown"},
            "primary_ticker": {"type": "string", "description": "Main subject ticker, or '' if none/multi"},
            "tickers": {"type": "array", "items": {"type": "string"},
                        "description": "All tickers covered or mentioned"},
            "publish_date": {"type": "string", "description": "YYYY-MM-DD, or '' if not visible"},
        },
        "required": ["publisher", "publisher_type", "doc_type", "report_scope", "tickers"],
    },
}

TOOL_OBSERVATIONS = {
    "name": "record_observations",
    "description": (
        "Record every quantitative metric stated in the document (price targets, prior targets, "
        "ratings, current price). Each MUST cite the page and an exact quote it came from. "
        "Omit anything not explicitly present — do not infer."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "observations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "ticker": {"type": "string"},
                        "metric": {"type": "string", "enum": [
                            "price_target", "prior_price_target", "rating", "current_price"]},
                        "value_num": {"type": ["number", "null"]},
                        "value_text": {"type": ["string", "null"], "description": "e.g. rating 'Buy'"},
                        "currency": {"type": "string"},
                        "unit": {"type": "string"},
                        "period": {"type": ["string", "null"]},
                        "source_page": {"type": "integer"},
                        "source_quote": {"type": "string",
                                         "description": "Exact text from the page containing this value"},
                        "confidence": {"type": "number", "description": "0.0-1.0"},
                    },
                    "required": ["ticker", "metric", "source_page", "source_quote", "confidence"],
                },
            }
        },
        "required": ["observations"],
    },
}

TOOL_TABLE = {
    "name": "summarize_table",
    "description": "Summarize what this table shows in 1-2 sentences, for retrieval.",
    "input_schema": {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
    },
}

TOOL_FIGURE = {
    "name": "caption_figure",
    "description": "Caption this figure for retrieval and classify what kind of image it is.",
    "input_schema": {
        "type": "object",
        "properties": {
            "caption": {"type": "string", "description": "1-2 sentences: what it shows + key takeaway"},
            "kind": {"type": "string", "enum": ["chart", "table", "photo", "logo"]},
        },
        "required": ["caption", "kind"],
    },
}


def _image_block(b64: str) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}


def extract_metadata(provider, page1_b64: str | None, page1_text: str) -> dict:
    content = []
    if page1_b64:
        content.append(_image_block(page1_b64))
    content.append({"type": "text", "text":
        f"First-page text:\n{(page1_text or '')[:6000]}\n\nRecord this document's metadata."})
    return provider.extract(tool=TOOL_METADATA, content=content)


def extract_observations(provider, doc_content: str) -> list[dict]:
    content = [{"type": "text", "text":
        f"Document content (page-tagged):\n\n{doc_content}\n\n"
        "Record every metric observation, each with its page and an exact source quote."}]
    result = provider.extract(tool=TOOL_OBSERVATIONS, content=content)
    return result.get("observations", []) or []


def summarize_table(provider, markdown: str) -> str:
    content = [{"type": "text", "text": f"Table (markdown):\n\n{markdown[:8000]}\n\nSummarize it."}]
    return provider.extract(tool=TOOL_TABLE, content=content, model=CHEAP).get("summary", "")


def caption_figure(provider, image_b64: str) -> dict:
    content = [_image_block(image_b64), {"type": "text", "text": "Caption and classify this figure."}]
    return provider.extract(tool=TOOL_FIGURE, content=content)
