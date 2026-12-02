"""Page-1 document classification → the 3 doc-level metadata fields.

A cheap Haiku pass over page-1 TEXT ONLY (no cover image — mostly logos), structured output via
forced tool use. Publisher is canonicalized in code (not the model's job); an empty date falls
back to the PDF CreationDate. Every scan is written to logs/scans/{sha256}.json for audit.
See doc/decisions.md.

Pure helpers (`canonicalize_publisher`, `resolve`) do no I/O so they're unit-testable offline;
`classify_page1` needs an LLM provider; `write_scan_audit` writes the audit file.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from django.conf import settings
from django.utils.dateparse import parse_date

CHEAP = "claude-haiku-4-5-20251001"

# Preferred vocabulary shown to the model — also the canonical spellings.
KNOWN_PUBLISHERS = [
    "UBS", "Barclays", "BofA", "Morgan Stanley", "JPMorgan", "Citi",
    "Bernstein", "BNP Paribas", "Mizuho", "Wells Fargo", "NVIDIA",
]
# Raw (lowercased) → canonical. Anything unmatched keeps its raw form and is flagged.
_ALIASES = {
    "ubs": "UBS",
    "barclays": "Barclays",
    "bofa": "BofA", "bofa securities": "BofA", "bofa global research": "BofA",
    "bank of america": "BofA", "merrill": "BofA", "merrill lynch": "BofA",
    "morgan stanley": "Morgan Stanley",
    "jpmorgan": "JPMorgan", "j.p. morgan": "JPMorgan", "jp morgan": "JPMorgan",
    "citi": "Citi", "citigroup": "Citi", "citi research": "Citi",
    "bernstein": "Bernstein", "alliancebernstein": "Bernstein",
    "bnp paribas": "BNP Paribas", "bnp paribas exane": "BNP Paribas", "exane": "BNP Paribas",
    "mizuho": "Mizuho", "mizuho securities": "Mizuho", "mizuho securities usa": "Mizuho",
    "wells fargo": "Wells Fargo", "wells fargo securities": "Wells Fargo",
    "nvidia": "NVIDIA", "nvidia corporation": "NVIDIA",
}
_DOC_TYPES = {"sell_side", "corporate", "unknown"}

TOOL_CLASSIFY = {
    "name": "classify_document",
    "description": "Record the publisher, type, and publication date of this document from its first page.",
    "input_schema": {
        "type": "object",
        "properties": {
            "publisher": {"type": "string", "description":
                "The firm that PRODUCED this document (the bank/broker whose research this is, or "
                "the company that issued it) — NOT the company it is about. If it is one of: "
                + ", ".join(KNOWN_PUBLISHERS) + " — use that exact name. Otherwise the name as "
                "printed. Empty string if not determinable from the page."},
            "doc_type": {"type": "string", "enum": ["sell_side", "corporate", "unknown"], "description":
                "sell_side = research written by a bank/broker about securities. corporate = "
                "material issued by the company itself. unknown = cannot confidently determine."},
            "publication_date": {"type": "string", "description":
                "Cover/as-of date as YYYY-MM-DD. Empty string if no date is printed on the page. "
                "Never guess or infer from the filename."},
            "description": {"type": "string", "description":
                "One sentence: what this document is about (subject company + topic). Used as "
                "retrieval and chart/table-captioning context."},
            "publisher_evidence": {"type": "string", "description":
                "Exact text on the page identifying the publisher."},
            "date_evidence": {"type": "string", "description":
                "Exact text on the page giving the date; empty if none."},
        },
        "required": ["publisher", "doc_type", "publication_date", "description", "publisher_evidence"],
    },
}


def _prompt(page1_text: str, filename: str) -> str:
    return (
        "You are classifying a financial document from its FIRST PAGE ONLY.\n\n"
        f"Filename (an unreliable hint — verify against the page text; never trust it over the "
        f"page): {filename}\n\n"
        f"First-page text:\n{(page1_text or '')[:6000]}\n\n"
        "Rules:\n"
        "- publisher = the firm that PRODUCED this document (the bank/broker who wrote the "
        "research, or the company that issued it). NOT the company the research is about.\n"
        "- doc_type: sell_side if a bank/broker wrote it as research; corporate if the company "
        "issued it about itself; unknown if you cannot tell.\n"
        "- publication_date: only if a date is printed on the page. Never infer from the filename "
        "or guess.\n"
        "- description: one sentence on what the document is about (subject company + topic).\n"
        '- When a field is not determinable from the page, return "unknown" (doc_type) or "" '
        "(publisher/date). Prefer that over a guess.\n"
        "- Cite the exact page text you used as evidence."
    )


def classify_page1(provider, page1_text: str, filename: str) -> dict:
    """Raw structured output from the model — no post-processing."""
    content = [{"type": "text", "text": _prompt(page1_text, filename)}]
    return provider.extract(tool=TOOL_CLASSIFY, content=content, model=CHEAP)


def canonicalize_publisher(raw: str) -> tuple[str, bool]:
    """Return (canonical_name, recognized). Unrecognized publishers keep their raw form."""
    name = (raw or "").strip()
    if not name:
        return ("", False)
    hit = _ALIASES.get(name.lower())
    if hit:
        return (hit, True)
    return (name, False)  # kept raw, flagged → behaves as unknown for canonical filters


def scan_fulltext_publisher(full_text: str) -> str:
    """Plan-C fallback: recover a publisher from the full document text when the page-1 scan
    couldn't. Prefers a name next to a © copyright mark (a producer signal, not the subject);
    else a single known publisher named anywhere. Returns a canonical publisher, or "".
    """
    low = (full_text or "").lower()
    if not low:
        return ""

    def named(alias: str, hay: str) -> bool:
        return re.search(rf"\b{re.escape(alias)}\b", hay) is not None

    # 1. copyright-adjacent known name — © marks the producer, not the subject company
    for m in re.finditer("©", low):
        window = low[m.start(): m.start() + 60]
        for alias, canon in _ALIASES.items():
            if named(alias, window):
                return canon
    # 2. exactly one known publisher named anywhere (abstain if zero or ambiguous)
    hits = {canon for alias, canon in _ALIASES.items() if named(alias, low)}
    return hits.pop() if len(hits) == 1 else ""


def resolve(raw: dict, pdf_creationdate: str | None, full_text: str | None = None) -> tuple[dict, list[str]]:
    """Canonicalize publisher, guard the doc_type enum, apply the date fallback, and — when the
    page-1 scan yields no publisher — the Plan-C full-text fallback.

    Returns (final, flags). `publisher_source` records where the publisher came from (page1 /
    fulltext_fallback); `date_source` records the date source (page1 / pdf_creationdate / none).
    """
    flags: list[str] = []

    publisher, recognized = canonicalize_publisher(raw.get("publisher", ""))
    if publisher.lower() == "unknown":  # model sometimes returns the literal "unknown"
        publisher, recognized = "", False
    publisher_source = "page1"
    if publisher and not recognized:
        flags.append("publisher_unrecognized")
    if not publisher and full_text:  # Plan-C: recover from footers / © / disclaimers
        recovered = scan_fulltext_publisher(full_text)
        if recovered:
            publisher, publisher_source = recovered, "fulltext_fallback"
    if not publisher:
        flags.append("publisher_unknown")

    doc_type = raw.get("doc_type") or "unknown"
    if doc_type not in _DOC_TYPES:
        doc_type = "unknown"

    page1_date = (raw.get("publication_date") or "").strip()
    if parse_date(page1_date):
        publication_date, date_source = page1_date, "page1"
    elif pdf_creationdate and parse_date(pdf_creationdate):
        publication_date, date_source = pdf_creationdate, "pdf_creationdate"
    else:
        publication_date, date_source = "", "none"

    final = {
        "publisher": publisher,
        "publisher_source": publisher_source,
        "doc_type": doc_type,
        "publication_date": publication_date,
        "date_source": date_source,
        "description": (raw.get("description") or "").strip(),
    }
    return final, flags


def write_scan_audit(*, sha256: str, source_path: str, page_count: int,
                     raw: dict, final: dict, flags: list[str]) -> Path:
    """Write one audit JSON per document to logs/scans/{sha256}.json."""
    out_dir = Path(settings.BASE_DIR) / "logs" / "scans"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{sha256}.json"
    payload = {
        "source_path": str(source_path),
        "sha256": sha256,
        "page_count": page_count,
        "model": CHEAP,
        "raw": raw,
        "final": final,
        "flags": flags,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return path
