"""Synthesis — turn retrieved chunks into a STRUCTURED, cited answer, or an honest refusal.

For a risk-first PM a hallucinated number is disqualifying, so trust rests on the citation, not the
prose — and the answer should be *scannable*, not a wall of text. The model returns an ordered list
of **claims**, each carrying the `[n]` sources that support it (the first claim is the one-line
bottom-line answer; the rest add supporting specifics), plus an explicit limitations line. We then
validate and render it ourselves. This does two things prompts alone can't:

1. **Per-claim citation fidelity, in code.** Each claim is checked against the sources we handed the
   model; a claim whose cited labels don't exist is **dropped** (a hallucinated label never reaches
   the reader), and the flat citation list is the validated union across surviving claims. No
   citation is taken on the model's word.
2. **Deterministic structure.** We build the markdown from the validated object, so the answer is
   always a bold lead → cited bullets → coverage note — the model can't ramble or mis-format.

Determinism comes from the fixed schema, not `temperature`. The corpus spans only Apr–Oct 2025,
so the prompt instructs: on partial coverage, answer within coverage and state the limit — never
fabricate.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .history import format_history
from .tools import RetrievalHit

_MAX_BODY_CHARS = 2500  # per-source cap keeps the synthesis prompt bounded (~10 sources)
_MAX_DOC_CHARS = 80     # document label cap (~10 sources ⇒ <1KB added to the prompt)
# Filenames end with a page count that is known to be WRONG (doc/decisions.md: "file says 18 pages but
# the PDF is 8"), so that tail is dropped rather than shown to the model.
_PAGES_SUFFIX = re.compile(r"\s*[-–]\s*\d+\s*pages?\s*$", re.IGNORECASE)

REFUSAL_TEXT = (
    "I couldn't find enough in the indexed research to answer that reliably. The corpus may not "
    "cover this, or the question may fall outside it (it spans NVIDIA-related broker research and "
    "corporate material dated roughly April–October 2025). Try narrowing to a firm, topic, or date "
    "the corpus is likely to hold."
)


@dataclass
class Synthesis:
    text: str
    citations: list[dict] = field(default_factory=list)
    abstained: bool = False
    structured: dict | None = None  # the validated {claims, limitations, sufficient_context} object


TOOL_SYNTHESIZE = {
    "name": "answer_from_sources",
    "description": "Write the answer as ordered cited claims, grounded strictly in the sources.",
    "input_schema": {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "description": (
                    "Ordered claims. claims[0] is the one-line bottom-line answer; the rest add "
                    "supporting specifics. Every claim carries the sources that support it."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "One claim, attributed to its firm and date.",
                        },
                        "sources": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "The [n] numbers of the sources supporting THIS claim.",
                        },
                    },
                    "required": ["text", "sources"],
                },
            },
            "limitations": {
                "type": "string",
                "description": (
                    "Coverage bounds or what's missing (the corpus spans only ~Apr–Oct 2025). "
                    "Empty string if there are none."
                ),
            },
            "sufficient_context": {
                "type": "boolean",
                "description": (
                    "true if the sources let you state the answer (even partially); false only if "
                    "the sources genuinely don't address the question."
                ),
            },
        },
        "required": ["claims", "limitations", "sufficient_context"],
    },
}


def _source_body(hit: RetrievalHit) -> str:
    """What the model sees for a source: the summary (tables/figures) then the raw content."""
    parts = []
    summary = hit.metadata.get("summary")
    if summary:
        parts.append(summary)
    if hit.content:
        parts.append(hit.content)
    return "\n".join(parts)[:_MAX_BODY_CHARS]


def _doc_label(hit: RetrievalHit) -> str:
    """Short document identity for a source header — often the ONLY place the subject appears.

    A chunk's own text frequently names no company ("Our price target of $240 is based upon 35x our
    CY26E non-GAAP EPS"), while its document does ("...- Barclays - NVDA - Revision ..."). Without
    this the synthesizer cannot tell that evidence retrieved for one name is about another, and will
    attribute it to whatever the question asked — observed live, where NVDA's $240 target came back
    as Palantir's, with every citation genuine and the claim still false.
    """
    name = (hit.metadata.get("document") or "").strip()
    if not name:
        return ""
    return _PAGES_SUFFIX.sub("", name.removesuffix(".pdf")).strip()[:_MAX_DOC_CHARS].strip()


def _render_sources(hits: list[RetrievalHit]) -> str:
    parts = []
    for i, hit in enumerate(hits, 1):
        doc = _doc_label(hit)
        header = f"{hit.citation} — {doc}" if doc else hit.citation
        parts.append(f"[{i}] ({header})\n{_source_body(hit)}")
    return "\n\n".join(parts)


def _history_block(history) -> str:
    """A fenced 'conversation so far' block — context for references, never a fact source."""
    rendered = format_history(history) if history else ""
    if not rendered:
        return ""
    return (
        "CONVERSATION SO FAR (context only — use it to understand what the QUESTION refers to; it "
        "is NEVER a source of facts. Every claim's [n] must point to a numbered SOURCE below; "
        "a fact the SOURCES don't support is not citable — do not import it):\n"
        f"{rendered}\n\n"
    )


def _prompt(query: str, hits: list[RetrievalHit], history=None) -> str:
    return (
        "You are a research assistant for a portfolio manager. Answer the QUESTION using ONLY the "
        "numbered SOURCES below — broker research and corporate documents.\n\n"
        + _history_block(history)
        + "Rules:\n"
        "- Ground every claim in the sources; do not use outside knowledge. The conversation above "
        "(if any) is only to interpret the question — never a source of facts.\n"
        "- Each source header shows its DOCUMENT after the citation. Use it to check the source is "
        "actually ABOUT the subject of the QUESTION: a chunk often states a figure without naming "
        "the company, and the document is the only place that subject appears. If the sources "
        "concern a different company than the one asked about, say the corpus does not cover the "
        "subject — never attach their figures to it. The document name is context for judging "
        "relevance, never a fact to quote.\n"
        "- Answer as `claims`, an ordered list. The FIRST claim is the bottom-line answer; "
        "add more claims for the supporting specifics. EVERY claim — including the first — must "
        "list in its `sources` the [n] numbers that support it. An uncited claim is dropped, so "
        "cite every claim. Attribute each figure, rating, and date to its firm and date.\n"
        "- limitations: coverage bounds (the corpus spans only ~April–October 2025) or what's "
        "missing; empty string if none. On partial coverage, answer what IS covered and note the "
        "limit — do not fabricate the rest, and don't refuse if a partial answer is honest.\n"
        "- sufficient_context: true if the sources let you state the answer (even partially); "
        "false only if the sources genuinely don't address the question.\n\n"
        f"QUESTION: {query}\n\nSOURCES:\n{_render_sources(hits)}"
    )


def _citations(by_label: dict[int, RetrievalHit], labels: list[int]) -> list[dict]:
    """Flat citation list for `labels` (deduped), carrying the asset crop for figures/tables."""
    seen: set[str] = set()
    out: list[dict] = []
    for label in labels:
        hit = by_label.get(label)
        if hit is None or hit.chunk_id in seen:
            continue
        seen.add(hit.chunk_id)
        entry = {
            "chunk_id": hit.chunk_id,
            "citation": hit.citation,
            "modality": hit.modality,
            "page": hit.metadata.get("page"),
            "asset": hit.metadata.get("asset"),
        }
        # Tables have no image crop, so the UI needs the text to render them at all; figures show
        # their caption under the chart. Kept off text citations to keep the payload lean.
        if hit.modality != "text":
            entry["summary"] = hit.metadata.get("summary") or ""
            entry["content"] = hit.content or ""
        out.append(entry)
    return out


def _render_markdown(claims, limitations, by_label) -> str:
    """Render the validated claims to markdown: bold lead → cited bullets → coverage note.

    Each claim appends its sources as inline citation strings (not [n] numbers — the source cards
    aren't numbered, so numbers would dangle)."""
    def cites(labels):
        return "; ".join(by_label[label].citation for label in labels)

    lead_text, lead_labels = claims[0]
    lines = [f"**{lead_text}** ({cites(lead_labels)})"]
    if claims[1:]:
        lines.append("")
        for text, labels in claims[1:]:
            lines.append(f"- {text} ({cites(labels)})")
    if limitations:
        lines.append("")
        lines.append(f"*Coverage note: {limitations}*")
    return "\n".join(lines)


def synthesize(provider, query: str, hits: list[RetrievalHit], history=None) -> Synthesis:
    """Answer `query` from `hits` as a structured, cited response — or refuse. Never returns an
    answer without a verifiable citation. `history` (if given) is CONTEXT for reference resolution
    only — the citation gate below still drops any claim not backed by a real source."""
    if not hits:
        return Synthesis(text=REFUSAL_TEXT, citations=[], abstained=True)

    try:
        raw = provider.extract(
            tool=TOOL_SYNTHESIZE,
            content=[{"type": "text", "text": _prompt(query, hits, history)}],
        )
    except Exception:
        return Synthesis(text=REFUSAL_TEXT, citations=[], abstained=True)

    by_label = {i: h for i, h in enumerate(hits, 1)}
    limitations = (raw.get("limitations") or "").strip()
    sufficient = bool(raw.get("sufficient_context", False))

    # Validate each claim: keep only labels that resolve to a real source, and DROP any claim left
    # with no valid source (an uncited specific is exactly what a PM must not see).
    claims: list[tuple[str, list[int]]] = []
    for claim in raw.get("claims") or []:
        if not isinstance(claim, dict):
            continue
        text = (claim.get("text") or "").strip()
        valid = [
            label
            for label in (claim.get("sources") or [])
            if isinstance(label, int) and label in by_label
        ]
        if text and valid:
            claims.append((text, valid))

    structured = {
        "claims": [{"text": t, "sources": ls} for t, ls in claims],
        "limitations": limitations,
        "sufficient_context": sufficient,
    }

    # Nothing verifiable to stand on → refuse. Otherwise show the cited answer; a model-flagged
    # `sufficient_context=false` marks it bounded (amber) but keeps the grounded claims + citations.
    if not claims:
        return Synthesis(text=REFUSAL_TEXT, citations=[], abstained=True, structured=structured)

    union: list[int] = []
    seen_labels: set[int] = set()
    for _, labels in claims:
        for label in labels:
            if label not in seen_labels:
                seen_labels.add(label)
                union.append(label)

    text = _render_markdown(claims, limitations, by_label)
    return Synthesis(
        text=text,
        citations=_citations(by_label, union),
        abstained=not sufficient,
        structured=structured,
    )
