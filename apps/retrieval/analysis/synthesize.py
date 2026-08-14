"""Synthesizer — narrate the executed bundle, grounded, or refuse.

Same discipline as `retrieval.synthesize`, with a wider source set: each claim may cite a **computed
figure** (a deterministic tool result) OR a **corpus chunk**. We reuse the `claims` schema, validate
every cited label against the sources we actually handed the model (dropping hallucinations), and
render the answer ourselves. Numbers come from the computed sources; research statements from cited
chunks; the chart is attached as trusted output. The model never introduces a figure of its own.
"""
from __future__ import annotations

from apps.retrieval.market import MarketResult
from apps.retrieval.synthesize import REFUSAL_TEXT, TOOL_SYNTHESIZE

ANALYSIS_SOURCE = "Analysis · Yahoo Finance + corpus"


def _sources(exec_out: dict) -> list[dict]:
    """Flatten handles into an ordered, numbered source list (figures + corpus chunks)."""
    handles, out = exec_out["handles"], []
    for rec in exec_out["records"]:
        if not rec.get("ok"):
            continue
        h = handles.get(rec["id"])
        if h is None:
            continue
        if h.kind == "chunks":
            for c in h.value:  # each chunk is its own citable source
                out.append({"kind": "chunk", "cite": c["citation"], "chunk_id": c["chunk_id"],
                            "model": f"{c['citation']}\n{c['text']}",
                            "card": {"chunk_id": c["chunk_id"], "citation": c["citation"],
                                     "modality": "text", "page": None, "asset": None}})
        elif h.kind in ("scalar", "series", "table", "dates"):
            out.append({"kind": "figure", "cite": h.label,
                        "model": f"(computed) {h.label}: {h.summary}"})
    return out


def _prompt(query: str, sources: list[dict]) -> str:
    block = "\n\n".join(f"[{i}] {s['model']}" for i, s in enumerate(sources, 1))
    return (
        "You are a research assistant for a portfolio manager. A chart is already shown. "
        "Answer the QUESTION as `claims` using ONLY the numbered SOURCES below — computed market "
        "figures and cited research.\n\n"
        "Rules:\n"
        "- The first claim is the one-line bottom line; add claims for the specifics. EVERY claim "
        "lists in `sources` the [n] it uses. An uncited claim is dropped.\n"
        "- Every NUMBER must come from a computed source; every research statement from a cited "
        "chunk. Do not invent figures, and do not mention the chart or your own capabilities.\n"
        "- limitations: note the small sample (one name, a few months of daily data) or coverage "
        "gaps; empty string if none. Answer within what the sources support.\n"
        "- sufficient_context: true if the sources let you say something real; false only if they "
        "don't address the question.\n\n"
        f"QUESTION: {query}\n\nSOURCES:\n{block}"
    )


def _valid_claims(raw: dict, n_sources: int):
    claims = []
    for claim in raw.get("claims") or []:
        if not isinstance(claim, dict):
            continue
        text = (claim.get("text") or "").strip()
        labels = [n for n in (claim.get("sources") or [])
                  if isinstance(n, int) and 1 <= n <= n_sources]
        if text and labels:
            claims.append((text, labels))
    return claims


def _render(claims, limitations, sources) -> str:
    def cites(labels):
        return "; ".join(sources[n - 1]["cite"] for n in labels)

    lead_text, lead_labels = claims[0]
    lines = [f"**{lead_text}** ({cites(lead_labels)})"]
    for text, labels in claims[1:]:
        lines.append(f"- {text} ({cites(labels)})")
    if limitations:
        lines.append(f"\n*Coverage note: {limitations}*")
    return "\n\n".join(lines[:1] + ["\n".join(lines[1:])]) if len(lines) > 1 else lines[0]


def synthesize_analysis(provider, query: str, exec_out: dict) -> MarketResult:
    """Turn an executor result into a grounded, cited MarketResult (or a refusal)."""
    chart = exec_out["artifacts"][-1].svg if exec_out.get("artifacts") else None
    sources = _sources(exec_out)
    if not sources:
        return MarketResult(text=REFUSAL_TEXT, chart_svg=chart, abstained=True,
                            market_source=ANALYSIS_SOURCE)

    try:
        raw = provider.extract(tool=TOOL_SYNTHESIZE,
                               content=[{"type": "text", "text": _prompt(query, sources)}])
    except Exception:
        raw = {}

    claims = _valid_claims(raw, len(sources))
    if not claims:
        # The chart is grounded even when the written summary isn't — show it, flag the gap.
        return MarketResult(
            text="I computed the chart but couldn't ground a written summary for this one.",
            chart_svg=chart, abstained=True, market_source=ANALYSIS_SOURCE)

    used = {n for _, labels in claims for n in labels}
    citations, seen = [], set()
    for n in sorted(used):
        src = sources[n - 1]
        if src["kind"] == "chunk" and src["chunk_id"] not in seen:
            seen.add(src["chunk_id"])
            citations.append(src["card"])

    limitations = (raw.get("limitations") or "").strip()
    return MarketResult(
        text=_render(claims, limitations, sources),
        chart_svg=chart, citations=citations, market_source=ANALYSIS_SOURCE,
        abstained=not bool(raw.get("sufficient_context", True)),
    )
