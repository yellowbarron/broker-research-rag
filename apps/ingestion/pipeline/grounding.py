"""SHELVED (doc/decisions.md). Observation grounding — not used in the vector + metadata MVP.

Kept for the design-journal record (the presence-only grounding was a key reason the structured
layer was cut; see doc/decisions.md). Pure functions, still importable by the existing unit tests.
"""
from __future__ import annotations

import re


def _norm(s) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _number_forms(value) -> set[str]:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return set()
    forms = {str(value).lower(), f"{f:.2f}", f"{f:g}"}
    if f.is_integer():
        forms.add(str(int(f)))
    return {x for x in forms if x}


def verify(observation: dict, page_texts: dict[int, str]) -> tuple[bool, float]:
    """Return (grounded, confidence).

    Grounded if the source_quote (or, failing that, the numeric value) appears in the text of
    source_page. Confidence is capped down when grounding is weak.
    """
    page = observation.get("source_page")
    text = _norm(page_texts.get(page, ""))
    base = float(observation.get("confidence", 1.0) or 1.0)
    if not text:
        return (False, min(base, 0.3))

    quote = _norm(observation.get("source_quote"))
    if quote and quote in text:
        return (True, base)

    for form in _number_forms(observation.get("value_num")):
        if form in text:
            return (True, min(base, 0.7))  # value present but quote didn't match verbatim

    return (False, min(base, 0.3))
