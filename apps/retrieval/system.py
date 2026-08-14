"""System handler — the meta / how-to-use side of the read path (sibling of market.py).

Answers a routed `system` query ("what can you do?", "do you remember our earlier chat?", "do you
store my data?") from a hand-authored SYSTEM_GUIDE — NOT the research corpus. This is why it does
NOT go through `synthesize`: that path expects numbered corpus SOURCES and its citation gate would
find none and wrongly abstain. Here the grounding source is the guide we control, so the answer is
plain grounded prose with no citations, no chart, and no abstain.

One cheap free-text LLM call, grounded strictly in the guide, fail-soft to a short static fallback
on any error — a meta question must never surface a stack trace or a fabricated capability.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .system_guide import SYSTEM_GUIDE

# Returned verbatim if the LLM call fails — honest, on-guide, and never an error to the user. Kept
# terse on purpose: it points at the guide's own headings rather than trying to restate them.
_FALLBACK = (
    "I answer questions from a fixed library of NVIDIA-related broker research and corporate "
    "documents (roughly June–September 2025), with page-level citations. I can also chart prices "
    "and compare brokers, and there's an **Agent Mode** toggle for more complex, multi-step asks. "
    "I don't carry memory between questions. Ask me something about the research and I'll cite my "
    "sources — or tell you if it's outside the corpus."
)

_PROMPT = (
    "You are describing THIS assistant to a portfolio manager, using ONLY the guide provided as "
    "context. Answer the question concisely and plainly. If the guide does not cover it, say so "
    "briefly rather than guessing. Do not mention that you are reading a guide, and do not invent "
    "capabilities, data, or limits that are not in it."
)


@dataclass
class SystemResult:
    text: str
    citations: list[dict] = field(default_factory=list)  # always empty — no corpus behind this
    abstained: bool = False                               # a guide answer is never an abstain
    ok: bool = True                                       # False when we fell back on an LLM error


def answer_system(provider, query: str) -> SystemResult:
    """Answer a meta question from the SYSTEM_GUIDE. Degrades to a static fallback on ANY error."""
    try:
        text = provider.answer(f"{_PROMPT}\n\nQUESTION: {query}", SYSTEM_GUIDE).strip()
    except Exception:
        return SystemResult(text=_FALLBACK, ok=False)
    if not text:
        return SystemResult(text=_FALLBACK, ok=False)
    return SystemResult(text=text)
