"""Render a session transcript for the read path's in-session memory (condense + synthesis).

The transcript is CONTEXT — used to resolve what a follow-up refers to and to form the search query.
It is never a source of facts: answers still come only from freshly retrieved, cited chunks (see
synthesize.py). Full prior answers are forwarded (a product choice), but each turn is capped so a
pathological answer can't blow the prompt budget.

History shape: ``[{"role": "user"|"assistant", "text": str}, ...]``, oldest→newest.
"""
from __future__ import annotations

_MAX_CHARS_PER_TURN = 2000
_ROLE_LABEL = {"user": "User", "assistant": "Assistant"}


def format_history(history, max_chars_per_turn: int = _MAX_CHARS_PER_TURN) -> str:
    """Render turns as a plain `User:/Assistant:` transcript; skip empties; `''` if none."""
    lines: list[str] = []
    for turn in history or []:
        if not isinstance(turn, dict):
            continue
        text = (turn.get("text") or "").strip()
        if not text:
            continue
        label = _ROLE_LABEL.get(turn.get("role"), "User")
        lines.append(f"{label}: {text[:max_chars_per_turn]}")
    return "\n\n".join(lines)
