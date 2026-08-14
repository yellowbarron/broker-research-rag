"""Load the versioned golden set and expose its gold passages as (sha256, page) sets.

The golden set is a hand-verified, git-tracked file (doc/mvp.md §7 Task 5) — not a DB table — so it
is diff-reviewable and reproducible. Questions are tagged single-doc / cross-doc / unanswerable with
a dev/test split; retrieval metrics run on the questions that carry gold passages, and the pure
refusal questions (no gold) are scored by the answer judge instead.
"""
from __future__ import annotations

import json
from pathlib import Path

from django.conf import settings

GOLDEN_PATH = Path(settings.BASE_DIR) / "apps" / "eval" / "data" / "golden_v1.json"


def load_golden(path: str | Path | None = None) -> list[dict]:
    """Return the list of question dicts from the golden file."""
    data = json.loads(Path(path or GOLDEN_PATH).read_text())
    return data["questions"]


def gold_pages(question: dict) -> set[tuple[str, int]]:
    """The (sha256, page) relevance labels for a question (empty for a hard-refuse question)."""
    return {(p["sha256"], p["page"]) for p in question.get("gold_passages", [])}


def has_gold(question: dict) -> bool:
    """True if the question carries relevance labels (so retrieval metrics apply to it)."""
    return bool(question.get("gold_passages"))
