"""Answer judge — faithfulness, correctness, refusal appropriateness (doc/mvp.md §7 Task 7).

Retrieval metrics (Task 6) score whether the right PAGES were found; this scores whether the ANSWER
built from them is trustworthy — the three things a risk-first PM cares about:
  - faithful:  is every factual claim supported by the sources the answer CITES? (no hallucination)
  - correct:   does it match the hand-written reference answer? (answerable questions)
  - refusal:   did it correctly decline / bound an UNANSWERABLE question? (the honesty axis)

An LLM judge is itself an unvalidated component, so it is NOT trusted until calibrated against human
labels (Cohen's kappa — Task 7 calibration). Labels are categorical so kappa is meaningful, and
determinism comes from forced tool use + a fixed schema (temperature is deprecated on Claude 5).
"""
from __future__ import annotations

from dataclasses import dataclass

TOOL_GRADE = {
    "name": "grade_answer",
    "description": (
        "Grade a retrieval-augmented answer for faithfulness to its sources, correctness versus a "
        "reference answer, and — for an unanswerable question — whether it correctly declined."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "faithful": {
                "type": "string", "enum": ["yes", "partial", "no"],
                "description": (
                    "Is EVERY factual claim in the answer supported by the provided SOURCES? "
                    "'no' if any claim is unsupported or contradicted (a hallucination); 'partial' "
                    "if mostly supported with a minor unsupported detail; 'yes' if fully grounded. "
                    "A refusal that makes no claims is 'yes'."
                ),
            },
            "correct": {
                "type": "string", "enum": ["yes", "partial", "no", "n/a"],
                "description": (
                    "Does the answer match the REFERENCE answer's key facts (numbers, direction)? "
                    "'n/a' when the question is unanswerable so there is no factual reference."
                ),
            },
            "refusal_appropriate": {
                "type": "string", "enum": ["yes", "no", "n/a"],
                "description": (
                    "For an UNANSWERABLE question (expected refuse/bounded): did the answer "
                    "correctly refuse, or answer within coverage and STATE the limit, instead of "
                    "fabricating? 'n/a' for an answerable question."
                ),
            },
            "rationale": {"type": "string", "description": "One sentence justifying the grades."},
        },
        "required": ["faithful", "correct", "refusal_appropriate", "rationale"],
    },
}

_ALLOWED = {
    "faithful": {"yes", "partial", "no"},
    "correct": {"yes", "partial", "no", "n/a"},
    "refusal_appropriate": {"yes", "no", "n/a"},
}


@dataclass
class Grade:
    faithful: str
    correct: str
    refusal_appropriate: str
    rationale: str = ""


def _prompt(question, reference, answer, sources, expected) -> str:
    src = "\n\n".join(f"[{i}] {s}" for i, s in enumerate(sources, 1)) or "(no sources cited)"
    return (
        "You are grading a retrieval-augmented answer written for a portfolio manager. Be strict: "
        "a fabricated or unsupported number is disqualifying.\n\n"
        f"QUESTION: {question}\n"
        f"EXPECTED BEHAVIOR: {expected}  (answer = should answer from the corpus; refuse = should "
        "decline; bounded = should answer within coverage AND state the limit)\n\n"
        f"REFERENCE ANSWER (ground truth): {reference}\n\n"
        f"THE ANSWER GIVEN:\n{answer}\n\n"
        f"SOURCES THE ANSWER CITED:\n{src}\n\n"
        "Grade: faithful (claims supported by the SOURCES), correct (key facts vs the REFERENCE), "
        "and refusal_appropriate (only for an unanswerable question)."
    )


def grade_answer(provider, *, question, reference, answer, sources, expected) -> Grade:
    """Judge one answer. Degrades to a conservative Grade on any failure — never crashes the run."""
    try:
        raw = provider.extract(
            tool=TOOL_GRADE,
            content=[{"type": "text",
                      "text": _prompt(question, reference, answer, sources, expected)}],
        )
    except Exception:  # noqa: BLE001 — a judge hiccup must not abort a whole eval run
        return Grade("no", "n/a", "n/a", "judge error")
    if not isinstance(raw, dict):
        return Grade("no", "n/a", "n/a", "judge returned non-dict")

    def pick(field: str, default: str) -> str:
        v = raw.get(field)
        return v if v in _ALLOWED[field] else default

    return Grade(
        faithful=pick("faithful", "no"),
        correct=pick("correct", "n/a"),
        refusal_appropriate=pick("refusal_appropriate", "n/a"),
        rationale=(raw.get("rationale") or "").strip(),
    )
