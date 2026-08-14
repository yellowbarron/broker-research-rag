"""manage.py run_judge — answer-quality metrics over the golden set (doc/mvp.md §7 Task 7).

For each golden question, runs the REAL read path (answer_query: route → retrieve → synthesize),
feeds the answer + the text of the sources it CITED to the judge, and aggregates:
  - answerable Qs  → faithfulness rate (no hallucinations) + correctness vs the reference
  - unanswerable Qs → refusal-appropriateness (the honesty headline)
Also reports a judge-INDEPENDENT refusal check (the system's own `abstained` flag vs expected), so
the judge's verdict can be sanity-checked against a deterministic signal. Costs LLM calls per
question (answer + judge); use --limit for a cheap smoke run before the full split.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

from apps.core.providers import get_llm_provider
from apps.eval.golden import load_golden
from apps.eval.judge import grade_answer
from apps.ingestion.models import Chunk
from apps.retrieval.orchestrator import answer_query


class Command(BaseCommand):
    help = "Answer-quality metrics (faithfulness / correctness / refusal) over the golden set."

    def add_arguments(self, parser):
        parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
        parser.add_argument("--limit", type=int, default=0, help="grade first N (smoke run)")

    def _cited_sources(self, answer) -> list[str]:
        """The text of the chunks the answer cited — what the judge checks faithfulness against."""
        cids = [c.get("chunk_id") for c in answer.citations if c.get("chunk_id")]
        by_id = {str(c.id): c for c in Chunk.objects.filter(id__in=cids)}
        out = []
        for cid in cids:
            ch = by_id.get(str(cid))
            if ch:
                out.append((ch.summary + "\n" + ch.content).strip()[:1500])
        return out

    def handle(self, *args, **opts):
        split, limit = opts["split"], opts["limit"]
        questions = [q for q in load_golden() if split == "all" or q["split"] == split]
        if limit:
            questions = questions[:limit]
        llm = get_llm_provider()

        rows = []
        for q in questions:
            ans = answer_query(q["question"])
            sources = self._cited_sources(ans)
            grade = grade_answer(
                llm, question=q["question"], reference=q["gold_answer"],
                answer=ans.text, sources=sources, expected=q["expected"],
            )
            rows.append({
                "id": q["id"], "type": q["type"], "expected": q["expected"],
                "question": q["question"], "gold_answer": q["gold_answer"],
                "answer": ans.text, "sources": [s[:600] for s in sources],  # for calibration sheet
                "abstained": ans.abstained,
                "faithful": grade.faithful, "correct": grade.correct,
                "refusal_appropriate": grade.refusal_appropriate, "rationale": grade.rationale,
            })
            self.stdout.write(
                f"  {q['id']:<4} exp={q['expected']:<8} faithful={grade.faithful:<7} "
                f"correct={grade.correct:<7} refusal={grade.refusal_appropriate:<4} "
                f"abstained={ans.abstained}"
            )

        answerable = [r for r in rows if r["expected"] == "answer"]
        unanswerable = [r for r in rows if r["expected"] in ("refuse", "bounded")]

        def rate(subset, pred):
            return round(sum(1 for r in subset if pred(r)) / len(subset), 3) if subset else 0.0

        summary = {
            "answerable_n": len(answerable),
            "faithful_yes": rate(answerable, lambda r: r["faithful"] == "yes"),
            "unfaithful_no": rate(answerable, lambda r: r["faithful"] == "no"),  # hallucinations
            "correct_yes": rate(answerable, lambda r: r["correct"] == "yes"),
            "correct_yes_or_partial": rate(
                answerable, lambda r: r["correct"] in ("yes", "partial")),
            "unanswerable_n": len(unanswerable),
            "refusal_appropriate": rate(unanswerable, lambda r: r["refusal_appropriate"] == "yes"),
            # judge-independent: did the system's abstain flag match the expectation?
            "abstain_matches_expectation": rate(
                rows, lambda r: r["abstained"] == (r["expected"] in ("refuse", "bounded"))
            ),
        }
        halluc = [r["id"] for r in answerable if r["faithful"] == "no"]

        tag = f" · first {limit}" if limit else ""
        self.stdout.write(f"\nAnswer quality · split={split}{tag}")
        self.stdout.write(f"  answerable (n={summary['answerable_n']}):  "
                          f"faithful(yes)={summary['faithful_yes']}  "
                          f"HALLUCINATION(no)={summary['unfaithful_no']}  "
                          f"correct(yes)={summary['correct_yes']}  "
                          f"correct(yes+partial)={summary['correct_yes_or_partial']}")
        self.stdout.write(f"  unanswerable (n={summary['unanswerable_n']}):  "
                          f"refusal_appropriate={summary['refusal_appropriate']}")
        self.stdout.write(f"  abstain-flag matches expectation (judge-free): "
                          f"{summary['abstain_matches_expectation']}")
        if halluc:
            self.stdout.write(self.style.WARNING(f"  ⚠ possible hallucinations: {halluc}"))
        self.stdout.write(Counter(r["faithful"] for r in answerable).__repr__())

        out_dir = Path(settings.BASE_DIR) / "logs" / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"judge_{split}.json"
        out_path.write_text(json.dumps({"summary": summary, "per_question": rows}, indent=2))
        self.stdout.write(f"Report → {out_path}")
