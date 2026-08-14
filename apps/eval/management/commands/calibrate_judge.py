"""manage.py calibrate_judge — validate the LLM answer-judge against human labels (Task 7).

An LLM judge is an unvalidated component; we don't trust its faithfulness/correctness/refusal grades
until they agree with a human. This command has two steps:

  --dump           write a BLIND labeling sheet (question + answer + cited sources, no judge grades)
                   from the latest judge run, for a human to fill in.
  --score SHEET    read the filled sheet + the judge run, compute Cohen's kappa per dimension.

Trust rule of thumb (Landis & Koch): kappa >= 0.6 is substantial agreement → the judge's aggregate
rates can be reported; below that, simplify the rubric before trusting the numbers. Ship the kappa
in the README (doc/mvp.md §7 Task 7).
"""
from __future__ import annotations

import json
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from apps.eval.metrics import cohen_kappa

# (dimension, which judge label counts as "applicable" — others are skipped for that dimension)
_DIMS = [
    ("faithful", lambda judge: judge in ("yes", "partial", "no")),
    ("correct", lambda judge: judge in ("yes", "partial", "no")),          # answerable only
    ("refusal_appropriate", lambda judge: judge in ("yes", "no")),          # unanswerable only
]
_BANDS = [(-1, "poor"), (0.0, "slight"), (0.2, "fair"), (0.4, "moderate"),
          (0.6, "substantial"), (0.8, "almost perfect")]


def _band(k: float) -> str:
    label = "poor"
    for lo, name in _BANDS:
        if k >= lo:
            label = name
    return label


class Command(BaseCommand):
    help = "Calibrate the answer-judge against human labels (Cohen's kappa)."

    def add_arguments(self, parser):
        parser.add_argument("--split", default="dev")
        parser.add_argument("--dump", action="store_true", help="write a blind labeling sheet")
        parser.add_argument("--score", metavar="SHEET", help="score a filled labeling sheet")

    def _report_path(self, split):
        return Path(settings.BASE_DIR) / "logs" / "eval" / f"judge_{split}.json"

    def handle(self, *args, **opts):
        split = opts["split"]
        report_path = self._report_path(split)
        if not report_path.exists():
            raise CommandError(f"No judge run at {report_path} — run `manage.py run_judge` first.")
        rows = json.loads(report_path.read_text())["per_question"]

        if opts["dump"]:
            self._dump(split, rows)
        elif opts["score"]:
            self._score(opts["score"], rows)
        else:
            raise CommandError("pass --dump (make a sheet) or --score SHEET (grade it).")

    def _dump(self, split, rows):
        sheet = [{
            "id": r["id"], "expected": r["expected"], "question": r.get("question", ""),
            "answer": r.get("answer", ""), "sources": r.get("sources", []),
            # fill these by hand — faithful:yes|partial|no  correct:yes|partial|no|n/a
            # refusal:yes|no|n/a (only for expected=refuse/bounded)
            "human_faithful": "", "human_correct": "", "human_refusal": "",
        } for r in rows]
        out = Path(settings.BASE_DIR) / "logs" / "eval" / f"calibration_sheet_{split}.json"
        out.write_text(json.dumps(sheet, indent=2))
        self.stdout.write(f"Blind labeling sheet ({len(sheet)} items) → {out}")
        self.stdout.write("Fill human_faithful / human_correct / human_refusal, then --score it.")

    def _score(self, sheet_path, rows):
        sheet = {s["id"]: s for s in json.loads(Path(sheet_path).read_text())}
        judge = {r["id"]: r for r in rows}
        field = {"faithful": "human_faithful", "correct": "human_correct",
                 "refusal_appropriate": "human_refusal"}
        self.stdout.write("\nJudge calibration · Cohen's kappa (human vs LLM judge)\n")
        for dim, applicable in _DIMS:
            human, machine = [], []
            for qid, s in sheet.items():
                h = (s.get(field[dim]) or "").strip()
                j = judge.get(qid, {}).get(dim, "")
                if h and applicable(j):  # both raters gave an applicable label
                    human.append(h)
                    machine.append(j)
            if len(human) < 2:
                self.stdout.write(f"  {dim:<20} (n={len(human)}) — too few labels")
                continue
            k = cohen_kappa(human, machine)
            agree = sum(1 for a, b in zip(human, machine, strict=True) if a == b) / len(human)
            flag = "  ✓ trust" if k >= 0.6 else "  ⚠ below 0.6"
            self.stdout.write(
                f"  {dim:<20} n={len(human):<3} kappa={k:+.3f} ({_band(k)}) agree={agree:.0%}{flag}"
            )
        self.stdout.write("")
