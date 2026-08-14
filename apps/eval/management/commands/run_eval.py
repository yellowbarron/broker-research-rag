"""manage.py run_eval — retrieval metrics over the golden set (doc/mvp.md §7 Task 6).

Integration harness: runs the REAL hybrid retriever (Voyage + BM25 + RRF + rerank) over the real
corpus for each golden question that carries gold passages, maps the hits to unique (sha256, page)
pages, and reports hit@5, recall@5/@50, MRR, nDCG@5 **per question-type** plus overall — with the
small-N caveat printed, because a mean over ~10-15 questions is noisy.

Two modes let us isolate what each read-path component contributes:
  --mode raw     : search the WHOLE corpus with the raw question (no router). The pessimistic floor.
  --mode routed  : the real read path — route → hard metadata filter (factual) / per-entity
                   decomposition (comparative) → retrieve. What a user actually gets.
--no-rerank is the reranker A/B. Defaults to the dev split so the test split stays out-of-sample.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from django.conf import settings
from django.core.management.base import BaseCommand

from apps.core.providers import get_llm_provider
from apps.eval.golden import gold_pages, has_gold, load_golden
from apps.eval.metrics import dedupe_ranking, hit_at_k, ndcg_at_k, recall_at_k, reciprocal_rank
from apps.retrieval.compare import retrieve_comparative
from apps.retrieval.query_analysis import QuerySpec
from apps.retrieval.router import route_query
from apps.retrieval.tools import search_semantic

METRICS = ["hit@5", "recall@5", "recall@50", "mrr", "ndcg@5"]


class Command(BaseCommand):
    help = "Retrieval metrics over the golden set, per question-type (raw vs routed, rerank A/B)."

    def add_arguments(self, parser):
        parser.add_argument("--split", default="dev", choices=["dev", "test", "all"])
        parser.add_argument("--mode", default="raw", choices=["raw", "routed"])
        parser.add_argument("--pool", type=int, default=50, help="retrieval depth (for recall@50)")
        parser.add_argument("--rerank", action="store_true", help="force reranker ON")
        parser.add_argument("--no-rerank", action="store_true", help="force reranker OFF")

    def _ranking(self, question, mode, pool, rerank, llm):
        """Deduped (sha256,page) ranking for a question, plus a short route label."""
        if mode == "raw":
            hits = search_semantic(question, QuerySpec(search_query=question),
                                   final_k=pool, rerank=rerank)
            route = "raw"
        else:
            plan = route_query(llm, question)
            if plan.intent == "comparative":
                hits = retrieve_comparative(plan, final_k=pool, rerank=rerank)
                route = f"comparative:{plan.axis}"
            else:
                hits = search_semantic(plan.spec.search_query, plan.spec,
                                       final_k=pool, rerank=rerank)
                route = f"factual(pub={plan.spec.publisher or '-'})"
        ranking = dedupe_ranking([(h.metadata["sha256"], h.metadata["page"]) for h in hits])
        return ranking, route

    def handle(self, *args, **opts):
        split, mode, pool = opts["split"], opts["mode"], opts["pool"]
        # Default to the live settings flag; --rerank / --no-rerank force the A/B either way.
        if opts["rerank"]:
            rerank = True
        elif opts["no_rerank"]:
            rerank = False
        else:
            rerank = settings.RETRIEVAL_RERANKER
        questions = [q for q in load_golden()
                     if has_gold(q) and (split == "all" or q["split"] == split)]
        if not questions:
            self.stderr.write(f"No gold-bearing questions for split={split}.")
            return
        llm = get_llm_provider() if mode == "routed" else None

        per_q = []
        for q in questions:
            gold = gold_pages(q)
            ranking, route = self._ranking(q["question"], mode, pool, rerank, llm)
            per_q.append({
                "id": q["id"], "type": q["type"], "n_gold": len(gold), "route": route,
                "hit@5": hit_at_k(ranking, gold, 5),
                "recall@5": recall_at_k(ranking, gold, 5),
                "recall@50": recall_at_k(ranking, gold, 50),
                "mrr": reciprocal_rank(ranking, gold),
                "ndcg@5": ndcg_at_k(ranking, gold, 5),
            })

        groups: dict[str, list[dict]] = defaultdict(list)
        for r in per_q:
            groups[r["type"]].append(r)
        groups["ALL"] = per_q

        def agg(rows, m):
            return mean(r[m] for r in rows) if rows else 0.0

        rr = "on" if rerank else "OFF"
        self.stdout.write(f"\nsplit={split} · mode={mode} · rerank={rr} · pool={pool}\n")
        header = f"{'type':<14}{'n':>4}   " + "".join(f"{m:>10}" for m in METRICS)
        self.stdout.write(header)
        self.stdout.write("-" * len(header))
        summary = {}
        for gname in ("single-doc", "cross-doc", "unanswerable", "ALL"):
            rows = groups.get(gname)
            if not rows:
                continue
            vals = {m: round(agg(rows, m), 3) for m in METRICS}
            summary[gname] = {"n": len(rows), **vals}
            self.stdout.write(
                f"{gname:<14}{len(rows):>4}   " + "".join(f"{vals[m]:>10.3f}" for m in METRICS)
            )
        if mode == "routed":
            routes = Counter(r["route"] for r in per_q)
            self.stdout.write("\nRoute mix: " + ", ".join(f"{k}×{v}" for k, v in routes.items()))
        self.stdout.write(
            "\nSmall-N: per-type means are over ~10-15 Qs; directional, not precise.\n"
            "Refuse Qs (no gold) are excluded; they're scored by the answer judge.\n"
        )

        report = {"split": split, "mode": mode, "rerank": rerank, "pool": pool,
                  "summary": summary, "per_question": per_q}
        out_dir = Path(settings.BASE_DIR) / "logs" / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"retrieval_{split}_{mode}_rerank-{'on' if rerank else 'off'}.json"
        out_path.write_text(json.dumps(report, indent=2))
        self.stdout.write(f"Report → {out_path}")
