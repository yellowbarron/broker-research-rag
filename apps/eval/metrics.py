"""Retrieval metrics at (doc sha256, page) granularity — doc/mvp.md §7 Task 6.

Gold passages are keyed on (sha256, page), not chunk id, so the labels survive re-chunking (they
anchor on the citation page, which is deterministic). A retrieved ranking is the ordered UNIQUE
(sha256, page) pairs from the hits — a page counts once, at its best rank. Relevance is binary
(a page is gold or it is not). All four metrics are pure functions over a ranking + a gold set, so
they're unit-tested offline; the golden-set integration (real corpus + Voyage) lives in the
run_eval command. Report per question-type with the small-N caveat — a mean over ~15 questions is
noisy, and that honesty is the point.
"""
from __future__ import annotations

import math

Passage = tuple[str, int]  # (sha256, page)


def dedupe_ranking(pairs: list[Passage]) -> list[Passage]:
    """Collapse a chunk-level ranking to unique pages, first occurrence winning (best rank)."""
    seen: set[Passage] = set()
    out: list[Passage] = []
    for p in pairs:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def recall_at_k(ranking: list[Passage], gold: set[Passage], k: int) -> float:
    """Fraction of gold pages present in the top-k retrieved pages."""
    if not gold:
        return 0.0
    return sum(1 for p in ranking[:k] if p in gold) / len(gold)


def hit_at_k(ranking: list[Passage], gold: set[Passage], k: int) -> float:
    """1.0 if AT LEAST ONE gold page is in the top-k, else 0.0 (mean → hit rate).

    The "can we answer at all?" signal. Unlike recall@k (fraction of ALL gold pages), a question
    with 5 gold pages isn't penalized for surfacing only one — often one page is enough to answer.
    """
    if not gold:
        return 0.0
    return 1.0 if any(p in gold for p in ranking[:k]) else 0.0


def reciprocal_rank(ranking: list[Passage], gold: set[Passage]) -> float:
    """1 / rank of the first gold page (1-indexed), or 0 if none retrieved. Mean → MRR."""
    for i, p in enumerate(ranking, 1):
        if p in gold:
            return 1.0 / i
    return 0.0


def cohen_kappa(rater_a: list[str], rater_b: list[str]) -> float:
    """Cohen's kappa: agreement between two raters on paired categorical labels, corrected for
    chance. 1.0 = perfect, 0 = chance-level, <0 = worse than chance. Used to decide whether the LLM
    answer-judge agrees with the human labels enough to trust (doc/mvp.md §7 Task 7: ship κ in the
    README, treat the judge as trustworthy only around κ ≥ 0.6)."""
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("raters must be non-empty and the same length")
    n = len(rater_a)
    po = sum(1 for a, b in zip(rater_a, rater_b, strict=True) if a == b) / n
    labels = set(rater_a) | set(rater_b)
    pe = sum((rater_a.count(lbl) / n) * (rater_b.count(lbl) / n) for lbl in labels)
    return 1.0 if pe >= 1.0 else (po - pe) / (1 - pe)


def ndcg_at_k(ranking: list[Passage], gold: set[Passage], k: int) -> float:
    """Binary-relevance nDCG@k: DCG over the top-k normalized by the ideal ordering."""
    if not gold:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 1) for i, p in enumerate(ranking[:k], 1) if p in gold)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0
