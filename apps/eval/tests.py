"""Offline unit tests for the retrieval metrics — pure math on synthetic rankings, no DB/API.

Real relevance is measured by the run_eval integration command against the corpus; these lock the
metric arithmetic (recall / MRR / nDCG at page granularity) so a refactor can't silently skew a
reported number.
"""
import math

from apps.eval.judge import grade_answer
from apps.eval.metrics import (
    cohen_kappa,
    dedupe_ranking,
    hit_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)


class _FakeJudge:
    """Offline judge provider: returns a canned grade dict (or raises)."""

    def __init__(self, returns=None, raises=False):
        self.returns = returns or {}
        self.raises = raises

    def extract(self, *, tool, content, model=None):
        if self.raises:
            raise RuntimeError("simulated judge failure")
        return dict(self.returns)

# (sha256, page) pages
A, B, C, D = ("sha1", 1), ("sha1", 2), ("sha2", 1), ("sha3", 9)


def test_dedupe_keeps_page_at_best_rank():
    # multiple chunks map to the same page → the page counts once, at its earliest rank
    assert dedupe_ranking([A, A, B, A, C]) == [A, B, C]


def test_recall_counts_unique_gold_in_top_k():
    ranking = [C, A, D, B]  # gold A,B sit at ranks 2 and 4
    gold = {A, B}
    assert recall_at_k(ranking, gold, 5) == 1.0
    assert recall_at_k(ranking, gold, 2) == 0.5  # only A within top-2
    assert recall_at_k(ranking, gold, 1) == 0.0


def test_hit_at_k_is_one_if_any_gold_present():
    ranking = [C, A, D, B]  # gold A,B; A at rank 2
    gold = {A, B}
    assert hit_at_k(ranking, gold, 5) == 1.0   # >=1 gold in top-5
    assert hit_at_k(ranking, gold, 2) == 1.0   # A alone still counts as a hit...
    assert recall_at_k(ranking, gold, 2) == 0.5  # ...where fraction-recall only credits half
    assert hit_at_k(ranking, gold, 1) == 0.0   # top-1 is C (not gold)


def test_reciprocal_rank_is_first_gold_hit():
    assert reciprocal_rank([C, A, B], {A, B}) == 0.5  # first gold at rank 2
    assert reciprocal_rank([C, D], {A}) == 0.0  # none retrieved → 0


def test_ndcg_rewards_earlier_gold_and_caps_at_one():
    gold = {A, B}
    perfect = ndcg_at_k([A, B, C], gold, 5)
    demoted = ndcg_at_k([C, A, B], gold, 5)
    assert perfect == 1.0  # both gold first → ideal ordering
    assert demoted < perfect  # same hits, worse ranks → lower
    exp = (1 / math.log2(3) + 1 / math.log2(4)) / (1 / math.log2(2) + 1 / math.log2(3))
    assert abs(demoted - exp) < 1e-9


def test_empty_gold_is_zero_not_crash():
    # a refuse question has no gold; metrics must return 0.0, never divide by zero
    assert recall_at_k([A], set(), 5) == 0.0
    assert ndcg_at_k([A], set(), 5) == 0.0
    assert reciprocal_rank([A], set()) == 0.0


# ------------------------------------------------------------------- answer judge (offline)
def test_grade_answer_parses_a_valid_grade():
    j = _FakeJudge({"faithful": "yes", "correct": "partial",
                    "refusal_appropriate": "n/a", "rationale": "grounded"})
    g = grade_answer(j, question="q", reference="r", answer="a", sources=["s"], expected="answer")
    assert (g.faithful, g.correct, g.refusal_appropriate) == ("yes", "partial", "n/a")
    assert g.rationale == "grounded"


def test_grade_answer_guards_out_of_enum_values():
    # a garbled label must fall back to the conservative default, not propagate
    j = _FakeJudge({"faithful": "maybe", "correct": "garbage", "refusal_appropriate": ""})
    g = grade_answer(j, question="q", reference="r", answer="a", sources=[], expected="answer")
    assert (g.faithful, g.correct, g.refusal_appropriate) == ("no", "n/a", "n/a")


def test_grade_answer_degrades_on_provider_error():
    g = grade_answer(_FakeJudge(raises=True), question="q", reference="r",
                     answer="a", sources=[], expected="refuse")
    assert g.faithful == "no" and "error" in g.rationale  # never crashes the run


# ----------------------------------------------------------- Cohen's kappa (judge calibration)
def test_cohen_kappa_perfect_chance_and_partial():
    assert cohen_kappa(["yes", "no", "yes"], ["yes", "no", "yes"]) == 1.0  # perfect agreement
    # systematically opposite → worse than chance (negative)
    assert cohen_kappa(["yes", "yes", "no", "no"], ["no", "no", "yes", "yes"]) < 0
    # 3 of 4 agree → substantial but not perfect
    k = cohen_kappa(["yes", "yes", "yes", "no"], ["yes", "yes", "no", "no"])
    assert abs(k - 0.5) < 1e-9


def test_cohen_kappa_rejects_mismatched_input():
    import pytest
    with pytest.raises(ValueError):
        cohen_kappa(["yes"], ["yes", "no"])


# ------------------------------------------------- frozen routes (paired A/B — apps/eval/routes.py)
# Without replay, each arm of an A/B calls the router separately; two runs of an IDENTICAL config
# moved the metrics on 7 of 21 questions (5 with an unchanged route label), because the rewritten
# search_query drifts. Replay is only trustworthy if a plan round-trips exactly.
def test_route_plan_round_trips_exactly():
    import datetime as dt

    from apps.eval.routes import plan_from_dict, plan_to_dict
    from apps.retrieval.query_analysis import QuerySpec
    from apps.retrieval.router import QueryPlan

    plan = QueryPlan(
        intent="comparative",
        spec=QuerySpec(search_query="nvda price target", publisher="UBS", doc_type="sell_side",
                       date_from=dt.date(2025, 6, 1), date_to=dt.date(2025, 9, 30)),
        axis="publisher", entities=["UBS", "Barclays"], ticker="NVDA", market_kind=None,
    )
    back = plan_from_dict(plan_to_dict(plan))
    assert back == plan  # dataclass equality: every field, dates included


def test_route_plan_round_trips_an_unfiltered_factual_plan():
    from apps.eval.routes import plan_from_dict, plan_to_dict
    from apps.retrieval.query_analysis import QuerySpec
    from apps.retrieval.router import QueryPlan

    plan = QueryPlan(intent="factual", spec=QuerySpec(search_query="datacenter revenue"))
    back = plan_from_dict(plan_to_dict(plan))
    assert back == plan
    assert back.spec.date_from is None and back.spec.publisher is None
