"""Read-path tests.

Two layers, both real-behaviour (project rule: never test impossible inputs):

* **Offline / deterministic** — RRF, the BM25 tokenizer, query-analysis canonicalization + graceful
  degradation, and the synthesis fidelity gate. These use a StubEmbeddingProvider and a FakeLLM
  returning canned structured dicts, so they run with no network and no keys.
* **Postgres wiring** (`@pytest.mark.django_db`) — dense ordering, BM25 exact-token match + index
  refresh, the HARD metadata filter's unknown-bucket rule, and an end-to-end `answer_query` trace.

IMPORTANT: StubEmbeddingProvider vectors are hash-derived and semantically meaningless, so **no test
here asserts retrieval *relevance*** — only wiring, ordering, filtering, and fidelity. Real quality
is measured by the golden-set eval (doc/decisions.md), which is out of this build.
"""
from __future__ import annotations

import uuid
from datetime import date

import pytest

from apps.core.providers.embeddings import StubEmbeddingProvider
from apps.retrieval.channels.bm25 import _tokenize, bm25_search, bm25_text, refresh_bm25
from apps.retrieval.channels.dense import dense_search
from apps.retrieval.fusion import rrf_fuse
from apps.retrieval.query_analysis import QuerySpec, analyze_query
from apps.retrieval.rerank import apply_rerank
from apps.retrieval.synthesize import (
    REFUSAL_TEXT,
    _doc_label,
    _render_sources,
    synthesize,
)
from apps.retrieval.tools import RetrievalHit, search_semantic

STUB = StubEmbeddingProvider(1024)


class FakeReranker:
    """Offline reranker: returns a preset order of indices (or reverses) with descending scores."""

    model = "fake-reranker"

    def __init__(self, order: list[int] | None = None, raises: bool = False):
        self.order = order
        self.raises = raises
        self.seen_docs = 0

    def rerank(self, query, documents, top_k=None):
        if self.raises:
            raise RuntimeError("simulated reranker failure")
        self.seen_docs = len(documents)
        order = self.order if self.order is not None else list(reversed(range(len(documents))))
        pairs = [(idx, float(len(order) - n)) for n, idx in enumerate(order)]
        return pairs[:top_k] if top_k else pairs


class FakeLLM:
    """Canned structured-output provider. Routes `.extract` by tool name so one instance can serve
    both the analysis and synthesis calls in an end-to-end test."""

    def __init__(self, returns: dict | None = None, raises: bool = False,
                 answer_raises: bool = False):
        self.returns = returns or {}
        self.raises = raises
        self.answer_raises = answer_raises
        self.calls: list[str] = []
        self.prompts: list[str] = []  # the text handed to `.extract`, per call
        self.answer_calls: list[tuple[str, str]] = []  # (query, context) per `.answer` call
        self.last_usage = {"input_tokens": 3, "output_tokens": 5}

    def answer(self, query: str, context: str = "") -> str:
        self.answer_calls.append((query, context))
        if self.answer_raises:
            raise RuntimeError("simulated LLM failure")
        return "fake answer"

    def extract(self, *, tool: dict, content: list, model: str | None = None) -> dict:
        self.calls.append(tool["name"])
        self.prompts.append(" ".join(b.get("text", "") for b in content))
        if self.raises:
            raise RuntimeError("simulated LLM failure")
        return dict(self.returns.get(tool["name"], {}))


# ----------------------------------------------------------------------------- RRF fusion (pure)
def test_rrf_rewards_cross_channel_agreement():
    # "b" is mid-rank in both channels; "a"/"x" top exactly one. Agreement should win.
    dense = ["a", "b", "c"]
    bm25 = ["x", "b", "y"]
    fused = dict(rrf_fuse([dense, bm25], k=60))
    assert fused["b"] > fused["a"] and fused["b"] > fused["x"]  # summed across both channels


def test_rrf_is_deterministic_on_ties():
    # Two ids each appearing once at rank 1 in different channels tie on score → chunk_id tiebreak.
    order = [cid for cid, _ in rrf_fuse([["m"], ["k"]], k=60)]
    assert order == ["k", "m"]  # deterministic ascending id, so runs are reproducible


# --------------------------------------------------------------------------- BM25 tokenizer (pure)
@pytest.mark.parametrize("text,expected", [
    ("Our $175.00 target", ["our", "$175.00", "target"]),
    ("NVDA.O rated Buy", ["nvda.o", "rated", "buy"]),
    ("margins near 30% on C2027E", ["margins", "near", "30%", "on", "c2027e"]),
])
def test_tokenizer_keeps_finance_tokens_whole(text, expected):
    assert _tokenize(text) == expected


# ------------------------------------------------------------------- query analysis (offline LLM)
def test_analyze_canonicalizes_known_publisher():
    llm = FakeLLM({"analyze_query": {
        "search_query": "nvda price target", "publisher": "J.P. Morgan",
        "doc_type": "sell_side", "date_from": "", "date_to": "",
    }})
    spec = analyze_query(llm, "What's J.P. Morgan's NVDA target?")
    assert spec.publisher == "JPMorgan" and spec.doc_type == "sell_side"


def test_analyze_drops_unrecognized_publisher():
    llm = FakeLLM({"analyze_query": {
        "search_query": "nvda", "publisher": "Some Boutique LLC",
        "doc_type": "any", "date_from": "", "date_to": "",
    }})
    spec = analyze_query(llm, "What does Some Boutique say?")
    assert spec.publisher is None and spec.doc_type is None  # never hide docs on an unknown firm


def test_analyze_ignores_relative_horizon_dates():
    # The benchmark landmine: "past two years" must NOT become a hard date filter (empty set).
    llm = FakeLLM({"analyze_query": {
        "search_query": "nvda price target change", "publisher": "",
        "doc_type": "any", "date_from": "", "date_to": "",  # model correctly leaves dates empty
    }})
    spec = analyze_query(llm, "change in NVDA PT over the past two years")
    assert spec.date_from is None and spec.date_to is None and not spec.has_filter()


def test_analyze_degrades_to_no_filter_on_failure():
    spec = analyze_query(FakeLLM(raises=True), "anything")
    assert spec.search_query == "anything" and not spec.has_filter()  # answerable, unfiltered


# ------------------------------------------------------------- reranker (pure, offline)
def _hit(label_id: str, modality: str = "text") -> RetrievalHit:
    return RetrievalHit(chunk_id=label_id, score=1.0, citation=f"Firm, p.{label_id}",
                        content=f"body {label_id}", modality=modality,
                        metadata={"page": 1, "summary": ""})


def test_apply_rerank_reorders_and_preserves_rrf_score():
    hits = [_hit("A"), _hit("B"), _hit("C")]
    diag: dict = {}
    out = apply_rerank(hits, "q", reranker=FakeReranker(order=[2, 0, 1]), final_k=2, diag=diag)
    assert [h.chunk_id for h in out] == ["C", "A"]           # reranker order, cut to final_k
    assert out[0].score == 3.0 and out[0].metadata["rrf_score"] == 1.0  # rerank score up, RRF kept
    assert diag["reranked"] and diag["rerank_model"] == "fake-reranker"


def test_apply_rerank_degrades_to_rrf_order_on_error():
    hits = [_hit("A"), _hit("B"), _hit("C")]
    diag: dict = {}
    out = apply_rerank(hits, "q", reranker=FakeReranker(raises=True), final_k=2, diag=diag)
    assert [h.chunk_id for h in out] == ["A", "B"]  # fell back to RRF order, no crash
    assert diag["rerank_error"] is True


# ------------------------------------------------------------------ synthesis fidelity (offline)
def _synth(claims=None, limitations="", sufficient=True) -> dict:
    return {"answer_from_sources": {
        "claims": claims or [], "limitations": limitations, "sufficient_context": sufficient,
    }}


# --- document identity in the source header (the U08 attribution failure) -------------------
# Live failure this guards: "price target on Palantir?" returned NVDA's $240 with real citations
# and every claim grounded — because the chunks named no company and the synthesizer was shown only
# "Barclays, Sep 2025, p.6". The subject lived solely in the document name, which it never saw.
def _doc_hit(label_id: str, document: str) -> RetrievalHit:
    hit = _hit(label_id)
    hit.metadata["document"] = document
    return hit


def test_source_header_carries_the_document_name():
    rendered = _render_sources([_doc_hit("A", "20250925 - Barclays - NVDA - Revision.pdf")])
    assert "Barclays - NVDA - Revision" in rendered
    assert rendered.startswith("[1] (Firm, p.A — 20250925 - Barclays - NVDA - Revision)")


def test_doc_label_strips_extension_and_the_unreliable_page_count():
    # Filename page counts are known to be wrong (doc/decisions.md: "file says 18 pages, PDF is 8"),
    # so that tail is dropped rather than shown to the model as if it were true.
    assert _doc_label(_doc_hit("A", "20250708 - UBS - NVDA - Taiwan Export - 18 pages.pdf")) == (
        "20250708 - UBS - NVDA - Taiwan Export")


def test_source_header_unchanged_when_no_document_is_known():
    # Hits without document metadata (e.g. the analysis agent's own sources) must render as before.
    assert _render_sources([_hit("A")]).startswith("[1] (Firm, p.A)\n")


def test_synthesis_shows_the_document_and_the_relevance_rule_to_the_model():
    hits = [_doc_hit("A", "20250925 - Barclays - NVDA - Revision.pdf")]
    llm = FakeLLM(_synth(claims=[{"text": "Barclays targets $240", "sources": [1]}]))
    synthesize(llm, "What is the price target on Palantir (PLTR)?", hits)
    prompt = llm.prompts[0]
    assert "Barclays - NVDA - Revision" in prompt          # the subject is now visible
    assert "actually ABOUT the subject of the QUESTION" in prompt  # and it is told what to do


def test_synthesis_drops_hallucinated_labels_and_dedups_union():
    hits = [_hit("A"), _hit("B"), _hit("C")]
    llm = FakeLLM(_synth(claims=[
        {"text": "lead", "sources": [2, 9]},        # 9 hallucinated → drops to [B]
        {"text": "detail", "sources": [2, 3]},      # B again (dedup) + C
        {"text": "uncited", "sources": [9]},         # no valid source → whole claim dropped
    ]))
    out = synthesize(llm, "q", hits)
    assert not out.abstained
    assert [c["chunk_id"] for c in out.citations] == ["B", "C"]  # union, deduped, ordered
    assert len(out.structured["claims"]) == 2                    # uncited claim dropped


def test_synthesis_renders_lead_bullets_and_coverage_note():
    hits = [_hit("A"), _hit("B")]
    llm = FakeLLM(_synth(claims=[
        {"text": "NVDA momentum holds", "sources": [1]},
        {"text": "DC revenue rose", "sources": [2]}], limitations="Only Jun–Sep 2025."))
    text = synthesize(llm, "q", hits).text
    assert "**NVDA momentum holds** (Firm, p.A)" in text     # bold lead with its citation
    assert "- DC revenue rose (Firm, p.B)" in text           # inline citation string, not [n]
    assert "*Coverage note: Only Jun–Sep 2025.*" in text


def test_synthesis_bounded_answer_keeps_provenance():
    hits = [_hit("A"), _hit("B")]
    llm = FakeLLM(_synth(claims=[{"text": "A says X", "sources": [1]}], sufficient=False))
    out = synthesize(llm, "q", hits)
    assert out.abstained is True                            # flagged not-fully-answered
    assert [c["chunk_id"] for c in out.citations] == ["A"]  # ...but keeps the grounded citation


def test_synthesis_refuses_without_calling_model_when_no_hits():
    llm = FakeLLM()
    out = synthesize(llm, "q", [])
    assert out.abstained and out.text == REFUSAL_TEXT and llm.calls == []  # no wasted LLM call


def test_synthesis_refuses_when_no_claim_is_citable():
    hits = [_hit("A")]
    llm = FakeLLM(_synth(claims=[{"text": "Confident but cites nothing.", "sources": []}]))
    out = synthesize(llm, "q", hits)
    assert out.abstained and out.citations == []  # an uncitable "answer" is not trustworthy


def test_history_fact_absent_from_sources_is_dropped():
    # Grounding backstop for in-session memory: a fact present ONLY in the conversation history must
    # never reach the answer. The model states it uncited; the citation gate drops it. Proves memory
    # shapes the query, never supplies facts.
    history = [{"role": "assistant", "text": "UBS's price target on NVDA is $999."}]
    hits = [_hit("A")]
    llm = FakeLLM(_synth(claims=[{"text": "The price target is $999.", "sources": []}]))
    out = synthesize(llm, "what's that target again?", hits, history=history)
    assert out.abstained and "$999" not in out.text          # history-fact cannot slip through


def test_history_context_still_allows_a_cited_claim():
    # With history present, a properly-cited claim still survives (good path intact).
    history = [{"role": "user", "text": "How did NVDA datacenter revenue do?"}]
    hits = [_hit("A")]
    llm = FakeLLM(_synth(claims=[{"text": "Datacenter revenue rose sharply", "sources": [1]}]))
    out = synthesize(llm, "and how did it do?", hits, history=history)
    assert not out.abstained and out.citations and "$" not in out.text


# --------------------------------------------------------------------- router (offline LLM)
def _route(intent="factual", search_query="q", publisher="", doc_type="any", date_from="",
           date_to="", comparison_axis="none", entities=None, ticker="",
           market_kind="none") -> dict:
    return {"route_query": {
        "intent": intent, "search_query": search_query, "publisher": publisher,
        "doc_type": doc_type, "date_from": date_from, "date_to": date_to,
        "comparison_axis": comparison_axis, "entities": entities or [],
        "ticker": ticker, "market_kind": market_kind,
    }}


def test_router_market_data_intent():
    from apps.retrieval.router import route_query
    llm = FakeLLM(_route(intent="market_data", ticker="NVDA", market_kind="event_study"))
    plan = route_query(llm, "how did NVDA trade after reports?")
    assert plan.intent == "market_data"
    assert plan.ticker == "NVDA" and plan.market_kind == "event_study"


def test_router_market_defaults_ticker_and_kind():
    from apps.retrieval.router import route_query
    # Empty ticker + an off-vocab kind fall back to the primary ticker + "chart".
    llm = FakeLLM(_route(intent="market_data", ticker="", market_kind="bogus"))
    plan = route_query(llm, "show me the price")
    assert plan.intent == "market_data" and plan.ticker == "NVDA" and plan.market_kind == "chart"


def test_router_publisher_axis_comparison():
    from apps.retrieval.router import route_query
    llm = FakeLLM(_route(intent="comparative", search_query="nvda price target",
                         comparison_axis="publisher", entities=["UBS", "Barclays"]))
    plan = route_query(llm, "compare NVDA PT, UBS vs Barclays")
    assert plan.intent == "comparative" and plan.axis == "publisher"
    assert plan.entities == ["UBS", "Barclays"]
    assert plan.spec.publisher is None  # base spec never pins one firm on the publisher axis


def test_router_publisher_axis_clears_doc_type_for_issuer_comparison():
    # Cross-doc-type comparison (NVIDIA's OWN projection vs BofA vs JPMorgan): all three are
    # publishers, and doc_type MUST be cleared so the issuer's corporate docs aren't filtered out by
    # a sell_side guess (they'd become publisher=NVIDIA AND doc_type=sell_side → empty).
    from apps.retrieval.router import route_query
    llm = FakeLLM(_route(intent="comparative", search_query="nvidia projected revenue",
                         comparison_axis="publisher", entities=["NVIDIA", "BofA", "JPMorgan"],
                         doc_type="sell_side"))
    plan = route_query(llm, "compare NVIDIA's own revenue projection to BofA and JPMorgan")
    assert plan.intent == "comparative" and plan.axis == "publisher"
    assert plan.entities == ["NVIDIA", "BofA", "JPMorgan"]   # issuer kept as a compared party
    assert plan.spec.publisher is None and plan.spec.doc_type is None  # corporate side survives


def test_router_subject_axis_comparison():
    from apps.retrieval.router import route_query
    llm = FakeLLM(_route(intent="comparative", search_query="datacenter revenue",
                         comparison_axis="subject", entities=["NVDA", "AMD"]))
    plan = route_query(llm, "compare NVDA vs AMD datacenter revenue")
    assert plan.intent == "comparative" and plan.axis == "subject"
    assert plan.entities == ["NVDA", "AMD"]


def test_router_factual_keeps_single_publisher_filter():
    from apps.retrieval.router import route_query
    llm = FakeLLM(_route(search_query="nvda rating", publisher="UBS", doc_type="sell_side"))
    plan = route_query(llm, "what is UBS's rating on NVDA")
    assert plan.intent == "factual" and plan.spec.publisher == "UBS"


def test_router_comparison_of_unknown_firms_falls_back_to_factual():
    from apps.retrieval.router import route_query
    # Only one entity resolves to a known firm → can't hard-isolate a comparison → factual.
    llm = FakeLLM(_route(intent="comparative", comparison_axis="publisher",
                         entities=["UBS", "Some Boutique LLC"]))
    plan = route_query(llm, "compare UBS vs Some Boutique")
    assert plan.intent == "factual"


def test_router_degrades_to_factual_on_failure():
    from apps.retrieval.router import route_query
    plan = route_query(FakeLLM(raises=True), "anything")
    assert plan.intent == "factual" and plan.spec.search_query == "anything"
    assert not plan.spec.has_filter()


# --------------------------------------------------------------- system route (offline LLM)
def test_router_system_intent():
    # A meta question the model tags `system` becomes a system plan (no entities/ticker/chart).
    from apps.retrieval.router import route_query
    llm = FakeLLM(_route(intent="system", search_query="what can you do?"))
    plan = route_query(llm, "what can you do?")
    assert plan.intent == "system" and plan.entities == [] and plan.ticker is None


def test_router_system_downgrades_to_factual_when_content_filter_present():
    # A doc-content question mis-tagged `system` but for which the model ALSO extracted a content
    # filter (doc_type/publisher) is a CORPUS question — the guard routes it factual, not the guide
    # (regression: "financials in the NVIDIA issuer doc" was stolen with doc_type=corporate).
    from apps.retrieval.router import route_query
    llm = FakeLLM(_route(intent="system", search_query="nvidia financials", doc_type="corporate"))
    plan = route_query(llm, "what financial info is in the nvidia issuer document")
    assert plan.intent == "factual" and plan.spec.doc_type == "corporate"


def test_router_does_not_route_research_to_system():
    # A content question tagged `factual` must NOT be captured by the system route (anti-steal).
    from apps.retrieval.router import route_query
    llm = FakeLLM(_route(intent="factual", search_query="ubs nvda rating", publisher="UBS"))
    plan = route_query(llm, "what is UBS's rating on NVDA")
    assert plan.intent == "factual" and plan.spec.publisher == "UBS"


def test_answer_system_returns_guide_grounded_text_no_citations():
    from apps.retrieval.system import answer_system
    from apps.retrieval.system_guide import SYSTEM_GUIDE
    llm = FakeLLM()
    result = answer_system(llm, "do you remember our earlier chat?")
    assert result.text == "fake answer" and not result.abstained and result.ok
    assert result.citations == []                       # never through the corpus citation gate
    assert llm.answer_calls[0][1] == SYSTEM_GUIDE        # grounded in the guide, as its context


def test_answer_system_falls_back_on_llm_error():
    from apps.retrieval.system import _FALLBACK, answer_system
    result = answer_system(FakeLLM(answer_raises=True), "what can you do?")
    assert result.text == _FALLBACK and not result.abstained and result.ok is False


# ----------------------------------------------------- in-session memory: condense (offline LLM)
_HISTORY = [
    {"role": "user", "text": "What is UBS's price target on NVDA?"},
    {"role": "assistant", "text": "UBS rates NVDA Buy with a price target of $175 (Jul 2025)."},
]


def _condensed(standalone="Barclays price target on NVDA", is_follow_up=True, new_topic=False):
    return {"condense_query": {
        "standalone_query": standalone, "is_follow_up": is_follow_up, "new_topic": new_topic,
    }}


def test_condense_rewrites_follow_up_into_standalone_query():
    from apps.retrieval.condense import condense_query
    result = condense_query(FakeLLM(_condensed()), "and Barclays?", _HISTORY)
    assert result.ran and result.standalone_query == "Barclays price target on NVDA"
    assert result.new_topic is False


def test_condense_no_history_makes_no_llm_call():
    from apps.retrieval.condense import condense_query
    llm = FakeLLM()
    result = condense_query(llm, "what can you do?", [])
    assert result.standalone_query == "what can you do?" and not result.ran
    assert llm.calls == []                                    # first turn pays nothing


def test_condense_new_topic_returns_message_unchanged():
    from apps.retrieval.condense import condense_query
    llm = FakeLLM(_condensed(standalone="show me AMD datacenter revenue", is_follow_up=False,
                             new_topic=True))
    result = condense_query(llm, "show me AMD datacenter revenue", _HISTORY)
    assert result.new_topic is True  # topic switch flagged, no contamination
    assert result.standalone_query == "show me AMD datacenter revenue"


def test_condense_degrades_to_raw_query_on_failure():
    from apps.retrieval.condense import condense_query
    result = condense_query(FakeLLM(raises=True), "and Barclays?", _HISTORY)
    assert result.standalone_query == "and Barclays?" and not result.ran


# ============================================================================= Postgres wiring
def _doc(publisher="UBS", doc_type="sell_side", pub_date=date(2025, 7, 1)):
    from apps.ingestion.models import Document
    return Document.objects.create(
        source_path="x.pdf", sha256=uuid.uuid4().hex, publisher=publisher,
        doc_type=doc_type, publication_date=pub_date, ingest_status="done",
    )


def _chunk(doc, content, *, page=1, modality="text", summary="", headings=None):
    from apps.ingestion.models import Chunk
    return Chunk.objects.create(
        document=doc, content=content, page=page, modality=modality, summary=summary,
        section_headings=headings or [], embedding=STUB.embed_texts([summary or content])[0],
    )


@pytest.fixture(autouse=True)
def _clear_bm25_cache():
    # The BM25 index is process-cached; each transactional test gets a fresh corpus, so drop it.
    refresh_bm25()
    yield
    refresh_bm25()


@pytest.mark.django_db
def test_dense_ranks_exact_text_match_first():
    from apps.retrieval.filters import allowed_chunks
    doc = _doc()
    target = _chunk(doc, "Blackwell ramp accelerates into Q4")
    _chunk(doc, "unrelated macro commentary on rates")
    _chunk(doc, "supply chain notes for the datacenter segment")
    qvec = STUB.embed_texts(["Blackwell ramp accelerates into Q4"], input_type="query")[0]
    ranked = dense_search(qvec, allowed_chunks(QuerySpec(search_query="q")), pool=10)
    assert ranked[0][0] == str(target.id) and ranked[0][1] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.django_db
def test_bm25_surfaces_exact_token_and_refresh_sees_new_rows():
    doc = _doc()
    # A handful of filler chunks so IDF is meaningful (a term in 1-of-N with N tiny gives ~0 IDF).
    for i in range(6):
        _chunk(doc, f"generic commentary number {i} on margins and guidance", page=i + 1)
    hits = bm25_search("Blackwell", allowed=None, pool=10)
    assert hits == []  # token absent from the corpus so far

    hot = _chunk(doc, "Blackwell GB300 shipments ramping.", page=99)
    refresh_bm25()  # without this the cached index would miss the new row
    hits = bm25_search("Blackwell", allowed=None, pool=10)
    assert hits and hits[0][0] == str(hot.id)


@pytest.mark.django_db
def test_bm25_on_empty_corpus_returns_empty_not_crash():
    # BM25Okapi([]) divides by zero; a fresh DB (before ingestion) must degrade to no hits.
    assert bm25_search("anything", allowed=None, pool=10) == []


@pytest.mark.django_db
def test_bm25_index_text_is_the_union_of_headings_summary_content():
    doc = _doc()
    ch = _chunk(doc, "raw serialized 175.00", summary="price target table", headings=["NVDA"])
    text = bm25_text(ch)
    assert "NVDA" in text and "price target table" in text and "175.00" in text


@pytest.mark.django_db
def test_hard_filter_unknown_bucket_rule():
    from apps.retrieval.filters import allowed_chunks
    ubs = _chunk(_doc(publisher="UBS", doc_type="sell_side"), "u")
    _chunk(_doc(publisher="", doc_type="unknown"), "blank-publisher unattributed")
    _chunk(_doc(publisher="Tiny Boutique", doc_type="sell_side"), "unrecognized firm")
    _chunk(_doc(publisher="NVIDIA", doc_type="corporate", pub_date=None), "corp deck, no date")

    all_ids = set(allowed_chunks(QuerySpec(search_query="q")).values_list("id", flat=True))
    assert len(all_ids) == 4  # no filter → everything is searchable, unknown included

    ubs_only = set(allowed_chunks(
        QuerySpec(search_query="q", publisher="UBS")).values_list("id", flat=True))
    assert ubs_only == {ubs.id}  # excludes "", unrecognized, and NVIDIA

    sell = allowed_chunks(QuerySpec(search_query="q", doc_type="sell_side")).count()
    assert sell == 2  # excludes doc_type=unknown and corporate

    dated = allowed_chunks(
        QuerySpec(search_query="q", date_from=date(2025, 1, 1))).count()
    assert dated == 3  # the null-date corporate deck drops out of a date-constrained query


@pytest.mark.django_db
def test_search_relaxes_a_date_filter_that_empties_the_corpus(settings):
    # The router sometimes mis-parses a date (hallucinated year, metric horizon) into a hard filter
    # that matches no document → a wrong refusal. The backstop must relax the date and still search.
    settings.RETRIEVAL_RERANKER = False
    doc = _doc(pub_date=date(2025, 7, 1))
    _chunk(doc, "NVDA datacenter revenue rose this quarter")
    refresh_bm25()
    diag: dict = {}
    hits = search_semantic(
        "datacenter revenue",
        QuerySpec(search_query="q", date_from=date(2026, 1, 1)),  # no 2026 docs exist
        embedder=STUB, diag=diag,
    )
    assert hits and diag.get("date_relaxed") is True  # relaxed, not an empty result


@pytest.mark.django_db
def test_search_keeps_a_date_filter_that_has_matches(settings):
    # Contrast: a date filter that DOES match must stay hard (not relaxed).
    settings.RETRIEVAL_RERANKER = False
    _chunk(_doc(pub_date=date(2025, 7, 1)), "NVDA revenue note")
    refresh_bm25()
    diag: dict = {}
    search_semantic("revenue", QuerySpec(search_query="q", date_from=date(2025, 1, 1)),
                    embedder=STUB, diag=diag)
    assert "date_relaxed" not in diag  # the filter matched, so it stayed


@pytest.mark.django_db
def test_search_semantic_reranks_pool_and_cuts_to_final_k(settings):
    settings.RETRIEVAL_RERANKER = True
    doc = _doc()
    for i in range(5):
        _chunk(doc, f"chunk number {i} about datacenter revenue", page=i + 1)
    refresh_bm25()
    diag: dict = {}
    fake = FakeReranker()  # reverses the pool
    hits = search_semantic("datacenter revenue", QuerySpec(search_query="q"),
                           final_k=2, embedder=STUB, reranker=fake, diag=diag, rerank=True)
    assert len(hits) == 2               # cut to final_k
    assert fake.seen_docs == 5          # the reranker saw the whole fused pool (<RERANK_POOL)
    assert diag["reranked"] and diag["rerank_n"] == 2


@pytest.mark.django_db
def test_answer_query_writes_trace_and_returns_cited_answer(monkeypatch, settings):
    from apps.observability.models import QueryTrace
    from apps.retrieval import orchestrator, tools

    settings.EMBEDDING_PROVIDER = "stub"
    settings.RERANK_PROVIDER = "stub"
    settings.RETRIEVAL_RERANKER = True
    monkeypatch.setattr(tools, "get_embedding_provider", lambda: STUB)
    doc = _doc()
    _chunk(doc, "NVDA datacenter revenue rose sharply this quarter.")
    refresh_bm25()

    llm = FakeLLM({
        "route_query": {"intent": "factual", "search_query": "nvda datacenter revenue",
                        "publisher": "", "doc_type": "any", "date_from": "", "date_to": "",
                        "comparison_axis": "none", "entities": []},
        "answer_from_sources": {
            "claims": [{"text": "DC revenue rose sharply", "sources": [1]}],
            "limitations": "", "sufficient_context": True},
    })
    monkeypatch.setattr(orchestrator, "get_llm_provider", lambda: llm)

    ans = orchestrator.answer_query("How did NVDA datacenter revenue do?")
    assert ans.route == "fast_path" and not ans.abstained
    assert ans.citations and ans.citations[0]["citation"]
    assert ans.structured and ans.structured["claims"]  # structured object surfaced

    trace = QueryTrace.objects.get(id=ans.trace_id)
    assert trace.n_steps == 5 and trace.tool_calls.count() == 5  # router+dense+bm25+rerank+synth
    tools_used = {tc.tool for tc in trace.tool_calls.all()}
    assert tools_used == {"router", "dense", "bm25", "rerank", "synthesize"}
    assert trace.input_tokens > 0  # usage summed from the fake provider


@pytest.mark.django_db
def test_answer_query_abstains_gracefully_on_synthesis_refusal(monkeypatch, settings):
    from apps.retrieval import orchestrator, tools

    settings.EMBEDDING_PROVIDER = "stub"
    settings.RERANK_PROVIDER = "stub"
    monkeypatch.setattr(tools, "get_embedding_provider", lambda: STUB)
    _chunk(_doc(), "some content")
    refresh_bm25()

    llm = FakeLLM({
        "route_query": {"intent": "factual", "search_query": "x", "publisher": "",
                        "doc_type": "any", "date_from": "", "date_to": "",
                        "comparison_axis": "none", "entities": []},
        "answer_from_sources": {
            "claims": [], "limitations": "", "sufficient_context": False},
    })
    monkeypatch.setattr(orchestrator, "get_llm_provider", lambda: llm)

    ans = orchestrator.answer_query("an unanswerable question")
    assert ans.abstained is True and ans.citations == [] and ans.text == REFUSAL_TEXT


@pytest.mark.django_db
def test_retrieve_comparative_guarantees_each_entity_is_represented():
    # UBS-only + Barclays-only chunks. A single fused top-k could return all of one side; the
    # per-entity fan-out must surface BOTH — the whole point of the comparative path.
    from apps.retrieval.compare import retrieve_comparative
    from apps.retrieval.router import QueryPlan

    ubs, barc = _doc(publisher="UBS"), _doc(publisher="Barclays")
    for i in range(6):
        _chunk(ubs, f"UBS note on nvda price target {i}", page=i + 1)
        _chunk(barc, f"Barclays note on nvda price target {i}", page=i + 1)
    refresh_bm25()

    plan = QueryPlan(intent="comparative", spec=QuerySpec(search_query="nvda price target"),
                     axis="publisher", entities=["UBS", "Barclays"])
    sub_diags: list = []
    hits = retrieve_comparative(plan, embedder=STUB, reranker=FakeReranker(), sub_diags=sub_diags)

    assert {h.metadata["compare_entity"] for h in hits} == {"UBS", "Barclays"}  # both sides present
    assert len({h.chunk_id for h in hits}) == len(hits)  # deduped
    assert len(sub_diags) == 2 and all(sd["n"] > 0 for sd in sub_diags)


@pytest.mark.django_db
def test_answer_query_comparative_path_traces_per_entity(monkeypatch, settings):
    from apps.observability.models import QueryTrace
    from apps.retrieval import orchestrator, tools

    settings.EMBEDDING_PROVIDER = "stub"
    settings.RERANK_PROVIDER = "stub"
    monkeypatch.setattr(tools, "get_embedding_provider", lambda: STUB)
    ubs, barc = _doc(publisher="UBS"), _doc(publisher="Barclays")
    for i in range(5):
        _chunk(ubs, f"UBS nvda price target note {i}", page=i + 1)
        _chunk(barc, f"Barclays nvda price target note {i}", page=i + 1)
    refresh_bm25()

    llm = FakeLLM({
        "route_query": {"intent": "comparative", "search_query": "nvda price target",
                        "publisher": "", "doc_type": "any", "date_from": "", "date_to": "",
                        "comparison_axis": "publisher", "entities": ["UBS", "Barclays"]},
        "answer_from_sources": {
            "claims": [{"text": "UBS $175 vs Barclays $240", "sources": [1]}],
            "limitations": "", "sufficient_context": True},
    })
    monkeypatch.setattr(orchestrator, "get_llm_provider", lambda: llm)

    ans = orchestrator.answer_query("Compare NVDA price target, UBS vs Barclays")
    assert ans.route == "comparative" and not ans.abstained

    trace = QueryTrace.objects.get(id=ans.trace_id)
    tools_used = {tc.tool for tc in trace.tool_calls.all()}
    assert {"router", "retrieve:UBS", "retrieve:Barclays", "synthesize"} <= tools_used


@pytest.mark.django_db
def test_answer_query_market_path_returns_chart_and_traces(monkeypatch):
    from apps.marketdata.models import Price
    from apps.observability.models import QueryTrace
    from apps.retrieval import orchestrator

    doc = _doc(publisher="UBS", pub_date=date(2025, 1, 2))  # a report → a marker on NVDA
    for i, d in enumerate([date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6)]):
        Price.objects.create(ticker="NVDA", date=d, close=100 + i, adj_close=100 + i, volume=0)
        Price.objects.create(ticker="^IXIC", date=d, close=100, adj_close=100, volume=0)

    llm = FakeLLM(_route(intent="market_data", ticker="NVDA", market_kind="chart"))
    monkeypatch.setattr(orchestrator, "get_llm_provider", lambda: llm)

    ans = orchestrator.answer_query("show me NVDA's price chart")
    assert ans.route == "market" and not ans.abstained
    assert ans.chart_svg and ans.chart_svg.startswith("<svg")
    assert ans.market_source == "Yahoo Finance" and ans.citations == []  # prices aren't corpus

    trace = QueryTrace.objects.get(id=ans.trace_id)
    assert {"router", "market_data"} <= {tc.tool for tc in trace.tool_calls.all()}
    assert doc.publisher == "UBS"  # (the seeded report exists; markers derive from its date)


@pytest.mark.django_db
def test_answer_query_system_path_traces_and_skips_synthesis(monkeypatch):
    # A meta question routes to the guide handler: no retrieval, no synthesize, no citation gate.
    from apps.observability.models import QueryTrace
    from apps.retrieval import orchestrator

    llm = FakeLLM(_route(intent="system", search_query="do you store my data?"))
    monkeypatch.setattr(orchestrator, "get_llm_provider", lambda: llm)

    ans = orchestrator.answer_query("do you store my data?")
    assert ans.route == "system" and not ans.abstained
    assert ans.text == "fake answer"                    # the handler's own text, not a refusal
    assert ans.citations == [] and ans.chart_svg is None and ans.structured is None

    trace = QueryTrace.objects.get(id=ans.trace_id)
    assert trace.n_steps == 2                            # router + system_guide only
    assert {tc.tool for tc in trace.tool_calls.all()} == {"router", "system_guide"}


@pytest.mark.django_db
def test_answer_query_condenses_follow_up_and_traces(monkeypatch, settings):
    # A follow-up ("and Barclays?") is condensed to a standalone query that drives retrieval; the
    # condense step is traced, and the RAW user text is what the trace records.
    from apps.observability.models import QueryTrace
    from apps.retrieval import orchestrator, tools

    settings.EMBEDDING_PROVIDER = "stub"
    monkeypatch.setattr(tools, "get_embedding_provider", lambda: STUB)
    _chunk(_doc(publisher="Barclays"), "Barclays sets its NVDA price target at $240.")
    refresh_bm25()

    llm = FakeLLM({
        **_condensed(standalone="Barclays price target on NVDA"),
        **_route(intent="factual", search_query="barclays nvda price target", publisher="Barclays"),
        "answer_from_sources": {"claims": [{"text": "Barclays PT is $240", "sources": [1]}],
                                "limitations": "", "sufficient_context": True},
    })
    monkeypatch.setattr(orchestrator, "get_llm_provider", lambda: llm)

    ans = orchestrator.answer_query("and Barclays?", history=_HISTORY)
    trace = QueryTrace.objects.get(id=ans.trace_id)
    assert "condense" in {tc.tool for tc in trace.tool_calls.all()}   # memory step traced
    assert "condense_query" in llm.calls                              # condense actually ran
    assert trace.query == "and Barclays?"  # raw query recorded, not the rewrite


@pytest.mark.django_db
def test_answer_query_no_history_skips_condense(monkeypatch, settings):
    # Regression guard: a single-shot query (no history) records NO condense step and makes no
    # condense LLM call — existing single-shot behaviour is unchanged.
    from apps.observability.models import QueryTrace
    from apps.retrieval import orchestrator, tools

    settings.EMBEDDING_PROVIDER = "stub"
    monkeypatch.setattr(tools, "get_embedding_provider", lambda: STUB)
    _chunk(_doc(), "NVDA datacenter revenue rose sharply.")
    refresh_bm25()

    llm = FakeLLM({
        **_route(search_query="nvda datacenter revenue"),
        "answer_from_sources": {"claims": [{"text": "DC rev rose", "sources": [1]}],
                                "limitations": "", "sufficient_context": True},
    })
    monkeypatch.setattr(orchestrator, "get_llm_provider", lambda: llm)

    ans = orchestrator.answer_query("How did NVDA datacenter revenue do?")
    trace = QueryTrace.objects.get(id=ans.trace_id)
    assert "condense" not in {tc.tool for tc in trace.tool_calls.all()}
    assert "condense_query" not in llm.calls


@pytest.mark.django_db
def test_synthesis_history_kill_switch_off(monkeypatch, settings):
    # CONVERSATION_MEMORY_SYNTHESIS=False → the synthesizer gets history=None (condense still runs
    # for retrieval; history just never reaches synthesis).
    from apps.retrieval import orchestrator, tools

    settings.EMBEDDING_PROVIDER = "stub"
    settings.CONVERSATION_MEMORY_SYNTHESIS = False
    monkeypatch.setattr(tools, "get_embedding_provider", lambda: STUB)
    _chunk(_doc(), "NVDA content.")
    refresh_bm25()

    seen: dict = {}
    real_synth = orchestrator.synthesize

    def spy(provider, query, hits, history=None):
        seen["history"] = history
        return real_synth(provider, query, hits, history=history)

    monkeypatch.setattr(orchestrator, "synthesize", spy)

    llm = FakeLLM({
        **_condensed(standalone="nvda"),
        **_route(search_query="nvda"),
        "answer_from_sources": {"claims": [{"text": "x", "sources": [1]}],
                                "limitations": "", "sufficient_context": True},
    })
    monkeypatch.setattr(orchestrator, "get_llm_provider", lambda: llm)

    orchestrator.answer_query("tell me more", history=_HISTORY)
    assert seen["history"] is None  # kill-switch → no history to synth


# ---------------------------------------- comparative sub-query construction (the U01 benchmark)
# Live failure this guards: "compare NVDA price target, UBS vs Barclays" intermittently answered
# "the sources do not contain a UBS price target". The publisher-axis sub-query is already
# hard-filtered to UBS, but the router left "UBS" in the search text, which ranked the UBS
# disclaimer/source-attribution boilerplate above the one chunk holding $175.
def _cmp_plan(axis: str, entities: list[str], search_query: str):
    from apps.retrieval.router import QueryPlan
    return QueryPlan(intent="comparative", spec=QuerySpec(search_query=search_query),
                     axis=axis, entities=entities)


def test_publisher_axis_subquery_drops_the_firm_names():
    from apps.retrieval.compare import _subspec

    plan = _cmp_plan("publisher", ["UBS", "Barclays"], "NVDA price target change UBS Barclays")
    spec = _subspec(plan, "UBS")
    assert spec.publisher == "UBS"                      # isolation via the HARD filter...
    assert spec.search_query == "NVDA price target change"   # ...not via the query text
    assert "UBS" not in spec.search_query and "Barclays" not in spec.search_query


def test_publisher_axis_strip_is_case_insensitive_and_keeps_multiword_firms():
    from apps.retrieval.compare import _subspec

    plan = _cmp_plan("publisher", ["Morgan Stanley", "BNP Paribas"],
                     "morgan stanley vs BNP Paribas on datacenter revenue")
    assert _subspec(plan, "Morgan Stanley").search_query == "vs on datacenter revenue"


def test_publisher_axis_keeps_the_query_when_stripping_would_empty_it():
    from apps.retrieval.compare import _subspec

    # Nothing left to search on → keep the original rather than send an empty query.
    plan = _cmp_plan("publisher", ["UBS", "Barclays"], "UBS Barclays")
    assert _subspec(plan, "UBS").search_query == "UBS Barclays"


def test_subject_axis_still_prepends_the_entity():
    from apps.retrieval.compare import _subspec

    # The subject is content-match, not a filter (doc/decisions.md) — it MUST stay in the text.
    plan = _cmp_plan("subject", ["NVDA", "AMD"], "datacenter revenue")
    spec = _subspec(plan, "AMD")
    assert spec.search_query == "AMD datacenter revenue" and spec.publisher is None
