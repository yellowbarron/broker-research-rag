# Design decisions & trade-offs

**Purpose.** One place that answers the case study's documentation ask — *"design choices and
trade-offs, what you tried, what worked or didn't, what you deliberately left out, failures"* and
*"choices, assumptions, and potential improvements."* Each decision below is recorded as
**Choice → Why → Alternatives → Trade-off/Assumption → Status**, with a pointer to where the full
reasoning lives.

**How to read the doc set.** This file is the distilled design record — start here for the *why*.
[evaluation.md](evaluation.md) holds the measured results and what they do not establish;
[ingestion.md](ingestion.md) is the ingestion-specific deep dive; [scaling.md](scaling.md) covers
storage at scale; [agents.md](agents.md) documents the grounded Analysis agent. The **D-numbers**
below (D1–D25) are entries from the dated build log kept during development.

---

## 0. Guiding principles (the lens for every choice)

The audience is **risk-first quant PMs**. These override cleverness, and every decision below traces
back to one of them:

1. **Trustworthiness > cleverness.** A hallucinated number is *disqualifying*. Every claim carries a
   verifiable page citation; citation fidelity is enforced **in code (validators + tests), not just
   prompts.** Prefer *"not found in the corpus"* over a fluent guess.
2. **Metadata vs. fact — the governing risk distinction.** *Metadata* is a cheap descriptive
   attribute of the **source** (used to filter/rank/cite); a *fact* is a claim **extracted from
   content**. A wrong tag only degrades ranking; a wrong fact **lies to a PM**. Different risk
   classes need different machinery — this is the intellectual core of the whole design.
3. **Production-minded:** pinned deps, reproducible, deterministic where possible; *small-that-works
   > large-that-demos.*
4. **Explainable to a non-ML PM;** **evaluation discipline** (golden set, faithfulness, out-of-sample
   awareness); **honest limitations** — overclaiming is the fastest way to fail with this team.

---

## 1. Framework & architecture

- **Django + Django admin** — brief hard-requires it (FastAPI excluded). Batteries-included: ORM is
  the metadata store, admin is a free inspection UI for chunks/citations, migrations give
  reproducibility. *Status:* locked.
- **Two decoupled systems — write path (ingestion) vs read path (retrieval).** Ingestion is a batch
  job that may run for hours; retrieval must answer in seconds. This split is *what makes it scalable
  to thousands of documents* (the brief's bar). *Status:* foundational (D1).
- **Celery + Redis for async ingestion.** *Alternatives:* RQ / Django-Q (lighter, fewer features);
  synchronous (simplest, doesn't scale). *Trade-off accepted:* one more moving part, mitigated by
  documented run steps. *Status:* kept. Redis host-port defaults to **6380** to avoid clashing with a
  local Redis (D9).
- **Docker for the full stack** (added this cycle) — gunicorn web + celery worker + Postgres + Redis,
  one command; Docling runs in **eager mode** (`TORCHDYNAMO_DISABLE=1`) so no C++ toolchain is needed
  in the image. *Status:* shipped. See the README for the run + deploy story.

---

## 2. PDF parsing / multimodal (System 1)

- **Docling (IBM, MIT)** — converts each PDF into a structured document with reading order, headings,
  tables as cell grids, figures with bounding boxes, and **per-page provenance**. Uses Docling's
  TableFormer + layout models.
  - *Alternatives:* **PyMuPDF** (fast text/image extraction but *not* document understanding —
    evaluated, **not used**: it is not a dependency and appears nowhere in the code);
    **unstructured.io** (variable table quality, steers to a
    paid API); **MinerU** (excellent but heavier/GPU, AGPL — named the top A/B if Docling underperforms);
    **Marker** (GPU, restrictive license); **cloud parsers** (LlamaParse/Textract/Azure/Google/Reducto —
    rejected on **data governance**: proprietary research would leave our infra + per-page cost).
  - *Why:* native `{page, bbox}` provenance, runs **locally** (licensed research never leaves the box,
    no per-page fees at scale), MIT, actively maintained.
  - *Trade-off accepted:* heavy install (pulls PyTorch ~1–2 GB), slower CPU parse — isolated in its own
    `uv` dependency group; GPU addable later. *Revisit when:* eval shows extraction quality is
    insufficient on these decks → A/B MinerU or a cloud parser.
  - *Evidence:* a 39-page stress deck parsed warm in ~60 s (~1.5 s/page), 23 tables + 42 figures.
    *Status:* locked (ingestion.md §1).
- **`pypdfium2`** rasterizes the on-demand "get doc" page renders at serve time and reads the PDF
  `CreationDate` used as the publication-date fallback; **figure crops come from Docling's own picture
  images** at parse time (`pipeline/chunk.py`), not from a second rasteriser. *Status:* shipped (D22).

---

## 3. Chunking

- **Two-stage: structure sets boundaries, semantics decides the cut inside them.** Stage 1 =
  Docling **HybridChunker** (structural, ~512-token target, tables/figures kept **whole**, configured
  *not* to hard-split long text on tokens). Stage 2 = split only *oversized text units* at
  embedding-similarity valleys. Stage 3 = `contextualize()` prepends the heading breadcrumb before
  embedding.
- **We own the heading-merge (`merge_peers=False`).** HybridChunker's same-heading merge
  **over-groups** — in testing it *"packed 4 tables into one chunk."* So tables stay individual and
  whole; consecutive same-heading text is merged by us, then semantically split.
- *Why this order:* if the chunker token-splits a long section first, the arbitrary cut is already
  baked in; letting semantics own the split lands cuts on topic shifts.
- *As-built note:* the Stage-2 similarity split uses a **local MiniLM** sentence embedder (cheap),
  though Voyage remains the default knob. *Status:* kept.

---

## 4. Multimodal representation (tables & charts as chunks)

- **Every modality becomes a text chunk in one embedding space**, and the **original crop is always
  kept as an `Asset` and shown as the citation.** The generated text is a *retrieval proxy for
  findability, never the fact itself* — *"a caption is never consumed as the answer; the image/table
  is."* This is what makes it safe (it does **not** reintroduce the cut fact-layer risk).
  - **Tables:** embed a short **LLM summary** (recall) but keep the **raw Docling serialization as the
    chunk content** (exact values + display). *"Summary for recall, raw for truth."*
  - **Charts/figures:** a **Claude vision caption** grounded in global context (the page-1 scan
    description) + local context (heading + adjacent text). Logos / tiny decorative images are
    **filtered, not captioned** (cost + noise).
- *Chosen over* `voyage-multimodal-3` image embedding — keeps one embedding space and yields text the
  synthesizer can also use to *explain* a chart in prose. *Assumption/cost:* one LLM call per
  table/chart — filter aggressively on dense decks. *Status:* built (D14; reverses an earlier
  chart-understanding cut).

---

## 5. Metadata model — five fields

None are extracted claims. Four describe the **document** (denormalized onto every chunk for
single-index filtering), two describe the **chunk**:

| Field | Level | Source | Role |
|---|---|---|---|
| `publisher` | doc | page-1 LLM (filename = untrusted hint) | firm that produced it — a bank **or** a corporation (one field spans both) |
| `doc_type` | doc | page-1 LLM | `sell_side` · `corporate` · `unknown` |
| `publication_date` | doc | page-1 LLM + PDF `CreationDate` fallback | cover/as-of date |
| `page_no` | chunk | Docling provenance | **the citation anchor — deterministic, so citations are real by construction** |
| `section_headings` | chunk | Docling hierarchy | breadcrumb, prepended before embedding |

- **The `unknown` bucket:** misclassification must never make a chunk invisible. An `unknown` doc is
  *excluded when a query filters on that attribute* but *fully present in unfiltered search.*
  `unknown` means "not attributed," never "deleted."
- **Subject ticker (NVDA) is deliberately NOT a field** — under pure-vector retrieval the subject is
  found by content match. *Assumption:* the corpus is NVDA-heavy, so this is acceptable; multi-name
  sector reports are handled by content match, not attribution.
- **Retired the term "issuer"** — it overloaded *who published* with *what kind*. Renamed to
  `publisher` (D10).
- **Page-1 classification:** a cheap **Haiku pass over page-1 text only** (covers are mostly logos),
  forced structured output, prefers `unknown`/`""` over a guess. Code (not the model) does publisher
  canonicalization (`J.P. Morgan`→`JPMorgan`), a full-text publisher fallback (D15, recovered 3
  previously-`unknown` NVIDIA docs), and a PDF-date fallback. Every scan is audited to one JSON/doc
  (see the metadata model in [ingestion.md](ingestion.md)).

---

## 6. Embeddings

- **Voyage `voyage-3-large` (text), 1024-dim.** *Alternatives:* OpenAI `text-embedding-3` (text-only,
  single-vendor simplicity), Cohere `embed-v4` (viable), local BGE/E5 (free/private but weaker,
  self-hosted). *Why Voyage:* strong retrieval quality **and** a multimodal ceiling (image-in-same-
  space) at zero early cost — *"choosing Voyage costs nothing early and raises the ceiling later."*
  *Trade-off:* a second vendor/key vs. all-OpenAI simplicity. *Status:* in use.
- **`voyage-multimodal-3` image embedding — cut** to a fidelity upgrade; charts enter RAG via the
  vision-caption→text-embed path instead (keeps one index) (D14).
- *Gotcha:* Voyage's free tier without a payment method is 3 RPM / 10K TPM — too low for batch;
  add a payment method (still free under 200M tokens).

---

## 7. Storage / database

- **Postgres + pgvector — a single store** for chunk vectors (`vector` column, **HNSW** index:
  `m=16, ef_construction=64`, cosine) *and* relational metadata. Semantic search is nearest-neighbour
  on `Chunk.embedding`; the metadata filter is a `WHERE` on the same rows. One thing to run and back
  up; Django-ORM native (`VectorField` + `HnswIndex`).
  - *Alternatives:* **Qdrant** (purpose-built, great filtering, native multi-vector — but a separate
    service; named the **top escape-hatch**); Weaviate/Milvus (heavier, split store); Pinecone
    (SaaS cost + data leaves our infra); Elasticsearch (JVM ops burden).
  - *Trade-off:* less specialized at extreme scale; HNSW params tuned by hand. *Revisit when:* >~10M
    vectors or latency degrades → move the vector channel to Qdrant with Postgres as system of record.
  - *Status:* locked (D2, ingestion.md §2). **Scaling to 100k+ files is documented separately in
    [scaling.md](scaling.md).**
- Page images / crops use a Django `ImageField` on local `media/` for the demo → S3/MinIO via
  `django-storages` in production.

---

## 8. Retrieval (System 2)

Pipeline: `query → analyze → HARD metadata filter (per channel) → [BM25 ‖ dense] → RRF fuse →
[rerank?] → top-k → synth`.

- **Keyword channel — `rank_bm25` (true Okapi BM25), in-memory.** *Alternative rejected:* Postgres
  full-text (`ts_rank`) — *"not real BM25."* *Assumption:* corpus fits in memory (1,407 chunks ≈ a
  few MB). *Revisit when:* the corpus outgrows memory → OpenSearch/ES (see scaling.md). *Known gap:*
  the index is per-process and isn't refreshed after ingestion — a freshly ingested doc misses the
  keyword channel until restart.
- **Dense channel — Voyage → pgvector NN**, applied *with* the hard metadata filter.
- **Fusion — Reciprocal Rank Fusion (RRF), k=60.** Parameter-light; no score normalization needed
  across the two incomparable score scales.
- **Metadata filter is HARD and PRE-fusion.** When a query names publisher/doc_type/date, it's a hard
  constraint on *both* retrievers' candidates *before* RRF — not a soft boost. *Why:* for a fund's
  accuracy bar, a false positive is worse than a miss; the three filterable fields live on the cover
  page (high-precision) and every scan is auditable, so recall risk is *bounded and visible, not
  silent.* *Corrected during design:* filtering must be pre-fusion — fusing first then filtering can
  leave fewer than top-k survivors.
- **Comparative sub-queries strip the compared firms' names (D25).** On the publisher axis the
  sub-query is *already* hard-filtered to one firm, so its name in the search text carries no
  information — and actively hurts: the chunks densest in "UBS" are the disclaimer and
  source-attribution boilerplate, which crowd out the page-1 table holding the price target. The
  benchmark's gold chunk went from **outside the top 5** to **rank 1–2**; live, the benchmark went
  from 2/3 to **4/4**. The subject axis deliberately does the opposite (there the entity IS the
  content match). `compare.py::_strip_entities`.
- **The synthesizer is shown each source's DOCUMENT, not just publisher/date/page (D25).** A chunk
  often states a figure without naming the company ("Our price target of $240 is based upon 35x our
  CY26E non-GAAP EPS"); the subject lives only in the document. Without it the model attributes
  evidence to whatever the question asked — live, NVDA's $240 came back as *Palantir's*, with every
  citation genuine and the judge correctly grading it `faithful=yes`. **Faithfulness is a provenance
  property, not a relevance one**, and the citation gate cannot catch this class. `synthesize.py`.
- **Reranker — Voyage `rerank-2-lite`, behind a flag, OFF (D24, re-derived D25).** Built, measured, ships disabled
  (`RETRIEVAL_RERANKER=false`). The *reasoning* was corrected on 2026-08-22: it looked like a clear
  win on the dev split (hit@5 0.762→0.857) until that gain was traced to **two questions out of
  twenty-one flipping**, failed to reproduce on a repeat run of the same split, and came out **flat
  on the held-out test split** (hit@5 +0.000, recall@5 −0.021, 10 of 12 questions unchanged). It is
  not that reranking *hurts* on the routed path — it is that it does **nothing that survives a repeat
  run or an out-of-sample split**, while costing a network call per query. Run-to-run noise from the
  stochastic router (±0.05 hit@5) was the same size as the effect being tested. **Re-derived on
  2026-08-22 with routing frozen and replayed**, so both arms search identical pools: hit@5 +0.000,
  recall@5 +0.036, but **MRR −0.124 (7 questions worse, 2 better)** and **nDCG@5 −0.053** —
  reproduced exactly twice. It *reorders* rather than improves, pulling a couple of extra gold pages
  into the top-5 while pushing the FIRST one down, and charges a network call per query for it.
  *This is the worked example of evaluation discipline: a plausible component was kept out because a
  properly paired experiment refused to confirm it.* Full workings:
  [evaluation.md](evaluation.md) §4–§5.
  *(On the **unrouted** path reranking does actively hurt, reproducibly on both splits — but that was
  never the path users get, and deciding from it was the original mistake.)*

---

## 9. Query routing & synthesis

- **Router intents:** factual · comparative · market (chart / event-study / performance) · analysis
  (Agent Mode) · system (help). **Default to factual on ambiguity** so research questions are never
  stolen by a meta-route. A doc-content question once leaked to the `system` route → fixed with a
  sharper prompt **plus a deterministic guard**: *if the analyzer pulled a content filter, route
  factual, never system* (D23).
- **Synthesis with mandatory page citations.** The synthesizer cites the pages of the chunks it was
  given; because `page_no` is deterministic Docling provenance, **citations are real by construction —
  there is no citation-extraction step to validate.** Uncited claims are dropped. On insufficient
  context the synthesizer **refuses** (*"not found in the corpus"*) — tested with deliberately
  unanswerable golden questions.
- *Failure found & fixed (D19):* false *"not found"* refusals were a **parsing** bug, not retrieval —
  the model intermittently returned the synthesis payload with the `claims` array **stringified**, so
  the code iterated characters and dropped every claim. Fixed with a deterministic repair at the
  provider `extract` seam (recovered 10/10 live).

---

## 10. LLM choice & determinism

- **Anthropic Claude** (over GPT-4o) — strongest on chart-reading + multi-step comparative reasoning,
  the heart of the benchmark query. Cheaper tiers (Haiku/Sonnet) for classification, routing, and
  captions; **Opus is the design intent for final synthesis** (ships on **Sonnet** today for
  cost/latency — an honest as-built note).
- **Determinism does NOT come from `temperature=0`** — **Claude 5 deprecated `temperature`** (sending
  it 400s). Determinism instead comes from **strict structured output (tool use + fixed schema) +
  stable prompts.** (Where older docs say "temperature=0," read it as this.)
- **Orchestration is hand-rolled on the Anthropic tool-use loop (raw SDK), not LangGraph** — for
  transparency and because the Postgres trace layer is then trivial; the loop is ~30 lines. LangGraph
  is kept as an escape hatch if the flow gets branchy (D8).

---

## 11. The pivot — structured facts built, then cut (D13) ★

The single most important — and most gradeable — decision.

- **What was built:** a structured *facts* layer — extract `price_target=175` into a SQL
  `Observation` table with a `Metric` registry, ticker normalization, and a `query_facts` tool;
  comparisons answered by `SELECT … WHERE ticker='NVDA' AND broker IN ('UBS','Barclays') ORDER BY
  date`. 34 docs were ingested through it.
- **Why it was cut:** metrics were **extracted before their boundaries were defined**, producing
  numbers that were **ungrounded, scenario-polluted, issuer-leaking, and duplicated at high
  confidence.** Concrete failures: base/bull/bear targets stored **unlabeled** (170/215/100 collapsed
  together); the same target duplicated across pages; ratings in two forms (`Outperform` and `O`);
  misreads in thematic docs at confidence 0.4–0.5 because *"grounding checked presence, not
  semantics."* The diagnosis: the layer *"treated a high-stakes claim with metadata-grade machinery
  (one LLM pass, presence-only grounding) and starved the real metadata. Both ends broke."*
- **What replaced it:** the vector + metadata system in this doc. "Answering numbers" moved to the
  synthesis step, guaranteed by deterministic page citations; exact numeric comparison became a
  **stated limitation** rather than a fabricated feature.
- **Status:** **shelved, not deleted** — the `Observation`/`Metric` models and `grounding.py` stay in
  the tree because *the design-journal entry on why extraction was cut is worth marks with a risk-first
  audience.* A narrow, **eval-gated** reopening ("Tier B") is future work.

---

## 12. Comparative decomposition & the bounded benchmark

- **Benchmark:** *"Compare the change in NVDA price target between UBS and Barclays over the past two
  years."* It fails naïve RAG because it is simultaneously multimodal, comparative/temporal, and
  provenance-demanding.
- **Corpus reality:** documents span **2025-04-27 → 2025-10-06** (the *sell-side notes* cluster
  2025-06-16 → 2025-09-30; NVIDIA's own corporate material widens the window at both ends) — the
  "two-year" span exceeds coverage either way.
- **Honest-bound response:** answer **within coverage and state the limit — never fabricate a two-year
  series.** The benchmark is included in the golden set as an **`unanswerable`** row (a bounded honest
  answer is the correct output).
- **Comparative decomposition (D16):** the router fans out per-entity filtered retrieval with a
  *guaranteed budget per entity*, then recombines — so UBS-vs-Barclays returns a real cited comparison
  instead of a crowded-out abstention. Deterministic, no agent loop.

---

## 13. Analysis agent / "Agent Mode" (D21)

- **One principle:** *the model PLANS; deterministic, typed tools COMPUTE and RENDER.* Every number
  and pixel comes from trusted code — the model never emits a figure, writes code, or draws a chart;
  it only chooses which tools to call. This keeps agent flexibility with the deterministic system's
  trust profile.
- **As built:** planner (1 Sonnet call) → validate → sequential `$ref`-chained deterministic steps
  (fail-soft) → synthesizer (1 Sonnet call) → a cited chart + narrative. **Exactly 2 LLM calls;** plan
  and every step land in the `QueryTrace`.
- **Closed op-set** for `compute` (returns, drawdown, realized_vol, event_study, …) — *"an open
  'compute anything' is code execution by the back door — rejected."* **No sandbox, no model-authored
  SQL, ever.** Tools pass **handles, not values** (`series#3`), so the model composes references but
  never types the numbers.
- **Guardrails:** bounded `max_steps`, per-request cost cap, fully traced (*"auditability is the trust
  story"*). Opt-in per-request toggle + global kill-switch `ANALYSIS_AGENT_ENABLED` (off ⇒ zero
  regression).
- **Deliberately un-built:** a verify/critic agent (*"trust is already the strongest axis"*),
  `make_table`, and research-fact tables (need the eval-gated Tier B). A planner→worker multi-agent
  decomposition is a possible extension *only if single-loop reasoning stalls.*
- *Honest limit found live:* an ambiguous ask ("since the last note") yields different-but-internally-
  consistent methodology across runs — grounding always held, the *methodology* varied; mitigated by
  sane defaults + the full plan in the trace.

---

## 14. Market data, system route, memory (supporting decisions)

- **Market data (D18):** Yahoo/`yfinance` prices are a **separate source type**, never conflated with
  the trusted research corpus. One-time idempotent pull cached in Postgres (read path never hits the
  network → deterministic); event studies are **market-adjusted** (abnormal return vs `^GSPC`/`^IXIC`);
  numbers/charts are computed deterministically and the LLM only narrates; charts are inline
  server-side SVG rendered outside the HTML sanitizer.
- **System/help route (D22, "Option B"):** meta-questions ("what can you do?") are answered by **one
  LLM call grounded in a hand-written `SYSTEM_GUIDE`**, returning its *own* text — **not** through the
  citation gate (no corpus chunks → it would wrongly abstain). Chosen over a static template (A,
  inflexible) and a keyword pre-router (C, brittle). Fail-soft to a static fallback.
- **In-session memory (D23, "Option B"):** a follow-up is **condensed into a standalone query** from
  the recent transcript (no LLM call on turn 1; degrades to the raw query on failure). Governing
  invariant: **memory shapes the QUERY, never the facts** — a grounding test proves a fact present
  only in history never reaches the answer (the citation gate drops it). **In-session only;**
  cross-session/per-user memory stays cut.

---

## 15. Chat UI & evaluation

- **Django templates + HTMX** over DRF + React — no JS build step, fast to ship, matches a Python-first
  stack; DRF+React kept as an option if a richer UI is wanted. Shipped: cited answers, chart crops, a
  **"how this was answered" trust panel**, reconstructed HTML tables + magnitude-only bar charts
  (display-only; stored content untouched), the source drawer, and the Agent-Mode toggle. **Multimodal
  *input* (upload an image/PDF as a query) is deferred;** the document-upload Ingestion Center is built.
- **Evaluation (built; results in [evaluation.md](evaluation.md)):** a frozen, versioned **golden
  set** — 40 questions tagged single-doc / cross-doc / unanswerable, each answerable row carrying
  `gold_passages` as (doc sha256, page), split dev 25 / test 15. Retrieval metrics **hit@5, recall@5,
  recall@50, MRR, nDCG@5 per question-type** with the small-N caveat printed on every run. Two
  findings: **routing replicates out-of-sample** (test recall@50 0.761→0.958, zero questions made
  worse) and **reranking does not** (D24). An **LLM answer-faithfulness judge** grades faithful /
  correct / refusal-appropriate; on dev it reports 84.2% faithful (n=19) and 50% appropriate refusal
  (n=6). *Honest as-built:* the judge is **not calibrated** — `calibrate_judge --dump` produced the
  blind labeling sheet and the Cohen's-κ scorer is implemented and unit-tested, but the human labels
  were never entered, so **no κ exists** and the judge's rates are the output of an unvalidated
  instrument.

---

## 16. Deliberately left out / cut / shelved

| Item | Status | Reason |
|---|---|---|
| Structured facts / `Observation` / SQL facts table | **Cut** (shelved in tree) | undefined metric boundaries → ungrounded, scenario-polluted numbers (D13) |
| Verify / critic agent | Cut | trust is already the strongest axis (D17) |
| `voyage-multimodal-3` image embedding | Cut → fidelity upgrade | charts enter via caption→text-embed (keeps one index) (D14) |
| ColPali page-image retrieval channel | Cut (ceiling) | *"cut first if the window tightens"* |
| Cross-session / per-user memory | Cut | in-session memory is built; cross-session is not (D23) |
| Multimodal input (image/PDF as a query) | Deferred | not MVP; the document-upload page is built instead |
| `make_table` + research-fact tables in the agent | Un-built | grounding fragility; needs eval-gated Tier B (D21) |
| Term "issuer" | Retired | overloaded who-published with what-kind (D10) |

---

## 17. Known limitations (honest)

- **Not a real-time system** — a fixed PDF corpus + a one-time price pull; no live feeds.
- **Extraction is imperfect** — table/chart extraction misses edge cases (rotated tables, dense
  multi-series); the plan is to *measure and report the error rate*, not claim perfection.
- **No investment advice** — retrieves and summarizes sourced views; makes no recommendations.
- **Scale tested to tens of docs, architected for thousands** — no validated million-doc claim (see
  [scaling.md](scaling.md) for the path to 100k+).
- **Corpus window Apr–Oct 2025 (sell-side notes Jun–Sep), NVDA-heavy** — the two-year benchmark is
  answered *within* coverage.
- **No options/IV/greeks data** despite the audience's option-income focus — a stated honest gap.
- **Keyword index is per-process and not refreshed on ingest** — a freshly ingested doc misses the
  BM25 channel until restart (dense/vector reflects it live).

---

## 18. Future work / production hardening

- **Judge calibration** — enter the 25 human labels and compute Cohen's κ; until then the
  faithfulness rates in §15 are uncalibrated (the tooling is built, the labeling is not done).
- **End-to-end answer quality on the test split** — only *retrieval* has been scored out-of-sample;
  the judge has been run on dev only.
- ~~Cross-doc-type comparison fix~~ — **SHIPPED** (commit `b62fe55`): the router now names the issuer
  as a publisher-axis party ("NVIDIA's own projection vs BofA vs JPMorgan" → 3 parties) and the
  comparative base spec drops `doc_type`, since each publisher is single-type and a `sell_side`
  filter could only exclude one side of an issuer-vs-broker compare. See §9.
- **Tier B — analyst-accuracy view (deferred)** — a *narrow, eval-gated* reopening of structured price
  targets, validated this time; would enable adaptive fact-tables in the agent.
- **Storage/scale escape hatches** — Qdrant for the vector channel, OpenSearch for keyword, S3/MinIO
  for assets, GPU for Docling throughput (see [scaling.md](scaling.md)).
- **Strict tool use (`strict: true`)** as upstream prevention for the stringified-tool-call class of
  bug.
- **HTTPS, real `SECRET_KEY`, static/media tier** — production hardening tracked in
  `config/settings/prod.py`.
