# Evaluation — results, method, and what they do not establish

**Purpose.** The case study grades *retrieval quality* and *evaluation discipline*. This file is the
citable record: what was measured, how, on which sample, and what the numbers do **not** support.
Raw reports live in `logs/eval/` (git-ignored — the corpus and runs are local); this file is the
committed summary.

**Headline, in one line:** *routing earns its keep out-of-sample; reranking does not — and the
harness had to be fixed before either claim was safe to make.*

> **Correction (2026-08-22).** An earlier version of this file concluded the reranker "does nothing
> that survives a held-out split." The direction survived scrutiny, but the *method* did not support
> the confidence: the two arms of every A/B had been routed **separately**, so the reranker effect
> was confounded with the router's query-rewrite drift. §5 documents the flaw; §4 is the re-run with
> the confound removed. The conclusion is unchanged; the evidence for it is not.

---

## 1. The instrument

**Golden set v1** (`apps/eval/data/golden_v1.json`) — 40 hand-written questions, frozen and
git-tracked so every run is comparable.

| | single-doc | cross-doc | unanswerable | total |
|---|---|---|---|---|
| dev | 10 | 9 | 6 | **25** (21 carry relevance labels) |
| test | 5 | 6 | 4 | **15** (12 carry relevance labels) |
| **total** | 15 | 15 | 10 | **40** |

Each answerable question carries `gold_passages` as `(document sha256, page)` pairs. Labels are keyed
to the **citation page**, not a chunk id, so they survive re-chunking. The 10 pure-refusal questions
carry no labels and are excluded from retrieval metrics — they are scored by the answer judge instead.

**Metrics** (`apps/eval/metrics.py`, pure functions, unit-tested offline). A retrieved ranking is the
ordered *unique* `(sha256, page)` pairs from the hits, so a page counts once at its best rank.
Relevance is binary.

- **hit@5** — did *at least one* gold page land in the top 5? The "can we answer at all" signal.
- **recall@5 / @50** — what *fraction of all* gold pages landed in the top k. Harsh by design: a
  question with 5 gold pages cannot score 1.0 at k=5 unless all five surface.
- **MRR** — 1 / rank of the first gold page.
- **nDCG@5** — binary-relevance DCG normalised by the ideal ordering.

**Two modes isolate what the read path contributes.** `--mode raw` searches the whole corpus with the
verbatim question and no router — the pessimistic floor. `--mode routed` is the real read path: LLM
routing → hard metadata filter (factual) or per-entity decomposition (comparative) → retrieve.

---

## 2. Every configuration measured

Corpus fixed at 34 documents / 1,407 chunks throughout. Retrieval depth `--pool 50`.

| split | mode | reranker | n | hit@5 | recall@5 | recall@50 | MRR | nDCG@5 |
|---|---|---|---|---|---|---|---|---|
| dev (run 1) | raw | off | 21 | 0.762 | 0.486 | 0.838 | 0.617 | 0.476 |
| dev (run 1) | raw | on | 21 | 0.667 | 0.393 | 0.838 | 0.498 | 0.363 |
| dev (run 1) | routed | off | 21 | 0.762 | 0.579 | 0.917 | 0.621 | 0.524 |
| dev (run 1) | routed | on | 21 | 0.857 | 0.674 | 0.917 | 0.601 | 0.540 |
| dev (run 2) | routed | off | 21 | 0.810 | 0.614 | 0.917 | 0.675 | 0.562 |
| dev (run 2) | routed | on | 21 | 0.810 | 0.662 | 0.929 | 0.531 | 0.512 |
| **test** | raw | off | 12 | 0.583 | 0.304 | 0.761 | 0.428 | 0.276 |
| **test** | raw | on | 12 | 0.417 | 0.256 | 0.761 | 0.381 | 0.243 |
| **test** | **routed** | **off** *(shipped)* | 12 | **0.583** | **0.399** | **0.958** | **0.449** | **0.349** |
| **test** | routed | on | 12 | 0.583 | 0.378 | 0.979 | 0.467 | 0.341 |

Every row above is **unpaired** — each arm called the router separately, so an on-vs-off comparison
across them is confounded (§5). They are kept as the record of what was measured, not as evidence.

**Paired runs (frozen routes, §5) — these are the evidence.** Identical candidate pools per arm;
each result reproduced exactly across two repeats.

| split | mode | reranker | compare.py fix | n | hit@5 | recall@5 | recall@50 | MRR | nDCG@5 |
|---|---|---|---|---|---|---|---|---|---|
| dev | routed | off | before | 21 | 0.810 | 0.602 | 0.917 | 0.674 | 0.552 |
| dev | routed | on | before | 21 | 0.810 | 0.662 | 0.929 | 0.530 | 0.510 |
| **dev** | **routed** | **off** *(shipped)* | **after** | 21 | **0.857** | **0.638** | **0.929** | **0.669** | **0.575** |
| dev | routed | on | after | 21 | 0.857 | 0.674 | 0.929 | 0.545 | 0.522 |

Run 1 = 2026-08-11. Everything else = 2026-08-22. The test split had never been scored before
2026-08-22; that comparison was written down before it was run, and it was run once. The test split
has **not** been re-run since the two fixes in §5a — iteration stayed on dev, by design.

---

## 3. Finding 1 — routing works, and it replicates

Adding the LLM router (which extracts publisher / doc_type / date filters and applies them as a hard
pre-fusion constraint, and decomposes comparisons per entity) is the single largest lever measured.

Paired per-question, held-out test split, reranker off on both sides:

| metric | routed better | worse | tie | mean delta |
|---|---|---|---|---|
| recall@5 | 4 | 2 | 6 | **+0.094** |
| recall@50 | 5 | **0** | 7 | **+0.197** |
| nDCG@5 | 4 | 3 | 5 | +0.072 |
| MRR | 4 | 4 | 4 | +0.022 |
| hit@5 | 1 | 1 | 10 | +0.000 |

`recall@50` moving 0.761 → 0.958 **with zero questions made worse** is the most robust signal in the
whole harness. It also replicates on dev (0.486 → 0.579 and 0.614 across two runs). The mechanism is
legible: a hard `publisher` filter removes the ten other firms' documents from the candidate pool
before fusion, and per-entity decomposition guarantees each side of a comparison its own budget.

**Caveat:** `hit@5` is flat on the test split. Routing improves *how much* of the relevant evidence
surfaces, not *whether any* of it does — for these 12 questions the top-5 already contained something
relevant either way.

---

## 4. Finding 2 — the reranker reshuffles; it does not improve

Voyage `rerank-2-lite` re-scores the top-40 fused pool and cuts to top-`k`. On the first dev run it
looked like a clear win. It is not — and the clean experiment is unambiguous.

**The experiment.** Routing is frozen once to `logs/eval/routes_dev.json` and **replayed** for both
arms (`--routes`, see §5), so the two arms search identical candidate pools and the *only* difference
is the reranker. Paired per-question, n=21, and the result is **identical across two repeats**:

| metric | rerank better | worse | tie | mean delta |
|---|---|---|---|---|
| hit@5 | 1 | 1 | 19 | **+0.000** |
| recall@5 | 2 | 2 | 17 | +0.036 |
| recall@50 | 0 | 0 | 21 | +0.000 |
| nDCG@5 | 3 | **6** | 12 | **−0.053** |
| MRR | 2 | **7** | 12 | **−0.124** |

**Decision: the reranker stays OFF** (`RETRIEVAL_RERANKER=false`), and the pre-registered rule was
"turn it on only if it wins hit@5 *and* recall@5." It does not: hit@5 is flat.

What it actually does is legible in the split between metrics. It pulls a couple of extra gold pages
into the top-5 (recall@5 +0.036) while pushing the **first** gold page *down* the list (MRR −0.124,
losing 7 questions to 2; nDCG@5 −0.053, losing 6 to 3). It reorders rather than improves — and it
costs a network call on every query to do it. For a reader who scans the first citation, that trade
is negative.

*Consistent sub-finding:* on the **unrouted** path reranking actively hurts, on both splits (dev
hit@5 0.762 → 0.667; test 0.583 → 0.417). Reranking a pool that was never metadata-filtered appears
to promote topically-similar-but-wrong pages. The original "the reranker hurts" claim came from
*that* comparison — a path users never get. Deciding from it was the original mistake.

---

## 5. Finding 3 — the harness was measuring its own noise

Before the fix, two runs of an **identical** config (dev · routed · reranker off) eleven days apart
moved the metrics on **7 of 21 questions** — and on **5 of those the route label was unchanged**
(`C09` went `hit@5` 0.000 → 1.000). The reports recorded `route` but **not the rewritten
`search_query`**, so nothing stored could explain, or rule out, the drift.

The cause: the router is an LLM call, invoked **separately for each arm** of an A/B. "Reranker on vs
off" was entangled with "the router phrased the question differently." Every reranker conclusion
before 2026-08-22 rests on that confound.

**Fix — freeze and replay** (`apps/eval/routes.py`, `run_eval --routes FILE`). The first run writes
each question's resolved `QueryPlan`; later runs replay it and skip the router. Reports now also
record `search_query`, `intent`, `publisher`, and the date window per question, so any two runs can
be checked for comparability after the fact.

**Result — the pipeline is deterministic.** Replaying the same routes twice produced **bit-identical
reports, 0 of 21 questions differing, in both configs.** So **100% of the observed run-to-run
variance was the router's query rewriting**; Voyage embeddings, pgvector, and BM25 contribute none.
That is a much sharper statement than "run-to-run noise," and it is what makes the §4 A/B
trustworthy.

**Look budget, stated plainly.** Six configurations were scored on the 21-question dev split before
the fix, plus the paired re-runs after, with no correction for multiple comparisons. The test split
has been looked at exactly once, with the comparison specified in advance. It is no longer virgin;
further configuration search must go back to dev.

---

## 5a. Two defects the harness found, and what fixing them cost

**U08 — attribution failure (fixed).** *"What is the price target on Palantir (PLTR)?"* returned
**"Barclays $240"** — NVDA's target. Palantir appears in **0 of 1,407 chunks**. This was not a
hallucination: every figure was genuinely in a cited chunk and the judge correctly graded it
`faithful=yes`. The three chunks used contained **no company name at all** ("Our price target of $240
is based upon 35x our CY26E non-GAAP EPS"), and the synthesizer was shown only `Barclays, Sep 2025,
p.6` — publisher, date, page. The subject lived solely in the document name, which it never saw.

*Fix:* pass the document identity in each source header and instruct the model to use it to judge
whether a source is about the question's subject (`synthesize.py`). Three lines and a prompt rule —
no new gate, no metadata change, no false-refusal risk. **Verified 3/3 runs:** it now abstains *and*
names the mismatch — *"all sources concern NVIDIA (NVDA), not Palantir."*

**U01 — the benchmark was flaky (fixed).** The flagship question intermittently answered *"the
sources do not contain a UBS price target."* UBS's $175 sits in exactly **one chunk of 32**.
Diagnosis: the router sometimes leaves the firm names in the rewritten query
(`"NVDA price target change UBS Barclays"`), but the publisher-axis sub-query is **already
hard-filtered** to that firm — so the name adds nothing and actively poisons ranking, because the UBS
chunks densest in "UBS" are the disclaimer and source-attribution boilerplate. Measured: gold chunk
**outside the top 5** with the names in, **rank 1–2** with them stripped, across three phrasings.

*Fix:* strip the compared entities from the search text on the publisher axis only
(`compare.py::_strip_entities`); the subject axis still prepends the entity, because there the
subject is content-match rather than a filter. **Live: 2/3 → 4/4** runs naming both firms and both
targets.

*Measured on the golden set* (same frozen routes, only `compare.py` changed):

| | hit@5 | recall@5 | recall@50 | MRR | nDCG@5 |
|---|---|---|---|---|---|
| before | 0.810 | 0.602 | 0.917 | 0.674 | 0.552 |
| after | **0.857** | **0.638** | 0.929 | 0.669 | **0.575** |

All of the gain is in **cross-doc** (hit@5 0.778 → 0.889, recall@5 0.494 → 0.578); single-doc and
unanswerable are untouched, 2 questions improved and **0 regressed** — the blast radius a
publisher-axis-only change should have.

**Honest caveat: the harness under-measures this fix.** At `--pool 50`, comparative retrieval gives
each entity `max(4, ceil(50/2)) = 25` chunks — 25 of the UBS document's 32 — so the gold chunk is in
the pool almost regardless of ranking. Production gives each entity **5**. For comparative questions
the eval is therefore not measuring the production configuration, and it is structurally insensitive
to exactly the ranking problem this fix addresses. The live 2/3 → 4/4 result is the stronger evidence.
Adding a `hit@FINAL_K` metric would close the gap and is the first thing to do next.

---

## 6. Answer quality (dev split only, uncalibrated)

`manage.py run_judge` grades each answer on three axes with forced tool use (`apps/eval/judge.py`).

| axis | result | denominator |
|---|---|---|
| faithful — every claim supported by the sources the answer cited | 84.2% "yes" (3 "no") | 19 answerable dev questions |
| correct — matches the reference answer's key facts | 78.9% "yes" | same 19 |
| refusal appropriate — declined, or answered within coverage *and stated the limit* | **50.0%** (3 of 6) | 6 unanswerable dev questions |
| abstain flag matched expectation | 84.0% | 25 dev questions |

**The judge is not calibrated.** `manage.py calibrate_judge --dump` produced a blind 25-row labeling
sheet (`logs/eval/calibration_sheet_dev.json`); the human label fields are empty, so no Cohen's kappa
has been computed. The kappa function is implemented and unit-tested and the trust threshold is
documented (κ ≥ 0.6, Landis–Koch), but until the labeling is done these four rows are the output of an
unvalidated instrument and should be quoted as such.

**Weakest axis: refusal.** 50% on 6 questions is 3 questions, and it is the axis this audience cares
most about — an over-eager answer to an unanswerable question is exactly the failure mode the whole
design is built to avoid. It is also the smallest cell in the harness. Both facts should be said aloud.

---

## 7. What these numbers do NOT establish

- **They do not measure whether a cited page supports its claim.** Citations are real *by
  construction* (page numbers come from Docling provenance, and `synthesize.py` drops claims whose
  cited sources don't resolve), but "the page exists and was retrieved" is not "the page says this."
  The faithfulness judge is the only instrument aimed at that, and it is uncalibrated.
- **They do not generalise beyond this corpus.** 34 NVIDIA-centric documents over ~5 months, 11
  publishers, one asset class.
- **Cell sizes are tiny.** The test split's per-type cells are n=5, n=6, n=1. Only the ALL row and the
  paired win/loss counts should be quoted; per-type test numbers are anecdote.
- **No end-to-end answer quality on the test split.** Only retrieval was scored out-of-sample; the
  judge has been run on dev only.
- **The golden set is not independent of the system.** The questions were written against this corpus
  with knowledge of what it contains.

---

## 8. Reproducing

```bash
uv run python manage.py run_eval --split dev  --mode routed --no-rerank
uv run python manage.py run_eval --split test --mode routed --no-rerank
uv run python manage.py run_judge --split dev
uv run python manage.py calibrate_judge --dump          # blind labeling sheet
uv run python manage.py calibrate_judge --score logs/eval/calibration_sheet_dev.json
```

Reports are written to `logs/eval/retrieval_{split}_{mode}_rerank-{on,off}.json`. Requires live
Anthropic + Voyage keys (routed mode makes one router call per question).
