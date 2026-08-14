# Grounded Analysis Agent — design + as-built

**Status: BUILT (opt-in beta, off by default).** Lives in `apps/retrieval/analysis/` (`tools.py`
toolbelt + op-set · `planner.py` · `executor.py` · `synthesize.py` · `agent.py`), routed via a new
`analysis` intent and gated by `settings.ANALYSIS_AGENT_ENABLED` **and** a per-request "🧪 Analysis"
composer toggle. The sections below are the design rationale; the **As built** note at the end records
what shipped and what the live runs taught us.

## 1. The problem

The read path routes to **fixed** handlers — factual, comparative, and three canned market kinds
(chart / event-study / performance). Anything outside those templates can't be served:

- *"Chart NVDA vs AMD price since the last earnings note."*
- *"Table the 5-day abnormal return after each Barclays note, next to the price on that date."*
- *"Which of my names outperformed the Nasdaq most this quarter, and show it."*

These are ordinary analyst asks. Today they either mis-route to a canned chart (the same NVDA line,
no new insight) or fall back to text RAG. We want a route that **assembles a bespoke chart/table on
the spot** for adaptive-visualization and multi-step reasoning requests.

## 2. The one principle — *grounded*, never open

> **The model PLANS. Deterministic, typed tools COMPUTE and RENDER. Every number and every pixel
> comes from trusted code — never from the model.**

This is the opposite of an open/code-executing agent. Claude never emits a figure, writes code, or
draws a chart. It only *chooses which tools to call and with what arguments*; our existing
deterministic primitives return the data and the SVG. That keeps the flexibility of an agent with
the trust profile of the current deterministic system — the only property this audience actually
buys.

**Why this is a small build:** the trusted primitives already exist —
`retrieval.tools.search_semantic`, `marketdata.prices.{adj_series,event_study}`,
`marketdata.chart.line_chart`. The agent is *just a bounded loop that composes them*. We are wrapping
existing tools, not writing a compute engine.

## 3. Architecture

A new **`analysis` route** (opt-in — §7), handled by a **hand-rolled bounded tool-use loop** on the
Anthropic Messages API (consistent with D8 — we own the loop, it's fully traceable; no framework).

```
query → router (analysis?) → loop:  plan → call a typed tool → observe result → …(≤N)… → finish
                                     every tool is deterministic; every step is a ToolCall row
```

### The toolbelt (typed, deterministic — the model only parameterizes these)

| Tool | Wraps (exists today) | Returns |
|---|---|---|
| `search_corpus(query, filters?)` | `search_semantic` | cited chunks (+ provenance) |
| `get_prices(ticker, start?, end?)` | `prices.adj_series` | a named series handle |
| `compute(op, inputs)` | `prices` math (extend) | return / abnormal-return / delta / correlation — **a value handle** |
| `make_chart(series_handles, markers?, kind)` | `chart.line_chart` (generalize) | trusted SVG |
| `make_table(columns, rows)` | new (thin) | markdown table — **rows are tool-output handles, not free text** |
| `finish(answer, uses[])` | — | terminal: the narration + which handles it cited |

**Handles, not values.** Tools return *references* to computed results (`series#3`, `value#7`), and
`make_chart`/`make_table` consume those handles. The model composes handles; it does not get to type
the numbers. This is the mechanism that keeps a generated *table* as trustworthy as a computed one.

### The loop (guardrails baked in)

- **Bounded:** `max_steps` (≈6) and a per-request **token/cost cap**; exceed → stop and return what's
  grounded so far, or abstain. No runaway.
- **Deterministic tools:** every tool is pure/DB-backed; determinism from tool use + fixed schemas
  (no `temperature`, per the Claude-5 constraint).
- **Fail-soft:** a tool error is fed back as an observation the model can react to; a fatal loop error
  abstains honestly (never a stack trace, never a fabricated answer).
- **Fully traced:** one `ToolCall` per step (we already have the model) → the "How this was answered"
  panel shows the exact plan the agent executed. Auditability *is* the trust story.

## 4. Trust guardrails (what keeps it grounded)

1. **No code execution, ever.** No sandbox, no `eval`, no model-authored SQL. Only the fixed toolbelt.
2. **Numbers only via handles.** Charts/tables render from tool-output handles; the model cannot
   inject a literal figure into a rendered artifact. *(Residual risk: the model can still put a wrong
   number in its prose `answer`. Mitigation: the narration is constrained to reference handles, same
   as the market route today, and the chart/table beside it are the source of truth.)*
3. **Citations preserved.** `search_corpus` results carry the same `{chunk_id, citation}` fidelity;
   `finish` must cite the handles it used, validated in code (drop hallucinated handle refs).
4. **Bounded cost/latency, surfaced.** The trace shows steps, tokens, cost — a PM sees exactly what it
   did and what it spent.

## 5. Structured-data ceiling (a real limit to state up front)

The agent can flexibly manipulate **price/market data** (structured, trusted) *now* — that covers
most "visualize this" asks. But a **table of research facts** (e.g. "each broker's price target")
needs **structured price targets**, which is the **cut `Observation` layer (Tier B, D13)**. So:

- **Now:** adaptive charts/tables over prices + event studies + corpus *text* snippets. Safe.
- **Needs Tier B first:** tables/plots of extracted numeric research facts (PTs, estimates). Gating
  the fact-agent behind a *validated* Tier B extraction keeps it honest.

## 6. Testing an agent (how we keep it green)

- **Scripted tool-call sequences:** a `FakeLLM` that emits a fixed sequence of `tool_use` blocks →
  assert the loop calls the right tools, respects `max_steps`, and assembles the expected
  chart/table. Deterministic, offline, no network.
- **Tool unit tests:** each primitive already has (or gets) its own deterministic test — the loop
  trusts tested tools.
- **Guardrail tests:** cap exceeded → graceful stop; tool error → fail-soft; hallucinated handle in
  `finish` → dropped.
- **Non-determinism is contained** to *which* tools the model picks (a routing-quality question for
  the eval harness), never to the *values* (always deterministic).

## 7. The toggle — "Analysis (beta)" (opt-in, off by default)

A **user-friendly switch** so the PM decides when to pay the extra latency/cost:

- **UI:** a small toggle in the composer — `🧪 Analysis (beta)` — with a tooltip: *"Composes live
  charts/tables for complex asks. Slower; still fully grounded and cited."* Off by default.
- **Wiring:** the toggle sets a per-request flag (form field / header, like the existing
  `X-Chat-Async`); a global kill-switch `settings.ANALYSIS_AGENT_ENABLED` gates it in all envs.
- **Routing rule:** the router only chooses `analysis` when **(a)** the toggle is on **and** **(b)**
  the request is genuinely complex/adaptive-viz (else the fast deterministic routes still win). With
  the toggle off, behaviour is exactly today's — zero regression, zero surprise cost.

## 8. Phased rollout

| Phase | Scope | Done when |
|---|---|---|
| **A — scaffold** | The bounded loop + `search_corpus`, `get_prices`, `finish`; flag + toggle; trace rows. No new viz yet. | A complex query runs the loop end-to-end behind the toggle; scripted-loop tests green. |
| **B — adaptive viz** | Generalize `chart.line_chart` (arbitrary series/overlays) + a `make_table` over handles + `compute` ops (return / abnormal / delta / correlation). | "Chart NVDA vs AMD since the last note" and "table 5-day drift per Barclays note" render correctly + grounded. |
| **C — reasoning polish** | Multi-step composition (retrieve → compute → chart in one answer), a self-check pass ("does every rendered number trace to a tool output?"), cost/latency tuning. | The §1 example asks all work; guardrail + cost tests green; documented limits. |
| **(later) fact-agent** | Adaptive tables over **Tier B** structured facts. | Gated behind a validated Tier-B extraction. |

## 9. Considerations / open decisions

- **Cost & latency:** a 6-step loop ≈ 6 LLM calls — materially slower/pricier than a route. The toggle
  (opt-in) is the answer; also a hard cost cap. Decision: default `max_steps`, cap value.
- **"Multiple agents":** v1 is a **single bounded loop** (simplest, most traceable). A planner→worker
  decomposition (orchestrator fans out focused sub-calls) is a *possible* extension but multiplies
  cost/latency and testing surface — not needed for v1; revisit only if single-loop reasoning stalls.
- **Where compute lives:** keep `compute` a **closed enum of ops** (return, abnormal, delta,
  correlation, min/max, pct-change). An open "compute anything" is code execution by the back door —
  rejected.
- **Prose-number risk:** the one place the model can still state a wrong number is its free-text
  narration. Options: (a) accept it (chart/table beside it are truth), (b) post-validate numbers in
  the narration against tool outputs. Decision deferred to Phase C.
- **Not building yet:** this is opt-in and off the critical path. Ship the deterministic insight kinds
  + this design entry first; build the loop when the core roadmap (ingestion page, etc.) allows.

---

## As built (what shipped + live-run learnings)

**Shape as designed:** planner (1 Sonnet call) → `validate` → deterministic steps (sequential,
`$ref`-chained, fail-soft) → synthesizer (1 Sonnet call) → a `MarketResult` (`chart_svg` + cited
narrative), rendered through the market route's existing UI path. Exactly 2 LLM calls; every number
and pixel from a tool. `route=analysis`; the plan + every step land in the QueryTrace.

**Toolbelt shipped:** `search_corpus`, `get_series`, `report_dates`, `compute` (closed op-set:
returns, cumulative_return, drawdown, realized_vol, rolling_stat[beta/corr], event_study, extremes,
proximity, summary_stats, range_position), `make_chart`. `make_table` deferred (grounding risk).

**Live-run learnings — the tools must be tolerant of a planner's *reasonable* wiring:**
1. A planner naturally wires `report_dates` (a date **list**) into `get_series(start=…)` to mean
   "since the notes." Fix: date bounds reduce a list (`start`→min, `end`→max) instead of crashing.
2. A planner wires `extremes` output (`(date, value)` rows) or `report_dates` as chart **markers**,
   and sometimes a bare-date list as `overlay`. Fix: markers accept dates *or* rows; a bare-date
   "overlay" is folded into markers rather than plotted as a (broken) second line.
   These are grounded-robustness fixes: the model's plan was sensible; the tools now honor it.
3. **Reproducibility caveat confirmed live:** "since the last research note" was interpreted with
   different start dates across runs (min-of-notes vs full history), giving different-but-internally-
   consistent numbers. Grounding held (never fabricated); the *methodology* varied — exactly the
   documented limit. Mitigations in place: sane defaults + the full plan shown in the trace.

**Verification:** 30+ offline tests (op math hand-computed, executor validation/fail-soft, synth
fidelity, routing gate, end-to-end trace) + live smoke (two novel compositions render charts +
grounded cited answers) + browser (toggle + chart). Toggle off ⇒ behaviour is exactly the
deterministic routes.
