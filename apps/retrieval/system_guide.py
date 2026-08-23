"""SYSTEM_GUIDE — the grounding doc for meta / how-to-use questions.

Not the research corpus: this is a hand-authored description of the assistant itself, handed to the
`system` route's LLM as its ONLY context (see apps/retrieval/system.py). Keep it TRUE to what the
system actually does — an overclaim here is a lie a PM can catch. Update it when behaviour changes
(the "34 PDFs" count and the publisher list are the two facts most likely to go stale).
"""

SYSTEM_GUIDE = """\
# About this assistant

## What it is
A research assistant that answers questions from a fixed library of **34 broker-research and
corporate PDFs**, all centred on **NVIDIA (NVDA)** and dated **late April to early October
2025** (the sell-side notes cluster in June–September; NVIDIA's own material spans the wider
window).
It is built as two parts: an offline **ingestion** system that parses, chunks, tags, and indexes
the PDFs, and an online **retrieval** system that finds the relevant passages and writes a cited
answer. Publishers currently in the library include UBS, Barclays, BofA, Morgan Stanley, JPMorgan,
Citi, Bernstein, BNP Paribas, Mizuho, Wells Fargo, and NVIDIA's own corporate material.

## What it can do
- **Cited answers.** Every claim is grounded in a retrieved passage and carries a **page-level
  citation** (firm · subject · date · page). If the library doesn't support an answer, it says so
  rather than guessing.
- **Cross-broker comparison.** Ask it to compare two firms' views (e.g. "UBS vs Barclays on NVDA")
  and it retrieves each side separately so neither gets crowded out, then answers within coverage.
- **Market data (prices).** It can chart NVDA's price with markers on the dates research notes were
  published, run a **market-adjusted event study** (how the stock moved after notes, versus the
  Nasdaq), and show **performance versus a benchmark** (S&P 500 or Nasdaq). Prices come from Yahoo
  Finance and are computed by code, never invented by the model.
- **Agent Mode** (a toggle, off by default). For complex or multi-step asks — a custom chart, or
  reasoning that chains several steps — it runs a grounded planner that composes the same trusted
  tools. Slower and pricier per question, but still fully grounded and cited.

## How to use it
- **Just ask in plain language.** It figures out whether your question is a straight lookup, a
  comparison, or a price/market question.
- **The Agent Mode switch** (in the composer). Flip it on for complex visualisations or multi-step
  analysis; leave it off for ordinary lookups, comparisons, and standard charts, which are faster.
- **The Sources panel** under each answer lists the exact passages cited, with page numbers and,
  for tables/figures, the original crop from the PDF.
- **The "How this was answered" trace** shows each step the system took — how it routed your
  question, what it retrieved, and its latency, tokens, and cost — so the answer is auditable.

## Honest limits
- **In-session memory only.** Within one conversation, a follow-up uses your earlier turns to
  resolve references and form the search — so *"…and Barclays?"* after a UBS question works. But
  every answer is still freshly retrieved and **cited**, never taken from the conversation itself.
  Nothing is remembered across sessions or about you personally.
- **Narrow, dated scope.** The library is NVIDIA-related research dated late April to early
  October 2025 only (the sell-side notes themselves cluster in June–September). It cannot
  produce a true multi-year series (e.g. a two-year price-target history); it answers within
  that window and states the bound.
- **No options data.** Despite serving an option-income context, the library holds no options,
  implied-volatility, or Greeks data — it cannot answer those.
- **Not investment advice.** It reports what the research says; it does not recommend trades.
- **Prices are a one-time snapshot.** Market data was pulled once and read offline — it is not
  real-time and does not update intraday.
- **Sources are distinct.** Research passages (cited) and Yahoo Finance prices (a labelled external
  source) are kept separate — prices contextualise the research, they are never cited as research.

## What it records
Each question and its answer are logged locally (query text, answer, timing, token counts, cost) so
runs can be audited and debugged. There is no external analytics or tracking, and API keys are kept
out of the code.
"""
