# Broker Research RAG

A multimodal Retrieval-Augmented Generation (RAG) assistant over broker-research PDFs, built in
**Django**. It answers questions about equity research — e.g. *"What is UBS's price target on
NVDA?"* or *"Compare UBS's and Barclays's stance on NVDA"* — and returns **synthesized answers
with page-level citations** to the source documents, or an explicit refusal when the corpus can't
support the claim. Trust rests on the citation, never on a fluent guess.

- **Measured results:** [doc/evaluation.md](doc/evaluation.md) — retrieval + answer metrics on a frozen golden set, dev **and** held-out test split, with what they don't establish
- **Design decisions & trade-offs:** [doc/decisions.md](doc/decisions.md) — choices, alternatives, assumptions, what was cut and why (start here for the "why")
- **Scaling & data storage:** [doc/scaling.md](doc/scaling.md) — how storage evolves from thousands to ~100k mixed-format files
- **Source of truth for scope:** [doc/mvp.md](doc/mvp.md) · **Historical design journal:** [doc/plan.md](doc/plan.md) · **Progress & decisions log:** [doc/tasks.md](doc/tasks.md)

> **Status: working end-to-end.** Both systems are built — **ingestion (write path)** and
> **retrieval (read path)** — over a corpus of **34 documents · 1,407 chunks · 0 null embeddings**
> (2025-04-27 → 2025-10-06; the sell-side notes cluster Jun–Sep. NVDA-heavy). Runs fully offline against deterministic stubs (no keys), or against
> live Anthropic + Voyage models. This is a **vector + metadata** system: an earlier structured-
> *facts* layer was deliberately cut (see [doc/mvp.md](doc/mvp.md) §1) — a wrong metadata tag only
> degrades ranking, whereas a wrong extracted *fact* lies to a PM.

## What it does

- **Cited synthesis.** Every answer carries page-level citations (`Bernstein, Jul 2025, p.2`);
  page numbers come from Docling provenance, so citations are real by construction.
- **Hybrid retrieval.** Keyword (BM25) + dense (vector) candidates fused with Reciprocal Rank
  Fusion, then a hard metadata filter, then top-k to the synthesizer.
- **Query routing.** A cheap classifier routes each question — factual · comparative · system/help
  — so the corpus is only searched when a corpus answer is warranted.
- **Comparative decomposition.** Cross-broker questions fan out per entity and are recombined,
  bounded by corpus coverage.
- **Grounded Analysis agent (Agent Mode).** An opt-in, multi-step agent that plans over the same
  retrievers for deeper questions — still page-cited.
- **Market data.** Yahoo (`yfinance`) prices as a clearly separate source type that contextualizes
  research (never mixed into cited research claims).
- **Citation "get doc" drawer.** Open the exact source page as an on-demand PDF render next to any
  citation; tables and figures are viewable inline.
- **In-session memory.** Follow-up questions carry prior turns as conversational context.
- **Ingestion Center** (`/ingestion/`): drag-drop PDF upload with live parse → chunk → embed
  progress, plus a filterable corpus browser.


## Architecture — two decoupled systems

- **System 1 — Ingestion (write path, async via Celery)** — `apps/ingestion`
  Docling parse → HybridChunker (with table summaries + figure captions) → attach the 5 metadata
  fields → embed → **Postgres + pgvector** (HNSW) and a **`rank_bm25`** keyword index. A cheap
  page-1 LLM pass tags each doc `{publisher, doc_type, publication_date}`; every chunk carries
  `{page_no, section_headings}`.
- **System 2 — Retrieval (read path, online)** — `apps/retrieval`
  route → `rank_bm25` + vector → **RRF** fuse → **hard** metadata filter → *[reranker behind a
  flag, currently off]* → top-k → Claude synthesizes a **page-cited** answer, or refuses.

Supporting apps: **`apps/core`** (swappable LLM/embedding provider seams) · **`apps/marketdata`**
(external prices) · **`apps/chat`** (chat UI + endpoints) · **`apps/observability`** (query traces
+ metrics) · **`apps/eval`** (golden-set eval harness).

## Requirements

- Python **3.12**, [**uv**](https://docs.astral.sh/uv/), and **Docker** (Postgres + Redis, or the
  full stack below).

## Setup — host development

```bash
# 1. Install dependencies into a managed venv (reproducible via uv.lock)
uv sync

# 2. Configure environment (defaults run fully offline with stub providers)
cp .env.example .env

# 3. Start Postgres (with pgvector) + Redis
docker compose up -d db redis

# 4. Migrate, and (optional) create an admin user to inspect ingested data
uv run python manage.py migrate
uv run python manage.py createsuperuser

# 5. Run the app
uv run python manage.py runserver
```

Then open:
- **http://localhost:8000/** — chat interface
- **http://localhost:8000/ingestion/** — Ingestion Center (upload + corpus browser)
- **http://localhost:8000/admin/** — inspect Documents, Chunks, and query traces
- **http://localhost:8000/metrics/** — observability dashboard

## Run the whole stack in one command (Docker)

The setup above runs the Django app on the host (via `uv`) against containerized Postgres/Redis —
convenient for development. For a **stable demo** (the dev server is single-threaded and drops
under load), run everything containerized instead:

```bash
cp .env.example .env          # fill in ANTHROPIC_API_KEY / VOYAGE_API_KEY for a real demo
docker compose up --build     # db + redis + web (gunicorn) + celery worker
```

Open **http://localhost:8000/**. What this gives you over `runserver`:

- **gunicorn** (a real multi-worker WSGI server) instead of the dev server — it won't fall over
  mid-demo, and `restart: unless-stopped` brings any crashed service back automatically.
- **One artifact, two places.** The identical image runs on your laptop *and* on a server, so
  "works locally" means "works on the box." Great as a live-demo fallback if a network hiccups.
- **DEBUG=False** (via `config.settings.prod`) — no stack traces leak to a viewer's browser.
- **Live ingestion works**: the Ingestion Center parses uploads in-process (Docling ships in the
  image, running in eager mode — no C++ toolchain needed); the Celery `worker` is the wired
  production path.

The `db`/`redis` services and the `pgdata` volume are unchanged, so an **already-ingested corpus
is preserved** across the switch. `./pdf_doc` and `./media` are bind-mounted, so source PDFs and
page-image renders are shared between `web` and `worker` and survive restarts.

### Serving it from a server (no domain needed)

With a static public IP you don't need a domain. Before `docker compose up --build`, set in `.env`:

```bash
ALLOWED_HOSTS=localhost,127.0.0.1,<your.server.ip>
CSRF_TRUSTED_ORIGINS=http://<your.server.ip>
WEB_PORT=80
```

Then it's reachable at `http://<your.server.ip>/` — a stable address, no changing tunnel URLs.
(Production hardening — HTTPS, a real `SECRET_KEY`, an nginx/S3 static+media tier — is tracked in
[config/settings/prod.py](config/settings/prod.py).)

## Ingesting the corpus

The broker PDFs are **not committed** (licensed research + git hygiene — see [doc/plan.md](doc/plan.md) §12).
Place them under `pdf_doc/`, then ingest either way:

```bash
# UI: drag-drop onto the Ingestion Center at /ingestion/ (live progress)

# CLI: batch-ingest a file or a whole directory
uv run python manage.py ingest pdf_doc/                 # via Celery (worker must be running)
uv run python manage.py ingest pdf_doc/ --eager         # inline, no worker
uv run python manage.py ingest path/to/one.pdf --force  # re-ingest even if present

# Optional: pull market-data prices that contextualize the research
uv run python manage.py pull_prices
```

Ingestion is idempotent (sha256 dedup) and error-isolated — one bad PDF sets its own row to
`error` and never breaks a batch.

## Using real models (optional, once you have keys)

Set in `.env`: `LLM_PROVIDER=anthropic`, `EMBEDDING_PROVIDER=voyage`, and fill in
`ANTHROPIC_API_KEY` / `VOYAGE_API_KEY`. With the defaults (`stub`) everything runs offline against
deterministic placeholders — useful for tests and demos without spend.

## Evaluation

A golden-set harness scores retrieval and answer faithfulness (it is actively being hardened):

```bash
uv run python manage.py run_eval      # retrieval metrics over the golden question set
uv run python manage.py run_judge     # LLM answer-faithfulness judge
uv run python manage.py calibrate_judge
```

## Tests

```bash
uv run pytest
```

## Tech stack

**Django** + Django admin · **Celery + Redis** (async ingestion) · **Postgres + pgvector** (HNSW,
single store for chunk metadata + vectors) · **`rank_bm25`** (keyword index) · **Docling** (PDF
parse: text/tables/figures + layout) · **Anthropic Claude** — cheaper tiers (Haiku/Sonnet) for
page-1 classification, query routing, and table/figure captions; Opus for final synthesis;
`temperature=0` for determinism · **Voyage AI** embeddings (`voyage-3-large` text,
`voyage-multimodal-3` image+text) · Django
templates + HTMX. Rationale in [doc/plan.md](doc/plan.md) §5.
