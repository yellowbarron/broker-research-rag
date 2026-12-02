# Ingestion — tool choices & decision record

A living record of *what* we chose for the ingestion pipeline, *why*, what we rejected, and
*when to revisit*. Written for future debugging and improvement: if a choice hurts later, the
"revisit when" line is the trigger to reopen it. Complements the overall design record in
[decisions.md](decisions.md); this file is the ingestion-specific deep dive.

## Decision summary

| Component | Choice | One-line reason |
|---|---|---|
| PDF parsing / doc understanding | **Docling** (IBM, MIT) | structured output (tables/figures) + page/bbox provenance, runs locally |
| Vector store | **pgvector in Postgres** | one store for chunk metadata + vectors; Django-ORM native |
| Text embeddings | **Voyage `voyage-3-large`** | strong retrieval quality; pairs with the multimodal model |
| Multimodal embeddings | **Voyage `voyage-multimodal-3`** | embeds chart images + text in one space (later phase) |
| Vision + synthesis LLM | **Anthropic Claude** | best chart-reading + comparative reasoning; Sonnet cheap / Opus final |
| Page-image render / figure crop | **Docling** picture images (crops) + **`pypdfium2`** (page renders) | crops come free from the parse; `pypdfium2` rasterizes whole pages on demand for the citation drawer |
| Chunking | **two-stage: HybridChunker (structure) + own merge + semantic split** | structure-respecting units, tables whole; we own the heading-merge + local-model semantic split; charts/tables captioned |
| Async pipeline | **Celery + Redis** | decouple slow parsing from the web server; scale to thousands |
| Keyword channel | **`rank_bm25`** (in-memory) | true Okapi BM25 at corpus scale; rebuilt from the chunk table |

---

## 1. PDF parsing — Docling

**Decision:** Use Docling to convert each PDF into a structured document (reading order,
headings, tables as cell grids, figures with bounding boxes, per-page provenance).

**Why:** The case hinges on handling text **and** tables **and** figures, and on citing the exact
page/figure. Docling gives structured output with `{page, bbox}` provenance natively, runs
**locally** (licensed broker research never leaves our infra, no per-page API fees at scale), is
MIT-licensed, Python-native, and actively maintained. Its table-structure model (**TableFormer**)
and layout model are the parts that turn a visual table/chart into something we can index and cite.

**Alternatives considered:**

| Option | What it is | Why not (for us) |
|---|---|---|
| **PyMuPDF (fitz)** | fast C text/image extractor | not document *understanding* — no table structure or layout classification. **Considered, not used:** figure crops come free from Docling's own picture images, and `pypdfium2` (already a dependency for the `CreationDate` fallback) rasterizes page renders — so a second extractor earned nothing. |
| **unstructured.io** | element partitioner, many formats | table quality variable; good "hi-res" mode also needs heavy ML; some features steer to a paid API. |
| **MinerU** | strong open-source PDF→MD/JSON | excellent quality but heavier/GPU-oriented setup, API churn, AGPL (license check). Top A/B candidate if Docling underperforms. |
| **Marker** | PDF→markdown via model pipeline | GPU strongly preferred; historically restrictive license for commercial use (verify); markdown-centric, less structured bbox output. |
| **Cloud parsers** (LlamaParse, AWS Textract, Azure Doc Intelligence, Google Document AI, Reducto) | API-based, best-in-class quality | **sends proprietary research to a third party** (governance), per-page cost, external dependency, reproducibility tied to their API. Rejected on data-governance + cost + self-ownership grounds. |

**Trade-offs accepted:** heavier install (pulls PyTorch, ~1–2 GB) and slower parsing on CPU. We
isolate Docling in its own `uv` dependency group and can add a GPU later.

**Revisit when:** table/figure extraction quality proves insufficient on *these specific* broker
decks (we measure this in the eval harness) → A/B against MinerU or, accepting the governance
trade-off, a cloud parser. Or if parse latency blocks throughput at thousands of docs → GPU.

---

## 2. Vector store — pgvector in Postgres

**Decision:** Store chunk embeddings in a `vector` column in Postgres (pgvector extension) with an
HNSW index, alongside the relational metadata and the `Fact` table.

**Why:** The **chunk metadata and the vectors live in one store**. Semantic search is
nearest-neighbour over `Chunk.embedding`, metadata filtering is a `WHERE` clause on the same rows,
and it's one thing to run/back up — Django ORM-native (already working: `VectorField` +
`HnswIndex`). HNSW scales to millions of vectors — well beyond "thousands of documents." (The
keyword channel is `rank_bm25`, held in memory and rebuilt from the chunk table.)

**Alternatives considered:**

| Option | What it is | Why not (for us) |
|---|---|---|
| **Qdrant** | purpose-built vector DB (Rust) | fast, great filtering, native multi-vector (good for ColPali). But a **separate service** → data split across Postgres + Qdrant, sync complexity, no transactional joins. Our top escape-hatch: add it *only* for the multimodal channel later, Postgres stays system of record. |
| **Weaviate** | vector DB + built-in hybrid | separate service, heavier, opinionated; split store. |
| **Milvus** | billion-scale vector DB | needs etcd/minio/etc.; massive overkill for our scale. |
| **LanceDB** | embedded, file-based ("SQLite for vectors") | zero-server & multimodal-friendly, but newer, and still a *second* store beside Postgres. |
| **Chroma** | dev-friendly embedded vector DB | great for prototyping; less production-hardened, weaker filtering/scale, separate store. |
| **Pinecone** | managed cloud vector DB | zero-ops but SaaS cost, **data leaves our infra** (governance), another vendor. |
| **Elasticsearch/OpenSearch** | mature BM25 + vector (RAGFlow uses ES) | one engine for hybrid search, but heavy JVM ops burden; another big service to run. |

**Trade-offs accepted:** pgvector is less specialized than a dedicated vector DB at extreme scale
(100M+), and HNSW memory/build params are tuned manually. Fine for this workload.

**Revisit when:** (a) >~10M vectors or latency degrades → move the vector channel to Qdrant while
keeping Postgres as system of record; (b) we implement **ColPali** late-interaction (multi-vector
per page) → Qdrant/Vespa for that channel specifically, since pgvector isn't ideal for multi-vector.

---

## 3. Embeddings — Voyage

**Decision:** `voyage-3-large` for text; `voyage-multimodal-3` for figures/charts (later phase).

**Why:** Strong retrieval quality, and — critically — the multimodal model embeds **images and
text into one shared space**, so a text query can retrieve a chart directly (the "surface the
original asset" requirement) without a lossy caption-only step. 1024-dim (matches our `EMBED_DIM`).

**Alternatives:** OpenAI `text-embedding-3` (text-only — figures need a caption step; single-vendor
simplicity); Cohere `embed-v4` (also multimodal — viable alternative); local BGE/E5/GTE (free,
private, but weaker + we'd host them). **Revisit when:** cost or latency pushes us to a local
model, or if Voyage quality underperforms OpenAI/Cohere on our golden questions.

## 4. Vision + synthesis LLM — Claude

**Decision:** Claude for figure captioning, fact extraction, and final synthesis. Sonnet/Haiku for
cheap high-volume steps (captions, routing), Opus for final answers. **Alternative:** GPT-4o (also
strong vision). **Why Claude:** strongest on chart-reading + multi-step comparative reasoning, the
heart of the benchmark query. **Revisit when:** a specific step is cheaper/better on another model.

## 5. Chunking — two-stage (structure + semantic) + multimodal capture

**Decision:** Docling's **HybridChunker with `merge_peers=False`** gives structure-respecting units
and keeps tables whole without gluing siblings together; **we own the merge** — consecutive
same-heading text is concatenated, then **semantically split** (local MiniLM sentence embeddings,
cut at similarity valleys or the token target). Tables keep their raw serialization as content +
get an **LLM summary** (the embedded text); charts become **figure chunks** whose content is a
**Claude vision caption**, each linked to its crop `Asset`. Every chunk carries the 5 metadata
fields (`publisher, doc_type, publication_date, page_no, section_headings`); we embed the
heading-breadcrumb + body. `repeat_table_header=True`, tokenizer aligned to Voyage (approximate).
**Why not delegate the merge to HybridChunker:** its same-heading `merge_peers` over-groups (it
packed 4 tables into one chunk in testing), so we use it only for structure/boundaries and take the
merge + split ourselves. A structure-ignoring global semantic chunker stays an A/B variant.
**Revisit when:** eval shows retrieval-precision issues → tune the token target / A/B a variant.

## 6. Async pipeline — Celery + Redis

**Decision:** Run ingestion as Celery tasks (broker: Redis). **Why:** parsing thousands of PDFs
must not block the web server; gives retries and concurrency. **Alternatives:** RQ / Django-Q /
Dramatiq (lighter, fewer features), or synchronous (simplest, doesn't scale). **Revisit when:**
operational simplicity matters more than features → RQ/Django-Q.

## 7. Original assets — Django media now, object storage later

**Decision:** Store figure/table crops + page images via Django `ImageField` (local `media/`) for
the demo. **Why:** simplest path to "show the original asset." **Revisit when:** production →
S3/MinIO via `django-storages`.

---

*Change log: initialized alongside the ingestion phase kickoff.*
