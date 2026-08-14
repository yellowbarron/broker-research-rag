# Scaling & data storage

**Purpose.** How the storage design evolves from the MVP (built for the brief's "thousands of
documents") to mass scale (~100k files in mixed formats). Answers the case study's **Data Storage**
choice and the **System design → Scalability** assessment criterion. The short version: *"a database"
is not one thing, the MVP deliberately collapses several stores into one for clarity, and scaling is
a sequence of well-signposted extractions — each triggered by a measured limit, not a guess.*

---

## 1. The reframe: "a database" is a stack of specialized stores

A production RAG system separates data by its **shape** and **access pattern**. What we ship
collapses several of these tiers into one Postgres instance (pgvector is a Postgres *extension*, not
a separate database) plus Redis — a deliberate MVP simplification the brief rewards ("reduce
complexity in favor of clarity"). Scaling to 100k files is mostly about **un-collapsing** them.

| Data (its shape) | Store type | What the MVP uses | What scales to 100k+ |
|---|---|---|---|
| Raw files — PDF, XLSX, PPTX, images, *any format* | **Object / blob store** | local `pdf_doc/` + `media/` (bind mounts) | **S3 / GCS / Azure Blob** — cheap, ~infinite, versioned; the DB stores only the key |
| Document + chunk **metadata**, provenance, query traces | **Relational (OLTP)** | Postgres | **Postgres** (same, managed RDS/Cloud SQL) — still the source of truth |
| **Embeddings** + similarity (ANN) search | **Vector index** | pgvector (HNSW) *inside* Postgres | pgvector into low millions; then a **dedicated vector DB** |
| **Keyword / lexical** (BM25) | **Inverted index** | `rank_bm25`, in-memory, per-process | **OpenSearch / Elasticsearch**, or Postgres FTS as a middle step |
| Broker / cache / sessions | **In-memory KV** | Redis (Celery broker) | Redis (same, managed) |

The "vector database we practiced" is therefore **one tier of five**. We simply run the vector tier
and the relational tier in the *same* Postgres — a feature at small scale (one store, real joins
between metadata and vectors, transactional writes), and something you split later.

---

## 2. The scaling math — what actually breaks, and in what order

100k docs × ~40 chunks/doc ≈ **4 million chunks/vectors**. At 1024-dim `float32` that is ~16 GB of
raw vectors *before* index-graph overhead (often 1.5–2×). Ordered by what breaks **soonest**:

1. **In-memory BM25 breaks first.** `apps/retrieval/channels/bm25.py` builds the entire index in
   each process's RAM and rebuilds it per worker — fine at the current 1,407 chunks, hopeless at 4M.
   It also isn't refreshed after ingestion (a freshly ingested doc misses the keyword channel until
   the process restarts). **First thing to move** → a real on-disk, sharded inverted index
   (OpenSearch/Elasticsearch), or Postgres full-text search as a cheaper interim step.
2. **Local disk breaks second.** 100k PDFs plus page-image renders will not fit on a container's
   disk. **Object store becomes mandatory** — raw files → S3; the DB keeps the object key; page
   renders go to S3 too (keyed by `doc + page`, so citations still resolve).
3. **pgvector is fine into the low millions, then reconsider.** HNSW in pgvector
   (`apps/ingestion/models.py`: `m=16`, `ef_construction=64`, cosine) handles a few million vectors
   on a well-provisioned box, but index-build time, RAM, and p99 latency under concurrent load get
   harder. Past that — or when you need high QPS, fast *filtered* ANN, horizontal sharding, or
   frequent re-indexing — a **dedicated vector DB** (Qdrant, Milvus, Weaviate, Vespa, or managed
   Pinecone) earns its added operational complexity.

---

## 3. "Different formats" is a *pipeline* problem, not a storage problem

This is the key insight, and it maps directly onto the brief's "normalize it into a single retrieval
space." Format and scale are **independent** concerns:

- **Raw bytes of any format** (PDF, XLSX, PPTX, DOCX, PNG…) sit untouched in the **object store**.
  Storage is format-agnostic.
- A **format-specific parser** turns each into the *same* chunk schema —
  `{content, embedding, metadata, page/figure provenance}`. Docling already covers
  PDF/DOCX/PPTX/XLSX/HTML; a new format means adding a *loader*, not a new database.
- Everything downstream (metadata DB, vector index, keyword index) only ever sees **normalized
  chunks**. Adding a format never touches the storage design.

---

## 4. Decision framework (what to reach for, and when)

- **Default: keep Postgres + pgvector as long as it holds.** One store, transactional, joins
  metadata + vectors, operationally simple. Correct for the brief's "thousands," and often into the
  low millions. *Don't add a distributed vector DB before you've measured pgvector failing.*
- **Graduate the keyword index off in-memory BM25 early** — it is the first bottleneck.
- **Add an object store as soon as you're past a demo** — cheap, and it removes the biggest wall.
- **Split out a dedicated vector DB only when a real limit binds** (QPS, vector count, re-index cost,
  filtered-ANN latency) — not preemptively.

**The one-liner for the interview:** *"The MVP runs four logical stores inside two processes
(Postgres + Redis) on purpose; scaling to 100k is a sequence of signposted extractions — object
store, then keyword index, then possibly a dedicated vector DB — each triggered by a measured limit,
not a guess."*

---

## 5. What stays constant at any scale

- **Provenance / citations.** Page and figure references live in the metadata DB; page renders live
  in the object store keyed by `doc + page`. Citations remain real by construction regardless of
  store count — the trust guarantee does not depend on the storage tier.
- **The normalized chunk is the interface.** Every store above is wired to the same
  `{content, embedding, metadata, provenance}` unit, which is why formats and scale can be tackled
  independently.
