"""Write-path models: the corpus and its retrievable units.

Field spec + metadata model live in doc/mvp.md (§2, §2a). Every chunk carries enough provenance
({publisher, doc_type, publication_date, page, section_headings}) to hard-filter and cite back to
the exact page of the source PDF. Observation / Metric / Security are SHELVED (doc/tasks.md D13):
kept in the tree for the design-journal record, not populated in the vector + metadata MVP.
"""
from __future__ import annotations

import uuid
from pathlib import Path

from django.db import models
from pgvector.django import HnswIndex, VectorField

# Must match settings.EMBED_DIM and the embedding model's output dimensionality.
# Literal constant because VectorField needs it at migration time.
EMBED_DIM = 1024


# --- Controlled vocabularies (see doc/mvp.md §2a) ---
class DocType(models.TextChoices):
    SELL_SIDE = "sell_side", "Sell-side"   # research written by a bank/broker
    CORPORATE = "corporate", "Corporate"   # material issued by the company itself
    UNKNOWN = "unknown", "Unknown"         # unattributed — stays searchable, excluded from hard filters


class Modality(models.TextChoices):
    TEXT = "text", "Text"
    TABLE = "table", "Table"
    FIGURE = "figure", "Figure"


class IngestStatus(models.TextChoices):
    PENDING = "pending", "Pending"
    PARSING = "parsing", "Parsing"
    CHUNKING = "chunking", "Chunking"
    EMBEDDING = "embedding", "Embedding"
    DONE = "done", "Done"
    ERROR = "error", "Error"


class AssetKind(models.TextChoices):
    CHART = "chart", "Chart"
    TABLE = "table", "Table"
    PHOTO = "photo", "Photo"
    LOGO = "logo", "Logo"


class Document(models.Model):
    """One source PDF — a sell-side note or a corporate document.

    Carries the 3 doc-level metadata fields (publisher, doc_type, publication_date). The other 2
    of the 5-field model (page_no, section_headings) live per-Chunk. See doc/mvp.md §2, §2a.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    source_path = models.CharField(max_length=1024)
    sha256 = models.CharField(max_length=64, unique=True, db_index=True)
    title = models.CharField(max_length=512, blank=True)
    publisher = models.CharField(max_length=128, blank=True, db_index=True)  # canonical firm, or "" if unknown
    doc_type = models.CharField(
        max_length=16, choices=DocType.choices, default=DocType.UNKNOWN, db_index=True
    )
    publication_date = models.DateField(null=True, blank=True, db_index=True)  # page-1 scan → PDF CreationDate fallback
    page_count = models.PositiveIntegerField(default=0)  # from the PDF, never the filename
    ingest_status = models.CharField(
        max_length=16, choices=IngestStatus.choices, default=IngestStatus.PENDING
    )
    ingest_error = models.TextField(blank=True)
    classification = models.JSONField(default=dict, blank=True)  # page-1 scan audit (raw + final + flags)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(fields=["publisher", "publication_date"]),
            models.Index(fields=["doc_type"]),
        ]
        ordering = ["-publication_date"]

    @property
    def display_name(self) -> str:
        """Human label for the corpus UI: the title if set, else the source filename."""
        return self.title or Path(self.source_path).name

    def __str__(self) -> str:
        return f"{self.publisher or '?'} · {self.doc_type} · {self.publication_date or 'n.d.'} · {self.title[:40]}"


class Chunk(models.Model):
    """A retrievable unit: a text block, a serialized table, or a figure caption."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="chunks")
    modality = models.CharField(max_length=8, choices=Modality.choices, default=Modality.TEXT)
    element_type = models.CharField(max_length=32, blank=True)  # raw Docling label (fidelity)
    section_headings = models.JSONField(default=list, blank=True)  # heading breadcrumb (Docling hierarchy)
    page = models.PositiveIntegerField()  # 1-indexed page (provenance)
    bbox = models.JSONField(null=True, blank=True)  # [x0, y0, x1, y1] region on the page
    content = models.TextField()  # text, serialized table (MD), or figure caption
    summary = models.TextField(blank=True)  # LLM summary (esp. tables/figures)
    embedding = VectorField(dimensions=EMBED_DIM, null=True, blank=True)
    token_count = models.PositiveIntegerField(default=0)
    order = models.PositiveIntegerField(default=0)  # reading order within the document
    parent = models.ForeignKey(  # parent/child for big tables (field now, splitting logic deferred)
        "self", on_delete=models.SET_NULL, null=True, blank=True, related_name="children"
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [
            HnswIndex(
                name="chunk_embedding_hnsw",
                fields=["embedding"],
                m=16,
                ef_construction=64,
                opclasses=["vector_cosine_ops"],
            ),
            models.Index(fields=["document", "page"]),
            models.Index(fields=["modality"]),
        ]
        ordering = ["document", "order"]

    def citation(self) -> str:
        """Render provenance like 'UBS, Jul 2025, p.14'."""
        d = self.document
        date = d.publication_date.strftime("%b %Y") if d.publication_date else "n.d."
        return f"{d.publisher or '?'}, {date}, p.{self.page}"

    def __str__(self) -> str:
        return f"[{self.modality}] {self.citation()}"


class Asset(models.Model):
    """An original visual asset (figure/table crop or full page image)."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="assets")
    chunk = models.ForeignKey(
        Chunk, on_delete=models.SET_NULL, null=True, blank=True, related_name="assets"
    )
    asset_kind = models.CharField(max_length=16, choices=AssetKind.choices, default=AssetKind.CHART)
    figure_label = models.CharField(max_length=32, blank=True)  # "Figure 32"
    page = models.PositiveIntegerField()
    bbox = models.JSONField(null=True, blank=True)
    image = models.ImageField(upload_to="assets/", null=True, blank=True)
    caption = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self) -> str:
        return f"{self.asset_kind} · doc={self.document_id} · p.{self.page}"


# ======================================================================================
# SHELVED (doc/tasks.md D13): the structured-facts layer. Not populated in the vector +
# metadata MVP — kept in the tree for the design-journal record. Do not build on these
# without re-opening the metric-ontology work (doc/mvp.md §1, §8).
# ======================================================================================
class Metric(models.Model):
    """Registry of tracked metrics — a controlled vocabulary, human-defined. SHELVED (see above)."""

    class ValueType(models.TextChoices):
        NUMERIC = "numeric", "Numeric"
        CATEGORICAL = "categorical", "Categorical"

    class AppliesTo(models.TextChoices):
        SELLSIDE = "sellside", "Sell-side only"
        ISSUER = "issuer", "Issuer only"
        ANY = "any", "Any publisher"

    key = models.CharField(max_length=32, primary_key=True)  # "price_target"
    label = models.CharField(max_length=64)  # "Price Target"
    value_type = models.CharField(max_length=16, choices=ValueType.choices)
    unit = models.CharField(max_length=16, blank=True)  # USD, x, %, rating-scale
    applies_to = models.CharField(max_length=16, choices=AppliesTo.choices, default=AppliesTo.ANY)
    description = models.TextField(blank=True)

    def __str__(self) -> str:
        return self.key


class Observation(models.Model):
    """A metric value AS STATED in a document (was `Fact`). The quantitative spine.

    Sparse: a document contributes only the metrics it actually contains. Revisions / series /
    comparisons are derived at query time from these observations — never stored (see doc/schema.md).
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="observations")
    ticker = models.CharField(max_length=16, db_index=True)  # subject of the metric
    metric = models.CharField(max_length=32, db_index=True)  # registry key: price_target|rating|...
    value_num = models.DecimalField(max_digits=18, decimal_places=4, null=True, blank=True)
    value_text = models.CharField(max_length=128, blank=True)  # e.g. rating "Buy"
    currency = models.CharField(max_length=8, blank=True)
    unit = models.CharField(max_length=16, blank=True)  # USD, x, %, USD/sh
    period = models.CharField(max_length=16, blank=True)  # fiscal period for estimates, "01/28e"
    as_of_date = models.DateField(null=True, blank=True, db_index=True)  # usually publish_date
    prior_value_num = models.DecimalField(  # doc-stated prior ("$170 prior") — cross-check/backfill
        max_digits=18, decimal_places=4, null=True, blank=True
    )
    page = models.PositiveIntegerField(null=True, blank=True)
    source_chunk = models.ForeignKey(
        Chunk, on_delete=models.SET_NULL, null=True, blank=True, related_name="observations"
    )
    confidence = models.FloatField(default=1.0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [models.Index(fields=["ticker", "metric", "as_of_date"])]
        ordering = ["ticker", "metric", "as_of_date"]

    def __str__(self) -> str:
        value = self.value_num if self.value_num is not None else self.value_text
        return f"{self.ticker} {self.metric}={value} @{self.as_of_date or 'n.d.'}"


class Security(models.Model):
    """Known-universe ticker registry: a canonical symbol + its aliases.

    Powers ticker normalization (RIC/Bloomberg/name → canonical) so the same name from
    different publishers collapses to one series, and unknown tickers are flagged.
    """

    symbol = models.CharField(max_length=16, primary_key=True)  # canonical, e.g. "NVDA"
    name = models.CharField(max_length=128)
    aliases = models.JSONField(default=list, blank=True)  # ["NVDA.O", "NVDA US", ...]
    active = models.BooleanField(default=True)

    class Meta:
        verbose_name_plural = "Securities"
        ordering = ["symbol"]

    def __str__(self) -> str:
        return f"{self.symbol} ({self.name})"
