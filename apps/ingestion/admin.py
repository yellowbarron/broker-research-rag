"""Admin registrations — a free inspection UI over the ingested corpus.

Used during the demo to show parsed chunks, extracted observations, and provenance.
"""
from django.contrib import admin

from .models import Asset, Chunk, Document, Metric, Observation


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ("publisher", "doc_type", "publication_date", "ingest_status", "page_count")
    list_filter = ("doc_type", "publisher", "ingest_status")
    search_fields = ("title", "publisher", "source_path", "sha256")
    date_hierarchy = "publication_date"


@admin.register(Chunk)
class ChunkAdmin(admin.ModelAdmin):
    list_display = ("document", "modality", "element_type", "page", "order", "token_count")
    list_filter = ("modality", "document__publisher")
    search_fields = ("content", "summary")
    raw_id_fields = ("document", "parent")


@admin.register(Observation)
class ObservationAdmin(admin.ModelAdmin):
    list_display = (
        "ticker", "metric", "value_num", "value_text", "prior_value_num", "as_of_date",
        "confidence", "document",
    )
    list_filter = ("metric", "ticker")
    search_fields = ("ticker", "value_text")
    raw_id_fields = ("document", "source_chunk")


@admin.register(Asset)
class AssetAdmin(admin.ModelAdmin):
    list_display = ("asset_kind", "figure_label", "document", "page")
    list_filter = ("asset_kind",)
    raw_id_fields = ("document", "chunk")


@admin.register(Metric)
class MetricAdmin(admin.ModelAdmin):
    list_display = ("key", "label", "value_type", "unit", "applies_to")
    list_filter = ("value_type", "applies_to")
