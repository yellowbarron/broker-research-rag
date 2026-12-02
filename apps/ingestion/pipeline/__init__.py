"""Ingestion pipeline (write path) — vector + metadata.

    parse → page-1 classify (metadata) → two-stage chunk (tables/charts captioned) → embed.
See doc/decisions.md for the full design.
"""
