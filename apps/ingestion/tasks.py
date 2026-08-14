"""Celery tasks for the async ingestion pipeline (write path)."""
from celery import shared_task


@shared_task
def ping() -> str:
    """Health check — proves the worker and broker are connected."""
    return "pong"


@shared_task
def ingest_document(path: str, force: bool = False) -> str:
    """Ingest one PDF (parse → extract → chunk → embed). Returns the Document id."""
    from apps.ingestion.pipeline.orchestrator import run_ingest

    return str(run_ingest(path, force=force).id)
