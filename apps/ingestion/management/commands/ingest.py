"""Ingest a PDF file or a directory of PDFs.

  uv run --group ingestion python manage.py ingest <path> [--force] [--eager]

--eager runs inline (no Celery worker) — simplest for the demo. Requires the `ingestion`
uv group (Docling).
"""
from pathlib import Path

from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Ingest a PDF file or a directory of PDFs into the corpus."

    def add_arguments(self, parser):
        parser.add_argument("path", help="A .pdf file or a directory of .pdf files")
        parser.add_argument("--force", action="store_true", help="Re-ingest even if already present")
        parser.add_argument("--eager", action="store_true", help="Run inline (no Celery worker)")

    def handle(self, *args, **opts):
        from apps.ingestion.pipeline.orchestrator import run_ingest
        from apps.ingestion.tasks import ingest_document

        target = Path(opts["path"])
        pdfs = sorted(target.glob("*.pdf")) if target.is_dir() else [target]
        if not pdfs:
            self.stderr.write(self.style.ERROR(f"No PDFs found at {target}"))
            return

        self.stdout.write(f"Ingesting {len(pdfs)} file(s)...")
        for pdf in pdfs:
            try:
                if opts["eager"]:
                    doc = run_ingest(str(pdf), force=opts["force"])
                    self.stdout.write(self.style.SUCCESS(
                        f"  ✓ {pdf.name} → {doc.ingest_status} "
                        f"({doc.chunks.count()} chunks, {doc.assets.count()} assets, "
                        f"{doc.observations.count()} obs)"
                    ))
                else:
                    ingest_document.delay(str(pdf), opts["force"])
                    self.stdout.write(f"  → queued {pdf.name}")
            except Exception as exc:  # noqa: BLE001
                self.stderr.write(self.style.ERROR(f"  ✗ {pdf.name}: {type(exc).__name__}: {exc}"))
