"""Dump one document's full ingestion result for manual review.

    uv run python manage.py inspect_doc UBS
    uv run python manage.py inspect_doc "cognac" --preview 300

Matches `query` against publisher / title / sha (substring). Also browsable in the Django
admin at /admin/ingestion/.
"""
from collections import Counter

from django.core.management.base import BaseCommand, CommandError
from django.db.models import Q

from apps.ingestion.models import Document


class Command(BaseCommand):
    help = "Dump a document's metadata + observations + assets + chunks for review."

    def add_arguments(self, parser):
        parser.add_argument("query", help="substring of publisher / title / sha")
        parser.add_argument("--preview", type=int, default=0,
                            help="truncate each chunk to N chars (0 = full content)")

    def handle(self, *args, query, preview, **opts):
        qs = Document.objects.filter(
            Q(publisher__icontains=query) | Q(title__icontains=query) | Q(sha256__startswith=query)
        )
        if not qs.exists():
            raise CommandError(f"no document matches {query!r}")
        if qs.count() > 1:
            self.stdout.write(f"{qs.count()} matches — showing the first:")
            for d in qs:
                self.stdout.write(f"    {d.publisher} | {d.title[:56]}")
            self.stdout.write("")

        d = qs.first()
        w = self.stdout.write
        w("=" * 78)
        w(f"{d.publisher or '?'} — {d.title or '(no title)'}")
        w(f"doc_type={d.doc_type}  publication_date={d.publication_date}  pages={d.page_count}  status={d.ingest_status}")
        w(f"sha={d.sha256[:12]}  source={d.source_path}")
        if d.classification:
            w(f"classification={d.classification}")

        w("-" * 78)
        w(f"ASSETS ({d.assets.count()}):")
        for a in d.assets.all().order_by("page"):
            w(f"  [{a.asset_kind}] p{a.page} {a.figure_label!r} :: {(a.caption or '')[:90]}")

        w("-" * 78)
        chunks = d.chunks.all().order_by("order")
        w(f"CHUNKS ({chunks.count()}) {dict(Counter(chunks.values_list('modality', flat=True)))}:")
        for c in chunks:
            body = c.summary or c.content
            if preview:
                body = body[:preview].replace("\n", " ")
            head = " › ".join(c.section_headings) if c.section_headings else ""
            w(f"\n  #{c.order} p{c.page} [{c.modality}/{c.element_type}] {head}")
            w(f"  {body}")
