"""Enable the pgvector extension before any VectorField table is created.

Hand-written and marked initial so the subsequent auto-generated models migration
depends on it — guaranteeing `CREATE EXTENSION vector` runs first.
"""
from django.db import migrations
from pgvector.django import VectorExtension


class Migration(migrations.Migration):
    initial = True

    dependencies: list = []

    operations = [
        VectorExtension(),
    ]
