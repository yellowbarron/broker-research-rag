from django.urls import path

from . import sources, views

app_name = "chat"

urlpatterns = [
    path("", views.index, name="index"),
    path("c/<uuid:conversation_id>/", views.index, name="conversation"),
    # Citation "open source page" drawer — resolve + render a source PDF page by UUID.
    path("source/<uuid:chunk_id>/manifest/", sources.source_manifest, name="source_manifest"),
    path("source/<uuid:doc_id>/page/<int:page>.png", sources.source_page, name="source_page"),
]
