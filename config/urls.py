from django.conf import settings
from django.contrib import admin
from django.urls import include, path, re_path
from django.views.static import serve as serve_media

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("apps.chat.urls")),
    path("ingestion/", include("apps.ingestion.urls")),
    path("metrics/", include("apps.observability.urls")),
]

# Serve user media (on-demand page-image renders for the "get doc" drawer, figure/table crops,
# uploaded PDFs). Kept DEBUG-independent so the drawer still works when the containerized stack
# runs with DEBUG=False. Django-served media is fine for this single-node demo; production would
# front it with nginx or an object store (see config/settings/prod.py).
urlpatterns += [
    re_path(r"^media/(?P<path>.*)$", serve_media, {"document_root": settings.MEDIA_ROOT}),
]
