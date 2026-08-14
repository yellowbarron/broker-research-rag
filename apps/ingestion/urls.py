from django.urls import path

from . import views

app_name = "ingestion"

urlpatterns = [
    path("", views.center, name="center"),
    path("upload/", views.upload, name="upload"),
    path("status/", views.status, name="status"),
]
