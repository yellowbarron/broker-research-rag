from __future__ import annotations

import uuid

from django.db import models


class Conversation(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    title = models.CharField(max_length=256, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return self.title or f"Conversation {self.id}"


class Message(models.Model):
    class Role(models.TextChoices):
        USER = "user", "User"
        ASSISTANT = "assistant", "Assistant"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    conversation = models.ForeignKey(
        Conversation, on_delete=models.CASCADE, related_name="messages"
    )
    role = models.CharField(max_length=10, choices=Role.choices)
    content = models.TextField(blank=True)  # may be empty when a message is an attachment only
    # Each element: {"chunk_id": ..., "citation": "UBS, NVDA, Jul 2025, p.14"}.
    citations = models.JSONField(default=list, blank=True)
    # market_data answers: a trusted server-rendered SVG chart + its external source label. Rendered
    # directly (outside the nh3 sanitizer, which strips SVG) — our own output, never model text.
    chart = models.TextField(blank=True)
    market_source = models.CharField(max_length=64, blank=True)
    # Optional user upload (case-study "designed to accept additional formats"). Stored + shown;
    # NOT yet used in retrieval — image-query retrieval (voyage-multimodal-3) is a deferred upgrade.
    attachment = models.FileField(upload_to="uploads/", null=True, blank=True)
    trace = models.ForeignKey(
        "observability.QueryTrace",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="messages",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp")

    class Meta:
        ordering = ["created_at"]

    def __str__(self) -> str:
        return f"{self.role}: {self.content[:50]}"

    @property
    def attachment_name(self) -> str:
        return self.attachment.name.rsplit("/", 1)[-1] if self.attachment else ""

    @property
    def is_image(self) -> bool:
        return bool(self.attachment) and self.attachment.name.lower().endswith(self.IMAGE_EXTS)
