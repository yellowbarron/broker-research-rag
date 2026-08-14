"""Observability models — the always-on trace layer (self-contained, no external vendor).

Every query becomes a QueryTrace; every agent tool call becomes a ToolCall. This captures
both software metrics (latency, tokens, cost) and quality metrics (abstention, steps), and
makes the agent's decisions auditable — a prerequisite for trusting an agentic system.
"""
from __future__ import annotations

import uuid

from django.db import models


class QueryTrace(models.Model):
    """One end-to-end query execution."""

    class Route(models.TextChoices):
        FAST_PATH = "fast_path", "Fast path (deterministic)"
        COMPARATIVE = "comparative", "Comparative (decomposed)"
        MARKET = "market", "Market data (prices)"
        SYSTEM = "system", "System / help (guide)"
        ANALYSIS = "analysis", "Analysis agent (grounded)"
        AGENT = "agent", "Agent loop"
        STUB = "stub", "Stub"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    query = models.TextField()
    route = models.CharField(max_length=16, choices=Route.choices, blank=True)
    answer = models.TextField(blank=True)
    abstained = models.BooleanField(default=False)
    n_steps = models.PositiveIntegerField(default=0)
    latency_ms = models.PositiveIntegerField(default=0)
    input_tokens = models.PositiveIntegerField(default=0)
    output_tokens = models.PositiveIntegerField(default=0)
    cost_usd = models.DecimalField(max_digits=10, decimal_places=6, default=0)
    error = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.route or '?'} · {self.latency_ms}ms · {self.query[:40]}"


class ToolCall(models.Model):
    """One tool invocation within a QueryTrace (a single agent step)."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    trace = models.ForeignKey(QueryTrace, on_delete=models.CASCADE, related_name="tool_calls")
    step = models.PositiveIntegerField(default=0)
    tool = models.CharField(max_length=64)
    args = models.JSONField(default=dict, blank=True)
    result_summary = models.TextField(blank=True)
    n_results = models.PositiveIntegerField(default=0)
    latency_ms = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["trace", "step"]

    def __str__(self) -> str:
        return f"step {self.step}: {self.tool}"
