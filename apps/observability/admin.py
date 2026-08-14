from django.contrib import admin

from .models import QueryTrace, ToolCall


class ToolCallInline(admin.TabularInline):
    model = ToolCall
    extra = 0
    fields = ("step", "tool", "args", "n_results", "latency_ms")
    readonly_fields = fields


@admin.register(QueryTrace)
class QueryTraceAdmin(admin.ModelAdmin):
    list_display = ("created_at", "route", "latency_ms", "n_steps", "abstained", "cost_usd", "query")
    list_filter = ("route", "abstained")
    search_fields = ("query", "answer")
    inlines = [ToolCallInline]


@admin.register(ToolCall)
class ToolCallAdmin(admin.ModelAdmin):
    list_display = ("trace", "step", "tool", "n_results", "latency_ms")
    list_filter = ("tool",)
