"""Chat endpoint (read-path UI).

A plain form POST (full-page render) is the no-JS baseline; when the composer's JS sends the
`X-Chat-Async` header, the same view returns the freshly rendered assistant message as an HTML
partial (JSON-wrapped) so the page swaps it in without a reload. One code path builds the messages;
only the response shape differs — progressive enhancement, not a second implementation.
"""
from __future__ import annotations

import random

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.template.loader import render_to_string

from apps.retrieval.orchestrator import answer_query

from .models import Conversation, Message

# Landing-screen quotes for an empty chat — one is picked at random per page load.
# "Keep thinking" is Anthropic's brand tagline for Claude (verified 2025 campaign).
QUOTES = [
    "Engineering is the closest thing to magic that exists in the world.",
    "Keep thinking.",
    "Make Great Things",
]


def index(request, conversation_id=None):
    conversation = (
        get_object_or_404(Conversation, id=conversation_id) if conversation_id else None
    )
    is_async = request.headers.get("X-Chat-Async") == "1"

    if request.method == "POST":
        text = (request.POST.get("message") or "").strip()
        attachment = request.FILES.get("attachment")
        analysis = request.POST.get("analysis") == "1"  # "Analysis (beta)" toggle
        if text or attachment:
            if conversation is None:
                conversation = Conversation.objects.create(title=(text or attachment.name)[:60])
            # In-session memory: prior turns of THIS conversation (last N exchanges), oldest→newest.
            # Built BEFORE saving the current message, so it excludes this turn.
            n = settings.CONVERSATION_MEMORY_TURNS
            prior = list(conversation.messages.all())[-2 * n:] if n > 0 else []
            history = [{"role": m.role, "text": m.content} for m in prior]
            Message.objects.create(
                conversation=conversation,
                role=Message.Role.USER,
                content=text,
                attachment=attachment,
            )
            # The attachment is stored + displayed but not yet used in retrieval (documented stub).
            result = answer_query(text, history=history, analysis=analysis)
            assistant = Message.objects.create(
                conversation=conversation,
                role=Message.Role.ASSISTANT,
                content=result.text,
                citations=result.citations,
                chart=result.chart_svg or "",         # market_data: trusted SVG (outside nh3)
                market_source=result.market_source or "",
                trace_id=result.trace_id,  # link the audit trace for this answer
            )
            if is_async:
                html = render_to_string("chat/_message.html", {"m": assistant}, request=request)
                return JsonResponse({"conversation_id": str(conversation.id), "html": html})

        if conversation is not None:
            return redirect("chat:conversation", conversation_id=conversation.id)
        return redirect("chat:index")

    context = {
        "conversation": conversation,
        "conversations": Conversation.objects.all()[:20],
        "chat_messages": conversation.messages.all() if conversation else [],
        "analysis_enabled": settings.ANALYSIS_AGENT_ENABLED,  # show the "Analysis (beta)" toggle
        "quote": random.choice(QUOTES),  # rotating landing-screen quote (empty chat)
    }
    return render(request, "chat/index.html", context)
