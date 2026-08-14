"""LLM providers.

`answer` is free-text synthesis; `extract` is structured output via tool use (the strict-schema
mechanism the ingestion pipeline relies on). Both stay behind this seam so the pipeline and the
future orchestrator never import a vendor SDK directly.
"""
from __future__ import annotations

import json
from typing import Protocol, runtime_checkable

from django.conf import settings


def _repair_tool_input(raw: dict) -> dict:
    """Recover a tool payload the model stringified into its first field.

    Claude occasionally emits structured output as, e.g., ``{"claims": "[{...}],\"limitations\":
    ...}"}`` — the whole arguments object serialized into ONE field as a string — instead of a
    real object. Left as-is a caller iterating ``raw["claims"]`` walks characters, not claims, and
    silently drops everything (observed live ~40-60% of synthesis calls → a false "not found"
    refusal). Reconstruct the object deterministically; a no-op on well-formed input.

    Two malformed shapes are handled: the value is the full array (``"[...]"``) or the object
    "tail" (``"[...],\"limitations\":...}"``, which becomes valid once the leading ``{"key":`` is
    restored). Guarded to only touch a single-field payload whose value looks like JSON, so normal
    string outputs (a rewritten query, a rating) pass through untouched.
    """
    if len(raw) != 1:
        return raw
    (key, value), = raw.items()
    if not (isinstance(value, str) and value.lstrip()[:1] in "[{"):
        return raw
    for candidate in (value, '{"' + key + '":' + value):
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {key: parsed}
    return raw


@runtime_checkable
class LLMProvider(Protocol):
    # Usage {input_tokens, output_tokens} of the most recent call — read by the read-path
    # orchestrator to fill QueryTrace tokens/cost. Reset per call; not thread-safe by design
    # (one provider instance per request in the single-shot pipeline).
    last_usage: dict

    def answer(self, query: str, context: str = "") -> str: ...

    def extract(self, *, tool: dict, content: list, model: str | None = None) -> dict: ...


class StubLLMProvider:
    """Offline placeholder — safe for non-LLM paths, honest about its limits."""

    last_usage: dict = {"input_tokens": 0, "output_tokens": 0}

    def answer(self, query: str, context: str = "") -> str:
        return (
            "🚧 The retrieval + tool-using agent aren't wired yet (Phase-1 scaffold), so I "
            "can't answer from the corpus. Once ingestion and the orchestrator land, this "
            "returns a synthesized, cited answer — or an explicit 'not found in the corpus'."
        )

    def extract(self, *, tool: dict, content: list, model: str | None = None) -> dict:
        raise RuntimeError(
            "Structured extraction needs a real LLM (set LLM_PROVIDER=anthropic) or a test "
            "fake — the stub cannot fabricate schema-valid data."
        )


class AnthropicLLMProvider:
    """Real Claude provider: free-text `answer` + structured `extract` (forced tool use)."""

    MODELS = {"smart": "claude-sonnet-5", "cheap": "claude-haiku-4-5-20251001"}

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is empty; set LLM_PROVIDER=stub to run offline.")
        self._api_key = api_key
        self._client = None
        self.last_usage: dict = {"input_tokens": 0, "output_tokens": 0}

    def _anthropic(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client

    def _record_usage(self, msg) -> None:
        u = getattr(msg, "usage", None)
        self.last_usage = {
            "input_tokens": getattr(u, "input_tokens", 0) or 0,
            "output_tokens": getattr(u, "output_tokens", 0) or 0,
        }

    # No `temperature` is sent: Claude 5 rejects it (400). Determinism comes from forced tool use +
    # fixed schemas + stable prompts. See doc/tasks.md learnings.
    def answer(self, query: str, context: str = "") -> str:
        body = f"Context:\n{context}\n\nQuestion: {query}" if context else query
        msg = self._anthropic().messages.create(
            model=self.MODELS["smart"],
            max_tokens=1024,
            messages=[{"role": "user", "content": body}],
        )
        self._record_usage(msg)
        return "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")

    def extract(self, *, tool: dict, content: list, model: str | None = None) -> dict:
        """Force a call to `tool` and return its (API-schema-validated) input dict."""
        msg = self._anthropic().messages.create(
            model=model or self.MODELS["smart"],
            max_tokens=4096,
            tools=[tool],
            tool_choice={"type": "tool", "name": tool["name"]},
            messages=[{"role": "user", "content": content}],
        )
        self._record_usage(msg)
        for block in msg.content:
            if getattr(block, "type", None) == "tool_use":
                return _repair_tool_input(dict(block.input))
        raise RuntimeError(f"No tool_use block returned for tool '{tool['name']}'.")


def get_llm_provider() -> LLMProvider:
    """Factory: pick the provider named by settings.LLM_PROVIDER."""
    if settings.LLM_PROVIDER == "anthropic":
        return AnthropicLLMProvider(settings.ANTHROPIC_API_KEY)
    return StubLLMProvider()
