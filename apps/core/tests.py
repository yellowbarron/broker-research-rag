"""Offline tests for the provider seam — no API keys, no database."""
from types import SimpleNamespace

from apps.core.providers.embeddings import StubEmbeddingProvider
from apps.core.providers.llm import (
    AnthropicLLMProvider,
    StubLLMProvider,
    _repair_tool_input,
)


def test_stub_embeddings_have_correct_dim_and_are_deterministic():
    provider = StubEmbeddingProvider(dim=1024)
    v1 = provider.embed_texts(["hello world"])
    v2 = provider.embed_texts(["hello world"])
    assert len(v1) == 1
    assert len(v1[0]) == 1024
    assert v1 == v2  # same input => same vector (reproducible)
    assert provider.embed_texts(["a"])[0] != provider.embed_texts(["b"])[0]


def test_stub_llm_answer_is_nonempty_string():
    # Config-independent: test the stub directly (the factory's choice depends on .env).
    answer = StubLLMProvider().answer("What is UBS's price target for NVDA?")
    assert isinstance(answer, str) and answer  # honest, non-empty placeholder


# --------------------------------------------------------- stringified tool-payload repair (Bug 1)
# Regression guard: Claude intermittently returns structured output as the whole arguments object
# serialized into ONE string field. Unrepaired, synthesis iterates a string (not claims) and hard-
# refuses a question it CAN answer. These lock in the deterministic recovery. Payloads below are the
# exact malformed shapes captured live from claude-sonnet-5 on the synthesis tool.
def test_repair_recovers_object_tail_stringified_payload():
    # The captured shape: value is the object "tail" — valid once `{"claims":` is restored.
    inner = ('[{"text":"NVDA Q2 rev $46.7B","sources":[1,2]}],'
             '"limitations":"","sufficient_context":true}')
    out = _repair_tool_input({"claims": inner})
    assert isinstance(out["claims"], list) and len(out["claims"]) == 1
    assert out["claims"][0]["sources"] == [1, 2]
    assert out["sufficient_context"] is True  # the swallowed sibling fields are recovered too


def test_repair_recovers_array_only_stringified_payload():
    out = _repair_tool_input({"claims": '[{"text":"x","sources":[3]}]'})
    assert isinstance(out["claims"], list) and out["claims"][0]["text"] == "x"


def test_repair_passes_through_wellformed_payload():
    good = {"claims": [{"text": "x", "sources": [1]}], "limitations": "",
            "sufficient_context": True}
    assert _repair_tool_input(good) == good  # already valid → untouched


def test_repair_ignores_plain_string_field():
    # A legitimate single-field string output (e.g. a rewritten query) must not be mangled.
    spec = {"search_query": "nvda price target"}
    assert _repair_tool_input(spec) == spec


def test_extract_repairs_stringified_payload_end_to_end():
    # Wire the repair into extract() with a fake SDK message — proves the seam applies it offline.
    prov = AnthropicLLMProvider(api_key="test-key")
    inner = ('[{"text":"NVDA GM 60.5%","sources":[1]}],'
             '"limitations":"June-Sept 2025","sufficient_context":true}')
    msg = SimpleNamespace(
        content=[SimpleNamespace(type="tool_use", input={"claims": inner})],
        usage=SimpleNamespace(input_tokens=5, output_tokens=7),
    )
    prov._client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: msg))
    out = prov.extract(tool={"name": "answer_from_sources"}, content=[])
    assert isinstance(out["claims"], list) and out["claims"][0]["text"] == "NVDA GM 60.5%"
    assert out["limitations"] == "June-Sept 2025"
