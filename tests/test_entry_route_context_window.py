"""An inference-db route declares the context window its provider states.

agentknit assumes a 400,000-token window when a schema names none and
compacts at 80 % of it: past the real window of the smaller models a
catalog offers. The window is read off the provider's models endpoint, in
whichever of its fields it is stated (each shape below is a real one).
"""

from __future__ import annotations

import io
import json

import pytest

pytest.importorskip("agentknit_tui")

from test_cache_ttl_seconds import load_face  # noqa: E402


@pytest.fixture
def face(monkeypatch):
    from agentknit import inference_db

    face = load_face("agent-kimi-k3-tui-superlean.py")
    # The entry and its key come from agentknit's inference-db; neither the
    # developer's database nor the keyring is read here.
    monkeypatch.setattr(inference_db, "load_entry",
                        lambda entry_id: {"id": entry_id,
                                          "list_models": {"url": f"https://{entry_id}/models"}})
    return face


def _listing(monkeypatch, face, payload, key="k"):
    from agentknit import inference_db
    monkeypatch.setattr(inference_db, "resolve_key", lambda entry: key)

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["auth"] = req.headers.get("Authorization")
        return _Resp(json.dumps(payload).encode())

    monkeypatch.setattr(face.urllib.request, "urlopen", fake_urlopen)
    return seen


def test_mistral_states_the_window_as_max_context_length(monkeypatch, face):
    seen = _listing(monkeypatch, face, {"object": "list", "data": [
        {"id": "mistral-large-4", "max_context_length": 1048576},
        {"id": "mistral-small-latest", "max_context_length": 262144},
    ]})
    assert face._declared_context_window("mistral", "mistral-small-latest") == 262144
    assert seen["url"] == "https://mistral/models"
    assert seen["auth"] == "Bearer k"  # the key never leaves the request header


def test_openrouter_and_kimi_state_it_as_context_length(monkeypatch, face):
    _listing(monkeypatch, face, {"data": [
        {"id": "openai/gpt-4o", "context_length": 128000},
        {"id": "kimi/k3-256k", "context_length": 262144},
    ]})
    assert face._declared_context_window("openrouter", "openai/gpt-4o") == 128000
    assert face._declared_context_window("kimi-coding", "kimi/k3-256k") == 262144


def test_opencode_states_it_as_limit_context(monkeypatch, face):
    # OpenCode Zen answers a bare list, not an {"object": "list", "data": ...}.
    _listing(monkeypatch, face, [
        {"id": "nemotron-3.5-lightning-free", "limit": {"context": 262144, "output": 262144}},
    ])
    assert face._declared_context_window("opencode-zen", "nemotron-3.5-lightning-free") == 262144


def test_a_provider_that_states_no_window_falls_back_to_the_measured_one(monkeypatch, face):
    """luj lists deepseek-v4.1-flash without a window; the window measured
    against the provider is declared then."""
    _listing(monkeypatch, face, {"data": [{"id": "deepseek-v4.1-flash", "owned_by": "luj"}]})
    assert face._declared_context_window("luj", "deepseek-v4.1-flash") is None
    _plain_spec(monkeypatch, face)
    schema = face._build_entry_schema("luj", "deepseek-v4.1-flash")
    assert schema["context_window"] == 1_048_576


def test_a_model_with_neither_a_stated_nor_a_measured_window_leaves_agentknits_default(
        monkeypatch, face):
    """Gemini, Hugging Face and the superleanai chat proxy list models
    without a window, and no window is measured for their models: the schema
    then names none and agentknit's own default applies."""
    _listing(monkeypatch, face, {"data": [{"id": "models/gemini-2.5-flash"}]})
    assert face._declared_context_window("gemini", "models/gemini-2.5-flash") is None
    _plain_spec(monkeypatch, face)
    schema = face._build_entry_schema("gemini", "models/gemini-2.5-flash")
    assert "context_window" not in schema


def test_the_measured_window_matches_a_family_and_its_dated_ids():
    measured = load_face("agent-kimi-k3-tui-superlean.py")._measured_context_window
    assert measured("deepseek-v4.1-flash") == 1_048_576
    assert measured("deepseek-v4.1-flash-1214") == 1_048_576  # a dated id of the family
    assert measured("deepseek-flash") == 1_048_576
    # A longer name that merely starts with a family's is another model.
    assert measured("deepseek-v4.1-flashy") is None
    assert measured("deepseek-v4-pro") is None
    assert measured("gpt-4o") is None


def test_a_window_the_provider_states_wins_over_the_measured_one(monkeypatch, face):
    """The provider's own figure is the authority; the table is for when it
    states none."""
    # A figure other than the table's tells the two apart.
    _listing(monkeypatch, face, {"data": [{"id": "deepseek/deepseek-v4.1-flash",
                                           "context_length": 1_000_000}]})
    assert face._declared_context_window("openrouter", "deepseek/deepseek-v4.1-flash") == 1_000_000
    _plain_spec(monkeypatch, face)
    schema = face._build_entry_schema("openrouter", "deepseek/deepseek-v4.1-flash")
    assert schema["context_window"] == 1_000_000


def test_an_unlisted_model_or_an_unreachable_list_leaves_the_default(monkeypatch, face):
    _listing(monkeypatch, face, {"data": [{"id": "other", "context_length": 128000}]})
    assert face._declared_context_window("openrouter", "openai/gpt-4o") is None

    def refuse(req, timeout=None):
        raise OSError("connection refused")

    monkeypatch.setattr(face.urllib.request, "urlopen", refuse)
    assert face._declared_context_window("openrouter", "openai/gpt-4o") is None


def test_an_entry_without_a_models_endpoint_is_not_asked(monkeypatch, face):
    from agentknit import inference_db
    monkeypatch.setattr(inference_db, "load_entry", lambda entry_id: {"id": entry_id})
    asked = []
    monkeypatch.setattr(face.urllib.request, "urlopen", lambda req, timeout=None: asked.append(req))
    assert face._declared_context_window("superleanai-kimi", "k3") is None
    assert asked == []


def _plain_spec(monkeypatch, face) -> None:
    """load_specification reads the developer's inference-db; stand it out."""
    monkeypatch.setattr(face.agentknit, "load_specification",
                        lambda model, inference_db: {"model": model, "endpoint": "https://x/v1",
                                                     "inference_db": inference_db})


def test_the_schema_declares_the_stated_window(monkeypatch, face):
    _listing(monkeypatch, face, {"data": [{"id": "anthropic/claude-haiku-4.5", "context_length": 200000}]})
    _plain_spec(monkeypatch, face)
    schema = face._build_entry_schema("openrouter", "anthropic/claude-haiku-4.5")
    assert schema["context_window"] == 200000
    assert schema["display_name"] == "anthropic/claude-haiku-4.5 via openrouter"
    # agentknit derives the trigger from the window: the schema names none.
    assert "compaction_trigger_tokens" not in schema
