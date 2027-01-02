"""The picker offers the ChatGPT (Codex) plan, one route per current model of Codex's own list."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("agentknit_tui")

from test_cache_ttl_seconds import load_face  # noqa: E402


@pytest.fixture
def face(monkeypatch, tmp_path):
    face = load_face("agent-kimi-k3-tui-superlean.py")
    cache = tmp_path / "models_cache.json"
    cache.write_text(json.dumps({"models": [
        {"slug": "gpt-6.1-terra", "context_window": 500000, "visibility": "list"},
        {"slug": "gpt-6.1-sol", "context_window": 500000, "visibility": "list"},
        {"slug": "gpt-6-sol", "context_window": 272000, "visibility": "list"},
        {"slug": "codex-auto-review", "context_window": 272000, "visibility": "hide"},
    ]}))
    monkeypatch.setattr(face, "CODEX_MODELS_CACHE", str(cache))
    return face


def test_the_filter_finds_the_current_models_of_the_plan(face):
    routes = face._route_choices()
    found = [routes[i] for i in face._matching_routes(routes, "openai-codex-plan", {})]
    assert [face._route_key(r) for r in found] == ["codex:gpt-6.1-terra", "codex:gpt-6.1-sol"]
    assert face._route_label(found[0]) == "openai-codex-plan · gpt-6.1-terra (subscription)"
    assert face._session_items(found[0], None) == {}


def test_schema_runs_the_command_with_the_model_and_its_window(face, monkeypatch, tmp_path):
    command = tmp_path / "openai-completions.py"
    command.write_text("")
    monkeypatch.setattr(face, "CODEX_COMMAND", str(command))
    schema = face._build_codex_schema("gpt-6.1-sol", 500000)
    assert schema["command"] == [str(command), "--model", "gpt-6.1-sol"]
    assert (schema["model"], schema["context_window"]) == ("gpt-6.1-sol", 500000)


def test_without_a_list_one_model_remains(face, monkeypatch, tmp_path):
    monkeypatch.setattr(face, "CODEX_MODELS_CACHE", str(tmp_path / "absent"))
    assert face._codex_models() == {"gpt-6.1-terra": 500000}
