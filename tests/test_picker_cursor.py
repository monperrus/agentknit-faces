"""The picker offers the Cursor subscription, served through the local shim."""

from __future__ import annotations

import sys

import pytest

pytest.importorskip("agentknit_tui")

from test_cache_ttl_seconds import load_face  # noqa: E402


@pytest.fixture
def face(monkeypatch):
    monkeypatch.delenv("CURSOR_MODEL", raising=False)
    return load_face("agent-kimi-k3-tui-superlean.py")


def _pick_cursor(face, monkeypatch) -> dict:
    captured: dict = {}

    class FakeTUI:
        def __init__(self, schema, **kwargs):
            captured.update(schema=schema, kwargs=kwargs)

        def run(self):
            pass

    monkeypatch.setattr(sys, "argv", ["a"])
    monkeypatch.setattr(face, "_run_route_picker",
                        lambda routes: next(r for r in routes if r["kind"] == "cursor"))
    monkeypatch.setattr(face.agentknit, "check_and_display_pricing", lambda *a, **k: None)
    monkeypatch.setattr(face, "AgentTUI", FakeTUI)
    captured["exit"] = face.main()
    return captured


def test_typing_cursor_finds_exactly_that_route(face):
    routes = face._route_choices()
    found = [routes[i] for i in face._matching_routes(routes, "cursor", {})]
    assert [r["kind"] for r in found] == ["cursor"]
    assert face._route_label(found[0]) == "Cursor · composer-2.5 (subscription)"
    assert face._route_key(found[0]) == "cursor:composer-2.5"


def test_picking_it_runs_the_shim_with_the_model(face, monkeypatch, tmp_path):
    shim = tmp_path / "cursor-completions.py"
    shim.write_text("")
    monkeypatch.setattr(face, "CURSOR_SHIM", str(shim))
    got = _pick_cursor(face, monkeypatch)
    assert got["exit"] == 0
    assert got["schema"]["command"] == [str(shim), "--model", "composer-2.5"]
    assert got["schema"]["model"] == "composer-2.5"
    assert got["schema"]["reports_prompt_tokens"] is False


def test_a_missing_shim_is_reported(face, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(face, "CURSOR_SHIM", str(tmp_path / "absent.py"))
    assert _pick_cursor(face, monkeypatch)["exit"] == 2
    assert "missing Cursor shim" in capsys.readouterr().err
