"""The picker offers Kimi's fast models through the superleanai gateway.

Kimi names them `flash` and `highspeed`; the labels also say "fast", which is
what one types, and that highspeed costs double.
"""

from __future__ import annotations

import sys

import pytest

pytest.importorskip("agentknit_tui")

from test_cache_ttl_seconds import load_face  # noqa: E402

FAST = ["k3.2-flash", "k3.1-pro-highspeed"]


@pytest.fixture
def face():
    return load_face("agent-kimi-k3-tui-superlean.py")


def _gateway_routes(face, routes=None):
    return [r for r in routes or face._route_choices() if r["kind"] == "superleanai"]


def test_fast_routes_are_listed_and_found_by_typing_fast(face):
    routes = face._route_choices()
    default, *fast = _gateway_routes(face, routes)
    assert "model" not in default and routes[0] is default  # the default stays first
    assert [r["model"] for r in fast] == FAST
    found = face._matching_routes(routes, "kimi fast", {})
    assert [routes.index(r) for r in fast] == found[:2]
    assert "2x" not in face._route_label(fast[0])
    assert "2x cost" in face._route_label(fast[1])
    # The 72-column picker shows 66 characters of a label, star included.
    assert all(len("★ " + face._route_label(r)) <= 66 for r in fast)


def test_the_gateway_routes_have_separate_pick_histories(face):
    default, *fast = _gateway_routes(face)
    assert face._route_key(default) == "superleanai"  # existing histories keep counting
    assert [face._route_key(r) for r in fast] == [f"superleanai:{m}" for m in FAST]


@pytest.mark.parametrize("index, model", [(0, "k3"), (1, FAST[0]), (2, FAST[1])])
def test_the_picked_model_reaches_the_session(face, monkeypatch, index, model):
    captured = {}

    class FakeTUI:
        def __init__(self, schema, **kwargs):
            captured.update(schema=schema, kwargs=kwargs)

        def run(self):
            pass

    route = _gateway_routes(face)[index]
    monkeypatch.setattr(sys, "argv", ["a"])
    monkeypatch.setenv("SUPERLEAN_PROXY_TOKEN", "unset-by-test")
    monkeypatch.setattr(face, "_run_route_picker", lambda routes: route)
    monkeypatch.setattr(face, "_patch_accept_encoding", lambda: None)
    monkeypatch.setattr(face, "_api_token", lambda: "test-token")
    monkeypatch.setattr(face, "_wait_for_gateway", lambda base: None)
    monkeypatch.setattr(face.agentknit, "check_and_display_pricing", lambda *a, **k: None)
    monkeypatch.setattr(face, "AgentTUI", FakeTUI)
    assert face.main() == 0
    assert captured["schema"]["model"] == model
    assert captured["schema"]["reports_cache_on_hit_only"] is True
    assert captured["kwargs"]["strict_cache_proof"] is True
