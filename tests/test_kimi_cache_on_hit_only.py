"""Kimi faces must declare that Kimi reports caching only on a hit.

Without `reports_cache_on_hit_only`, a first call that misses the cache
(so without cache fields) aborts in strict cache-proof mode as soon as
the first prompt exceeds the declared `min_cacheable_tokens`.
"""

from __future__ import annotations

import pytest
from test_cache_ttl_seconds import _capture_schema, load_face

FACES = ("agent-kimi-k3.py", "agent-kimi-k3-tui.py",
         "agent-kimi-k3.1-python.py", "agent-kimi-k3.1-python-repl.py")


@pytest.mark.parametrize("filename", FACES)
def test_face_declares_it(filename, monkeypatch):
    if "tui" in filename:
        pytest.importorskip("agentknit_tui")
    assert _capture_schema(monkeypatch, filename)["reports_cache_on_hit_only"] is True


def test_superlean_gateway_schema_declares_it(monkeypatch):
    pytest.importorskip("agentknit_tui")
    module = load_face("agent-kimi-k3-tui-superlean.py")
    monkeypatch.setenv("SUPERLEAN_PROXY_TOKEN", "unset-by-test")
    schema = module._build_schema(module.PROD_GATEWAY, "test-token")
    assert schema["reports_cache_on_hit_only"] is True
