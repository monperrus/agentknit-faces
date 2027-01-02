"""`a` starts in the nono sandbox: what it hands over, and how the confined stage finds its way back."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("agentknit_tui")

from test_cache_ttl_seconds import REPO_ROOT, load_face  # noqa: E402

FACE = "agent-kimi-k3-tui-superlean.py"


@pytest.fixture
def face(monkeypatch):
    monkeypatch.delenv("NONO_AGENT", raising=False)
    for name in ("SUPERLEAN_API_KEY", "CURSOR_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return load_face(FACE)


@pytest.fixture
def terminal(face, monkeypatch):
    monkeypatch.setattr(face.nono_launch, "in_terminal", lambda: True)


class Started(Exception):
    pass


def run_main(face, monkeypatch, *args):
    """main() with a fixed route; returns (program, argv, items) of the sandboxed start, None when there was none."""
    seen = {}

    def execv(program, argv):
        raise Started(program, argv)

    monkeypatch.setattr(sys, "argv", ["/home/x/bin/a", *args])
    monkeypatch.setattr(face, "_route_choices", lambda: [])
    monkeypatch.setattr(face, "_run_route_picker", lambda _r: {"kind": "model", "entry_id": "surplus-min10", "model": "m"})
    monkeypatch.setattr(face, "AgentTUI", lambda *a, **k: type("App", (), {"run": lambda self: None})())
    monkeypatch.setattr(face, "_build_entry_schema", lambda *_a: {})
    monkeypatch.setattr(face, "validate_schema", lambda _s: None)
    monkeypatch.setattr(face.agentknit, "check_and_display_pricing", lambda _s: None)
    monkeypatch.setattr(face.nono_launch, "NONO_AGENT", Path("/bin/true"))
    monkeypatch.setattr(face.nono_launch, "hand_over", seen.update)
    monkeypatch.setattr(face.nono_launch.os, "execv", execv)
    monkeypatch.setenv("PATH", os.environ["PATH"])
    monkeypatch.setenv("FACES_TEST_KEY", "k")
    try:
        code = face.main()
    except Started as exc:
        return (*exc.args, seen)
    return code


def test_starts_confined_in_a_terminal(face, monkeypatch, terminal):
    program, argv, _items = run_main(face, monkeypatch, "fix", "it")
    assert program == Path("/bin/true")
    assert argv[:5] == ["/bin/true", "agentknit-tui", "fix", "it", "--route"]
    assert "k" not in argv


@pytest.mark.parametrize("why", ["--no-sandbox", "confined already", "no terminal"])
def test_starts_as_before(face, monkeypatch, why):
    monkeypatch.setattr(face.nono_launch, "in_terminal", lambda: why != "no terminal")
    if why == "confined already":
        monkeypatch.setenv("NONO_AGENT", "1")
    assert run_main(face, monkeypatch, *(["--no-sandbox"] if why == "--no-sandbox" else [])) == 0


def test_local_gateway_is_refused(face, monkeypatch, terminal, capsys):
    assert run_main(face, monkeypatch, "--local") == 2
    assert "--no-sandbox" in capsys.readouterr().err


def test_missing_sandbox_does_not_start_unconfined(face, monkeypatch, terminal, capsys):
    real = face.nono_launch.start

    def start(route, items):
        monkeypatch.setattr(face.nono_launch, "NONO_AGENT", Path("/nonexistent"))
        real(route, items)

    monkeypatch.setattr(face.nono_launch, "start", start)
    assert run_main(face, monkeypatch) == 2
    assert "not started in the sandbox" in capsys.readouterr().err


def test_confined_stage_restores_argv_and_path(face, monkeypatch):
    nl = face.nono_launch
    payload = json.dumps({"route": {"kind": "cursor", "model": "c"}, "program": "/home/x/bin/a"})
    monkeypatch.setattr(sys, "argv", ["/s/agentknit-tui", "--session", "abc", "--route", payload])
    monkeypatch.setenv("PATH", f"/nono:{nl.SHIM_DIR}:/usr/bin")
    assert nl.confined_route() == {"kind": "cursor", "model": "c"}
    assert sys.argv == ["/home/x/bin/a", "--session", "abc"]
    assert os.environ["PATH"] == "/nono:/usr/bin"
    assert nl.confined_route() is None


def test_shim_comes_right_after_home_bin(face):
    nl, own = face.nono_launch, str(Path.home() / "bin")
    assert nl.search_path(f"/a:{own}:/usr/bin") == f"/a:{own}:{nl.SHIM_DIR}:/usr/bin"
    assert nl.search_path("/usr/bin") == f"{nl.SHIM_DIR}:/usr/bin"
    shim = nl.SHIM_DIR / "agentknit-tui"
    assert not shim.is_symlink() and os.access(shim, os.X_OK) and FACE in shim.read_text()


def test_only_the_key_of_the_route_is_handed_over(face, monkeypatch, tmp_path):
    db = tmp_path / "db.toml"
    db.write_text("""
[endpoints.one]
name = "one"
url = "https://one.example/v1"
type = "chat-completions"
[[endpoints.one.key]]
source = "command"
command = "echo from-command"
[[endpoints.one.key]]
source = "keyring"
service = "s"
username = "u"
[endpoints.free]
name = "free"
url = "https://free.example/v1"
type = "chat-completions"
[[endpoints.free.key]]
source = "none"
""")
    monkeypatch.setenv("INFERENCE_DB", str(db))
    assert face._session_items({"kind": "model", "entry_id": "one", "model": "m"}, None) == {("s", "u"): "from-command"}
    assert face._session_items({"kind": "model", "entry_id": "free", "model": "m"}, None) == {}


@pytest.mark.parametrize(("bound", "ok"), [
    ({"keyring_service": "login2", "keyring_username": "other"}, False),
    ({"inference_db": "kimi-coding"}, False),
    ({"inference_db": "surplus-min10"}, True),
    ({"key_env": "SOME_VAR"}, True),
])
def test_a_resumed_session_cannot_name_another_key(face, monkeypatch, bound, ok):
    from agentknit import _core

    monkeypatch.setenv("FACES_TEST_KEY", "k")
    monkeypatch.setattr(_core, "_bind_schema_to_resumed_session", lambda _s, _i: bound)
    route = {"kind": "model", "entry_id": "surplus-min10", "model": "m"}
    if ok:
        assert face._session_items(route, "sid") == {}  # the fixture's only source is the environment
    else:
        with pytest.raises(RuntimeError, match="pick that route"):
            face._session_items(route, "sid")


def test_released_copy_runs_nothing_of_the_workspace(face, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    top = tmp_path / ".local/lib/released/prototypes"
    here, workspace = top / "agentknit-faces", tmp_path / "workspace/prototypes"
    with pytest.raises(SystemExit, match="release-bin"):
        face._engine_path(here, [])
    for name in ("agentknit", "agentknit-tui"):
        (top / name).mkdir(parents=True)
    path = face._engine_path(here, [str(workspace / "agentknit"), "/usr/lib"])
    assert path == [str(here), str(top / "agentknit-tui"), str(top / "agentknit"), "/usr/lib"]
    beside = face._engine_path(workspace / "agentknit-faces", ["/usr/lib"])
    assert beside[1:3] == [str(workspace / "agentknit-tui"), str(workspace / "agentknit")]


def test_key_reaches_a_child_process_through_the_session_keyring(tmp_path):
    """In a process of its own, as it replaces the session keyring. The child reads it with plain keyctl calls."""
    pytest.importorskip("agent_workflow._session_secrets")
    child = ("from agent_workflow._session_secrets import _Keys; k = _Keys(); "
             "print([(k.describe(i).split(';')[-1], k.read(i).decode()) for i in k.session_members()])")
    code = (f"import os, sys; sys.path.insert(0, {str(REPO_ROOT)!r}); import nono_launch; "
            f"nono_launch.hand_over({{('s', 'u'): 'v'}}); os.execv(sys.executable, [sys.executable, '-c', {child!r}])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.stdout.strip() == "[('secretspec:agentknit-faces:s/u', 'v')]", out.stderr
