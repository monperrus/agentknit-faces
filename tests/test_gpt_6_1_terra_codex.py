"""The GPT-6.1 Terra face runs over the ChatGPT (Codex) plan.

The plan's backend speaks the Responses API only, so the face reaches it
through agentknit's ``run://`` backend and the fleet's completions command,
which it names by its path. The schema it builds carries what was measured
against that backend on 2026-12-30: the context window the plan's model list
states, and the prompt size from which the backend can serve a prefix from
its cache.
"""

from __future__ import annotations

import datetime
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FACE = REPO_ROOT / "agent-gpt-6.1-terra-codex.py"
MODEL = "gpt-6.1-terra"
COMMAND = os.path.expanduser("~/bin/openai-completions.py")
EXPECTED_TOOLS = ["read_file", "write_file", "str_replace", "exec_shell",
                  "nohup", "nohup_query", "nohup_wait"]


def load_face():
    spec = importlib.util.spec_from_file_location("face_gpt_6_1_terra_codex", FACE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def face(monkeypatch: pytest.MonkeyPatch):
    """The face, with the completions command present and no network behind it.

    The command belongs to another repository: a test must not depend on
    whether the developer's machine has it.
    """
    module = load_face()
    monkeypatch.setattr(module, "COMPLETIONS_COMMAND", "/nonexistent/openai-completions.py")
    monkeypatch.setattr(module.os.path, "isfile", lambda path: True)
    monkeypatch.setattr(module.agentknit, "run_repl", lambda *args, **kwargs: None)
    return module


def capture_task(face, monkeypatch: pytest.MonkeyPatch) -> dict:
    """What the face hands run_task, and the session id it answers with."""
    captured: dict = {}
    monkeypatch.setattr(face.agentknit, "run_task", lambda *args, **kwargs: captured.update(
        args=args, kwargs=kwargs) or SimpleNamespace(session_id="session-456"))
    return captured


def test_schema_names_the_plan_command_as_the_backend(face):
    schema = face.build_schema()

    assert schema["model"] == MODEL
    assert schema["endpoint"] == f"run://{face.COMPLETIONS_COMMAND}"
    # The command picks its model itself: without --model it would answer with
    # its own default, whichever model that is the day of the call.
    assert schema["command"] == [face.COMPLETIONS_COMMAND, "--model", MODEL]
    assert schema["display_name"] == "GPT-6.1 Terra (ChatGPT plan)"


def test_schema_declares_the_window_the_plan_states(face):
    assert face.build_schema()["context_window"] == 500_000


def test_schema_declares_the_measured_cache_floor(face):
    """1,026 prompt tokens cannot hit the plan's cache; 1,027 can.

    agentknit exempts a miss whose prompt is *below* the floor, so a floor of
    1,026 would report the 1,026-token prompt as a caching failure.
    """
    assert face.MIN_CACHEABLE_TOKENS == 1027
    assert face.build_schema()["min_cacheable_tokens"] == 1027


def test_a_miss_below_the_floor_is_not_a_caching_failure():
    """The floor, through agentknit's own checker, on the two measured sizes."""
    from types import SimpleNamespace

    from agentknit._core import _enforce_cache_proof

    def events_at(prompt_tokens: int) -> list[str]:
        seen: list[str] = []
        # A message stamped now: an old one would make the checker report a
        # cold resume (the cache expired) instead of what is asked here.
        now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        session = {"strict_cache_proof": True, "llm_call_count": 2,
                   "min_cacheable_tokens": 1027,
                   "on_event": lambda event_type, data: seen.append(event_type),
                   "messages": [{"ts": now}]}
        usage = SimpleNamespace(prompt_tokens=prompt_tokens, cached_tokens=0,
                                cache_creation_tokens=0, has_cache_proof=True)
        _enforce_cache_proof(session, usage)
        return seen

    assert events_at(1026) == ["cache_below_minimum"]
    # A miss at the first size that can hit is a real one, and is reported.
    assert events_at(1027) == ["cache_proof_missing"]


def test_schema_names_no_reasoning_effort_the_command_would_drop(face):
    """The command maps ``reasoning: "off"`` to effort ``none`` and forwards no
    other effort: a ``reasoning_effort`` field would be dropped unread, so the
    schema names none and the model reasons at the plan's default effort."""
    assert "request_params" not in face.build_schema()


def test_strict_cache_proof_is_off(face, monkeypatch):
    """The plan's cache misses some requests it could serve, so a miss must
    not be reported as a broken conversation."""
    captured = capture_task(face, monkeypatch)
    monkeypatch.setattr(sys, "argv", [FACE.name, "say", "ok"])

    face.main()

    assert captured["kwargs"]["strict_cache_proof"] is False


def test_schema_offers_the_shell_and_background_tools(face):
    schema = face.build_schema()

    assert [spec["function"]["name"] for spec in schema["tool_specs"]] == EXPECTED_TOOLS
    assert schema["tools"] == ["t_read", "t_write", "t_update", "t_run",
                               "t_nohup", "t_query_exec", "t_nohup_wait"]


def test_a_missing_completions_command_is_named_not_imported(face, monkeypatch):
    monkeypatch.setattr(face.os.path, "isfile", lambda path: False)

    with pytest.raises(SystemExit) as stopped:
        face.build_schema()

    # sys.exit(str) hands the text to the interpreter, which prints it: the
    # message itself is what names the command and where it comes from.
    message = str(stopped.value)
    assert face.COMPLETIONS_COMMAND in message
    assert "agent-fleet" in message


def test_one_shot_task_runs_on_the_face_schema(face, monkeypatch, capsys):
    captured = capture_task(face, monkeypatch)
    monkeypatch.setattr(sys, "argv", [FACE.name, "--non-interactive", "say", "ok"])

    face.main()

    schema = captured["args"][0]
    assert captured["args"][1] == "say ok"
    assert schema["model"] == MODEL
    assert schema["command"] == [face.COMPLETIONS_COMMAND, "--model", MODEL]
    assert captured["kwargs"]["non_interactive"] is True
    assert captured["kwargs"]["session_id"] is None
    assert "HOME" in captured["kwargs"]["system_prompt_supplement"]
    # run_task keeps the session but says nothing about it: the face names
    # the command that comes back to it.
    assert capsys.readouterr().out.endswith("\nResume: %s --session session-456\n" % FACE.name)


def test_stdin_task_and_session_are_forwarded(face, monkeypatch):
    captured = capture_task(face, monkeypatch)
    monkeypatch.setattr(sys, "argv", [FACE.name, "--session", "session-123"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(sys.stdin, "read", lambda: "task from stdin\n")

    face.main()

    assert captured["args"][1] == "task from stdin"
    assert captured["kwargs"]["session_id"] == "session-123"


def test_the_session_id_value_is_never_a_task(face, monkeypatch):
    """``--session <id>`` with no task opens the REPL; the id is not the task."""
    captured = capture_task(face, monkeypatch)
    repls: list[dict] = []
    monkeypatch.setattr(face.agentknit, "run_repl",
                        lambda *args, **kwargs: repls.append(kwargs))
    monkeypatch.setattr(sys, "argv", [FACE.name, "--session", "do-not-run-me"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    face.main()

    assert captured == {}
    assert repls == [{"non_interactive": False, "session_id": "do-not-run-me",
                      "system_prompt_supplement": face._SUPPLEMENT,
                      "strict_cache_proof": False}]
