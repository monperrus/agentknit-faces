#!/usr/bin/env python3
"""Run agentknit with GPT-6.1 Terra over the ChatGPT (Codex) plan.

The plan's backend speaks the OpenAI Responses API only, so inference goes
through agentknit's ``run://`` subprocess backend, pointed at
``~/bin/openai-completions.py``: that command turns a chat/completions
payload into a Responses request, authenticates with the ChatGPT OAuth login
of ``codex login`` (``~/.codex/auth.json``, refreshed by the command itself)
and answers in chat/completions shape. No API key is used or needed: the
plan's quota is what is spent.

The command belongs to the agent-fleet repository and is not on PyPI, so this
face is a local one: it runs from a checkout (or from the released copy a
link in ``~/bin`` points at), never as ``uvx agentknit-faces``.

Usage:
    agent-gpt-6.1-terra-codex.py "<task>"           # one-shot
    agent-gpt-6.1-terra-codex.py                    # interactive REPL
    agent-gpt-6.1-terra-codex.py --session <id>     # resume a previous session
    agent-gpt-6.1-terra-codex.py --non-interactive  # disable ask_user_question
    echo "<task>" | agent-gpt-6.1-terra-codex.py    # task on stdin
"""

from __future__ import annotations

import os
import sys

import agentknit
from agentknit.async_toolkit import enable_nohup

MODEL = "gpt-6.1-terra"
# The command is not distributed on PyPI: it belongs to the agent-fleet
# repository and is installed on the fleet's hosts as ~/bin/openai-completions.py.
COMPLETIONS_COMMAND = os.path.expanduser("~/bin/openai-completions.py")
# The window the plan's model list states for the model (its ``context_window``
# field, read on 2026-12-30; the same entry states 872,000 as the maximum).
CONTEXT_WINDOW = 500_000
# The plan's backend caches a prefix only from 1,024 tokens of instructions.
# Measured against it on 2026-12-30, twice, with a fresh cache key each time:
# a 1,026-token prompt (1,023 of instructions) reports ``cached_tokens: 0`` on
# both calls, a 1,027-token one (1,024 of instructions) reports 1,024 on the
# second. agentknit exempts a miss below the floor, so the floor is the first
# prompt size that can hit.
MIN_CACHEABLE_TOKENS = 1027
# The plan's cache serves a prefix it already saw on most requests, not on
# every one: 30 identical requests in a row, through the command, reported
# ``cached_tokens: 0`` on 6 of them (2026-12-30), and a session's second and
# third calls missed while a replay of their exact payloads hit. A miss is
# therefore no sign of a broken conversation, and strict cache proof, which
# warns on each one, is off: the cache accounting is still recorded and shown.
STRICT_CACHE_PROOF = False

_home = os.path.expanduser("~")
_cwd = os.getcwd()
_SUPPLEMENT = (
    "Environment paths (do NOT assume or guess these \u2014 use the values below):\n"
    f"- HOME: {_home}\n"
    f"- Current working directory: {_cwd}\n"
    f"Never assume the home directory is /home/user; it is {_home}.\n"
    "When creating git commits, use the author/committer email "
    "martin.monperrus+ai@gnieh.org."
)


def build_schema() -> dict:
    """The schema of a session on this model: the plan's command as backend."""
    if not os.path.isfile(COMPLETIONS_COMMAND):
        sys.exit(
            f"OpenAI completions command not found: {COMPLETIONS_COMMAND}\n"
            "It is installed by agent-fleet (deploy-bin.py); see that repository's howto-deploy.md."
        )
    schema = agentknit.load_specification(MODEL, f"run://{COMPLETIONS_COMMAND}")
    # The command decides the model itself: agentknit's payload names it too,
    # but the command overrides it with its own default unless --model is given.
    schema["command"] = [COMPLETIONS_COMMAND, "--model", MODEL]
    schema["display_name"] = "GPT-6.1 Terra (ChatGPT plan)"
    schema["context_window"] = CONTEXT_WINDOW
    schema["min_cacheable_tokens"] = MIN_CACHEABLE_TOKENS
    # No reasoning effort is named: the command forwards none (it maps only
    # ``reasoning: "off"`` to effort ``none``), so the model reasons at the
    # effort the plan applies by default.

    # Async shell tools ("nohup" / "nohup_query"): definitions and
    # implementations live in agentknit.async_toolkit; one call wires specs +
    # dispatch.
    enable_nohup(schema)
    return schema


def main() -> None:
    """Dispatch a one-shot task, stdin task, or interactive agent REPL."""
    schema = build_schema()

    non_interactive = "--non-interactive" in sys.argv
    session_id = None
    if "--session" in sys.argv:
        index = sys.argv.index("--session")
        if index + 1 < len(sys.argv):
            session_id = sys.argv[index + 1]

    flags_with_value = {"--session"}
    task_args: list[str] = []
    skip_next = False
    for argument in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if argument in flags_with_value:
            skip_next = True
            continue
        if argument.startswith("--"):
            continue
        task_args.append(argument)

    task = " ".join(task_args) if task_args else None
    common = dict(
        non_interactive=non_interactive,
        session_id=session_id,
        system_prompt_supplement=_SUPPLEMENT,
        strict_cache_proof=STRICT_CACHE_PROOF,
    )
    if not task and not sys.stdin.isatty():
        task = sys.stdin.read().strip() or None
    if task:
        result = agentknit.run_task(schema, task, **common)
        # run_task saves the session but prints no way back to it, unlike the
        # agentknit CLI: name the command that resumes it.
        print(f"\nResume: {resume_command(result.session_id)}")
    else:
        agentknit.run_repl(schema, **common)


def resume_command(session_id: str) -> str:
    """The command that resumes *session_id*: this program, run from wherever
    it was run from (a link in ~/bin or the module of the wheel)."""
    return f"{_program()} --session {session_id}"


def _program() -> str:
    """How this program was started, as a shell word."""
    program = sys.argv[0] if sys.argv and sys.argv[0] else __file__
    return f'"{program}"' if " " in program else program


if __name__ == "__main__":
    main()
