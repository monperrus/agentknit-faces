"""Start a local TUI face inside nono, through agent-fleet's ``nono-agent.py`` (level ``secure``).

The face runs twice. Outside, it asks for the route and reads the one API key that route needs, since
the sandbox reaches no Secret Service. Then it becomes ``nono-agent.py agentknit-tui``, which looks up
``agentknit-tui`` in $PATH and confines what it finds: ``nono-launch/agentknit-tui``, which runs the face,
which reads its route from ``--route`` and starts the session.

The key goes in a new kernel session keyring, under the names of its usual keyring item, where the
``keyring_session`` backend finds it. It is never in argv, in a file or in the environment.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import NoReturn

ROUTE_FLAG = "--route"
OPT_OUT = "--no-sandbox"
SHIM_DIR = Path(__file__).resolve().parent / "nono-launch"
NONO_AGENT = Path.home() / "bin" / "nono-agent.py"

Items = dict[tuple[str, str], str]  # (service, username) -> secret


def wanted(argv: list[str]) -> bool:
    """Whether this start is to be confined: a session in a terminal that is not confined already."""
    return (OPT_OUT not in argv and ROUTE_FLAG not in argv and not os.environ.get("NONO_AGENT")
            and in_terminal())


def in_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def hand_over(items: Items) -> None:
    """Join a new session keyring that holds only `items`. An error stops the launch: it would go on in the
    operator's keyring, or without its key."""
    from agent_workflow._session_secrets import POSSESSOR_ONLY, _Keys

    keys = _Keys()
    keys.join_new_session()
    for (service, name), value in items.items():
        keys.setperm(keys.add(f"secretspec:agentknit-faces:{service}/{name}", value.encode()), POSSESSOR_ONLY)


def search_path(path: str) -> str:
    """$PATH with SHIM_DIR right after ~/bin, where nono-agent.py then puts its own directory before it."""
    dirs = [d for d in path.split(os.pathsep) if d and d != str(SHIM_DIR)]
    own = str(Path.home() / "bin")
    at = dirs.index(own) + 1 if own in dirs else 0
    return os.pathsep.join([*dirs[:at], str(SHIM_DIR), *dirs[at:]])


def start(route: dict, items: Items) -> NoReturn:
    """Become the confined session on `route`."""
    if not os.access(NONO_AGENT, os.X_OK):
        raise RuntimeError(f"no {NONO_AGENT}: cannot start in the sandbox ({OPT_OUT} starts without it)")
    hand_over(items)
    os.environ["PATH"] = search_path(os.environ.get("PATH", ""))
    payload = json.dumps({"route": route, "program": sys.argv[0]})
    os.execv(NONO_AGENT, [str(NONO_AGENT), "agentknit-tui", *sys.argv[1:], ROUTE_FLAG, payload])


def confined_route() -> dict | None:
    """The route chosen outside, None when this is not the confined stage. Makes sys.argv and $PATH those of
    the launcher again: agentknit prints argv[0] in its resume command, and the session's shells must find the
    real agentknit-tui."""
    if ROUTE_FLAG not in sys.argv[:-1]:
        return None
    at = len(sys.argv) - 1 - sys.argv[::-1].index(ROUTE_FLAG)
    payload = json.loads(sys.argv[at + 1])
    sys.argv[:] = [payload["program"], *sys.argv[1:at], *sys.argv[at + 2:]]
    os.environ["PATH"] = os.pathsep.join(
        d for d in os.environ.get("PATH", "").split(os.pathsep) if d != str(SHIM_DIR))
    return payload["route"]
