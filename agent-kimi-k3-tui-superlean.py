#!/usr/bin/env python3
"""Textual TUI for Kimi K3 routed through the superleanai middleware.

Same agent as agent-kimi-k3-tui.py, but instead of hitting
https://api.kimi.com/coding/v1 directly, every request goes through the
superleanai gateway's ``kimi`` profile:

    client --> <gateway>/kimi/v1/chat/completions
           --> https://api.kimi.com/coding/v1/chat/completions

Two gateway modes, selected by ``--local``:

* production (default) -- https://api.superleanai.com, which logs every
  request to the production Postgres database. Auth is a long-lived v2
  EdDSA JWT bound to an ``api_keys`` row created on
  https://dashboard.superleanai.com/keys (the Kimi Coding Plan credential
  is stored encrypted server-side under that row). The token lives in the
  system keyring (service ``login2``, username ``SUPERLEAN_API_KEY``; env
  var of the same name takes precedence). If you revoke/rotate the key on
  the dashboard, mint a replacement JWT server-side over the same jti and
  update the keyring entry.
* local (``--local``) -- spins up ``go run ./cmd/proxy`` from the local
  superleanai checkout on a free loopback port; traffic is only logged
  locally (if SUPERLEANAI_DATABASE_URL is set). Auth is a short-lived
  HS256 JWT minted locally (same as ``cmd/createjwt --byok``): its
  ``openrouter_key`` claim carries the real Kimi Coding Plan API key read
  from the system keyring (service ``login2``, username ``kimi_api_key``),
  which the gateway swaps into the upstream ``Authorization`` header.

Note: the production gateway no longer accepts those self-minted HS256
BYOK tokens -- it requires v2 EdDSA JWTs (``internal/auth``), which only
the dashboard signer (holder of the production Ed25519 private key) can
issue. That is why auth against production goes through a dashboard-bound
token while ``--local`` keeps minting BYOK tokens.

Neither key is ever placed in this script or on a command line.

Usage:
    agent-kimi-k3-tui-superlean.py "<task>"           # open TUI with task prefilled
    agent-kimi-k3-tui-superlean.py                    # interactive TUI
    agent-kimi-k3-tui-superlean.py --local            # use a local gateway instance
    agent-kimi-k3-tui-superlean.py --session <id>     # resume a previous session
    agent-kimi-k3-tui-superlean.py --non-interactive  # disable ask_user_question
    agent-kimi-k3-tui-superlean.py --no-strict-cache-proof   # tolerate an endpoint
                                                             # that reports no cache
                                                             # accounting
    agent-kimi-k3-tui-superlean.py --no-sandbox       # start without nono

In a terminal the session starts confined by nono, at nono-agent.py's level
``secure`` (see nono_launch.py): the route is picked outside, and the session
gets the API key of that route only. ``--local`` needs ``--no-sandbox``, since
the sandbox closes the loopback ports.

The first screen asks which inference provider / model to use; the five
routes picked most often in the last 7 days are listed first (marked with a
star) and the rest keeps the catalog order. Pick history is machine-local
state at ``$XDG_STATE_HOME/agentknit-faces/route-picks.json``; only list
selections count, esc (the gateway default) is not a pick. Routes:

* superleanai (default) -- this script's usual Kimi-K3-over-gateway
  schema, with the superleanai endpoint chosen by --local.
* superleanai, fast -- the same gateway and settings with one of Kimi's
  fast models, FAST_MODELS (type "fast" to find them).
* Cursor -- the Cursor subscription, through ~/bin/cursor-completions.py;
  the model is ``composer-2.5`` unless $CURSOR_MODEL names another one.
* openai-codex-plan -- the ChatGPT (Codex) plan, one route per current model
  of Codex's own list (~/.codex/models_cache.json), through
  ~/bin/openai-completions.py, which uses the login of `codex login`.
* anything else -- an inference-db entry (the filter also matches the
  entry's name and url, e.g. ``inference.luj.fr`` finds entry ``luj``); the models offered come from
  inference-db's cached model list (~/.config/inference-db/models.json,
  refresh with `inference-db refresh-models`). Non-superleanai routes are
  plain agentknit loads, which only speak chat-completions -- entries typed
  "messages" (Anthropic) or "responses" (OpenAI Responses, ChatGPT Codex)
  are not offered at all, and models obviously unusable for chat
  (video/image/audio generators, :batch-only ids) are filtered out of
  large catalogs. The schema declares the context window the provider
  states for the model (asked of its models endpoint when the route is
  picked), else the window measured for the model's family
  (_MEASURED_CONTEXT_WINDOWS); a model with neither leaves agentknit's
  default.
"""

import atexit
import json
import os
import re
import secrets as _secrets
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from typing import NamedTuple
from pathlib import Path


def _engine_path(here: Path, path: list[str]) -> list[str]:
    """``sys.path`` with the agentknit and agentknit-tui beside this repository first.

    From its released copy (agent-fleet's release-bin.py), which confined sessions cannot
    write, the face must run nothing of the workspace, which they can: the directories of the
    editable installs go, and a missing engine is an error instead of the workspace's.
    """
    beside = [here.parent / name for name in ("agentknit-tui", "agentknit")]
    if here.is_relative_to(Path.home() / ".local" / "lib" / "released"):
        for repo in beside:
            if not repo.is_dir():
                raise SystemExit(f"{repo} is missing: release it with release-bin.py, see README.md")
        workspace = (Path.home() / "workspace").resolve()
        path = [d for d in path if d and not Path(d).resolve().is_relative_to(workspace)]
    return [str(here), *map(str, beside), *path]


sys.path[:] = _engine_path(Path(__file__).resolve().parent, sys.path)

from textual import on
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import Input, Label, ListItem, ListView, Static

MODEL = "k3"
# Kimi's fast models, also offered through the gateway, with what the picker
# says about them. The usage cost is Kimi's own, from its /models endpoint.
FAST_MODELS = {
    "k3.2-flash": "fast",
    "k3.1-pro-highspeed": "fast, 2x cost",
}
# Production gateway endpoint and K3's temperature=1 quirk come from
# inference-db (upstream: entry kimi-coding); --local overrides the endpoint.
INFERENCE_DB = "superleanai-kimi"
PROFILE_NAME = "kimi"
PROD_GATEWAY = "https://api.superleanai.com"
KEYRING_SERVICE = "login2"
KEYRING_KIMI_KEY = "kimi_api_key"
KIMI_CONTEXT_WINDOW = 1048576

SUPERLEAN_ROOT = os.environ.get(
    "SUPERLEANAI_ROOT", os.path.expanduser("~/workspace/superleanai")
)


def _keyring_password(username: str, required: bool = True) -> str:
    import keyring

    value = keyring.get_password(KEYRING_SERVICE, username)
    if not value and required:
        raise RuntimeError(
            f"No '{username}' in system keyring (service '{KEYRING_SERVICE}')."
        )
    return value or ""


def _jwt_secret() -> str:
    return os.environ.get("JWT_SECRET") or _keyring_password("JWT_SECRET")


def _api_token() -> str:
    """Dashboard-issued v2 JWT for the production gateway (see module docstring)."""
    return os.environ.get("SUPERLEAN_API_KEY") or _keyring_password("SUPERLEAN_API_KEY")


def _mint_proxy_jwt(kimi_api_key: str, secret: str) -> str:
    """Mint the gateway auth token, same claims as cmd/createjwt --byok."""
    import jwt  # PyJWT, also used by superleanai's Python predecessor

    claims = {
        "email": "martin@monperrus.net",
        "openrouter_key": kimi_api_key,  # forwarded upstream as the Bearer key
        "jti": _secrets.token_hex(8),
        "iat": int(time.time()),
    }
    return jwt.encode(claims, secret, algorithm="HS256")


def _pick_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _start_local_proxy() -> tuple[subprocess.Popen, int]:
    """Start ``go run ./cmd/proxy`` on a free loopback port, wait until up."""
    if not os.path.isdir(os.path.join(SUPERLEAN_ROOT, "cmd", "proxy")):
        raise RuntimeError(
            f"superleanai checkout not found at {SUPERLEAN_ROOT} "
            "(set SUPERLEANAI_ROOT to override)."
        )
    profiles = os.path.join(SUPERLEAN_ROOT, "service", "profiles")
    if not os.path.isfile(os.path.join(profiles, f"{PROFILE_NAME}.json")):
        raise RuntimeError(
            f"Missing profile {os.path.join(profiles, PROFILE_NAME + '.json')} "
            f'(expected e.g. {{"target_url": "https://api.kimi.com/coding", '
            f'"tool_strategy": "debloat"}}).'
        )
    port = _pick_port()
    proc = subprocess.Popen(
        ["go", "run", "./cmd/proxy", "--port", str(port), "--profiles", profiles],
        cwd=SUPERLEAN_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    def _stop() -> None:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    atexit.register(_stop)

    deadline = time.monotonic() + 60  # first `go run` may compile
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"superleanai proxy exited early (code {proc.returncode}).")
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/", timeout=1
            ) as resp:
                if resp.status == 200:
                    return proc, port
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("superleanai proxy did not come up within 60s.")


def _wait_for_gateway(url: str, timeout: float = 15) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "/", timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Gateway {url} is not reachable.")


import agentknit
from agentknit import validate_schema
from agentknit.exceptions import (
    AgentSpecDisabledError,
    AgentSpecInvalidError,
    AuthenticationError,
    PricingLimitExceededError,
    RateLimitError,
)
from agentknit_tui import AgentTUI

import nono_launch


_home = os.path.expanduser("~")
_cwd = os.getcwd()
_SUPPLEMENT = (
    "Environment paths (do NOT assume or guess these — use the values below):\n"
    f"- HOME: {_home}\n"
    f"- Current working directory: {_cwd}\n"
    f"Never assume the home directory is /home/user; it is {_home}.\n"
    "When creating git commits, use the author/committer email "
    "martin.monperrus@gnieh.org."
)


def _patch_accept_encoding() -> None:
    """Make agentknit's requests-based client never send Accept-Encoding.

    The superleanai gateway forwards client headers verbatim upstream but
    strips Content-Encoding from the response, so an explicitly-requested
    gzip body would come back compressed yet undeclared and break the JSON
    parser. With ``identity`` requested, the upstream answers in plain JSON.
    """
    import requests

    original = requests.Session.request

    def request_without_accept_encoding(self, method, url, **kwargs):
        headers = dict(kwargs.pop("headers", None) or {})
        # requests prepares a default Accept-Encoding even when headers are
        # passed, so it must be overridden explicitly with identity.
        headers["Accept-Encoding"] = "identity"
        kwargs["headers"] = headers
        return original(self, method, url, **kwargs)

    requests.Session.request = request_without_accept_encoding


def _build_schema(gateway_base: str, token: str, model: str = MODEL) -> dict:
    schema = agentknit.load_specification(model, inference_db=INFERENCE_DB)
    if gateway_base != PROD_GATEWAY:
        schema["endpoint"] = f"{gateway_base}/{PROFILE_NAME}/v1"
    # Auth is the minted JWT, supplied via env var so it never appears on a
    # command line; an explicit key_env wins over the entry's key sources.
    schema.pop("keyring_service", None)
    schema.pop("keyring_username", None)
    schema.pop("auth", None)
    schema["key_env"] = "SUPERLEAN_PROXY_TOKEN"
    os.environ["SUPERLEAN_PROXY_TOKEN"] = token
    schema["display_name"] = ("Kimi K3" if model == MODEL else model) + " via superleanai"
    # Kimi sends its cache fields only on a cache hit and omits them on a
    # miss, at any prompt size (measured 2026-12-24).  The first call of a
    # session misses unless a recent one left the shared prefix warm, so
    # agentknit must read "absent" as 0 cached.
    schema["reports_cache_on_hit_only"] = True
    # Context window measured by llmprobe (reports/k3); the K3.1 and
    # K3.2 ids have the same 1 Mi window per the Coding Plan /models endpoint.
    schema["context_window"] = KIMI_CONTEXT_WINDOW
    # Trigger compaction at 75 % of the window: the last observed prompt plus
    # one more assistant reply + tool result must still fit.
    schema["compaction_trigger_tokens"] = int(KIMI_CONTEXT_WINDOW * 0.75)
    return schema


def _declared_context_window(entry_id: str, model: str) -> int | None:
    """The context window the entry's provider states for *model*, in tokens;
    None when the entry lists no models, lists none for *model*, or states
    no window (Gemini, Hugging Face, luj and the superleanai chat proxy do
    not), or when the list cannot be fetched.

    Each provider names the window its own way (``max_context_length`` at
    Mistral, ``context_length`` at OpenRouter and Kimi, ``max_input_tokens``
    at Anthropic, ``limit.context`` at OpenCode Zen), so the known field
    names are read in turn.
    """
    from agentknit import inference_db as idb

    try:
        entry = idb.load_entry(entry_id)
        url = (entry.get("list_models") or {}).get("url")
        if not url:
            return None
        headers = {"Authorization": f"Bearer {idb.resolve_key(entry)}",
                   **(entry.get("headers") or {})}
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers),
                                    timeout=15) as resp:
            listing = json.load(resp)
    except Exception:
        return None
    models = listing.get("data") if isinstance(listing, dict) else listing
    for listed in models if isinstance(models, list) else []:
        if not isinstance(listed, dict) or listed.get("id") != model:
            continue
        for field in ("max_input_tokens", "max_context_length", "context_length",
                      "context_window"):
            value = listed.get(field)
            if isinstance(value, int) and value > 0:
                return value
        limit = listed.get("limit")
        context = limit.get("context") if isinstance(limit, dict) else None
        return context if isinstance(context, int) and context > 0 else None
    return None


# The context window of the model families a provider states no window for
# on its models endpoint, as measured against the provider itself: the
# DeepSeek V4 models accept a 1,048,036-token prompt and reject a ~1.07M one
# at luj, and answer "longer than the model's context length (1048576
# tokens)" at Azure (2026-12-28).  A model is matched by the family its id
# ends with, so a dated id (``deepseek-v4.1-flash-1214``) gets it too.
_MEASURED_CONTEXT_WINDOWS = {
    "deepseek-flash": 1_048_576,
    "deepseek-v4-flash": 1_048_576,
    "deepseek-v4.1-flash": 1_048_576,
}


def _measured_context_window(model: str) -> int | None:
    """The measured window of *model*'s family, None when it has none."""
    name = model.rsplit("/", 1)[-1]
    for family, window in _MEASURED_CONTEXT_WINDOWS.items():
        if name == family or name.startswith(family + "-"):
            return window
    return None


def _build_entry_schema(entry_id: str, model: str) -> dict:
    """Plain agentknit schema for an inference-db entry (no gateway).

    The schema declares the window the provider states for the model when it
    states one, else the window measured for the model's family when one is:
    agentknit otherwise assumes 400,000 tokens and compacts at 80 % of that,
    past the real window of the smaller models a catalog offers (gpt-4o,
    claude-haiku-4.5, mistral-small, kimi's 256k models).
    """
    schema = agentknit.load_specification(model, inference_db=entry_id)
    schema["display_name"] = f"{model} via {entry_id}"
    window = (_declared_context_window(entry_id, model)
              or _measured_context_window(model))
    if window is not None:
        schema["context_window"] = window
    return schema


# Cursor serves no OpenAI-compatible route: agentknit reaches it through a shim
# that dresses its native protocol as one chat/completions round.
CURSOR_SHIM = os.path.expanduser("~/bin/cursor-completions.py")
CURSOR_MODEL = os.environ.get("CURSOR_MODEL") or "composer-2.5"


def _build_cursor_schema(model: str) -> dict:
    """Same settings as agentknit-cursor.py, which documents their basis."""
    if not os.path.exists(CURSOR_SHIM):
        raise RuntimeError(f"missing Cursor shim: {CURSOR_SHIM}")
    schema = agentknit.load_specification(model, f"run://{CURSOR_SHIM}")
    schema["command"] = [CURSOR_SHIM, "--model", model]
    schema["command_timeout"] = 600  # one round boots Cursor's agent harness
    schema["context_window"] = 200_000
    schema["reports_prompt_tokens"] = False  # absent from Cursor's protocol
    schema["display_name"] = f"Cursor {model}"
    return schema


# The ChatGPT (Codex) plan speaks the Responses API only: the command translates.
# agent-gpt-6.1-terra-codex.py documents the measurements behind these settings.
CODEX_COMMAND = os.path.expanduser("~/bin/openai-completions.py")
CODEX_MODELS_CACHE = os.path.expanduser("~/.codex/models_cache.json")
CODEX_FALLBACK = {"gpt-6.1-terra": 500_000}  # without a readable list


def _codex_models() -> dict[str, int]:
    """Model -> context window, as codex last listed them for this login."""
    try:
        with open(CODEX_MODELS_CACHE, encoding="utf-8") as f:
            listed = json.load(f)["models"]
        found = {m["slug"]: int(m["context_window"]) for m in listed if m.get("visibility", "list") == "list"}
    except (OSError, ValueError, KeyError, TypeError):
        found = {}
    return found or CODEX_FALLBACK


def _build_codex_schema(model: str, window: int) -> dict:
    if not os.path.exists(CODEX_COMMAND):
        raise RuntimeError(f"missing {CODEX_COMMAND}")
    schema = agentknit.load_specification(model, f"run://{CODEX_COMMAND}")
    schema["command"] = [CODEX_COMMAND, "--model", model]
    schema["context_window"] = window
    schema["min_cacheable_tokens"] = 1027
    schema["display_name"] = f"{model} (ChatGPT plan)"
    return schema


# Model ids that can never carry a chat conversation, by what they are for.
# Provider catalogs mix generators, audio, retrieval and embedding ids into
# /models; offering them in the picker is a guaranteed 400/404. Grouped so
# that a missing modality is easy to spot:
#   image/video generators: veo sora imagen dall-e image video 3d
#   audio / realtime:        tts audio transcribe parakeet whisper speech music live
#   retrieval & safety:      embed bge- rerank moderation guard
#   agent products, not chat endpoints: computer-use deep-research aqa
#       antigravity robotics lyria nano-banana
_BAD_MODEL_PARTS = (
    "veo", "sora", "imagen", "dall-e", "image", "video", "3d", "nano-banana",
    "tts", "audio", "transcribe", "parakeet", "whisper", "speech", "music", "live",
    "embed", "bge-", "rerank", "moderation", "guard", "clip",
    "computer-use", "deep-research", "aqa", "antigravity", "robotics", "lyria",
)


def _model_chat_ok(model_id: str) -> bool:
    """Keep model ids that can plausibly carry a chat conversation."""
    low = model_id.lower()
    if low.endswith((":batch", "-batch")):
        return False
    return not any(p in low for p in _BAD_MODEL_PARTS)


# Release channels that do not change which model family an id belongs to:
# gemini-3-flash-preview is the preview channel of gemini-3-flash.
_CHANNEL_SUFFIXES = ("-preview", "-latest", "-exp", "-experimental")

# Letters glued to a number that make it a size or a count rather than a
# version: granite-8b, mixtral-8x7b, llama-3-8k. Any other glued letter names
# a variant, as the "o" of gpt-4o.
_SIZE_UNITS = frozenset("bkmx")

# A snapshot date is an ordering signal, not part of the model's identity:
# gemini-2.5-flash-native-audio-preview-09-2025 is older than -preview-12-2025,
# gpt-4o is the alias of gpt-4o-2024-11-20.
_DATE_YMD = re.compile(r"-(?:preview-)?(\d{4})-(\d{2})-(\d{2})$")
_DATE_COMPACT = re.compile(r"-(?:preview-)?(\d{8})$")
_DATE_MY = re.compile(r"-(?:preview-)?(\d{1,2})-(\d{4})$")
_DATE_FOUR = re.compile(r"-(?:preview-)?(\d{4})$")


def _plausible(year: int, month: int, day: int) -> bool:
    """Whether a parsed stamp could be a release date (year 0 = unknown)."""
    if year and not 2020 <= year <= 2035:
        return False
    if not 1 <= month <= 12:
        return False
    return day == 0 or 1 <= day <= 31


def _split_date(low: str) -> tuple[str, tuple[int, ...]]:
    """Strip a trailing snapshot date; return (base id, (year, month, day)).

    Shaped after the stamps providers actually use: ``2025-07-28``,
    ``20250728``, ``09-2025``, ``2512`` (YYMM), ``0613`` (MMDD) and ``2025``.
    """
    match = _DATE_YMD.search(low)
    if match:
        year, month, day = (int(g) for g in match.groups())
        if _plausible(year, month, day):
            return low[: match.start()], (year, month, day)
    match = _DATE_COMPACT.search(low)
    if match:
        digits = match.group(1)
        year, month, day = int(digits[:4]), int(digits[4:6]), int(digits[6:])
        if _plausible(year, month, day):
            return low[: match.start()], (year, month, day)
    match = _DATE_MY.search(low)
    if match:
        month, year = int(match.group(1)), int(match.group(2))
        if _plausible(year, month, 0):
            return low[: match.start()], (year, month, 0)
    match = _DATE_FOUR.search(low)
    if match:
        value = match.group(1)
        short, rest = int(value[:2]), int(value[2:])
        if 20 <= short <= 35 and _plausible(0, rest, 0):
            return low[: match.start()], (2000 + short, rest, 0)
        if _plausible(int(value), 0, 0):
            return low[: match.start()], (int(value), 0, 0)
        if _plausible(0, short, rest):
            return low[: match.start()], (0, short, rest)
    return low, ()


def _strip_channels(suffix: str) -> str:
    """Drop trailing release channels (``-preview``, ``-latest``, ...)."""
    stripped = True
    while stripped:
        stripped = False
        for channel in _CHANNEL_SUFFIXES:
            if suffix.endswith(channel):
                suffix = suffix[: -len(channel)]
                stripped = True
    return suffix


class _ModelId(NamedTuple):
    """How a catalog id decomposes into a model family member."""

    prefix: str
    version: tuple[int, ...]
    variant: str
    date: tuple[int, ...]
    channel: bool  # named after a release channel (-preview, -latest, ...)


def _model_version(model_id: str) -> _ModelId | None:
    """Split an id into (family prefix, version, variant, snapshot date).

    ``models/gemini-3.1-flash`` -> _ModelId("models/gemini-", (3, 1),
    "-flash", (), False); ``claude-opus-5`` -> _ModelId("claude-opus-",
    (5,), "", (), False).

    Only cleanly versioned ids get a version, so that a size is never mistaken
    for one: the number is 1-2 digits, not zero-padded, and not glued to a
    size unit (``granite-8b``, ``ministral-3b-2512``; but ``gpt-4o`` is
    version 4 with an ``o`` variant), and further
    components only continue across ``.`` or ``-`` before another such
    number that is not followed by a letter (``llama-3.1-70b`` is version
    3.1, size 70b -- version 3, not 3.1.70).
    """
    low, date = _split_date(model_id.lower().lstrip("~@"))
    start = next((i for i, c in enumerate(low) if c.isdigit()), None)
    if start is None:
        # A snapshot date can be the only ordering an id carries, as in
        # antigravity-preview-05-2026.
        return _ModelId(low, (), "", date, False) if date else None
    groups: list[int] = []
    i = end = start
    while True:
        j = i
        while j < len(low) and low[j].isdigit():
            j += 1
        digits = low[i:j]
        if len(digits) > 2 or (len(digits) > 1 and digits[0] == "0"):
            break  # a date stamp or a year, not a version component
        if not groups and j < len(low) and low[j].isalpha():
            k = j
            while k < len(low) and low[k].isalpha():
                k += 1
            if set(low[j:k]) <= _SIZE_UNITS:
                return None  # a size or a count, as in granite-8b
            # Otherwise the letters name a variant, as in gpt-4o: version 4.
        groups.append(int(digits))
        end = j
        if not (j + 1 < len(low) and low[j] in ".-" and low[j + 1].isdigit()):
            break
        k = j + 1
        while k < len(low) and low[k].isdigit():
            k += 1
        if len(low[j + 1:k]) > 2 or (k < len(low) and low[k].isalpha()):
            break
        i = j + 1
    if not groups:
        return None
    suffix = _strip_channels(low[end:])
    return _ModelId(low[:start], tuple(groups), suffix, date,
                    suffix != low[end:])


def _model_rank(parts: _ModelId) -> tuple:
    """Order ids of one family: newest version, then plain name, then newest date.

    Across versions the version wins, so ``gemini-3.8-flash`` beats a dated
    ``gemini-2.5-flash-09-2025``. Within a version the plain id beats its own
    snapshots (``gpt-4o`` over ``gpt-4o-2024-11-20``), a snapshot beats the
    floating ``-latest`` / ``-preview`` alias, and snapshots order by date.
    """
    tier = 0 if parts.channel else (1 if parts.date else 2)
    return parts.version, tier, parts.date


def _shadowed_models(models: list[str]) -> set[str]:
    """Ids made redundant by a newer member of the same model family.

    Three kinds of redundancy: an older version of a family, an older
    generation of it (``gpt-4o`` and ``gpt-5-mini`` once ``gpt-6`` exists --
    a variant suffix names a size or a modality, not a different generation),
    and an unversioned alias of it (``gemini-flash-latest`` names whatever
    ``gemini-3.8-flash`` is today, so listing both offers the same model
    twice).
    """
    newest: dict[tuple[str, str], tuple[tuple, str]] = {}
    families: dict[str, tuple[str, str]] = {}
    parsed: dict[str, _ModelId] = {}
    generation: dict[str, int] = {}
    for model in models:
        parts = _model_version(model)
        if parts is None:
            continue
        family = (parts.prefix, parts.variant)
        rank = _model_rank(parts)
        if family not in newest or rank > newest[family][0]:
            newest[family] = (rank, model)
        families[model] = family
        parsed[model] = parts
        if parts.version:
            generation[parts.prefix] = max(generation.get(parts.prefix, 0),
                                           parts.version[0])
    names = {(prefix + suffix.lstrip("-")).rstrip("-") for prefix, suffix in newest}
    shadowed = set()
    for model in models:
        if model in families:
            if newest[families[model]][1] != model:
                shadowed.add(model)
                continue
            # Same variant, older generation: gpt-4o under gpt-6.
            version = parsed[model].version
            if version and version[0] < generation[parsed[model].prefix]:
                shadowed.add(model)
            continue
        low = model.lower().lstrip("~@")
        alias = _strip_channels(_split_date(low)[0]).rstrip("-")
        if not any(c.isdigit() for c in alias) and alias in names:
            shadowed.add(model)
    return shadowed


def _route_label(route: dict) -> str:
    if route["kind"] == "superleanai":
        model = route.get("model")
        if model:
            return f"superleanai → kimi-coding ({FAST_MODELS[model]}: {model})"
        return "superleanai → kimi-coding (logged gateway, Kimi K3)"
    if route["kind"] == "cursor":
        return f"Cursor · {route['model']} (subscription)"
    if route["kind"] == "codex":
        return f"openai-codex-plan · {route['model']} (subscription)"
    if route["kind"] == "entry":
        return route["entry_id"]
    return f"{route['entry_id']} · {route['model']}"


def _route_haystack(route: dict) -> str:
    """What the picker filter searches: the label plus the provider's name and
    url, so that ``inference.luj.fr`` finds entry ``luj``."""
    return f"{_route_label(route)} {route.get('provider', '')}".lower()


# The picker promotes what is actually used: the five routes picked most
# often in the last week come first, everything else keeps catalog order.
PICK_TOP = 5
PICK_WINDOW_DAYS = 7
# Picks are kept a little longer than the window so that reading the history
# never needs a rewrite; older ones are dropped on the next write.
PICK_HISTORY_DAYS = 30


def _route_key(route: dict) -> str:
    """Stable identity of a route across runs (labels are for humans)."""
    if route["kind"] == "superleanai":
        # The default route keeps the bare key its recorded picks already use.
        return f"superleanai:{route['model']}" if route.get("model") else "superleanai"
    if route["kind"] == "cursor":
        return f"cursor:{route['model']}"
    if route["kind"] == "codex":
        return f"codex:{route['model']}"
    if route["kind"] == "entry":
        return f"entry:{route['entry_id']}"
    return f"model:{route['entry_id']}:{route['model']}"


def _picks_path() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(base) / "agentknit-faces" / "route-picks.json"


def _load_picks(now: float | None = None) -> dict[str, list[float]]:
    """Pick timestamps per route key, without history past the retention."""
    try:
        raw = json.loads(_picks_path().read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    cutoff = (now if now is not None else time.time()) - PICK_HISTORY_DAYS * 86400
    picks: dict[str, list[float]] = {}
    for key, stamps in raw.items():
        if not isinstance(stamps, list):
            continue
        kept = [t for t in stamps if isinstance(t, (int, float)) and t >= cutoff]
        if kept:
            picks[key] = kept
    return picks


def _record_pick(route: dict, now: float | None = None) -> None:
    """Append one pick of ``route`` to the history; never fatal."""
    now = now if now is not None else time.time()
    picks = _load_picks(now)
    picks.setdefault(_route_key(route), []).append(now)
    path = _picks_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(picks))
        tmp.replace(path)
    except OSError:
        pass  # a read-only state dir must not break picking


def _recent_pick_rank(
    routes: list[dict], picks: dict[str, list[float]], now: float | None = None
) -> dict[str, int]:
    """Route key -> position (0-based) among the routes picked most this week.

    Ties go to the route picked most recently, so equal counts still reflect
    what was actually used last. Routes that no longer exist in ``routes``
    are ignored, so a stale history cannot reorder a changed catalog.
    """
    now = now if now is not None else time.time()
    since = now - PICK_WINDOW_DAYS * 86400
    counts: dict[str, tuple[int, float]] = {}
    for route in routes:
        key = _route_key(route)
        stamps = [t for t in picks.get(key, []) if t >= since]
        if stamps:
            counts[key] = (len(stamps), max(stamps))
    ranked = sorted(counts, key=lambda key: counts[key], reverse=True)
    return {key: position for position, key in enumerate(ranked[:PICK_TOP])}


def _picker_order(
    routes: list[dict], indices: list[int], recent: dict[str, int]
) -> list[int]:
    """The promoted routes first (in rank order), then the rest unchanged."""
    return sorted(indices,
                  key=lambda i: (recent.get(_route_key(routes[i]), len(recent)), i))


def _route_choices() -> list[dict]:
    """First-screen routes: the gateway (default, fast), Cursor, the Codex plan, then one per (entry, model)."""
    from agentknit import inference_db as idb

    import tomllib

    with open(idb.db_path(), "rb") as f:
        entries = tomllib.load(f).get("endpoints", {})
    cache_path = Path(idb.db_path()).parent / "models.json"
    cached: dict = {}
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text())

    routes: list[dict] = [
        {"kind": "superleanai", "provider": PROD_GATEWAY},
        *({"kind": "superleanai", "model": m, "provider": PROD_GATEWAY} for m in FAST_MODELS),
        {"kind": "cursor", "model": CURSOR_MODEL, "provider": "cursor.sh"},
    ]
    codex = _codex_models()
    old = _shadowed_models(list(codex))
    routes += [{"kind": "codex", "model": m, "window": window, "shadowed": m in old,
                "provider": "openai chatgpt.com"} for m, window in codex.items()]
    for entry_id in sorted(entries):
        if entry_id == INFERENCE_DB:
            continue
        entry = entries[entry_id]
        if not isinstance(entry, dict):
            continue  # sub-tables (headers, list_models, ...) share the prefix
        if entry.get("dormant"):
            continue  # exhausted/dead account, kept in the db for reference
        provider = f"{entry.get('name', '')} {entry.get('url', '')}"
        types = entry.get("type") or []
        if isinstance(types, str):
            types = [types]
        # agentknit only speaks chat-completions to the entry's url; it
        # cannot honour "messages" (Anthropic /v1/messages) or "responses"
        # (OpenAI Responses API) types and 400/404s on them. Offering those
        # routes only produced guaranteed-broken sessions.
        if "chat-completions" not in types:
            continue
        # A cached list holding only non-chat ids (luj once listed only its
        # speech model) must not hide the chat models the entry declares.
        cached_models = [m for m in (cached.get(entry_id) or {}).get("models") or []
                         if _model_chat_ok(m)]
        models = cached_models or [m for m in entry.get("models") or []
                                   if _model_chat_ok(m)]
        if entry.get("list_models", {}).get("unsupported") and not models:
            continue
        if models:
            shadowed = _shadowed_models(models)
            routes.extend({"kind": "model", "entry_id": entry_id, "model": m,
                           "shadowed": m in shadowed, "provider": provider}
                          for m in sorted(models))
        else:
            routes.append({"kind": "entry", "entry_id": entry_id,
                           "provider": provider})
    return routes


def _matching_routes(routes: list[dict], query: str, recent: dict) -> list[int]:
    """Indices a query shows.

    A catalog that lists every generation of every model is a wall, not a
    choice: only the newest generation and version of each family is listed
    (gpt-4o and gpt-5-mini go once gpt-6 arrives).  Two escape
    hatches keep older ones reachable: typing a full id shows exactly that
    model, and a route picked in the last week is never hidden (the promoted
    five must stay one keypress away).
    """
    text = query.strip().lower()
    terms = text.split()
    hits = [i for i, r in enumerate(routes)
            if all(t in _route_haystack(r) for t in terms)]
    if text:
        exact = [i for i in hits if str(routes[i].get("model", "")).lower() == text]
        if exact:
            return exact
    freshness = [i for i in hits
                 if not routes[i].get("shadowed")
                 or _route_key(routes[i]) in recent]
    return freshness or hits


class ProviderPickerScreen(Screen[dict]):
    """First screen: pick the inference provider / model for this session."""

    CSS = """
    ProviderPickerScreen {
        align: center middle;
    }
    #picker {
        width: 72;
        height: auto;
        max-height: 90%;
        border: round $accent;
        padding: 1 2;
    }
    #picker-filter {
        height: auto;
        margin: 0 0 1 0;
    }
    #picker-list-box {
        height: auto;
        max-height: 30;
    }
    #picker-list-box ListView {
        height: auto;
        max-height: 30;
    }
    #picker-hint {
        color: $text-muted;
    }
    """

    BINDINGS = [("escape", "cancel", "Use default")]

    def __init__(self, routes: list[dict]) -> None:
        super().__init__()
        self._routes = routes
        self._visible = list(range(len(routes)))
        self._generation = 0
        # Read once: the history only changes when this picker records a pick,
        # and a single session makes at most one.
        self._recent = _recent_pick_rank(routes, _load_picks())

    def compose(self) -> ComposeResult:
        with Vertical(id="picker"):
            yield Static("Which inference provider / model?", id="picker-title")
            yield Input(placeholder="filter (e.g. kimi, glm, opus)…", id="picker-filter")
            yield Vertical(id="picker-list-box")
            yield Static("type to filter · ↓/↑/enter: select · esc: default (superleanai)"
                         " · ★: picked in the last 7 days, listed first"
                         " · chat models only, newest generation of each;"
                         " type an id to reach an older version",
                         id="picker-hint")

    def on_mount(self) -> None:
        self._rebuild_list("")
        self.query_one("#picker-filter", Input).focus()

    def _rebuild_list(self, query: str) -> None:
        terms = query.strip().lower().split()
        self._visible = _matching_routes(self._routes, query, self._recent)
        if not terms:
            # Opening the picker: most-picked-this-week first, then the rest
            # in catalog order. A filter query keeps plain catalog order --
            # a short filtered list is easier to scan unsorted.
            self._visible = _picker_order(self._routes, self._visible, self._recent)
        self._generation += 1
        view = ListView(*[
            # Fresh ids each rebuild: the previous ListView unmounts
            # asynchronously, so reusing ids would clash in the DOM registry.
            ListItem(Label(self._display_label(self._routes[i])),
                     id=f"route-{self._generation}-{i}")
            for i in self._visible[:200]  # cap: ListView with 1000+ items is slow
        ])
        box = self.query_one("#picker-list-box", Vertical)
        box.remove_children()
        box.mount(view)

    def _display_label(self, route: dict) -> str:
        """Hint the promotion with a star; filter matching still uses the label."""
        return ("★ " if _route_key(route) in self._recent else "") + _route_label(route)

    def _choose(self, route: dict) -> None:
        _record_pick(route)
        self.dismiss(route)

    @on(Input.Changed)
    def _filter(self, event: Input.Changed) -> None:
        self._rebuild_list(event.value)

    def on_key(self, event) -> None:
        if self.focused and self.focused.id == "picker-filter":
            if event.key == "down":
                self.query_one(ListView).focus()
                event.stop()
                return
            if event.key == "enter":
                # On a unique match, enter picks it directly; otherwise move
                # into the list (same as arrow down).
                event.stop()
                if len(self._visible) == 1:
                    self._choose(self._routes[self._visible[0]])
                elif self._visible:
                    self.query_one(ListView).focus()
                return

    @on(ListView.Selected)
    def _selected(self, event: ListView.Selected) -> None:
        index = int(str(event.item.id).rsplit("-", 1)[-1])
        self._choose(self._routes[index])

    def action_cancel(self) -> None:
        self.dismiss({"kind": "superleanai"})


def _run_route_picker(routes: list[dict]) -> dict:
    """Show the picker as a first screen; returns the chosen route."""
    from textual.app import App

    class PickerApp(App[dict]):
        def compose(self) -> ComposeResult:
            yield from ()

        def on_mount(self) -> None:
            self.push_screen(ProviderPickerScreen(routes),
                             lambda route: self.exit(route))

    app = PickerApp()
    app.run()
    return app.return_value or {"kind": "superleanai"}


def _session_items(route: dict, session_id: str | None) -> nono_launch.Items:
    """The keyring items that a confined session on ``route`` needs, read outside the sandbox.

    A resumed session goes on with the key it was run on, whatever the route (agentknit's
    _bind_schema_to_resumed_session). Confined sessions write the snapshot that names it, so
    only the key of the route the operator picked is ever read: another one is refused.
    """
    from agentknit import _core, inference_db as idb

    if route["kind"] == "codex":
        return {}  # the command reads ~/.codex/auth.json, which the sandbox leaves open
    if route["kind"] == "cursor":
        import keyring

        key = os.environ.get("CURSOR_API_KEY") or keyring.get_password("cursor", "api_key")
        return {("cursor", "api_key"): key} if key else {}
    superlean = route["kind"] == "superleanai"
    entry_id, model = (INFERENCE_DB, route.get("model", MODEL)) if superlean else (route["entry_id"], route["model"])
    entry = idb.load_entry(entry_id)
    sources = [(s["service"], s["username"]) for s in entry.get("key") or [] if s.get("source") == "keyring"]
    schema = {"model": model, "inference_db": entry_id, "endpoint": idb.entry_url(entry, model)}
    bound = _core._bind_schema_to_resumed_session(schema, session_id) if session_id else schema
    item = (bound.get("keyring_service"), bound.get("keyring_username"))
    if (item not in sources) if any(item) else bound.get("inference_db") not in (None, entry_id):
        used = "/".join(map(str, item)) if any(item) else bound["inference_db"]
        raise RuntimeError(f"session {session_id} ran with the key of {used}: pick that route to resume it")
    if superlean:
        return {(KEYRING_SERVICE, "SUPERLEAN_API_KEY"): _api_token()}
    # Under the name of every keyring source: the key can come from a file or a command that
    # the sandbox closes, and the session tries the keyring next.
    key = _core._get_key_for_schema(schema)
    return dict.fromkeys(sources, key) if key else {}


def main() -> int:
    route = nono_launch.confined_route()
    local = "--local" in sys.argv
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
    task = " ".join(task_args)

    confine = route is None and nono_launch.wanted(sys.argv)
    if confine and local:
        print("--local needs --no-sandbox: the sandbox closes the loopback ports", file=sys.stderr)
        return 2
    if route is None:
        route = _run_route_picker(_route_choices())
    if confine:
        try:
            if route["kind"] == "entry":
                route = {**route, "model": input("model id: ").strip()}
            nono_launch.start(route, _session_items(route, session_id))
        except (AuthenticationError, AgentSpecInvalidError, RuntimeError, OSError, ImportError) as exc:
            print(f"not started in the sandbox: {exc}", file=sys.stderr)
            return 2

    # Strict cache proof is Kimi's guarantee: the coding-plan API reports
    # cached_tokens on every call once the prefix floor is crossed.  Other
    # entries cannot honour it -- Google's OpenAI-compatible surface returns no
    # cache accounting at all -- so it is on for the gateway route and opt-in
    # elsewhere (--strict-cache-proof / --no-strict-cache-proof).
    strict_cache_proof = "--strict-cache-proof" in sys.argv or (
        route["kind"] == "superleanai" and "--no-strict-cache-proof" not in sys.argv)

    try:
        if route["kind"] == "superleanai":
            _patch_accept_encoding()
            if local:
                token = _mint_proxy_jwt(_keyring_password(KEYRING_KIMI_KEY), _jwt_secret())
            else:
                token = _api_token()
            if local:
                _proc, port = _start_local_proxy()
                gateway_base = f"http://127.0.0.1:{port}"
                print(f"superleanai middleware (local) on {gateway_base}/{PROFILE_NAME}/v1")
            else:
                gateway_base = PROD_GATEWAY
                _wait_for_gateway(gateway_base)
                print(f"superleanai middleware (production) on {gateway_base}/{PROFILE_NAME}/v1")
            schema = _build_schema(gateway_base, token, route.get("model", MODEL))
        elif route["kind"] == "cursor":
            schema = _build_cursor_schema(route["model"])
        elif route["kind"] == "codex":
            schema = _build_codex_schema(route["model"], route["window"])
        else:
            model = route.get("model") or input("model id: ").strip()
            schema = _build_entry_schema(route["entry_id"], model)

        validate_schema(schema)
        agentknit.check_and_display_pricing(schema)
    except AgentSpecDisabledError as exc:
        print(f"Agent disabled: {exc.comment or exc}", file=sys.stderr)
        return 2
    except AgentSpecInvalidError as exc:
        print(exc, file=sys.stderr)
        return 2
    except PricingLimitExceededError as exc:
        print(f"ABORT: {exc}", file=sys.stderr)
        return 2
    except AuthenticationError as exc:
        print(f"Authentication error: {exc}", file=sys.stderr)
        return 2
    except RateLimitError as exc:
        print(f"Rate limited: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2

    app = AgentTUI(
        schema,
        non_interactive=non_interactive,
        session_id=session_id,
        system_prompt_supplement=_SUPPLEMENT,
        prefill=task,
        strict_cache_proof=strict_cache_proof,
        # Kimi caches prefixes in 256-token blocks (measured 2026-12-24: a
        # 327-token prompt hits 256): below one block no call can hit.
        min_cacheable_tokens=256 if route["kind"] == "superleanai" else None,
    )
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
