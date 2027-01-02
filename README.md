# agentknit-faces

Thin launchers ("faces") that run [agentknit](https://pypi.org/project/agentknit/)
against a specific LLM, provider, or backend. Each face hardcodes a model
endpoint and forwards everything else (REPL, tool loop, session storage,
`--session`, ...) to agentknit itself.

## Install & run

```bash
uvx agentknit-glm-5.3 "<task>"          # one-shot, fresh conversation
uvx agentknit-glm-5.3                   # interactive REPL
```

`uvx` pulls the `agentknit-faces` package from PyPI on demand. TUI faces need
the `tui` extra:

```bash
uvx --from "agentknit-faces[tui]" agentknit-glm-5.3-tui
```

## Faces shipped on PyPI

| Command | Backend |
|---|---|
| `agentknit-glm-5.3` | glm-5.3 via api.z.ai |
| `agentknit-glm-5.3-tui` | glm-5.3 via api.z.ai, Textual TUI |
| `agentknit-glm-5.3-flash-tui` | glm-5.3-flash via api.z.ai, Textual TUI |
| `agentknit-deepseek-v4-flash` | DeepSeek V4 Flash via the official DeepSeek API (`api.deepseek.com`) |
| `agentknit-gpt-5.6-sol-surplus` | GPT-5.6 Sol via Surplus Intelligence (`api.surplusintelligence.ai/min10/v1`) |
| `agentknit-kimi-k3` | Kimi K3 via the official Kimi Coding Plan API |
| `agentknit-kimi-k3-tui` | Kimi K3 via the official Kimi Coding Plan API, Textual TUI |
| `agentknit-kimi-k3.1-python` | Kimi K3.1 Pro via the Kimi Coding Plan API; only `read_file`, `write_file`, `str_replace`, and `python` tools |
| `agentknit-kimi-k3.1-python-repl` | Kimi K3.1 Pro via the Kimi Coding Plan API; one persistent `python` REPL tool for everything, including reading, writing, and editing files |

API keys are resolved from the system keyring (never from source-controlled
env files):

| Face | keyring service | keyring username |
|---|---|---|
| glm faces | `z.ai` | `api_key` |
| deepseek faces | `login2` | `deepseek_api_key` |
| GPT-5.6 Sol via Surplus | `login2` | `api.surplusintelligence.ai` |
| kimi faces | `login2` | `kimi_api_key` |

### Coding sessions as notebooks

`agentknit-kimi-k3.1-python-repl` automatically maintains every session as a
valid Jupyter notebook (nbformat 4.5), with no extra dependency. User prompts
and assistant replies become Markdown cells. Each `python` tool call becomes a
code cell, with stdout, stderr, execution count, and the exit code in cell
metadata. Writes are atomic after each durable agent event, so the notebook is
readable while the agent is working.

The notebook is stored beside the session's JSONL transcript. On resume, the
canonical notebook is `<session_id>.ipynb` in the model's session directory and
is rebuilt from saved history before new cells are appended. Pass `--notebook`
to print its path, or `--notebook <path>` to choose a different file.

### Minimum cacheable prompt size

Providers cache nothing below a floor, and agentknit's strict
cache-proof mode needs to know it (`min_cacheable_tokens`) so that a
legitimately uncacheable short prompt is not reported as a caching failure.
The faces declare the floor in their schema:

| Backend | Floor | Basis |
|---|---|---|
| z.ai (`glm-5.3`, `glm-5.3-flash`) | 66 prompt tokens | measured: prefixes are cached in 64-token blocks; prompt 63/64/65 → `cached_tokens: 0`, prompt 66 → `cached_tokens: 64` |
| Kimi Coding Plan (`k3`) | 256 prompt tokens | measured: prefixes are cached in 256-token blocks; a 327-token prompt hits 256 |

Kimi also omits its cache fields on every miss instead of sending 0, whatever
the prompt size, so the Kimi faces declare `reports_cache_on_hit_only`; without
it a first call that misses aborts with `CacheProofError`. The faces that
run on the installed agentknit keep a 4096 floor for releases that predate
that field.

See `tests/test_min_cacheable_tokens.py` for the measurement notes and the
regression tests.

## Usage

```bash
agentknit-glm-5.3 "<task>"                  # one-shot, fresh conversation
agentknit-glm-5.3                           # interactive REPL
agentknit-glm-5.3 --session <id> "<task>"   # resume a previous conversation
echo "<task>" | agentknit-glm-5.3           # task piped via stdin
```

## Local-only faces (not on PyPI)

The repo also hosts faces with machine-specific paths (local checkouts,
subprocess completion scripts, internal gateways). They stay out of the
wheel and are symlinked into `~/bin` locally:

| Script | Backend |
|---|---|
| `agent-glm-5.3-tui-superlean.py` | glm-5.3 TUI routed through the superleanai production middleware |
| `agent-kimi-k3-tui-superlean.py` | Kimi K3 TUI routed through the superleanai middleware |
| `agent-gpt-5.6-luna-copilot.py` | GitHub Copilot GPT-5.6 Luna (needs `~/bin/copilot-gpt-5.6-luna.py`) |
| `agent-gpt-6.1-terra-codex.py` | GPT-6.1 Terra over the ChatGPT (Codex) plan, through `~/bin/openai-completions.py` (agent-fleet); no API key, the plan's quota is spent |
| `agent-deepseek-flash.py` / `agent-deepseek-flash-tui.py` | DeepSeek Flash via the official DeepSeek API (`api.deepseek.com`); REPL and Textual TUI |
| `agent-deepseek-v4-flash-zen-async.py` | DeepSeek V4 Flash (free) via the Zen backend |
| `agent-deepseek-v4-flash-async.py` | Abstract async agent loop, parametrised by model |
| `agent-claude-haiku-async.py` | Claude Haiku (via claude.ai OAuth), agent-workflow wrapped |

In a terminal, `agent-kimi-k3-tui-superlean.py` (`~/bin/a`) starts its session confined by nono, through
`~/bin/nono-agent.py` at level `secure`. The route is picked outside, and the session gets the API key of that
route only, in a kernel session keyring (`nono_launch.py`). `--no-sandbox` starts it as before; `--local` needs it.
Like every confined session, it does not start in the home directory itself.

`~/bin/a` runs from a released copy, which confined sessions cannot write, and so do the two packages it imports.
After a commit in one of the three repositories, `release-bin.py` (agent-fleet) names it. Read the change, then add `--yes`:

```bash
cd ~/workspace/prototypes
release-bin.py agentknit/agentknit/__init__.py agentknit-tui/agentknit_tui/__init__.py
release-bin.py --allow-workspace-paths a
```

The only workspace path left in the face is the gateway that `--local` starts.

## Development

Face files use dashes (`agent-glm-5.3.py`) for direct execution; the wheel
packages underscore-named copies. Regenerate them before building:

```bash
./build-modules.sh
python -m build --wheel
```
