#!/usr/bin/env bash
# yogaco: Claude Code with yoga-ai's local model.
#
#   yogaco [claude arguments...]
#   MODEL=qwen4-35b-a3b CTX=65536 yogaco
#
# - If the local server does not answer, it starts it with `make serve` (isolated
#   systemd unit yoga-llama: an OOM kills only the server, not the session).
# - If another model is running, it leaves it alone: it stops and says so.
# - Loads the mods/yogaco-hud mod (only here): a band above the prompt with model,
#   server tok/s and context.
# - Claude Code uses a separate config folder (~/.claude-yoga): login, settings,
#   history and memory of your normal installation stay untouched. No traffic
#   to Anthropic (telemetry off).
set -euo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
MODEL="${MODEL:-qwen4-35b-a3b-yoga}"
CTX="${CTX:-65536}"          # Claude Code's system prompt + tools exceed 20k tokens
PORT="${PORT:-8080}"
URL="http://127.0.0.1:$PORT"

running_slots() { curl -sf "$URL/props" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("total_slots",1))' 2>/dev/null; }
running_model() { curl -sf "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null; }

if curl -sf "$URL/health" >/dev/null 2>&1; then
  cur="$(running_model || true)"
  if [ "$cur" != "$MODEL" ]; then
    echo "yogaco: '$cur' is already running on port $PORT (wanted: '$MODEL')." >&2
    echo "        use MODEL=$cur yogaco, or 'make -C $ROOT stop' and try again." >&2
    exit 1
  fi
  if [ "$(running_slots || echo 1)" -gt 1 ]; then
    echo "yogaco: the server has several slots: Claude Code's side requests would run in parallel" >&2
    echo "        with the conversation and decode collapses (3-7 tok/s). Restart it: 'make -C $ROOT stop' and run yogaco again." >&2
    exit 1
  fi
else
  if systemctl --user is-active -q yoga-llama 2>/dev/null; then
    echo "yogaco: the yoga-llama server is already starting, waiting..." >&2
  else
    echo "yogaco: starting $MODEL (ctx $CTX) on port $PORT..." >&2
    make -s -C "$ROOT" serve MODEL="$MODEL" CTX="$CTX" PORT="$PORT" NP=1
  fi
  for _ in $(seq 1 600); do
    curl -sf "$URL/health" >/dev/null 2>&1 && break
    if ! systemctl --user is-active -q yoga-llama 2>/dev/null; then
      echo "yogaco: the server stopped while starting, see the log in $ROOT/results/" >&2
      exit 1
    fi
    sleep 1
  done
  curl -sf "$URL/health" >/dev/null || { echo "yogaco: the server does not answer after 10 minutes" >&2; exit 1; }
fi

# the server's real context window (Claude Code does not know the model and would assume 1M:
# auto-compact would never trigger before the server rejects the request)
N_CTX="$(curl -sf "$URL/props" | python3 -c 'import json,sys; print(json.load(sys.stdin)["default_generation_settings"]["n_ctx"])' 2>/dev/null || echo "$CTX")"
export CLAUDE_CODE_MAX_CONTEXT_TOKENS="$N_CTX"

export CLAUDE_CONFIG_DIR="${YOGACO_CONFIG_DIR:-$HOME/.claude-yoga}"
export ANTHROPIC_BASE_URL="$URL"
export ANTHROPIC_AUTH_TOKEN="local"
unset ANTHROPIC_API_KEY
export ANTHROPIC_MODEL="$MODEL"
export ANTHROPIC_SMALL_FAST_MODEL="$MODEL"
export ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL"
export ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$MODEL"
export CLAUDE_CODE_SUBAGENT_MODEL="$MODEL"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
# a single slot (requests queue up; the server's RAM cache restores the conversation after
# a side request): as few side requests as possible, each one makes the conversation wait
export CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION=0
export CLAUDE_CODE_ENABLE_AWAY_SUMMARY=0
export CLAUDE_CODE_DISABLE_AGENT_PROGRESS_SUMMARIES=1
export CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1
export DISABLE_TELEMETRY=1
export DISABLE_ERROR_REPORTING=1
export API_TIMEOUT_MS=3600000        # the first prefill of the system prompt takes a while
export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-16384}"
mkdir -p "$CLAUDE_CONFIG_DIR"
# auto mode has a classifier check every tool call, i.e. another request to the local model
# with the whole context: too slow here. Default: file edits accepted, commands asked.
# (only if no defaultMode was chosen yet: your own choice stays)
python3 - "$CLAUDE_CONFIG_DIR/settings.json" <<'PY'
import json, os, sys
p = sys.argv[1]
d = json.load(open(p)) if os.path.exists(p) and os.path.getsize(p) else {}
perm = d.setdefault("permissions", {})
if "defaultMode" not in perm:
    perm["defaultMode"] = "acceptEdits"
    json.dump(d, open(p, "w"), indent=2)
PY

export YOGACO=1   # the yogaco-hud mod only draws with this marker
# Shorter, stable prompt (long-context prefill is the bottleneck, ~100 tok/s):
# - only the essential tools: the definitions of Agent, Workflow, ScheduleWakeup... are ~6k tokens
#   (YOGACO_TOOLS=default to get them all)
# - the sections that change at every start (cwd, git status, environment) leave the system prompt:
#   the prefix stays identical across sessions and the server's RAM cache reuses it
exec claude --plugin-dir "$ROOT/mods/yogaco-hud" \
  --tools "${YOGACO_TOOLS:-Bash,Read,Edit,Write}" \
  --exclude-dynamic-system-prompt-sections "$@"
