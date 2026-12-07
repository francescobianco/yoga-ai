#!/usr/bin/env bash
# yogaco: Claude Code con il modello locale di yoga-ai.
#
#   yogaco [argomenti di claude...]
#   MODEL=qwen4-35b-a3b CTX=65536 yogaco
#
# - Se il server locale non risponde, lo avvia con `make serve` (unit systemd
#   isolata yoga-llama: un OOM uccide solo il server, non la sessione).
# - Se sta girando un altro modello, non lo tocca: si ferma e lo dice.
# - Carica la mod mods/yogaco-hud (solo qui): riga sopra il prompt con modello,
#   tok/s del server e contesto.
# - Claude Code usa una cartella di configurazione separata (~/.claude-yoga):
#   login, impostazioni, cronologia e memoria della tua installazione normale
#   restano intatti. Nessun traffico verso Anthropic (telemetria spenta).
set -euo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
MODEL="${MODEL:-qwen4-35b-a3b-yoga}"
CTX="${CTX:-65536}"          # il prompt di sistema + tool di Claude Code supera i 20k token
PORT="${PORT:-8080}"
URL="http://127.0.0.1:$PORT"

running_slots() { curl -sf "$URL/props" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("total_slots",1))' 2>/dev/null; }
running_model() { curl -sf "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null; }

if curl -sf "$URL/health" >/dev/null 2>&1; then
  cur="$(running_model || true)"
  if [ "$cur" != "$MODEL" ]; then
    echo "yogaco: sulla porta $PORT gira già '$cur' (voluto: '$MODEL')." >&2
    echo "        usa MODEL=$cur yogaco, oppure 'make -C $ROOT stop' e riprova." >&2
    exit 1
  fi
  if [ "$(running_slots || echo 1)" -gt 1 ]; then
    echo "yogaco: il server ha più slot: le richieste secondarie di Claude Code girerebbero in parallelo" >&2
    echo "        alla conversazione e il decode crolla (3-7 tok/s). Riavvialo: 'make -C $ROOT stop' e rilancia yogaco." >&2
    exit 1
  fi
else
  if systemctl --user is-active -q yoga-llama 2>/dev/null; then
    echo "yogaco: il server yoga-llama si sta già avviando, attendo..." >&2
  else
    echo "yogaco: avvio $MODEL (ctx $CTX) sulla porta $PORT..." >&2
    make -s -C "$ROOT" serve MODEL="$MODEL" CTX="$CTX" PORT="$PORT" NP=1
  fi
  for _ in $(seq 1 600); do
    curl -sf "$URL/health" >/dev/null 2>&1 && break
    if ! systemctl --user is-active -q yoga-llama 2>/dev/null; then
      echo "yogaco: il server si è fermato durante l'avvio, vedi il log in $ROOT/results/" >&2
      exit 1
    fi
    sleep 1
  done
  curl -sf "$URL/health" >/dev/null || { echo "yogaco: il server non risponde dopo 10 minuti" >&2; exit 1; }
fi

# finestra di contesto reale del server (Claude Code non conosce il modello e assumerebbe 1M:
# l'auto-compact non scatterebbe mai prima che il server rifiuti la richiesta)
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
# una sola slot (le richieste vanno in fila; la cache in RAM del server ripristina la conversazione dopo
# una richiesta secondaria): meno richieste accessorie possibile, ognuna fa aspettare la conversazione
export CLAUDE_CODE_ENABLE_PROMPT_SUGGESTION=0
export CLAUDE_CODE_ENABLE_AWAY_SUMMARY=0
export CLAUDE_CODE_DISABLE_AGENT_PROGRESS_SUMMARIES=1
export CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1
export DISABLE_TELEMETRY=1
export DISABLE_ERROR_REPORTING=1
export API_TIMEOUT_MS=3600000        # il primo prefill del prompt di sistema richiede tempo
export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${CLAUDE_CODE_MAX_OUTPUT_TOKENS:-16384}"
mkdir -p "$CLAUDE_CONFIG_DIR"
# auto mode fa valutare ogni tool call da un classificatore, cioè un'altra richiesta al modello
# locale con tutto il contesto: troppo lento qui. Default: modifiche ai file accettate, comandi chiesti.
# (solo se non è già stato scelto un defaultMode: una tua scelta resta)
python3 - "$CLAUDE_CONFIG_DIR/settings.json" <<'PY'
import json, os, sys
p = sys.argv[1]
d = json.load(open(p)) if os.path.exists(p) and os.path.getsize(p) else {}
perm = d.setdefault("permissions", {})
if "defaultMode" not in perm:
    perm["defaultMode"] = "acceptEdits"
    json.dump(d, open(p, "w"), indent=2)
PY

export YOGACO=1   # la mod yogaco-hud disegna solo con questo marcatore
# Prompt più corto e stabile (il prefill a contesto lungo è il collo di bottiglia, ~100 tok/s):
# - solo i tool essenziali: le definizioni di Agent, Workflow, ScheduleWakeup... sono ~6k token
#   (YOGACO_TOOLS=default per averli tutti)
# - le sezioni che cambiano a ogni avvio (cwd, git status, ambiente) escono dal prompt di sistema:
#   il prefisso resta identico tra sessioni e la cache in RAM del server lo riusa
exec claude --plugin-dir "$ROOT/mods/yogaco-hud" \
  --tools "${YOGACO_TOOLS:-Bash,Read,Edit,Write}" \
  --exclude-dynamic-system-prompt-sections "$@"
