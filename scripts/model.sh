#!/usr/bin/env bash
# Gestione modelli via LM Studio (lms) - runtime llama.cpp Vulkan su Arc iGPU.
# Uso: scripts/model.sh list                 # modelli registrati in models.conf
#      scripts/model.sh pull  <nome>         # scarica in models/ e importa in LM Studio (symlink)
#      scripts/model.sh load  <nome> [ctx]   # avvia server LM Studio e carica il modello
#      scripts/model.sh serve <nome> [ctx]  # llama-server nostro su :8080 (consigliato)
#      scripts/model.sh unload
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONF="$ROOT/models.conf"
LMS="${LMS:-$HOME/.lmstudio/bin/lms}"

lookup() {
  local name
  while IFS='|' read -r name FILE URL XARGS; do
    name="$(echo $name)"; FILE="$(echo $FILE)"; URL="$(echo $URL)"; XARGS="$(echo $XARGS)"
    [ "$name" = "$1" ] && break
  done < <(grep -v '^#' "$CONF")
  [ "$name" = "$1" ] || { echo "modello '$1' non trovato in models.conf" >&2; exit 1; }
  REPO="$(echo "$URL" | sed -E 's#https://huggingface.co/([^/]+/[^/]+)/.*#\1#')"
}

case "${1:-list}" in
  list)
    grep -v '^#' "$CONF" | awk -F'|' '{gsub(/ +/,"",$1); gsub(/ +/,"",$2); printf "%-20s %s\n",$1,$2}' ;;
  pull)
    lookup "$2"; mkdir -p "$ROOT/models"
    curl -L --retry 5 -C - -o "$ROOT/models/$FILE" "$URL"
    # lms import -l crea symlink relativi (rotti): lo facciamo a mano, assoluto
    mkdir -p "$HOME/.lmstudio/models/$REPO"
    ln -sfn "$ROOT/models/$FILE" "$HOME/.lmstudio/models/$REPO/$FILE" ;;
  load)
    lookup "$2"; CTX="${3:-32768}"
    "$LMS" server start
    "$LMS" unload --all >/dev/null 2>&1 || true
    # gpu max = tutti i layer su Arc (memoria unificata, heap Vulkan ~23 GB)
    # lms load fa fuzzy-match sul nome: risolviamo il modelKey esatto dal path
    KEY="$("$LMS" ls --json | python3 -c "import sys,json;print(next(m['modelKey'] for m in json.load(sys.stdin) if m['path']=='$REPO/$FILE'))")"
    "$LMS" load "$KEY" -y --gpu max -c "$CTX" --identifier "$2"
    "$LMS" ps ;;
  serve)
    # Build nostra (scripts/build-llama.sh): int dot attivo, ~1.8x più veloce di LM Studio.
    # -bs (backend sampling): campiona su GPU, evita la sync per token -> 16 -> 22.5 tok/s su LFM2.5-24B.
    # -np 1: un solo agent alla volta, niente KV sprecata per slot paralleli.
    #   Con una slot la cache in RAM (--cache-ram) ripristina la conversazione dopo una richiesta diversa
    #   (misurato: 26 token rielaborati invece di 6420). NP>1 fa girare le richieste in parallelo: il decode crolla.
    # -ot per_layer_token_embd=CPU: tabella n-gram di Qwen4 in RAM/SSD (mmap), non nell'heap Vulkan.
    # --load-mode mmap: con Vulkan il default 'auto' NON usa mmap e la tabella (11 GB) finisce in RAM anonima -> OOM.
    # --cache-ram 2048: la prompt cache di default arriva a 8 GB di RAM.
    NAME="$2"; lookup "$NAME"; CTX="${3:-32768}"; shift $(( $# >= 3 ? 3 : 2 ))
    "$LMS" unload --all >/dev/null 2>&1 || true
    exec "$ROOT/bin/llama-server" -m "$ROOT/models/$FILE" --alias "$NAME" \
      --host 127.0.0.1 --port "${PORT:-8080}" -c "$CTX" --jinja \
      -ngl 999 -fa on -ub 512 -np "${NP:-1}" $([ "${NP:-1}" -gt 1 ] && echo -kvu) -bs -ot per_layer_token_embd=CPU \
      --load-mode mmap --lazy-mode on --cache-ram 2048 --metrics $XARGS "$@" ;;
  unload)
    "$LMS" unload --all ;;
  *) echo "uso: $0 list|pull|load|serve|unload"; exit 1 ;;
esac
