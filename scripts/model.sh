#!/usr/bin/env bash
# Model management: our llama-server, or LM Studio (lms) with its llama.cpp Vulkan runtime.
# Usage: scripts/model.sh list                 # models registered in models.conf
#        scripts/model.sh pull  <name>         # download into models/ and link into LM Studio (symlink)
#        scripts/model.sh serve <name> [ctx]   # our llama-server on :8080 (recommended)
#        scripts/model.sh load  <name> [ctx]   # start the LM Studio server and load the model
#        scripts/model.sh unload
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
  [ "$name" = "$1" ] || { echo "model '$1' not found in models.conf" >&2; exit 1; }
  REPO="$(echo "$URL" | sed -E 's#https://huggingface.co/([^/]+/[^/]+)/.*#\1#')"
}

case "${1:-list}" in
  list)
    grep -v '^#' "$CONF" | awk -F'|' '{gsub(/ +/,"",$1); gsub(/ +/,"",$2); printf "%-20s %s\n",$1,$2}' ;;
  pull)
    lookup "$2"; mkdir -p "$ROOT/models"
    curl -L --retry 5 -C - -o "$ROOT/models/$FILE" "$URL"
    # lms import -l creates relative (broken) symlinks: make an absolute one by hand
    mkdir -p "$HOME/.lmstudio/models/$REPO"
    ln -sfn "$ROOT/models/$FILE" "$HOME/.lmstudio/models/$REPO/$FILE" ;;
  load)
    lookup "$2"; CTX="${3:-32768}"
    "$LMS" server start
    "$LMS" unload --all >/dev/null 2>&1 || true
    # gpu max = all layers on the Arc iGPU (unified memory, Vulkan heap ~23 GB)
    # lms load fuzzy-matches the name: resolve the exact modelKey from the path
    KEY="$("$LMS" ls --json | python3 -c "import sys,json;print(next(m['modelKey'] for m in json.load(sys.stdin) if m['path']=='$REPO/$FILE'))")"
    "$LMS" load "$KEY" -y --gpu max -c "$CTX" --identifier "$2"
    "$LMS" ps ;;
  serve)
    # Our build (scripts/build-llama.sh): integer dot enabled, ~1.8x faster than LM Studio.
    # -bs (backend sampling): sample on the GPU, no sync per token -> 16 -> 22.5 tok/s on LFM2.5-24B.
    # -np 1: one agent at a time, no KV wasted on parallel slots.
    #   With one slot the RAM cache (--cache-ram) restores the conversation after an unrelated request
    #   (measured: 26 tokens reprocessed instead of 6420). NP>1 runs requests in parallel: decode collapses.
    # -ot per_layer_token_embd=CPU: Qwen4's n-gram table stays in RAM/SSD (mmap), not in the Vulkan heap.
    # --load-mode mmap: with Vulkan the default 'auto' does NOT use mmap and the table (11 GB) lands in anonymous RAM -> OOM.
    # --cache-ram 2048: the default prompt cache grows up to 8 GB of RAM.
    NAME="$2"; lookup "$NAME"; CTX="${3:-32768}"; shift $(( $# >= 3 ? 3 : 2 ))
    "$LMS" unload --all >/dev/null 2>&1 || true
    exec "$ROOT/bin/llama-server" -m "$ROOT/models/$FILE" --alias "$NAME" \
      --host 127.0.0.1 --port "${PORT:-8080}" -c "$CTX" --jinja \
      -ngl 999 -fa on -ub 512 -np "${NP:-1}" $([ "${NP:-1}" -gt 1 ] && echo -kvu) -bs -ot per_layer_token_embd=CPU \
      --load-mode mmap --lazy-mode on --cache-ram 2048 --metrics $XARGS "$@" ;;
  unload)
    "$LMS" unload --all ;;
  *) echo "usage: $0 list|pull|load|serve|unload"; exit 1 ;;
esac
