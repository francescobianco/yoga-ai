#!/usr/bin/env bash
# Riconverte solo token_embd/output (la "testa" sul vocabolario) in un tipo con kernel veloce
# su Arc Xe-LPG, lasciando bit-identici tutti gli altri tensori.
#
# Perché: il mat-vec q6_K su Vulkan/Intel va a ~26 GFLOPS; la testa di LFM2.5 (128k x 2048)
# costava 20 ms/token su ~75. In q8_0 costa ~5 ms (e q8_0 è più preciso di q6_K).
#
# Uso: scripts/retype-head.sh <in.gguf> <out.gguf> [tipo=q8_0]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IN="$1"; OUT="$2"; TYPE="${3:-q8_0}"
Q="$ROOT/vendor/llama.cpp/build/bin/llama-quantize"
[ -x "$Q" ] || cmake --build "$ROOT/vendor/llama.cpp/build" -j"$(nproc)" --target llama-quantize

# Base = tipo prevalente del file (Q4_0 -> Q4_0 è bit-esatto); COPY ignorerebbe gli override.
"$Q" --allow-requantize --token-embedding-type "$TYPE" --output-tensor-type "$TYPE" "$IN" "$OUT" Q4_0

# Verifica: deve cambiare solo la testa
PYTHONPATH="$ROOT/vendor/llama.cpp/gguf-py" python3 - "$IN" "$OUT" <<'EOF'
import sys
import numpy as np
from gguf import GGUFReader
a, b = GGUFReader(sys.argv[1]), GGUFReader(sys.argv[2])
tb = {t.name: t for t in b.tensors}
diff = [t.name for t in a.tensors
        if t.tensor_type != tb[t.name].tensor_type
        or not np.array_equal(np.asarray(t.data).view(np.uint8), np.asarray(tb[t.name].data).view(np.uint8))]
print("tensori modificati:", diff)
sys.exit(0 if set(diff) <= {"token_embd.weight", "output.weight"} else 1)
EOF
