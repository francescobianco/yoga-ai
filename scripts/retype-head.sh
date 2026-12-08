#!/usr/bin/env bash
# Re-quantize only token_embd/output (the vocabulary "head") to a type with a fast kernel
# on Arc Xe-LPG, leaving every other tensor bit-identical.
#
# Why: the q6_K mat-vec on Vulkan/Intel runs at ~26 GFLOPS; LFM2.5's head (128k x 2048)
# cost 20 ms/token out of ~75. In q8_0 it costs ~5 ms (and q8_0 is more accurate than q6_K).
#
# Usage: scripts/retype-head.sh <in.gguf> <out.gguf> [type=q8_0]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IN="$1"; OUT="$2"; TYPE="${3:-q8_0}"
Q="$ROOT/vendor/llama.cpp/build/bin/llama-quantize"
[ -x "$Q" ] || cmake --build "$ROOT/vendor/llama.cpp/build" -j"$(nproc)" --target llama-quantize

# Base = the file's main type (Q4_0 -> Q4_0 is bit-exact); COPY would ignore the overrides.
"$Q" --allow-requantize --token-embedding-type "$TYPE" --output-tensor-type "$TYPE" "$IN" "$OUT" Q4_0

# Check: only the head may change
PYTHONPATH="$ROOT/vendor/llama.cpp/gguf-py" python3 - "$IN" "$OUT" <<'EOF'
import sys
import numpy as np
from gguf import GGUFReader
a, b = GGUFReader(sys.argv[1]), GGUFReader(sys.argv[2])
tb = {t.name: t for t in b.tensors}
diff = [t.name for t in a.tensors
        if t.tensor_type != tb[t.name].tensor_type
        or not np.array_equal(np.asarray(t.data).view(np.uint8), np.asarray(tb[t.name].data).view(np.uint8))]
print("changed tensors:", diff)
sys.exit(0 if set(diff) <= {"token_embd.weight", "output.weight"} else 1)
EOF
