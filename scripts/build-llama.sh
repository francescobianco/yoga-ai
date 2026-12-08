#!/usr/bin/env bash
# Build llama.cpp tuned for Intel Core Ultra (Meteor Lake) + Arc iGPU (Vulkan).
# Usage: scripts/build-llama.sh [ref]   (default: latest master; 'keep' = do not fetch)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/vendor/llama.cpp"
REF="${1:-master}"

if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$SRC"
fi
[ "$REF" = keep ] || { git -C "$SRC" fetch --depth 1 origin "$REF"; git -C "$SRC" reset -q --hard; git -C "$SRC" checkout -q FETCH_HEAD; }

# yoga-ai patches (patches/*.patch), applied in order on top of upstream
for p in "$ROOT"/patches/*.patch; do
  [ -e "$p" ] || continue
  git -C "$SRC" apply --check "$p" 2>/dev/null && git -C "$SRC" apply "$p" && echo "patch: $(basename "$p")"
done

# Ubuntu 24.04's glslc (shaderc 2023.8) does NOT support GL_EXT_integer_dot_product:
# without it ggml-vulkan loses the DP4a path (MMVQ) -> much slower decode on Intel.
# We use the glslc from the LunarG Vulkan SDK (downloaded into vendor/, no sudo).
SDK_VER="${VULKAN_SDK_VERSION:-1.4.363.0}"
SDK="$ROOT/vendor/vulkansdk/$SDK_VER/x86_64"
if [ ! -x "$SDK/bin/glslc" ]; then
  mkdir -p "$ROOT/vendor/vulkansdk"
  curl -L "https://sdk.lunarg.com/sdk/download/$SDK_VER/linux/vulkansdk-linux-x86_64-$SDK_VER.tar.xz" \
    | tar -xJ -C "$ROOT/vendor/vulkansdk"
fi

# GGML_NATIVE=ON  -> the 155H's AVX2 / AVX-VNNI / FMA
# GGML_VULKAN=ON  -> offload to the Arc iGPU (unified memory)
cmake -S "$SRC" -B "$SRC/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DVulkan_GLSLC_EXECUTABLE="$SDK/bin/glslc" \
  -DGGML_NATIVE=ON \
  -DGGML_VULKAN=ON \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build "$SRC/build" -j"$(nproc)" --target llama-server llama-cli llama-bench llama-completion llama-quantize llama-perplexity

mkdir -p "$ROOT/bin"
for b in llama-server llama-cli llama-bench; do
  ln -sf "$SRC/build/bin/$b" "$ROOT/bin/$b"
done
echo "OK: $(git -C "$SRC" rev-parse --short HEAD) -> $ROOT/bin"
