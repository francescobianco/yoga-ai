# Qwen4-35B-A3B on Arc Xe-LPG (155H): log and roadmap towards 30 tok/s

Model: 35B parameters (3B active) + a 20B n-gram table ("engram", per_layer_token_embd) + an MTP layer.
Layout: 40 layers = 10 × (3 × Gated DeltaNet + 1 × sparse attention), MoE with 256 experts (8 + 1 shared),
4-branch hyper-connections (rank 256), 248k vocabulary.

## Setup that works
- Unsloth **UD-IQ4_XS** GGUF: file 1 (weights, 20.5 GB) in the Vulkan heap, file 2 (n-gram table IQ4_NL, 11.5 GB)
  on the SSD: `-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on`.
- ⚠️ Without `--load-mode mmap` (the default `auto` does not use mmap with Vulkan) the table ends up in anonymous RAM
  (7-11 GB) and with WebStorm/Chrome open the system goes OOM. The default prompt cache (8 GB) must be limited too
  (`--cache-ram`).
- ⚠️ When launched from the IDE's terminal, processes live in the IDE's systemd scope (`OOMPolicy=stop`):
  an OOM closes WebStorm as well. That is why `make serve` uses `systemd-run --user` (unit `yoga-llama`).
- UD-Q4_K_S (22.7 GB) does not fit in the heap (~23 GB) together with KV and buffers.

## Measurements (2026-12-06, llama.cpp 8e821c7, tg32 with llama-bench)
| configuration | tok/s | notes |
|---|---|---|
| UD-IQ4_XS, default | 10.85 | server: 10.7-11.0 |
| + `GGML_VK_RM_KQ=4` (patch 0001) | 11.76 | +8%; other rows/WG combinations: noise or worse |
| variant A: head q6_K→q8_0, `hc_*_up` q6_K→f16 (`scripts/retype.py`) | 12.46 | +15%, the rest bit-identical |
| A + `RM_KQ=4` | 12.55 | |
| MTP n=1 (server, IQ4_XS base) | 12.5-12.9 | +16%, acceptance 78-87% |
| MTP n=2 / n=3 | 10.3-11.5 / 9.1-11.4 | worse: verification activates more experts |
| variant B: all non-expert q8_0/q6_K → **q5_K** (head and hc too) | 16.6 | speed test |
| variant C: B + expert gate/up iq4_xs → **q4_K**, router f32 → f16 | **18.0** | server 17.2-17.4 |
| **C + MTP n=1** (server) | **19.4-21.2** | acceptance 68-88% |
| **yoga** (from Q8_0 + imatrix, same types as C) | **17.3-18.0** | same as C (same bytes); server + MTP 19.3-19.4 without tools, 16.3 with tools |
| `GGML_VK_INTEL_MMVQ_LARGE_M=1024` (patch 0001) | +3% on A, -5% on B | left off |

### The lesson: block alignment
On Xe-LPG (Mesa ANV) types with 2-byte-aligned blocks are slow in mat-vec: **q8_0 (34 B), q6_K (210 B),
q4_0/iq4_xs/iq4_nl (18 B)**. q4_K (144 B) and q5_K (176 B) are 4-byte aligned and run 1.5 to 2.5 times faster
for the same shape (e.g. `hc_down_inject` m=260: q8_0 75 µs → q5_K 34 µs; head: q6_K 12.6 ms → q5_K 4.6 ms).
Rule: **only q4_K/q5_K K-quants** for the weights read during decode.
Variants B/C are converted from UD-IQ4_XS (double quantization): they serve to measure speed.
The version to use must be built from the Q8_0 source.

### Yoga variant (2026-12-07): `models/Qwen4-35B-A3B-yoga-*`
From the Q8_0 source with `scripts/retype.py --imatrix imatrix_unsloth.gguf` (per-expert imatrix):
expert gate/up/down **q4_k**, router and indexer q/k **f16**, head and everything else (attention, shared expert,
hc, ssm_out, nextn, ple) **q5_k**; `token_embd` stays q8_0; the n-gram table (file 2) is a link to file 2
of UD-IQ4_XS. Generation: ~1 h on one core.

| | UD-IQ4_XS | C | **yoga** |
|---|---|---|---|
| decode tg32 | 10.85 | 17.1-18.0 | **17.3-18.0** |
| perplexity wikitext-2 (16×2048) | 6.5596 | 6.6526 | **6.6393** (±0.135) |
| agent eval (MTP n=1) | | 9/10, 23.2 s/task | **10/10, 21.9 s/task** |

C's double quantization cost little (−0.2% PPL relative to C, within noise): the +1.2% relative to UD
comes from the choice of types (UD keeps attention/shared experts at 6-8 bits). It is the price of +65% speed.

## Real agent: CPU sampling and prefill (variant C, server)
With **tools** in the request, llama-server enables the (lazy) grammar and gives up backend sampling:
decode collapsed from 19.8 to **11.6 tok/s**. Cause: the logits (248k floats) live in the pinned `Vulkan_Host` buffer,
which on Mesa ANV is **write-combined** (there is no HOST_VISIBLE|COHERENT|CACHED type; ggml falls back to
VISIBLE|COHERENT). The sampler read them one by one: ~33 ms/token, whatever the sampler chain
(even `temperature` alone).
- `patches/0002`: copies the logit row with streaming reads (`movntdqa`) before sampling.
  CPU sampling: 4077 → 609 ms per 128 tokens. **With tools: 11.6 → 18.7 tok/s** (MTP n=1).

Prefill (llama-bench): pp8 57, pp32 39 (!), pp128 130, pp512 204 tok/s. Already at 32 tokens the router activates
~63% of the experts: ~12 GB are read, and the matmul kernels with small n perform poorly
(`m=260 k=8192` 1.29 ms vs 34 µs/column in mat-vec; expert MUL_MAT_ID ~25 GB/s).
The server also splits the prompt for context checkpoints (start of the last user message and 4 tokens
before the end): on the first turn 39 tokens = 3 passes (2.1 s). In later agent turns only the final
4-token chunk remains.

**`patches/0004`**: MUL_MAT with 8 < n ≤ 64 run as mat-vec in blocks of 8 columns (B and D bindings
shifted by whole columns) and per-token MUL_MAT_ID up to 64 tokens (upstream: 8). Thresholds: `GGML_VK_MMV_CHUNK_MAX`,
`GGML_VK_MMV_ID_MAX_TOKENS` (default 64, the best measured). test-backend-ops MUL_MAT/MUL_MAT_ID: all pass.

| llama-bench, yoga | pp16 | pp32 | pp48 | pp64 | pp128 | pp512 |
|---|---|---|---|---|---|---|
| before | 23 | 38 | 66 | 83 | 125 | 203 |
| patch 0004 | **69-73** | **82-84** | **87-89** | **91** | 127 | 206 |

`patches/0003`: with `-bs` the server ignores the client's `backend_sampling:false` (the web UI sends it), except
when the chain cannot run on the backend (tool grammar, reasoning budget). Web UI: 16-18 → 18.9 tok/s.

## Fusing the small ops (patch 0005, 2026-12-07)
Yoga profile: 61 ms per token with the perf logger, ~42 in matmuls and ~15 in hundreds of small ops.
- `HC_POST_SIG`: SIGMOID → SCALE(2) → DSV4_HC_POST in one dispatch. The upstream fusion `HC_POST_GATE`
  (SCALE → SIGMOID → SCALE → HC_POST) does not trigger with a merged `hc_*_down_inject`: the 1/hc scale comes before the split.
- `MUL_MAT_SCALE`: mat-vec + SCALE (flag `MAT_VEC_FUSION_FLAGS_OUT_SCALE`, `out_scale` in the push constants).
- 240 fewer dispatches per token; greedy output identical with and without (`GGML_VK_NO_YOGA_FUSION=1` turns them off).
- Debug: `GGML_VK_DUMP_GRAPH=N` prints the nodes of the N-th decode graph (real order, after reordering).

**Lesson:** with the perf logger 61.2 → 59.3 ms, but in llama-bench the gain is ~1-2%, within noise. The logger
serializes every op and inflates the cost of small ops: in normal execution the 5-8 µs dispatches
partly overlap. The "15 ms" of small ops are really worth much less: fusion alone does not lead to 30 tok/s.
Measured on battery (balanced profile): ~16.5 tok/s vs 17.3-18.0 on AC.

## Flash attention for prefill (patch 0006, 2026-12-07)

The 155H's Arc has no matrix cores: FA runs on the scalar path, which with head size 256
keeps only 8 query rows per workgroup (16 rows exhaust the registers: 24 GFLOPS) and re-reads
K/V for each group. At 8.7k context FA was 49% of prefill (10 layers × ~220 ms per 512-token
ubatch). No parameter of the scalar path helped (blocks, subgroups, skipping masked
blocks, q8_0 K/V: all the same or worse).

New kernel `flash_attn_xe_prefill.comp`: a 512-thread workgroup keeps in shared memory
32 query rows (4 tokens × the 8 heads sharing one K/V head, Q in pre-scaled f16),
loads K/V blocks of 32 positions once per workgroup, Q·K in f16 with f32 partial sums
(D split over 2 lanes + shuffle), distributed O accumulator (2 rows × 8 dims per thread), online
softmax, skips blocks whose mask is all -inf. It is used with no matrix cores, f16 K/V, D=256,
a GQA ratio dividing 32, ≥16 tokens; `GGML_VK_FA_XE_PREFILL=0` goes back to the old path.

| case (microbench, D=256, 16 q heads / 2 kv) | old | new |
|---|---|---|
| 512 tokens × 8704 kv | 197-223 ms | 75 ms (2.6-3×) |
| 512 tokens × 2048 kv | 52 ms | 19 ms |
| 16-128 tokens × 8704 kv | 15-81 ms | 3-30 ms |

Real model (llama-bench pp512, on AC): d0 204 → 202 (unchanged), @d8192 107 → 145-150 tok/s (+40%),
@d16384 79 → 142 tok/s (+80%: with sparse attention the cost barely grows with context any more).
Quality: PPL wikitext-2 (16×2048) 6.639 → 6.618 (within error), test-backend-ops FA 6036/6036 OK.

What mattered (lesson): on Xe-LPG the kernel is latency-bound, not FLOP-bound. Going from
256 to 512 threads per workgroup gave more than everything else (114 → 77 ms); larger register
tiles with fewer threads are worse (128 threads: 179 ms). f16 math instead of
f16→f32 conversions changes nothing.

## Where decode time really goes (patch 0007, diagnostics, 2026-12-08)

The perf logger serializes ops and test-backend-ops microbenchmarks overlap independent copies:
neither gives the real cost of an op inside the token. New tools (off by default):
`GGML_VK_SKIP="OP[:k,m];..."` (or `ALL`) drops the dispatches of the chosen ops: the tok/s delta is their
real cost. `GGML_VK_BARRIER=0|1` removes the barriers / reduces them to compute-only.
`GGML_VK_SYNC_LOGGER` now prints the cause of each barrier (RAW/WAR/WAW).
`GGML_ALLOC_QUARANTINE=N` delays the reuse of freed blocks by N nodes.

Baseline 59.7 ms/token (16.75 tok/s). Real cost (skipping the op):

| op | ms/token | real GB/s |
|---|---|---|
| experts (MUL_MAT_ID) | 10.6 | 53 |
| qkv q5_K 2048→12288 | 10.1 | 51 |
| hc_up 256→8192 | 6.5 | 18 |
| q5_K 4096→2048 | 6.1 | 38 |
| hc_down 8192→260 | 5.3 | 22 |
| all matmuls | 32 | |
| CPU (all dispatches dropped: 347 tok/s) | 2.9 | |

**The bottleneck is barriers**: without barriers (wrong results, timing only) decode runs at
27.7 tok/s (36 ms): ~23 ms/token are GPU drains. Per token: ~1966 dispatches, 1406 barriers
(1075 RAW = true dependencies, 289 WAR + 42 WAW from memory reuse) → ~16 µs per barrier. A
compute-only barrier costs the same. The allocator quarantine removes only 66 barriers (the WARs
become RAWs shortly after). Tuning the expert/hc kernels (rows per workgroup, MMVQ for small k)
improves the perf logger but not tok/s. The way forward: shorten the dependency chain (fusing
consecutive ops, ~27-30 segments per layer), not faster kernels.

## Fusing SILU into the mat-vec (patch 0008, 2026-12-08, opt-in)

`GGML_VK_SILU_MMV=1`: the silu of the hc chain (down_inject → silu → hc_up) is applied while hc_up's q5_K
mat-vec reads B. Greedy output identical, barriers 1406 → 1355 per token, but tok/s unchanged (16.5 vs 16.8,
noise): every workgroup recomputes the silu on the same vector and cancels the saving. Left off.
The patch also contains `GGML_VK_FA_XE_DEBUG` (why the FA prefill kernel rejects a shape).
Lesson: removing a barrier is worth ~16 µs only if the work added to the fused kernel is negligible.

## Per-token profile, variant A (`GGML_VK_PERF_LOGGER`, ms)
| ms | op | effective GB/s |
|---|---|---|
| 9.0 | experts iq4_xs (gate+up) | ~ |
| 8.3 | head q8_0 248320×2048 | 64 |
| 8.0 | `ssm_out`/`attn_output` q8_0 4096→2048 (×40) | 44 |
| 7.6 | `attn_qkv_gate` q5_K 2048→12288 (×30) | 69 |
| 6.3 | `hc_*_up` f16 256→8192 (×80) | 53 (q6_K was 13) |
| 6.0 | `hc_*_down_inject` q8_0 8192→260 (×80) | 30: few rows, GPU underused |
| 4.3 | experts q4_K (down) | |
| 3.5 | q8_0 2048→512 (×100: attn k/v, shared expert) | 32: latency |
| ~17 | hundreds of small ops (norm, add, sigmoid, hc pre/post…) | 5-10 µs per dispatch |
| **84** | **total** (serialized) | |

## The ceiling: bytes per token
About 2.6 GB/token with the UD-IQ4_XS layout: active experts ~0.55, shared expert q8_0 ~0.13,
linear attention (qkv_gate q5_K + ssm_out q8_0) ~0.79, full attention q8_0 ~0.30, hyper-connections ~0.35,
head ~0.53. With 75-90 GB/s real bandwidth the ceiling is **~30 tok/s**: 30 tok/s also needs fewer bytes, not just better kernels.

## Roadmap (every step measured: tok/s + quality)
1. ~~**"yoga" quant layout**~~ done (see above), same types as C. To try: fewer bytes, from the Q8_0 source: all experts q4_K (the fastest type here),
   `ssm_out`/attention/shared expert at 4-5 bits, head q4_K/q5 instead of q8_0, hc in f16 or q8_0 depending on
   the kernel. Target ~1.6 GB/token. Quality: KL divergence and perplexity against the reference + agent eval.
2. **Kernels for unfavourable shapes**: split-k for `hc_*_down_inject` (m=260, k=8192), small mat-vecs
   (2048→512) merged (shared expert gate+up, k+v).
3. **Fusing small ops** (~17 ms): hc pre/post + norm + add, sigmoid/softplus in the GDN.
4. **MTP n=1** on top of everything (+16% measured).
5. Prefill: pp512 232 tok/s, to be revisited after step 1.
