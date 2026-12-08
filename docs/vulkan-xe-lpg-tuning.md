# Tuning llama.cpp Vulkan on Arc Xe-LPG (Meteor Lake, 155H)

Measurement log. Decode is bound by memory bandwidth: the practical ceiling of the
LPDDR5x is about 100 GB/s, and LFM2.5-24B-A2B reads about 1.3 GB per token.

## 1. Build: glslc with integer dot product
Ubuntu 24.04's glslc (shaderc 2023.8) does not support `GL_EXT_integer_dot_product`.
With the glslc from the LunarG Vulkan SDK 1.4.363 the log shows `int dot: 1`.
qwen3-4b Q4_K_M: about 8 tok/s (LM Studio) vs 14.5 tok/s (our build).

## 2. Server: `--backend-sampling`
In llama-server, sampling on the CPU costs one synchronization per token.
`-bs` takes decode from 16.2 to 22.5 tok/s.

## 3. Throughput per type (test-backend-ops, MUL_MAT_ID, n=1)
| type | GFLOPS |
|---|---|
| q4_K | 247-255 (only through MMVQ: without it, 97) |
| q4_0 | 159-181 (forced MMVQ: 129) |
| iq4_xs | 98-127 |
| iq2_xs | 82-85 |
| q8_0 | 70-74 |
| q6_K | 50-53 |
| mxfp4 | 48 |

The rows per workgroup (`rm_stdq`, `rm_kq`, `rm_stdq_int`, `rm_kq_int`, `rm_id`) can be
overridden from environment variables with `patches/0001`. The Intel defaults are already
optimal or close to it.

Caution: the microbenchmark does **not** predict the real model. Converting the Q4_0 experts
to Q4_K (same bits per weight) gave 21.5 tok/s instead of 22.4.

## 4. Per-token profile (`GGML_VK_PERF_LOGGER=1`), LFM2.5-24B-A2B QAD-Q4_0
| op | ms/token |
|---|---|
| **output head `MUL_MAT_VEC q6_K m=128000`** | **20.1** |
| experts `MUL_MAT_ID_VEC q4_0` (gate+up+down) | about 25 |
| dense `MUL_MAT_VEC q4_0` | about 13 |
| FLASH_ATTN | 1-4 |
| total (serialized, with the logger) | about 75 |

The vocabulary head (128k × 2048) in q6_K takes more than a quarter of the time.
With `scripts/retype-head.sh` (head in q8_0, every other tensor bit-identical)
it drops to 5.4 ms:
- decode: from 22.4 to 25.4 tok/s (+13%);
- prefill pp512: from 286 to 348 tok/s (+22%);
- the server with `-bs` reaches 25.5 tok/s.

⚠️ Quality: on the `csv_sum` task the variant fails 4 times out of 4 (it answers 220 instead of
220.5, without checking), while the original fails 1 time out of 4. In theory q8_0 is more
accurate, but the QAD model was distilled with the q6_K head. A larger eval
(or the KL divergence with `llama-perplexity`) is needed before adopting it.

## 5. What does not work here
- **Speculative decoding** (DSpark 3.2 tok/s, n-gram 15-16 tok/s on normal text): in a
  MoE, verifying k tokens activates different experts and costs almost k times the bandwidth.
  (MTP with one draft token is the exception: +16-25% on Qwen4-35B-A3B, see the Qwen4 log.)
- **IQ quants**, such as UD-Q3_K_XL with IQ3_XXS/IQ4_XS experts: 13.5 tok/s, smaller but slower.
- **q8_0 KV cache**: no effect at depth.
- **Reasoning budget**: 512 gives 9/10 and 57 s/task, 128 gives 8/10. Unlimited is better
  (10/10, 34 s/task).
- **Decode vs context depth**: 23 tok/s at 0 tokens, 19 at 8k, 16 at 16k. That is why pi
  already compacts around 10k tokens (`pi/agent/settings.json`).

## Next steps (fork)
1. Q4_0 `mul_mat_vec_id` shader for Xe-LPG: today about 50 GB/s effective vs about
   70 for q4_K. Q4_0 is simpler, so it should be faster, not slower.
2. Output head: q8_0 reads 262 MB per token. A q4_0 or q4_K head would be faster
   (about 2 ms) but must be validated with the KL divergence.
3. The dense q4_0 mat-vec runs at about 85-105 GFLOPS: there is headroom there too.
