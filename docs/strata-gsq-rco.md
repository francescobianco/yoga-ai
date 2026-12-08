# Study: Strata + GSQ-RCO (Qwen3.8-Flash-Next on small hardware)

Sources: the video "Running Qwen3.8-Flash-Next in 12GB of VRAM" (No place like localhost, 2026-10-07),
[Niko1221/Strata](https://github.com/Niko1221/Strata),
[ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
papers [GSQ 2604.18556](https://arxiv.org/abs/2604.18556) and [RCO 2605.00649](https://arxiv.org/abs/2605.00649).

## The model

Qwen3.8-Flash-Next: a MoE with about 125B parameters, 48 layers, 512 experts per layer of which 10
are active per token (tiny experts, `moe_intermediate=640`), hybrid linear (SSM) + full attention,
an MTP head and vision. Only a few billion parameters are active, so the
**bytes read per token are few**, even though the total weights are huge.

There is also a per-layer n-gram embedding table (51.2B parameters, 28.8 GB in IQ4_NL)
that does no matmul: it is a **lookup**, and one row is read per token.

## The three techniques

1. **GSQ + RCO quantization (ISTA-DASLab).**
   - *GSQ*: post-training scalar quantization that learns the grid and the scales with
     Gumbel-Softmax. At 2-3 bits it gets close to vector quantization, but stays in the
     standard GGUF format.
   - *RCO*: assigns **each tensor** its own quant type (Q2_0, IQ2_XS, IQ4_NL…)
     under an exact size budget, with an optimization on a Riemannian manifold.
     The result is a mixed-precision GGUF.
   - Result: IQ3_XXS (3 bpw, 75.8 GB) keeps 99.4% of BF16 (354 GB). Q2_0 (2.4 bpw)
     is the fastest because it avoids the lookup-table formats, which are expensive to decode.
2. **Memory hierarchy for experts (Strata).** The most used experts live in VRAM
   (the "desk"), all the others in RAM, where the CPU computes them in parallel with the GPU
   (the "shelves"). The n-gram table stays mmapped on the SSD (the "archive"), with
   `-lm mmap --lazy-mode on`.
3. **Speculative decoding with the MTP head**: 1.6 to 1.8 times faster with the same output.

The claim is that "32 GB of RAM plus VRAM are enough". On an RTX 5070 (12 GB + 64 GB RAM) Q2_0
reaches about 94 tok/s.

## Does it apply to this PC (Core Ultra 7 155H, 32 GB unified, Arc iGPU)?

| Requirement | Here | Verdict |
|---|---|---|
| RAM + VRAM ≥ 32 GB | **32 GB total**: the iGPU has no VRAM of its own, it shares the same RAM | ❌ borderline |
| Q2_0 / IQ2_XS: shard 1 resident | 37.6 / 39.2 GB | ❌ does not fit, it would page from the SSD |
| Gyro-S (agentionai, trellis TQ) | 27.6 GB resident, with the desktop already using 9 or more | ⚠️ only on an "empty" system, and it needs the Strata engine (TQ types are not in upstream llama.cpp) |
| Strata engine for Intel | SYCL/oneAPI, experimental, **"Arc iGPUs untested, shared memory planning missing"** | ❌ / to be tried |
| Strata CUDA/HIP | no NVIDIA/AMD here | ❌ |

**Conclusion:** the idea is right for this machine (MoE with few active parameters and
mixed quantization), but Qwen3.8-Flash-Next is **20-30% too large** for 32 GB
of unified memory. Not adopted as the first candidate.

What can be reused right away:
- **Target MoE models with few active parameters**, well quantized: LFM2.5-24B-A2B QAD-Q4_0
  (13.6 GB) is exactly in this class.
- **mmap + lazy loading for lookup tables**: with models that have per-layer embeddings, the table
  can stay on NVMe (this is how Qwen4-35B-A3B's n-gram table is used later on).
- **Speculative decoding / MTP**: LM Studio has `--speculative-draft-mtp` and
  `--speculative-draft-model`. Liquid publishes `LFM2.5-24B-A2B-DSpark`, to be checked as a draft model.
- **Mixed-precision quants** (Unsloth UD, GSQ-RCO once released for smaller models).

Optional experiment, only after the baseline: Gyro-S or Q2_0 mmapped from NVMe with upstream
llama.cpp (Q2_0) to measure what paging costs. I expect a few tok/s. It needs 66 GB
of downloads, and the free space is there (160 GB).
