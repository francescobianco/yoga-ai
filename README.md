<div align="center">

# yoga-ai

**A local coding agent on a thin-and-light Intel laptop.**<br>
Tuned llama.cpp, quantization layouts and agent tooling that turn a **Core Ultra 7 155H** laptop into a machine that runs
a 35B-parameter MoE model fully offline, fast enough to drive an autonomous coding agent.

[![Hardware](https://img.shields.io/badge/hardware-Core%20Ultra%207%20155H-0071C5?logo=intel&logoColor=white)](#-the-machine)
[![GPU](https://img.shields.io/badge/iGPU-Arc%20Xe--LPG%20%28Meteor%20Lake%29-0071C5?logo=intel&logoColor=white)](#-the-machine)
[![Backend](https://img.shields.io/badge/backend-Vulkan%20%2B%20Mesa%20ANV-AC162C?logo=vulkan&logoColor=white)](#-what-made-the-difference)
[![Engine](https://img.shields.io/badge/engine-llama.cpp%20%2B%208%20patches-8A2BE2)](patches/)
[![Agent eval](https://img.shields.io/badge/agent%20eval-10%2F10-2EA44F)](#-supported-models)
[![Offline](https://img.shields.io/badge/runs-100%25%20offline-2EA44F)](#-yogaco-claude-code-on-the-local-model)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

<br>

| 🧠 Qwen4-35B-A3B "yoga" | ⚡ decode | 📥 prefill | 🪟 context | ✅ agent eval |
|:---:|:---:|:---:|:---:|:---:|
| 35B total · 3B active | **17 tok/s** (20-22 with MTP) | **200 tok/s** · 150 at 8k | **64k** | **10 / 10** |

</div>

---

## 👋 Do you have a laptop like this one?

If your machine has an **Intel Core Ultra 1st gen (Meteor Lake: 125H / 155H / 165H / 185H)** with the integrated **Arc
graphics** and 32 GB of RAM, this repo is for you. The **Lenovo Yoga Slim 7 14IMH9** we tune on shares its platform with many 2024
laptops: ASUS Zenbook 14 UX3405MA, Lenovo ThinkBook 14+ 2024, Dell Latitude 5450 and others. The model catalog, the llama.cpp
patches and the quantization layouts here should work on all of them with little or no change.

No discrete GPU, no cloud: the integrated GPU shares the system memory, so **memory bandwidth decides how fast a model can go**.
The winning recipe is a **Mixture-of-Experts model with few active parameters**, a quantization layout that only uses
the kernels that are fast on Xe-LPG, and a llama.cpp build patched for this GPU.

> 💬 Running a similar machine? Open an [issue](https://github.com/francescobianco/yoga-ai/issues) with your numbers:
> benchmarks from other Meteor Lake laptops are very welcome.

## 💻 The machine

| | |
|---|---|
| **Laptop** | Lenovo Yoga Slim 7 14IMH9 |
| **CPU** | Intel Core Ultra 7 155H: 6 P-cores (HT) + 8 E-cores + 2 LP E-cores, AVX2 + AVX-VNNI |
| **GPU** | Intel Arc integrated, Meteor Lake, 8 Xe-cores (Xe-LPG), no matrix cores, Mesa ANV / Vulkan 1.4 |
| **RAM** | 32 GB LPDDR5x shared with the GPU (~23 GB usable as Vulkan heap, ~75-90 GB/s real) |
| **NPU** | Intel NPU (`/dev/accel/accel0`): not used, decode is bandwidth-bound |
| **OS** | Ubuntu, Linux 7.x |

## 🧩 Supported models

Every model here is measured on this laptop, plugged in, `balanced` power profile, with **our** llama.cpp build.
The agent score comes from [`eval/agent_eval.py`](eval/agent_eval.py): 10 real tasks with shell and file tools, each
checked automatically.

| | Model | Quant | Size | Decode | Prefill | Agent | Notes |
|:---:|---|---|---:|---:|---:|:---:|---|
| ⭐ | **Qwen4-35B-A3B "yoga"** | yoga layout (K-quants, from Q8_0 + imatrix) | 20.8 GB | **17 tok/s** · 20-22 with MTP | **200 tok/s** · 150 at 8k | **10/10** | **reference model**: smartest that runs well here |
| ✅ | Qwen4-35B-A3B | Unsloth UD-IQ4_XS | 20.5 GB | 11 tok/s · 12.5-13 with MTP | n/a | n/a | original layout; IQ kernels are slow on Xe-LPG |
| ✅ | **LFM2.5-24B-A2B** | QAD-Q4_0 | 13.6 GB | **22.5 tok/s** | ~310 tok/s | **10/10** | fastest; great when you need speed over depth |
| 🧪 | LFM2.5-24B-A2B "yoga" | QAD-Q4_0 + q8_0 head | 13.6 GB | 25.5 tok/s | +22% | 9/10 | experimental: one task fails consistently |
| ✅ | Qwen3-4B | Q4_K_M | 2.5 GB | 14.5 tok/s | n/a | 8/10 | small fallback |

⭐ reference · ✅ supported · 🧪 experimental

**Coming next** (from the [roadmap](docs/qwen4-35b-a3b-tuning.md)):
- a lighter Qwen4 "yoga" layout (~1.6 GB read per token instead of ~2.3) for 25-30 tok/s;
- a quality check of the LFM2.5 "yoga" head (KL divergence + agent eval).

Want another model tested? Open an issue: MoE models with ≤3B active parameters and ≤22 GB on disk fit this machine.

> **Note:** Qwen4-35B-A3B also needs its 11.5 GB n-gram table (second GGUF file), which stays on the SSD and is
> read through mmap. The Qwen4 "yoga" file is not downloadable. It is generated locally from the Q8_0 release plus an imatrix with
> [`scripts/retype.py`](scripts/retype.py); the recipe is in [docs/qwen4-35b-a3b-tuning.md](docs/qwen4-35b-a3b-tuning.md).

## 🚀 Quick start

```bash
git clone https://github.com/francescobianco/yoga-ai && cd yoga-ai

sudo scripts/system-tune.sh apply           # power profile, swappiness, memlock (plug in the charger)
scripts/build-llama.sh                      # llama.cpp + Vulkan SDK glslc + our patches
scripts/model.sh pull lfm25-24b-a2b         # download a model listed in models.conf

make serve MODEL=lfm25-24b-a2b CTX=32768    # OpenAI-compatible llama-server on :8080 (isolated systemd unit)
make status | make stop
```

Then point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`, or use one of the agents below.
To add a model, add one line to [`models.conf`](models.conf).

## 🤖 yogaco: Claude Code on the local model

[`scripts/yogaco.sh`](scripts/yogaco.sh) runs **Claude Code against the local model**: the whole agent harness, no
cloud model, no telemetry.

```bash
ln -s "$PWD/scripts/yogaco.sh" ~/.local/bin/yogaco
yogaco                                      # starts the server if needed, then Claude Code
```

- It uses a separate config folder (`~/.claude-yoga`), so your normal Claude Code login, settings and memory stay untouched.
- It reads the real context window from the server and trims the system prompt to the essential tools: tool definitions
  were 64% of the prompt, and prefill is the expensive part on an iGPU.
- The [`yogaco-hud`](mods/yogaco-hud) mod adds a status band above the prompt: model, live tok/s, prefill/decode speed of
  the last turn and context usage.

There is also `make test-pi` for [pi](https://github.com/badlogic/pi-mono) with an isolated config in `pi/agent/`.

## 🔧 What made the difference

| Change | Gain | Where |
|---|---|---|
| Vulkan SDK `glslc` instead of Ubuntu's: enables integer dot product (DP4a) | **1.8×** decode | `scripts/build-llama.sh` |
| GPU-side sampling (`--backend-sampling`), forced on in the server | **+39%** | patch 0003 |
| Flash-attention prefill kernel written for Xe-LPG (no matrix cores) | **2.6×** FA, prefill **+40%** at 8k, **+80%** at 16k | patch 0006 |
| "yoga" quant layout: only kernels that are fast on Xe-LPG, q8_0 vocab head | **+13%** decode, **+22%** prefill | `scripts/retype.py` |
| MTP speculative decoding, 1 draft token | **+16-25%** decode | `models.conf` |
| Small-batch mat-vec in chunks, fused hyper-connection ops | +5-10% prefill, ~+2% decode | patches 0004, 0005 |
| One server slot + RAM prompt cache: a side request does not evict the agent's KV | no full re-prefill between turns | `scripts/model.sh` |

**Where the time goes now.** A decode token takes ~60 ms. About **23 ms are GPU barriers** between dependent ops
(~1400 per token, ~16 µs each on Xe-LPG); without them the same work runs at 27.7 tok/s. The next gains come from
shortening the dependency chain, not from faster matmuls. Patch 0007 adds the tools to measure this (`GGML_VK_SKIP`,
`GGML_VK_BARRIER`, barrier causes in `GGML_VK_SYNC_LOGGER`).

**Power limits matter.** With the `balanced` profile the GPU drops from 2250 to ~1700 MHz after ~15 s of load,
so long prefills run 10-25% slower than short benchmarks suggest.

## 📁 Repository layout

```
models.conf              model registry: name | file | URL | extra server args
scripts/model.sh         pull / serve / load models (our llama-server or LM Studio)
scripts/build-llama.sh   build llama.cpp with Vulkan and apply patches/
scripts/retype.py        build a "yoga" quant layout from a high-precision GGUF
scripts/system-tune.sh   power profile, swappiness, memlock
scripts/yogaco.sh        Claude Code on the local model
mods/yogaco-hud/         Claude Code mod: speed and context band for yogaco
patches/                 llama.cpp patches (Vulkan kernels, fusions, server, diagnostics)
eval/                    agent benchmark and speed scripts
results/                 JSON results of every agent run
docs/                    detailed tuning logs
```

## 📚 Deep dives

- [Qwen4-35B-A3B tuning log](docs/qwen4-35b-a3b-tuning.md): quant layouts, kernel profiles, flash attention, barriers
- [Vulkan on Xe-LPG tuning log](docs/vulkan-xe-lpg-tuning.md): build flags, mat-vec tuning, LM Studio comparison
- [Original README (Italian)](docs/README.it.md)
- [Study: Strata + GSQ-RCO](docs/strata-gsq-rco.md): why Qwen3.8-Flash-Next does not fit 32 GB unified memory


## 🤝 Contributing

Measurements from other Meteor Lake or Arrow Lake laptops, and new model candidates are the most useful
contributions. Please include laptop model, RAM, kernel and Mesa version, power profile and whether you were plugged in.

## 📄 License

[MIT](LICENSE) © Francesco Bianco
