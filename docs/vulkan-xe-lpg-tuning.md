# Tuning di llama.cpp Vulkan su Arc Xe-LPG (Meteor Lake, 155H)

Diario delle misure. Il decode è limitato dalla banda di memoria: il tetto pratico della
LPDDR5x è circa 100 GB/s, e LFM2.5-24B-A2B legge circa 1,3 GB per token.

## 1. Build: glslc con integer dot
Il glslc di Ubuntu 24.04 (shaderc 2023.8) non supporta `GL_EXT_integer_dot_product`.
Con il glslc del Vulkan SDK LunarG 1.4.363 il log mostra `int dot: 1`.
qwen3-4b Q4_K_M: circa 8 tok/s (LM Studio) contro 14,5 tok/s (build nostra).

## 2. Server: `--backend-sampling`
In llama-server il campionamento su CPU costa una sincronizzazione per token.
`-bs` porta il decode da 16,2 a 22,5 tok/s.

## 3. Throughput per tipo (test-backend-ops, MUL_MAT_ID, n=1)
| tipo | GFLOPS |
|---|---|
| q4_K | 247-255 (solo via MMVQ: senza scende a 97) |
| q4_0 | 159-181 (MMVQ forzato: 129) |
| iq4_xs | 98-127 |
| iq2_xs | 82-85 |
| q8_0 | 70-74 |
| q6_K | 50-53 |
| mxfp4 | 48 |

Le righe per workgroup (`rm_stdq`, `rm_kq`, `rm_stdq_int`, `rm_kq_int`, `rm_id`) si possono
sovrascrivere da variabile d'ambiente con `patches/0001`. I default per Intel sono già
ottimali o quasi.

Attenzione: il microbenchmark **non** predice il modello reale. Riconvertire gli expert
Q4_0 in Q4_K (bit/peso uguali) ha dato 21,5 tok/s contro 22,4.

## 4. Profilo per token (`GGML_VK_PERF_LOGGER=1`), LFM2.5-24B-A2B QAD-Q4_0
| op | ms/token |
|---|---|
| **testa output `MUL_MAT_VEC q6_K m=128000`** | **20,1** |
| expert `MUL_MAT_ID_VEC q4_0` (gate+up+down) | circa 25 |
| denso `MUL_MAT_VEC q4_0` | circa 13 |
| FLASH_ATTN | 1-4 |
| totale (seriale, con logger) | circa 75 |

La testa del vocabolario (128k × 2048) in q6_K costa più di un quarto del tempo.
Con `scripts/retype-head.sh` (testa in q8_0, tutti gli altri tensori bit-identici)
scende a 5,4 ms:
- decode: da 22,4 a 25,4 tok/s (+13%);
- prefill pp512: da 286 a 348 tok/s (+22%);
- il server con `-bs` arriva a 25,5 tok/s.

⚠️ Qualità: sul compito `csv_sum` la variante sbaglia 4 volte su 4 (risponde 220 invece di
220,5, senza verificare), mentre l'originale sbaglia 1 volta su 4. In teoria q8_0 è più
preciso, ma il modello QAD è stato distillato con la testa q6_K. Serve un eval più grande
(o la KL-divergence con `llama-perplexity`) prima di adottarla.

## 5. Cose che non funzionano qui
- **Speculative decoding** (DSpark 3,2 tok/s, n-gram 15-16 tok/s su testo normale): in un
  MoE verificare k token attiva expert diversi e costa quasi k volte la banda.
- **Quant IQ**, come UD-Q3_K_XL con expert IQ3_XXS/IQ4_XS: 13,5 tok/s, più piccola ma più lenta.
- **KV cache q8_0**: nessun effetto in profondità.
- **Budget di ragionamento**: 512 dà 9/10 e 57 s/compito, 128 dà 8/10. Meglio illimitato
  (10/10, 34 s/compito).
- **Decode e profondità di contesto**: 23 tok/s a 0 token, 19 a 8k, 16 a 16k. Per questo pi
  compatta già intorno ai 10k token (`pi/agent/settings.json`).

## Prossimi passi (fork)
1. Shader Q4_0 `mul_mat_vec_id` per Xe-LPG: oggi circa 50 GB/s effettivi contro i circa
   70 di q4_K. Q4_0 è più semplice, quindi dovrebbe essere più veloce, non più lento.
2. Testa output: q8_0 legge 262 MB per token. Una testa q4_0 o q4_K sarebbe più veloce
   (circa 2 ms) ma va validata con la KL-divergence.
3. Il mat-vec denso q4_0 viaggia a circa 85-105 GFLOPS: c'è margine anche lì.
