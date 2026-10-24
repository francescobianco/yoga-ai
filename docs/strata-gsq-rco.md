# Studio: Strata + GSQ-RCO (Qwen3.8-Flash-Next su hardware piccolo)

Fonti: video "Running Qwen3.8-Flash-Next in 12GB of VRAM" (No place like localhost, 2026-10-07),
[Niko1221/Strata](https://github.com/Niko1221/Strata),
[ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
paper [GSQ 2604.18556](https://arxiv.org/abs/2604.18556) e [RCO 2605.00649](https://arxiv.org/abs/2605.00649).

## Il modello

Qwen3.8-Flash-Next: MoE da circa 125B parametri, 48 layer, 512 expert per layer di cui 10
attivi per token (expert minuscoli, `moe_intermediate=640`), attenzione ibrida lineare
(SSM) + full, testa MTP e visione. I parametri attivi sono pochi miliardi, quindi i
**byte letti per token sono pochi**, anche se i pesi totali sono enormi.

C'è poi una tabella di embedding n-gram per layer (51,2B parametri, 28,8 GB in IQ4_NL)
che non fa matmul: è un **lookup**, e per ogni token se ne legge una riga.

## Le tre tecniche

1. **Quantizzazione GSQ + RCO (ISTA-DASLab).**
   - *GSQ*: quantizzazione scalare post-training che impara la griglia e le scale con
     Gumbel-Softmax. A 2-3 bit si avvicina alla quantizzazione vettoriale, ma resta in
     formato GGUF standard.
   - *RCO*: assegna a **ogni tensore** un tipo di quant diverso (Q2_0, IQ2_XS, IQ4_NL…)
     sotto un budget di dimensione esatto, con un'ottimizzazione su varietà riemanniana.
     Il risultato è un GGUF a precisione mista.
   - Risultato: IQ3_XXS (3 bpw, 75,8 GB) mantiene il 99,4% del BF16 (354 GB). Q2_0 (2,4 bpw)
     è il più veloce perché evita i formati con lookup table, che sono costosi da decodificare.
2. **Gerarchia di memoria per expert (Strata).** Gli expert più usati stanno in VRAM
   (la "scrivania"), tutti gli altri in RAM, dove li calcola la CPU in parallelo alla GPU
   (gli "scaffali"). La tabella n-gram resta mmap su SSD (l'"archivio"), con
   `-lm mmap --lazy-mode on`.
3. **Decoding speculativo con la testa MTP**: dà da 1,6 a 1,8 volte più velocità a parità di output.

Ne esce "32 GB tra RAM e VRAM bastano". Sull'RTX 5070 (12 GB + 64 GB RAM) Q2_0
arriva a circa 94 tok/s.

## Applicabilità a questo PC (Core Ultra 7 155H, 32 GB unificati, Arc iGPU)

| Requisito | Qui | Esito |
|---|---|---|
| RAM + VRAM ≥ 32 GB | **32 GB totali**: l'iGPU non ha VRAM propria, condivide la stessa RAM | ❌ al limite |
| Q2_0 / IQ2_XS: shard 1 residente | 37,6 / 39,2 GB | ❌ non entra, andrebbe in paging da SSD |
| Gyro-S (agentionai, trellis TQ) | 27,6 GB residenti, con il desktop che ne usa già 9 o più | ⚠️ solo a sistema "vuoto", e richiede l'engine Strata (tipi TQ non presenti nel llama.cpp upstream) |
| Engine Strata per Intel | SYCL/oneAPI, sperimentale, **"iGPU Arc non testate, manca la pianificazione della memoria condivisa"** | ❌ / da sperimentare |
| Strata CUDA/HIP | niente NVIDIA/AMD | ❌ |

**Conclusione:** l'idea è giusta per questa macchina (MoE con pochi parametri attivi e
quantizzazione mista), ma Qwen3.8-Flash-Next è **troppo grande di un 20-30%** per 32 GB
unificati. Non lo adotto come primo candidato.

Cosa si può riusare subito:
- **Puntare su MoE con pochi parametri attivi** quantizzati bene: LFM2.5-24B-A2B QAD-Q4_0
  (13,6 GB) è esattamente in questa classe.
- **mmap + lazy per tabelle lookup**: con modelli che hanno embedding per layer, la tabella
  si lascia su NVMe.
- **Decoding speculativo / MTP**: LM Studio ha `--speculative-draft-mtp` e
  `--speculative-draft-model`. Liquid pubblica `LFM2.5-24B-A2B-DSpark`, da verificare come draft.
- **Quant a precisione mista** (Unsloth UD, GSQ-RCO quando usciranno per modelli più piccoli).

Esperimento opzionale, solo dopo la baseline: Gyro-S o Q2_0 in mmap da NVMe con llama.cpp
upstream (Q2_0) per misurare quanto costa il paging. Mi aspetto pochi tok/s. Servono 66 GB
di download e lo spazio libero c'è (160 GB).
