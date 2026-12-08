# Qwen4-35B-A3B su Arc Xe-LPG (155H): diario e roadmap verso 30 tok/s

Modello: 35B parametri (3B attivi) + tabella n-gram da 20B ("engram", per_layer_token_embd) + strato MTP.
Layout: 40 layer = 10 × (3 × Gated DeltaNet + 1 × sparse attention), MoE 256 expert (8 + 1 shared),
hyper-connection a 4 rami (rank 256), vocabolario 248k.

## Setup che funziona
- GGUF Unsloth **UD-IQ4_XS**: file 1 (pesi, 20,5 GB) nell'heap Vulkan, file 2 (tabella n-gram IQ4_NL, 11,5 GB)
  su SSD: `-ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on`.
- ⚠️ Senza `--load-mode mmap` (il default `auto` con Vulkan non usa mmap) la tabella finisce in RAM anonima
  (7-11 GB) e con WebStorm/Chrome aperti si va in OOM. Anche la prompt cache di default (8 GB) va limitata
  (`--cache-ram`).
- ⚠️ Lanciati dal terminale dell'IDE, i processi stanno nella scope systemd dell'IDE (`OOMPolicy=stop`):
  un OOM fa chiudere anche WebStorm. Per questo `make serve` usa `systemd-run --user` (unit `yoga-llama`).
- UD-Q4_K_S (22,7 GB) non sta nell'heap (~23 GB) insieme a KV e buffer.

## Misure (2026-12-06, llama.cpp 8e821c7, tg32 con llama-bench)
| configurazione | tok/s | note |
|---|---|---|
| UD-IQ4_XS, default | 10,85 | server: 10,7-11,0 |
| + `GGML_VK_RM_KQ=4` (patch 0001) | 11,76 | +8%; altre combinazioni di righe/WG: rumore o peggio |
| variante A: testa q6_K→q8_0, `hc_*_up` q6_K→f16 (`scripts/retype.py`) | 12,46 | +15%, il resto bit-identico |
| A + `RM_KQ=4` | 12,55 | |
| MTP n=1 (server, IQ4_XS base) | 12,5-12,9 | +16%, accettazione 78-87% |
| MTP n=2 / n=3 | 10,3-11,5 / 9,1-11,4 | peggio: la verifica attiva più expert |
| variante B: tutto il non-expert q8_0/q6_K → **q5_K** (anche testa e hc) | 16,6 | prova di velocità |
| variante C: B + expert gate/up iq4_xs → **q4_K**, router f32 → f16 | **18,0** | server 17,2-17,4 |
| **C + MTP n=1** (server) | **19,4-21,2** | accettazione 68-88% |
| **yoga** (da Q8_0 + imatrix, stessi tipi di C) | **17,3-18,0** | uguale a C (stessi byte); server + MTP 19,3-19,4 senza tool, 16,3 con tool |
| `GGML_VK_INTEL_MMVQ_LARGE_M=1024` (patch 0001) | +3% su A, -5% su B | lasciato spento |

### La lezione: allineamento dei blocchi
Su Xe-LPG (Mesa ANV) i tipi con blocchi allineati a 2 byte sono lenti in mat-vec: **q8_0 (34 B), q6_K (210 B),
q4_0/iq4_xs/iq4_nl (18 B)**. q4_K (144 B) e q5_K (176 B) sono allineati a 4 e vanno da 1,5 a 2,5 volte più veloci
a parità di forma (es. `hc_down_inject` m=260: q8_0 75 µs → q5_K 34 µs; testa: q6_K 12,6 ms → q5_K 4,6 ms).
Regola: **solo K-quant q4_K/q5_K** sui pesi letti in decode.
Le varianti B/C sono riconvertite dalla UD-IQ4_XS (doppia quantizzazione): servono a misurare la velocità.
La versione da usare va fatta dal sorgente Q8_0.

### Variante yoga (2026-12-07): `models/Qwen4-35B-A3B-yoga-*`
Dal sorgente Q8_0 con `scripts/retype.py --imatrix imatrix_unsloth.gguf` (imatrix per expert):
expert gate/up/down **q4_k**, router e indexer q/k **f16**, testa e tutto il resto (attention, shared expert,
hc, ssm_out, nextn, ple) **q5_k**; `token_embd` resta q8_0; la tabella n-gram (file 2) è un link al file 2
della UD-IQ4_XS. Generazione: ~1 h su un core.

| | UD-IQ4_XS | C | **yoga** |
|---|---|---|---|
| decode tg32 | 10,85 | 17,1-18,0 | **17,3-18,0** |
| perplexity wikitext-2 (16×2048) | 6,5596 | 6,6526 | **6,6393** (±0,135) |
| eval agentico (MTP n=1) | | 9/10, 23,2 s/compito | **10/10, 21,9 s/compito** |

La doppia quantizzazione di C pesava poco (−0,2% di PPL rispetto a C, dentro il rumore): il +1,2% rispetto alla UD
viene dalla scelta dei tipi (la UD tiene attention/shared expert a 6-8 bit). È il prezzo dei +65% di velocità.

## Agent reale: campionamento su CPU e prefill (variante C, server)
Con i **tool** nella richiesta llama-server attiva la grammatica (lazy) e rinuncia al backend sampling:
il decode crollava da 19,8 a **11,6 tok/s**. Causa: i logit (248k float) stanno nel buffer pinned `Vulkan_Host`,
che su Mesa ANV è **write-combined** (non esiste un tipo HOST_VISIBLE|COHERENT|CACHED; ggml ripiega su
VISIBLE|COHERENT). Il sampler li leggeva uno per uno: ~33 ms/token, qualunque catena di sampler
(anche solo `temperature`).
- `patches/0002`: copia la riga dei logit con letture streaming (`movntdqa`) prima di campionare.
  Sampling su CPU: 4077 → 609 ms per 128 token. **Con tool: 11,6 → 18,7 tok/s** (MTP n=1).

Prefill (llama-bench): pp8 57, pp32 39 (!), pp128 130, pp512 204 tok/s. Già a 32 token il router attiva
~63% degli expert: si leggono ~12 GB, e i kernel matmul con n piccolo rendono poco
(`m=260 k=8192` 1,29 ms contro 34 µs/colonna in mat-vec; expert MUL_MAT_ID ~25 GB/s).
Il server spezza inoltre il prompt per i context checkpoint (inizio dell'ultimo messaggio utente e 4 token
prima della fine): al primo turno 39 token = 3 passate (2,1 s). Nei turni successivi di un agent resta solo lo
spezzone finale da 4 token.

**`patches/0004`**: MUL_MAT con 8 < n ≤ 64 eseguita come mat-vec a blocchi di 8 colonne (binding di B e D
spostati di colonne intere) e MUL_MAT_ID per-token fino a 64 token (upstream 8). Soglie: `GGML_VK_MMV_CHUNK_MAX`,
`GGML_VK_MMV_ID_MAX_TOKENS` (default 64, il migliore misurato). test-backend-ops MUL_MAT/MUL_MAT_ID: tutti passati.

| llama-bench, yoga | pp16 | pp32 | pp48 | pp64 | pp128 | pp512 |
|---|---|---|---|---|---|---|
| prima | 23 | 38 | 66 | 83 | 125 | 203 |
| patch 0004 | **69-73** | **82-84** | **87-89** | **91** | 127 | 206 |

`patches/0003`: con `-bs` il server ignora `backend_sampling:false` del client (la web UI lo manda), tranne
quando la catena non può girare sul backend (grammatica dei tool, reasoning budget). Web UI: 16-18 → 18,9 tok/s.

## Fusione delle op piccole (patch 0005, 2026-12-07)
Profilo yoga: 61 ms per token col perf logger, ~42 nelle matmul e ~15 in centinaia di op piccole.
- `HC_POST_SIG`: SIGMOID → SCALE(2) → DSV4_HC_POST in un dispatch. La fusione upstream `HC_POST_GATE`
  (SCALE → SIGMOID → SCALE → HC_POST) non scatta con `hc_*_down_inject` unito: la scala 1/hc sta prima dello split.
- `MUL_MAT_SCALE`: mat-vec + SCALE (flag `MAT_VEC_FUSION_FLAGS_OUT_SCALE`, `out_scale` nei push constant).
- 240 dispatch per token in meno; output greedy identico con e senza (`GGML_VK_NO_YOGA_FUSION=1` le spegne).
- Debug: `GGML_VK_DUMP_GRAPH=N` stampa i nodi dell'N-esimo grafo di decode (ordine reale, dopo il riordino).

**Lezione:** col perf logger 61,2 → 59,3 ms, ma in llama-bench il guadagno è ~1-2%, nel rumore. Il logger
serializza ogni op e gonfia il costo delle op piccole: in esecuzione normale i dispatch da 5-8 µs si
sovrappongono in parte. I "15 ms" di op piccole valgono realmente molto meno: la fusione non porta ai 30 tok/s.
Misure fatte a batteria (profilo balanced): ~16,5 tok/s contro 17,3-18,0 alla corrente.

## Flash attention per il prefill (patch 0006, 2026-12-07)

Sull'Arc del 155H non ci sono matrix core: la FA gira sul percorso scalare, che con teste da 256
tiene solo 8 righe di query per workgroup (16 righe esauriscono i registri: 24 GFLOPS) e rilegge
K/V per ogni gruppo. A 8,7k di contesto la FA era il 49% del prefill (10 layer × ~220 ms per ubatch
da 512). Nessun parametro del percorso scalare aiutava (blocchi, subgroup, salto dei blocchi
mascherati, K/V q8_0: tutti uguali o peggio).

Kernel nuovo `flash_attn_xe_prefill.comp`: un workgroup da 512 thread tiene in memoria condivisa
32 righe di query (4 token × le 8 teste che condividono la testa K/V, Q in f16 pre-scalato),
carica blocchi K/V da 32 posizioni una volta per workgroup, Q·K in f16 con somme parziali in f32
(D diviso su 2 lane + shuffle), accumulatore O distribuito (2 righe × 8 dim per thread), softmax
online, salto dei blocchi con maschera tutta -inf. Si attiva senza matrix core, f16 K/V, D=256,
GQA che divide 32, ≥16 token; `GGML_VK_FA_XE_PREFILL=0` torna al percorso vecchio.

| caso (microbench, D=256, 16 teste q / 2 kv) | vecchio | nuovo |
|---|---|---|
| 512 token × 8704 kv | 197-223 ms | 75 ms (2,6-3×) |
| 512 token × 2048 kv | 52 ms | 19 ms |
| 16-128 token × 8704 kv | 15-81 ms | 3-30 ms |

Modello reale (llama-bench pp512, alla corrente): d0 204 → 202 (invariato), @d8192 107 → 145-150 tok/s (+40%),
@d16384 79 → 142 tok/s (+80%: con l'attenzione sparsa il costo quasi non cresce più col contesto).
Qualità: PPL wikitext-2 (16×2048) 6,639 → 6,618 (entro l'errore), test-backend-ops FA 6036/6036 OK.

Cosa ha contato (lezione): sull'Xe-LPG il kernel è limitato dalla latenza, non dai FLOP. Passare da
256 a 512 thread per workgroup ha dato più di tutto il resto (114 → 77 ms); blocchi di registri
più grandi con meno thread peggiorano (128 thread: 179 ms). Il prodotto f16 al posto delle
conversioni f16→f32 non cambia nulla.

## Dove va davvero il tempo del decode (patch 0007, diagnostica, 2026-12-08)

Il perf logger serializza le op e i microbench di test-backend-ops sovrappongono copie indipendenti:
nessuno dei due dà il costo reale di un'op dentro il token. Strumenti nuovi (spenti di default):
`GGML_VK_SKIP="OP[:k,m];..."` (o `ALL`) salta i dispatch delle op scelte: il delta di tok/s è il loro
costo reale. `GGML_VK_BARRIER=0|1` toglie le barriere / le riduce a solo-compute.
`GGML_VK_SYNC_LOGGER` ora scrive la causa di ogni barriera (RAW/WAR/WAW).
`GGML_ALLOC_QUARANTINE=N` ritarda di N nodi il riuso dei blocchi liberati.

Base 59,7 ms/token (16,75 tok/s). Costo reale (saltando l'op):

| op | ms/token | GB/s reali |
|---|---|---|
| expert (MUL_MAT_ID) | 10,6 | 53 |
| qkv q5_K 2048→12288 | 10,1 | 51 |
| hc_up 256→8192 | 6,5 | 18 |
| q5_K 4096→2048 | 6,1 | 38 |
| hc_down 8192→260 | 5,3 | 22 |
| tutte le matmul | 32 | |
| CPU (tutti i dispatch saltati: 347 tok/s) | 2,9 | |

**Il collo di bottiglia sono le barriere**: senza barriere (risultati sbagliati, solo tempi) il decode va a
27,7 tok/s (36 ms): ~23 ms/token sono svuotamenti della GPU. Per token: ~1966 dispatch, 1406 barriere
(1075 RAW = dipendenze vere, 289 WAR + 42 WAW da riuso della memoria) → ~16 µs per barriera. La
barriera solo-compute costa uguale. La quarantena dell'allocatore toglie solo 66 barriere (i WAR
diventano RAW poco dopo). Le regolazioni dei kernel expert/hc (righe per workgroup, MMVQ per k piccole)
migliorano il perf logger ma non i tok/s. Strada: accorciare la catena di dipendenze (fusioni di op
consecutive, ~27-30 segmenti per layer), non kernel più veloci.

## Fusione SILU nel mat-vec (patch 0008, 2026-12-08, opt-in)

`GGML_VK_SILU_MMV=1`: la silu della catena hc (down_inject → silu → hc_up) viene applicata mentre il mat-vec
q5_K di hc_up legge B. Output greedy identico, barriere 1406 → 1355 per token, ma tok/s invariati (16,5 vs 16,8,
rumore): ogni workgroup ricalcola la silu sullo stesso vettore e annulla il risparmio. Lasciata spenta.
La patch contiene anche `GGML_VK_FA_XE_DEBUG` (motivo del rifiuto del kernel FA prefill per forma).
Lezione: togliere una barriera vale ~16 µs solo se il lavoro aggiunto al kernel fuso è trascurabile.

## Profilo per token, variante A (`GGML_VK_PERF_LOGGER`, ms)
| ms | op | GB/s effettivi |
|---|---|---|
| 9,0 | expert iq4_xs (gate+up) | ~ |
| 8,3 | testa q8_0 248320×2048 | 64 |
| 8,0 | `ssm_out`/`attn_output` q8_0 4096→2048 (×40) | 44 |
| 7,6 | `attn_qkv_gate` q5_K 2048→12288 (×30) | 69 |
| 6,3 | `hc_*_up` f16 256→8192 (×80) | 53 (q6_K era 13) |
| 6,0 | `hc_*_down_inject` q8_0 8192→260 (×80) | 30: poche righe, GPU sottoutilizzata |
| 4,3 | expert q4_K (down) | |
| 3,5 | q8_0 2048→512 (×100: attn k/v, shared expert) | 32: latenza |
| ~17 | centinaia di op piccole (norm, add, sigmoid, hc pre/post…) | costo per dispatch 5-10 µs |
| **84** | **totale** (seriale) | |

## Il tetto: byte per token
Circa 2,6 GB/token con il layout UD-IQ4_XS: expert attivi ~0,55, shared expert q8_0 ~0,13,
linear attention (qkv_gate q5_K + ssm_out q8_0) ~0,79, attention piena q8_0 ~0,30, hyper-connection ~0,35,
testa ~0,53. Con 75-90 GB/s reali il tetto è **~30 tok/s**: i 30 tok/s richiedono anche meno byte, non solo kernel migliori.

## Roadmap (ogni passo misurato: tok/s + qualità)
1. ~~**Layout di quant "yoga"**~~ fatto (vedi sopra), stessi tipi di C. Da provare: meno byte, dal sorgente Q8_0: expert tutti q4_K (il tipo più veloce qui),
   `ssm_out`/attention/shared expert a 4-5 bit, testa q4_K/q5 invece di q8_0, hc in f16 o q8_0 a seconda
   del kernel. Obiettivo ~1,6 GB/token. Qualità: KL-divergence e perplexity contro il riferimento + eval agentico.
2. **Kernel per forme sfavorevoli**: split-k per `hc_*_down_inject` (m=260, k=8192), mat-vec piccoli
   (2048→512) uniti (gate+up dello shared expert, k+v).
3. **Fusione delle op piccole** (~17 ms): hc pre/post + norm + add, sigmoid/softplus nel GDN.
4. **MTP n=1** sopra a tutto (+16% misurato).
5. Prefill: pp512 232 tok/s, da rivedere dopo il punto 1.
