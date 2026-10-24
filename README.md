# yoga-ai

Banco di prova per LLM locali su **Lenovo Yoga Slim 7 14IMH9**.
**Obiettivo:** trovare il modello più intelligente e utile da usare come *agent* per questo PC
che giri interamente in locale.

## Hardware

| | |
|---|---|
| CPU | Intel Core Ultra 7 155H: 6 P-core (cpu 0-11 con HT), 8 E-core (12-19), 2 LP-E (20-21). AVX2 + AVX-VNNI |
| RAM | 32 GB LPDDR5x condivisa (circa 23 GB visibili come heap Vulkan) |
| GPU | Intel Arc (Meteor Lake, 8 Xe-core) con driver Mesa ANV e Vulkan 1.4 |
| NPU | Intel NPU (`/dev/accel/accel0`), oggi non usata da llama.cpp |

Su questo hardware conviene puntare su modelli **MoE con pochi parametri attivi**
(es. LFM2.5-24B-A2B, con 2B attivi): la banda di memoria è il collo di bottiglia, e sono i
parametri attivi (non quelli totali) a decidere quanti token/s si ottengono.

## Struttura

```
models.conf             registro dei modelli da testare (nome | file | URL)
scripts/model.sh        pull / load / unload via LM Studio (lms)
scripts/system-tune.sh  ottimizzazioni di sistema (profilo performance, swappiness, memlock)
scripts/build-llama.sh  (opzionale) llama.cpp compilato da sorgente con Vulkan + -march=native
eval/agent_eval.py      benchmark agentico: tool calling su compiti reali + velocità
results/                risultati JSON di ogni run
```

## Uso

```bash
sudo scripts/system-tune.sh apply      # prima di ogni sessione di test (meglio con l'alimentatore collegato)
sudo scripts/system-tune.sh persist    # una tantum: swappiness + memlock permanenti

scripts/model.sh pull lfm25-24b-a2b    # scarica e importa in LM Studio
scripts/build-llama.sh                 # llama.cpp + Vulkan SDK glslc (int dot)
scripts/model.sh serve lfm25-24b-a2b   # llama-server ottimizzato su :8080 (consigliato)
scripts/model.sh load lfm25-24b-a2b    # alternativa: LM Studio su :1234
python3 eval/agent_eval.py --model lfm25-24b-a2b --base-url http://127.0.0.1:8080/v1
python3 eval/server_speed.py           # decode/prefill reali da llama-server
```

Per aggiungere un modello basta aggiungere una riga a `models.conf`.

### Make

```bash
make test-pi              # apre pi-agent sul modello locale più veloce (avvia llama-server se serve)
make test-pi DIR=~/progetto
make serve | stop | status | eval | speed | build
```

`make test-pi` usa una configurazione di pi isolata in `pi/agent/` (`PI_CODING_AGENT_DIR`), quindi
`~/.pi/agent` non viene toccato. Le sessioni restano in `pi/agent/sessions/`, che è nel gitignore.

## Runtime

Il motore principale è il **nostro llama.cpp** (`scripts/build-llama.sh` + `scripts/model.sh serve`).
LM Studio (`~/.lmstudio/bin/lms`, runtime `llama.cpp-linux-x86_64-vulkan-avx2`) resta come alternativa,
ma qui è circa 1,8 volte più lento e va in GPU hang sui MoE grandi. `scripts/build-llama.sh` compila
llama.cpp aggiornato all'ultimo master, utile quando un modello nuovo richiede un'architettura
non ancora supportata da LM Studio. `agent_eval.py` funziona con qualsiasi endpoint
OpenAI-compatibile (`--base-url http://127.0.0.1:8080/v1` per llama-server).

## Benchmark agentico

`eval/agent_eval.py` dà al modello tre tool (`run_shell`, `read_file`, `write_file`) e
10 compiti, ognuno in una sandbox temporanea con verifica automatica: aritmetica senza tool,
info di sistema (CPU, RAM), file system, CSV, lettura e modifica di config, bug fix,
scrittura ed esecuzione di uno script. Per ogni compito misura passaggi, chiamate ai tool,
chiamate malformate, tempo e token/s.

> I comandi girano davvero su questa macchina (cwd = sandbox in /tmp). Una denylist blocca
> sudo, rete e `rm -rf /`, ma non è un sandbox di sicurezza vero.

## Risultati

Misure del 2026-10-24, profilo energetico `balanced` (prima di `system-tune.sh apply`), con alimentatore collegato.

| Modello | Quant | Engine | Score agent | Decode tok/s | s/task | Note |
|---|---|---|---|---|---|---|
| **LFM2.5-24B-A2B** | QAD-Q4_0 (13,6 GB) | **llama.cpp nostro**, `-bs` | **10/10** | **22,5** (bench 23,9) | **34** | modello consigliato attuale |
| LFM2.5-24B-A2B "yoga" | QAD-Q4_0 + testa q8_0 | llama.cpp nostro, `-bs` | 9/10 ⚠️ | **25,5** (bench 25,4) | 30 | sperimentale: `csv_sum` sbaglia 4 volte su 4, vedi docs |
| LFM2.5-24B-A2B | UD-Q3_K_XL (Unsloth) | llama.cpp nostro | n/d | 13,5 (bench) | n/d | expert IQ3_XXS: kernel lenti su Intel |
| LFM2.5-24B-A2B | QAD-Q4_0 | llama.cpp nostro, senza `-bs` | 10/10 | 16,2 | 43 | |
| LFM2.5-24B-A2B | QAD-Q4_0 | LM Studio Vulkan | n/d | GPU hang | n/d | `ErrorDeviceLost` (watchdog i915) |
| LFM2.5-24B-A2B | QAD-Q4_0 | LM Studio CPU | n/d | 3,5 | n/d | |
| LFM2.5-24B-A2B + DSpark | draft F16 | llama.cpp nostro | n/d | 3,2 | n/d | accettazione 25-31%, la verifica costa troppo sull'iGPU |
| Qwen3-4B | Q4_K_M | llama.cpp nostro | n/d | 14,5 (bench) | n/d | |
| Qwen3-4B | Q4_K_M | LM Studio Vulkan | 8/10 | circa 8 | 112 | thinking lungo |

### Cosa ha fatto la differenza
1. **glslc del Vulkan SDK** invece di quello di Ubuntu: abilita `GL_EXT_integer_dot_product` (DP4a). Vale 1,8x sulla stessa iGPU.
2. **`--backend-sampling`**: campionamento su GPU, evita la sincronizzazione per token. Vale +39% in llama-server.
3. Peggiorano invece: `GGML_VK_FORCE_MMVQ=1` (-10% su Q4_0) e lo speculative DSpark (5x più lento).
4. Prefill: `-ub 512` dà circa 310 tok/s su 2k token, senza GPU hang.
5. **Testa del vocabolario in q8_0** (`scripts/retype-head.sh`): il mat-vec q6_K su Intel è lentissimo (20 ms/token su 75). In q8_0 dà +13% in decode e +22% in prefill. Ha però un effetto sulla qualità ancora da verificare.

Il diario completo delle misure è in [docs/vulkan-xe-lpg-tuning.md](docs/vulkan-xe-lpg-tuning.md). Le patch a llama.cpp
stanno in `patches/` e `build-llama.sh` le applica.
