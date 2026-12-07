# yoga-ai - comandi rapidi
# make test-pi            apre pi-agent sul modello locale più veloce (avvia il server se serve)
# make test-pi DIR=~/x    ... con pi che lavora nella cartella ~/x
# make serve / stop       gestisce llama-server in background
# make eval / speed       benchmark agentico / velocità
#
# llama-server gira in una unit systemd separata (yoga-llama): se la RAM finisce, l'OOM killer
# ferma solo il server e non il terminale/IDE da cui è stato lanciato (OOMPolicy=stop di GNOME).

MODEL ?= lfm25-24b-a2b
CTX   ?= 32768
PORT  ?= 8080
NP    ?= 1
DIR   ?= $(CURDIR)
LOG   := $(CURDIR)/results/server.log

.PHONY: test-pi serve stop status eval speed build

build:
	scripts/build-llama.sh

serve:
	@if curl -sf http://127.0.0.1:$(PORT)/health >/dev/null; then \
	  echo "llama-server già attivo su :$(PORT)"; \
	else \
	  echo "avvio llama-server ($(MODEL), ctx $(CTX)) -> $(LOG)"; \
	  mkdir -p results; \
	  systemd-run --user --unit=yoga-llama --collect -q -p OOMPolicy=continue \
	    -p StandardOutput=truncate:$(LOG) -p StandardError=inherit -E PORT=$(PORT) -E NP=$(NP) \
	    $(CURDIR)/scripts/model.sh serve $(MODEL) $(CTX); \
	  timeout 180 sh -c 'until curl -sf http://127.0.0.1:$(PORT)/health >/dev/null; do sleep 1; done' \
	    || { echo "server non partito, vedi $(LOG)"; exit 1; }; \
	  echo "pronto"; \
	fi

stop:
	-systemctl --user stop yoga-llama 2>/dev/null; pkill -x llama-server || true

status:
	@curl -s http://127.0.0.1:$(PORT)/health; echo
	@scripts/system-tune.sh status

# Config pi isolata in pi/agent (non tocca ~/.pi/agent)
test-pi: serve
	cd $(DIR) && PI_CODING_AGENT_DIR=$(CURDIR)/pi/agent pi --provider yoga-local --model $(MODEL)

eval: serve
	python3 eval/agent_eval.py --model $(MODEL) --base-url http://127.0.0.1:$(PORT)/v1

speed: serve
	python3 eval/server_speed.py --base http://127.0.0.1:$(PORT)
