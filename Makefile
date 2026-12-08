# yoga-ai - shortcuts
# make test-pi            open pi (coding agent) on the local model (starts the server if needed)
# make test-pi DIR=~/x    ... with pi working in ~/x
# make serve / stop       run llama-server in the background (MODEL=, CTX=, NP=)
# make eval / speed       agent benchmark / speed benchmark
#
# llama-server runs in its own systemd unit (yoga-llama): if RAM runs out, the OOM killer
# stops only the server, not the terminal/IDE that launched it (GNOME's OOMPolicy=stop).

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
	  echo "llama-server already running on :$(PORT)"; \
	else \
	  echo "starting llama-server ($(MODEL), ctx $(CTX)) -> $(LOG)"; \
	  mkdir -p results; \
	  systemd-run --user --unit=yoga-llama --collect -q -p OOMPolicy=continue \
	    -p StandardOutput=truncate:$(LOG) -p StandardError=inherit -E PORT=$(PORT) -E NP=$(NP) \
	    $(CURDIR)/scripts/model.sh serve $(MODEL) $(CTX); \
	  timeout 180 sh -c 'until curl -sf http://127.0.0.1:$(PORT)/health >/dev/null; do sleep 1; done' \
	    || { echo "server did not start, see $(LOG)"; exit 1; }; \
	  echo "ready"; \
	fi

stop:
	-systemctl --user stop yoga-llama 2>/dev/null; pkill -x llama-server || true

status:
	@curl -s http://127.0.0.1:$(PORT)/health; echo
	@scripts/system-tune.sh status

# Isolated pi config in pi/agent (does not touch ~/.pi/agent)
test-pi: serve
	cd $(DIR) && PI_CODING_AGENT_DIR=$(CURDIR)/pi/agent pi --provider yoga-local --model $(MODEL)

eval: serve
	python3 eval/agent_eval.py --model $(MODEL) --base-url http://127.0.0.1:$(PORT)/v1

speed: serve
	python3 eval/server_speed.py --base http://127.0.0.1:$(PORT)
