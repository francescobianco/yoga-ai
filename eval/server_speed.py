#!/usr/bin/env python3
"""Real decode/prefill from llama-server (the timings field), plus draft acceptance when active.
(The prompts are in Italian on purpose: they match the historical measurements.)

Usage: python3 eval/server_speed.py [--base http://127.0.0.1:8080] [--runs 2]
"""
import argparse
import json
import statistics
import urllib.request

PROMPTS = {
    "prosa": "Spiega in circa 250 parole come funziona la memoria virtuale in Linux.",
    "codice": "Scrivi uno script Python che legge un CSV con colonne region,amount e stampa il totale "
              "per regione, con argparse e gestione errori.",
    "agent": "Elenca i comandi bash per: trovare i 5 file più grandi in /var/log, mostrare l'uso della "
             "RAM, controllare lo spazio disco, e spiega brevemente ciascuno.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--runs", type=int, default=2)
    a = ap.parse_args()
    for name, p in PROMPTS.items():
        tg, pp, acc = [], [], []
        for _ in range(a.runs):
            body = json.dumps({"messages": [{"role": "user", "content": p}],
                               "max_tokens": 300, "temperature": 0.1}).encode()
            req = urllib.request.Request(f"{a.base}/v1/chat/completions", body,
                                         {"Content-Type": "application/json"})
            t = json.load(urllib.request.urlopen(req, timeout=600))["timings"]
            tg.append(t["predicted_per_second"])
            pp.append(t["prompt_per_second"])
            if t.get("draft_n"):
                acc.append(t["draft_n_accepted"] / t["draft_n"])
        print(f"{name:<8} decode {statistics.median(tg):6.1f} tok/s  prefill {statistics.median(pp):6.1f} tok/s"
              + (f"  draft accept {statistics.mean(acc):.0%}" if acc else ""), flush=True)


if __name__ == "__main__":
    main()
