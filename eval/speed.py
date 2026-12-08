#!/usr/bin/env python3
"""Measure real speed (prefill and decode separately) through LM Studio's native API.
(The prompts are in Italian on purpose: they match the historical measurements.)

Usage: python3 eval/speed.py --model <identifier> [--runs 3]
"""
import argparse
import json
import statistics
import urllib.request

PROMPT_SHORT = "Scrivi una spiegazione di circa 300 parole su come funziona la memoria virtuale in Linux."
PROMPT_LONG = ("Riassumi in 5 punti il testo seguente.\n\n" + "Il kernel Linux gestisce processi, memoria e dispositivi. " * 120)


def run(base, model, prompt, max_tokens):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0.1, "stream": False}).encode()
    req = urllib.request.Request(f"{base}/api/v0/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        s = json.load(r)["stats"]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:1234")
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    run(a.base, a.model, "ciao", 8)  # warm-up
    for name, p in (("short", PROMPT_SHORT), ("long-prompt", PROMPT_LONG)):
        tg, ttft = [], []
        for _ in range(a.runs):
            s = run(a.base, a.model, p, 256)
            tg.append(s["tokens_per_second"])
            ttft.append(s["time_to_first_token"])
        print(f"{a.model:<22} {name:<12} decode {statistics.median(tg):6.1f} tok/s   "
              f"TTFT {statistics.median(ttft):5.2f}s", flush=True)


if __name__ == "__main__":
    main()
