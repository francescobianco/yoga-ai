#!/usr/bin/env python3
"""Real decode/prefill from llama-server (the timings field), plus draft acceptance when active.
(Prompts in English since 2026-12-09; earlier measurements used Italian prompts.)

Usage: python3 eval/server_speed.py [--base http://127.0.0.1:8080] [--runs 2]
"""
import argparse
import json
import statistics
import urllib.request

PROMPTS = {
    "prose": "Explain in about 250 words how virtual memory works in Linux.",
    "code": "Write a Python script that reads a CSV with columns region,amount and prints the total "
            "per region, with argparse and error handling.",
    "agent": "List the bash commands to: find the 5 largest files in /var/log, show RAM usage, "
             "check disk space, and briefly explain each one.",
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
