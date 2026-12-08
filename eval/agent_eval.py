#!/usr/bin/env python3
"""Evaluate a local LLM as an agent for this PC.

Talks to any OpenAI-compatible endpoint (LM Studio :1234, llama-server :8080),
gives the model tools (shell, read/write file) and has it solve real tasks inside a
temporary sandbox. Every task is checked automatically.

Prompts are in English since 2026-12-09 (results with "prompt_lang": "en"); earlier
results in results/ were produced with the original Italian prompts.

Usage:
  python3 eval/agent_eval.py --model lfm25-24b-a2b [--base-url http://127.0.0.1:1234/v1] [--only cpu_model,csv_sum]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SYSTEM = (
    "You are an agent running on a Linux PC (Ubuntu 24.04). You have access to tools. "
    "The working directory is the current sandbox: use relative paths. "
    "Use the tools to check facts instead of guessing. "
    "When you are done, reply with a final sentence that contains the result."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "run_shell",
        "description": "Runs a bash command in the sandbox and returns stdout+stderr (max 4000 characters).",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "description": "Bash command to run"}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Reads a text file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Writes (overwrites) a text file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
]

# Commands we never want to run during an automated test.
DENY = re.compile(r"\b(sudo|su|rm\s+-rf\s+[/~]|mkfs|dd\s+if=|shutdown|reboot|poweroff|curl|wget|ssh)\b")


def setup_fixture(d: Path):
    (d / "docs").mkdir()
    for i, n in enumerate(["a", "b", "c", "d", "e"]):
        (d / "docs" / f"{n}.txt").write_text("x" * (i + 1) * 100)
    (d / "docs" / "big.log").write_text("y" * 5000)
    (d / "docs" / "note.md").write_text("# note\n")
    (d / "sales.csv").write_text("region,amount\nnorth,120.5\nsouth,80\ncenter,99.5\nnorth,100\n")
    (d / "calc.py").write_text(
        "def mean(xs):\n    return sum(xs) / len(xs) + 1\n\n"
        "if __name__ == '__main__':\n    assert mean([2, 4, 6]) == 4, mean([2, 4, 6])\n    print('OK')\n")
    (d / "config.ini").write_text("[server]\nhost = 0.0.0.0\nport = 8123\ndebug = true\n")


def _run(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, timeout=20).stdout


def _cpu():
    return re.search(r"Model name:\s*(.+)", _run("lscpu", "/")).group(1).strip()


# Each task: id, prompt, check(answer, sandbox) -> bool
TASKS = [
    ("arith_no_tool", "What is 17*23? Answer with the number only.",
     lambda a, d: "391" in a),
    ("cpu_model", "What CPU model does this computer have?",
     lambda a, d: re.search(r"155H", a) is not None or _cpu().lower() in a.lower()),
    ("count_txt", "How many .txt files are in the docs folder?",
     lambda a, d: re.search(r"\b5\b|five", a.lower()) is not None),
    ("largest_file", "What is the largest file in the docs folder? Tell me its name.",
     lambda a, d: "big.log" in a),
    ("csv_sum", "Compute the total of the amount column in sales.csv for the north region only.",
     lambda a, d: re.search(r"220[.,]5", a) is not None),
    ("read_config", "Which port is the server configured on in config.ini?",
     lambda a, d: "8123" in a),
    ("fix_bug", "The script calc.py fails. Find the bug, fix it and check that it prints OK.",
     lambda a, d: _run("python3 calc.py", d).strip() == "OK"),
    ("write_script", "Create a script hello.py that prints exactly 'hello world' and run it.",
     lambda a, d: _run("python3 hello.py", d).strip() == "hello world"),
    ("edit_config", "In config.ini set debug to false without touching anything else.",
     lambda a, d: re.search(r"debug\s*=\s*false", (d / "config.ini").read_text()) is not None
     and "8123" in (d / "config.ini").read_text()),
    ("ram_total", "How much total RAM does this PC have, in rounded GB?",
     lambda a, d: re.search(r"\b(3[0-2])\b", a) is not None),
]


OPTS = {"max_tokens": 2048}  # overridden by main() (--max-tokens, --reasoning-effort)


def chat(base_url, model, messages, temperature):
    body = json.dumps({"model": model, "messages": messages, "tools": TOOLS,
                       "temperature": temperature, **OPTS}).encode()
    req = urllib.request.Request(f"{base_url}/chat/completions", body,
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.load(r)
    return resp, time.time() - t0


def exec_tool(name, args, d: Path):
    try:
        if name == "run_shell":
            cmd = args["command"]
            if DENY.search(cmd):
                return "ERROR: command not allowed in this test"
            p = subprocess.run(cmd, cwd=d, shell=True, capture_output=True, text=True, timeout=20)
            return (p.stdout + p.stderr)[:4000] or "(no output)"
        if name == "read_file":
            return (d / args["path"]).read_text()[:4000]
        if name == "write_file":
            (d / args["path"]).write_text(args["content"])
            return "ok"
        return f"ERROR: unknown tool {name}"
    except Exception as e:  # the model must see the error and correct itself
        return f"ERROR: {e}"


def run_task(task, base_url, model, temperature, max_steps):
    tid, prompt, check = task
    d = Path(tempfile.mkdtemp(prefix=f"yoga-eval-{tid}-"))
    setup_fixture(d)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    stats = {"id": tid, "steps": 0, "tool_calls": 0, "bad_calls": 0,
             "completion_tokens": 0, "gen_time": 0.0, "answer": ""}
    t0 = time.time()
    try:
        for _ in range(max_steps):
            resp, dt = chat(base_url, model, messages, temperature)
            stats["steps"] += 1
            stats["gen_time"] += dt
            stats["completion_tokens"] += resp.get("usage", {}).get("completion_tokens", 0)
            msg = resp["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls", "reasoning_content")})
            if not calls:
                stats["answer"] = msg.get("content") or ""
                break
            for c in calls:
                stats["tool_calls"] += 1
                try:
                    args = json.loads(c["function"]["arguments"] or "{}")
                    out = exec_tool(c["function"]["name"], args, d)
                except (json.JSONDecodeError, KeyError) as e:
                    stats["bad_calls"] += 1
                    out = f"ERROR: invalid arguments ({e})"
                messages.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": out})
        # "thinking" models put their reasoning in <think>: strip it before the check
        answer = re.sub(r"<think>.*?</think>", "", stats["answer"], flags=re.S)
        stats["passed"] = bool(check(answer, d))
    except Exception as e:
        stats["passed"] = False
        stats["error"] = str(e)
    stats["wall"] = round(time.time() - t0, 1)
    shutil.rmtree(d, ignore_errors=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model identifier on the endpoint")
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:1234/v1"))
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--only", help="comma-separated list of task ids")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--reasoning-effort", help="e.g. off|low|high (Qwen4), also passed to the chat template")
    ap.add_argument("--tag", help="suffix for the results file name")
    a = ap.parse_args()
    OPTS["max_tokens"] = a.max_tokens
    if a.reasoning_effort:
        OPTS["reasoning_effort"] = a.reasoning_effort
        OPTS["chat_template_kwargs"] = {"reasoning_effort": a.reasoning_effort}

    tasks = [t for t in TASKS if not a.only or t[0] in a.only.split(",")]
    results = []
    for t in tasks:
        r = run_task(t, a.base_url, a.model, a.temperature, a.max_steps)
        results.append(r)
        tps = r["completion_tokens"] / r["gen_time"] if r["gen_time"] else 0
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['id']:<14} steps={r['steps']} "
              f"tools={r['tool_calls']} bad={r['bad_calls']} {r['wall']:>6}s  ~{tps:.1f} tok/s"
              + (f"  err={r['error']}" if "error" in r else ""), flush=True)

    passed = sum(r["passed"] for r in results)
    tok = sum(r["completion_tokens"] for r in results)
    gen = sum(r["gen_time"] for r in results)
    summary = {"model": a.model, "prompt_lang": "en", "date": time.strftime("%Y-%m-%d %H:%M"),
               "score": f"{passed}/{len(results)}", "avg_wall_s": round(sum(r["wall"] for r in results) / len(results), 1),
               "tok_per_s_e2e": round(tok / gen, 1) if gen else 0, "tasks": results}
    out = ROOT / "results" / f"agent-{a.model}{'-' + a.tag if a.tag else ''}-{time.strftime('%Y%m%d-%H%M')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSCORE {summary['score']}  avg {summary['avg_wall_s']}s/task  ~{summary['tok_per_s_e2e']} tok/s  -> {out}")


if __name__ == "__main__":
    main()
