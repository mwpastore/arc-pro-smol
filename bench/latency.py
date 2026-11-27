"""Latency benchmark shaped like small assistant tasks: shared system prompt + tools, short answers.

Usage: [REPS=3] [QUIET=1] [TEMP=0] python3 latency.py [URL]
The first request warms the prompt cache and is excluded from the summary.
"""
import json, os, sys, time, urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8095"

TOOLS = [
    {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": list(props)}}}
    for name, desc, props in [
        ("run_shell", "Run a shell command on the user's machine and return stdout/stderr.",
         {"command": {"type": "string", "description": "The exact shell command to run."},
          "cwd": {"type": "string", "description": "Working directory."}}),
        ("read_file", "Read a text file and return its contents.",
         {"path": {"type": "string", "description": "Absolute path of the file."}}),
        ("search_history", "Search the user's shell history for commands matching a query.",
         {"query": {"type": "string", "description": "Substring or fuzzy query."},
          "limit": {"type": "integer", "description": "Max results."}}),
        ("get_weather", "Get the current weather for a city.",
         {"city": {"type": "string", "description": "City name."}}),
    ]
]
SYSTEM = (
    "You are a terse shell assistant embedded in the user's terminal. The user runs Linux (Ubuntu) with bash. "
    "When asked for a command, reply with only the command on one line, no explanation and no code fences. "
    "When a tool is needed, call it; otherwise answer in one short sentence. "
    "Prefer standard GNU coreutils, git, docker, systemctl, journalctl, find, grep, sed, awk, jq and curl. "
    "Never invent flags. Quote paths that may contain spaces. Avoid destructive commands unless asked. "
) * 4

TASKS = [
    "command: find all files over 100MB under /var and sort by size",
    "command: show the last 50 lines of the docker service log and follow it",
    "command: undo my last git commit but keep the changes staged",
    "What's the weather in Lisbon?",
    "Find the command I used last week to resize images with ffmpeg.",
    "command: list listening TCP ports with the owning process",
    "In one sentence: what does `set -euo pipefail` do?",
    "command: replace foo with bar in every .py file under src recursively",
]


def post(body):
    r = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))


rows = []
REPS = int(os.environ.get("REPS", "1"))
QUIET = os.environ.get("QUIET") == "1"
for i, task in enumerate(TASKS * REPS):
    t0 = time.perf_counter()
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}],
            "tools": TOOLS, "max_tokens": 256}
    if os.environ.get("TEMP"):
        body["temperature"] = float(os.environ["TEMP"])
    res = post(body)
    wall = (time.perf_counter() - t0) * 1000
    t = res.get("timings", {})
    msg = res["choices"][0]["message"]
    out = (msg.get("content") or "").strip().replace("\n", " ")
    if msg.get("tool_calls"):
        f = msg["tool_calls"][0]["function"]
        out = f"[tool] {f['name']}({f['arguments']})"
    dn, da = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
    rows.append((wall, t.get("prompt_ms", 0), t.get("predicted_per_second", 0), dn, da, t.get("predicted_n", 0), t.get("predicted_ms", 0)))
    if QUIET:
        continue
    print(f"{i}: wall={wall:6.0f}ms  prompt={t.get('prompt_n', 0):4d}tok/{t.get('prompt_ms', 0):5.0f}ms  "
          f"(cached {t.get('cache_n', 0):4d})  gen={t.get('predicted_n', 0):3d}tok @ {t.get('predicted_per_second', 0):5.1f}/s"
          + (f"  draft {da}/{dn}" if dn else "") + f"  | {out[:70]}", flush=True)

warm = rows[1:]  # first request pays for the uncached system prompt
dn = sum(r[3] for r in warm); da = sum(r[4] for r in warm)
print(f"== warm: median wall {sorted(r[0] for r in warm)[len(warm) // 2]:.0f} ms, total {sum(r[0] for r in warm):.0f} ms, "
      f"decode {sum(r[5] for r in warm) / sum(r[6] for r in warm) * 1000:.1f} tok/s (token-weighted), "
      f"accept {da}/{dn} = {da / max(dn, 1):.0%}")
