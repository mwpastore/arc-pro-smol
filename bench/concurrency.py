"""Throughput and latency at N concurrent requests (closed loop: N workers, each sends its next request as soon as the last returns).

Usage: [LEVELS=1,2,4] [REPS=3] [ROUNDS=3] [GEN=256] [MODEL=name] python3 concurrency.py [URL]

Two workloads per level:
  small      latency.py's tasks (shared system prompt + tools, short answers), REPS passes over the 8 tasks.
  sustained  ROUNDS rounds of N simultaneous GEN-token generations (ignore_eos, temperature 0, prompt cache off).

Uses only the OpenAI endpoints and `usage`, so it also runs against other servers (e.g. vLLM);
llama.cpp's `timings` (per-stream decode speed, MTP draft acceptance) are reported when present.
Each level starts with one untimed batch of N requests to warm the slots' prompt caches.
"""
import json, os, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.argv, argv = sys.argv[:1], sys.argv  # latency.py reads argv/env at import; keep it from running its loop
URL = argv[1] if len(argv) > 1 else "http://localhost:8095"
LEVELS = [int(x) for x in os.environ.get("LEVELS", "1,2,4").split(",")]
REPS = int(os.environ.get("REPS", "3"))
ROUNDS = int(os.environ.get("ROUNDS", "3"))
GEN = int(os.environ.get("GEN", "256"))
MODEL = os.environ.get("MODEL")

# Same workload definition as latency.py, without importing it (importing would run its benchmark).
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "latency.py")).read()
ns = {}
exec(src[src.index("TOOLS = ["):src.index("def post(")], ns)
TOOLS, SYSTEM, TASKS = ns["TOOLS"], ns["SYSTEM"], ns["TASKS"]

TOPICS = ["the history of computing", "how tides work", "the life cycle of stars", "bread baking",
          "the Roman road network", "how vaccines train the immune system", "container shipping", "jazz harmony"]


def post(path, body):
    if MODEL:
        body["model"] = MODEL
    r = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    res = json.load(urllib.request.urlopen(r, timeout=3600))
    return time.perf_counter() - t0, res


def small(i):
    return post("/v1/chat/completions", {
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASKS[i % len(TASKS)]}],
        "tools": TOOLS, "max_tokens": 256})


def sustained(i):
    return post("/v1/completions", {
        "prompt": f"Write a long, detailed essay about {TOPICS[i % len(TOPICS)]}.\n\n",
        "max_tokens": GEN, "temperature": 0, "ignore_eos": True, "cache_prompt": False})


def run(fn, n_requests, conc):
    """Closed loop: conc workers drain a shared queue. Returns (elapsed_s, [(wall_s, response)])."""
    todo, lock, out = iter(range(n_requests)), threading.Lock(), []

    def worker():
        while True:
            with lock:
                i = next(todo, None)
            if i is None:
                return
            r = fn(i)
            with lock:
                out.append(r)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(conc) as ex:
        for f in [ex.submit(worker) for _ in range(conc)]:
            f.result()
    return time.perf_counter() - t0, out


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def report(name, conc, elapsed, out):
    walls = [w * 1000 for w, _ in out]
    toks = sum(r["usage"]["completion_tokens"] for _, r in out)
    line = (f"{name:9s} c={conc}  n={len(out):3d}  wall p50 {pct(walls, .5):6.0f} ms  p90 {pct(walls, .9):6.0f} ms  "
            f"| {len(out) / elapsed:5.2f} req/s  {toks / elapsed:6.1f} tok/s aggregate")
    ts = [r["timings"] for _, r in out if "timings" in r]
    if ts:
        dec = sum(t["predicted_n"] for t in ts) / max(sum(t["predicted_ms"] for t in ts), 1e-9) * 1000
        pre = sorted(t["prompt_ms"] for t in ts)[len(ts) // 2]
        dn, da = sum(t.get("draft_n", 0) for t in ts), sum(t.get("draft_n_accepted", 0) for t in ts)
        line += f"  | per-stream decode {dec:5.1f} tok/s  prompt p50 {pre:4.0f} ms"
        if dn:
            line += f"  accept {da / dn:.0%}"
    print(line, flush=True)


for conc in LEVELS:
    run(small, conc, conc)  # warm each slot's prompt cache
    report("small", conc, *run(small, len(TASKS) * REPS, conc))
for conc in LEVELS:
    run(sustained, conc, conc)
    report("sustained", conc, *run(sustained, conc * ROUNDS, conc))
