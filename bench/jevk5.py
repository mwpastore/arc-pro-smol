#!/usr/bin/env python3
"""Benchmark jevk5 (or another decision model) on an Ollaya server, and compare two runs.

  bench/jevk5.py run [--url URL] [--model jevk5] [--runs 20] [--out FILE]
  bench/jevk5.py compare A.json B.json

`run` sends a fixed set of /v1/systemone requests, built here so that every machine sends exactly
the same bytes, and records wall-clock latency per request, the answers, and what the server
reports about itself (version, device, VRAM). Run it on the server's own host against localhost,
so the network stays out of the numbers. The API key comes from OLLAYA_API_KEY.

Cases. `q1-short` (172 tokens) is the representative one: JevBench's public items send one
question per request, with 125 to 4,033 input tokens (median 209). `q1-2k` and `q1-4k` cover that
range's long tail. The multi-question cases and `q1-8k` are stress cases, beyond anything in
JevBench.

Ollaya runs a full pass over the state for each question, with no shared prefix, so input tokens
and time grow linearly with the number of questions (172 -> 595 -> 1,048 tokens for 1, 3 and 5).

`compare` prints the latency of two runs side by side, and checks that they made the same
decisions: same choice / score per question ("tie" for a yes/no within 0.05 of 0.5 on both),
and the largest probability difference. Each run
also records whether all its timed requests returned identical answers (`answers_stable`).

Standard library only.
"""

import argparse
import concurrent.futures
import datetime
import json
import os
import platform
import socket
import statistics
import sys
import time
import urllib.error
import urllib.request

# --- requests ------------------------------------------------------------------------------

SHORT_STATE = {
    "subject": "Invoice and a late delivery",
    "message": (
        "Hi, I ordered the 27-inch monitor three weeks ago (order 48213) and it still hasn't "
        "arrived. Tracking hasn't moved in nine days. Can you also send me an invoice for last "
        "month's subscription? My accountant needs it by Friday."
    ),
}

# Distinct paragraphs, so a long state isn't one sentence repeated (which tokenizes unusually).
_PARAGRAPHS = [
    "Customer wrote that the delivery for order {n} was promised for Tuesday but the courier never came.",
    "Agent {n} replied that the warehouse shows the parcel as dispatched and asked for a photo of the porch.",
    "The customer said the building has a concierge who keeps a log, and nothing was signed for on day {n}.",
    "A note from billing says invoice {n} was generated, but the PDF link in the email returns an error.",
    "The customer asked whether the subscription renews automatically and how to switch to annual billing.",
    "Agent {n} escalated the ticket to logistics and promised an update within two business days.",
    "Logistics replied that the carrier lost track of {n} parcels in the same depot this week.",
    "The customer mentioned they have been a subscriber for {n} months and are considering cancelling.",
]


def long_state(paragraphs):
    lines = [_PARAGRAPHS[i % len(_PARAGRAPHS)].format(n=1000 + i) for i in range(paragraphs)]
    return {"subject": "Ticket history", "thread": lines, "latest": SHORT_STATE["message"]}


Q_BILLING = {"type": "noul", "instructions": "Is this message about billing?"}
Q_INTENT = {
    "type": "choice",
    "instructions": "What does the customer want most?",
    "criteria": {
        "invoice": "Needs an invoice or receipt",
        "refund": "Wants money back",
        "delivery": "Wants to know where an order is",
        "cancel": "Wants to cancel",
        "other": "Anything else",
    },
}
Q_URGENCY = {
    "type": "score",
    "instructions": "How urgent is this for the customer?",
    "criteria": ["Not urgent", "Within a week", "Within a day or two", "Immediately"],
}
Q_SENTIMENT = {
    "type": "choice",
    "instructions": "What is the customer's tone?",
    "criteria": {"positive": None, "neutral": None, "negative": None},
}
Q_DEPARTMENT = {
    "type": "choice",
    "instructions": "Which team should handle this first?",
    "criteria": {
        "billing": "Invoices, payments, subscriptions",
        "logistics": "Shipping and delivery",
        "returns": "Returns and exchanges",
        "technical": "Product faults and setup",
        "sales": "New purchases and upgrades",
        "retention": "Customers who want to leave",
        "legal": "Privacy and legal requests",
        "general": "Everything else",
    },
}

CASES = [
    # name, state, questions
    ("q1-short", SHORT_STATE, {"billing": Q_BILLING}),
    ("q3-short", SHORT_STATE, {"intent": Q_INTENT, "billing": Q_BILLING, "urgency": Q_URGENCY}),
    ("q5-short", SHORT_STATE, {"intent": Q_INTENT, "billing": Q_BILLING, "urgency": Q_URGENCY,
                               "sentiment": Q_SENTIMENT, "department": Q_DEPARTMENT}),
    ("q1-2k", long_state(80), {"billing": Q_BILLING}),
    ("q1-4k", long_state(160), {"billing": Q_BILLING}),
    # Stress cases, beyond JevBench.
    ("q3-2k", long_state(80), {"intent": Q_INTENT, "billing": Q_BILLING, "urgency": Q_URGENCY}),
    ("q1-8k", long_state(320), {"billing": Q_BILLING}),
]

# Concurrency: this case, sent by N clients at once.
CONCURRENCY_CASE = "q1-short"

# --- HTTP ----------------------------------------------------------------------------------


class Client:
    def __init__(self, url, key, timeout):
        self.url = url.rstrip("/")
        self.key = key
        self.timeout = timeout

    def _req(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if self.key:
            req.add_header("Authorization", f"Bearer {self.key}")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.load(r)
        except urllib.error.HTTPError as e:
            raise SystemExit(f"{method} {path}: HTTP {e.code}: {e.read().decode(errors='replace')[:500]}")
        return out, (time.perf_counter() - t0) * 1000

    def get(self, path):
        return self._req("GET", path)[0]

    def decide(self, body):
        return self._req("POST", "/v1/systemone", body)


# --- run -----------------------------------------------------------------------------------


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summarize(ms):
    return {
        "n": len(ms),
        "min": round(min(ms), 1),
        "p50": round(pct(ms, 50), 1),
        "p90": round(pct(ms, 90), 1),
        "max": round(max(ms), 1),
        "mean": round(statistics.fmean(ms), 1),
    }


def server_info(c, model):
    info = {}
    for path in ("/api/version", "/api/ps"):
        try:
            info[path] = c.get(path)
        except SystemExit as e:
            info[path] = str(e)
    ps = info["/api/ps"]
    for m in ps.get("models", []) if isinstance(ps, dict) else []:
        if m.get("name", "").split(":")[0] == model.split(":")[0]:
            info["device"] = m.get("device")
            info["size_vram_gib"] = round(m.get("size_vram", 0) / 2**30, 2)
            info["context_length"] = m.get("context_length")
            info["digest"] = m.get("digest")
    return info


def cmd_run(a):
    c = Client(a.url, os.environ.get("OLLAYA_API_KEY", ""), a.timeout)
    print(f"server {a.url}, model {a.model}, {a.warmup} warm-up + {a.runs} runs per case", file=sys.stderr)

    # Load the model before anything is timed.
    c.decide({"model": a.model, "state": SHORT_STATE, "questions": {"billing": Q_BILLING}})
    info = server_info(c, a.model)
    print(f"device {info.get('device')}, {info.get('size_vram_gib')} GiB VRAM", file=sys.stderr)

    result = {
        "label": a.label or socket.gethostname(),
        "when": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": {"hostname": socket.gethostname(), "platform": platform.platform()},
        "server": info,
        "model": a.model,
        "settings": {"runs": a.runs, "warmup": a.warmup, "concurrency": a.concurrency},
        "cases": {},
    }

    for name, state, questions in CASES:
        body = {"model": a.model, "state": state, "questions": questions}
        for _ in range(a.warmup):
            c.decide(body)
        ms, outs = [], []
        for _ in range(a.runs):
            out, t = c.decide(body)
            ms.append(t)
            outs.append(out.get("answers"))
        tokens = (out.get("usage") or {}).get("input_tokens")
        stable = all(o == outs[0] for o in outs)
        s = summarize(ms)
        result["cases"][name] = {"questions": len(questions), "input_tokens": tokens, "ms": s,
                                 "samples_ms": [round(x, 1) for x in ms], "answers": outs[0],
                                 "answers_stable": stable}
        print(f"{name:10} {len(questions)}q {str(tokens):>6} tok  p50 {s['p50']:8.1f}  p90 {s['p90']:8.1f} ms"
              f"{'' if stable else '  (answers varied between runs)'}", file=sys.stderr)

    if a.concurrency:
        name, state, questions = next(x for x in CASES if x[0] == CONCURRENCY_CASE)
        body = {"model": a.model, "state": state, "questions": questions}
        conc = {}
        for n in a.concurrency:
            total = max(a.runs, 4 * n)
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(n) as ex:
                ms = list(ex.map(lambda _: c.decide(body)[1], range(total)))
            wall = time.perf_counter() - t0
            conc[str(n)] = {"requests": total, "ms": summarize(ms), "req_per_s": round(total / wall, 2)}
            print(f"{name} x{n:<3} p50 {conc[str(n)]['ms']['p50']:8.1f} ms  {conc[str(n)]['req_per_s']:6.2f} req/s",
                  file=sys.stderr)
        result["concurrency"] = {"case": name, "clients": conc}

    out = json.dumps(result, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(out + "\n")
        print(f"wrote {a.out}", file=sys.stderr)
    else:
        print(out)


# --- compare -------------------------------------------------------------------------------


# A yes/no answer this close to 0.5 on both sides is a coin flip: report "tie", not a mismatch.
TIE_MARGIN = 0.05


def answer_diff(x, y):
    """("yes" | "tie" | "NO", largest probability difference) for one question's two answers."""
    if x is None or y is None:
        return "NO", None
    t = x.get("type")
    if t == "noul":
        a, b = x["noul"], y["noul"]
        if (a >= 0.5) == (b >= 0.5):
            return "yes", abs(a - b)
        return ("tie" if abs(a - 0.5) <= TIE_MARGIN and abs(b - 0.5) <= TIE_MARGIN else "NO"), abs(a - b)
    # A score answer is the expected level (a float), so compare the most likely level instead.
    px, py = x.get("probabilities", {}), y.get("probabilities", {})
    d = max(abs(px[k] - py.get(k, 0)) for k in px)
    if t == "choice":
        same = x.get("choice") == y.get("choice")
    else:
        same = max(px, key=px.get) == max(py, key=py.get)
    return ("yes" if same else "NO"), d


def cmd_compare(a):
    A, B = (json.load(open(p)) for p in (a.a, a.b))
    la, lb = A["label"], B["label"]
    print(f"A: {la}  {A['server'].get('device')}  {A['server'].get('size_vram_gib')} GiB  ({A['when']})")
    print(f"B: {lb}  {B['server'].get('device')}  {B['server'].get('size_vram_gib')} GiB  ({B['when']})")
    if A["server"].get("digest") != B["server"].get("digest"):
        print("warning: the model digests differ, so the answers may too")
    print()
    print(f"{'case':10} {'q':>2} {'tokens':>6}  {'A p50':>8} {'B p50':>8} {'B/A':>6}  {'A p90':>8} {'B p90':>8}  same  max|dp|  stable A/B")
    worst = 0.0
    for name, ca in A["cases"].items():
        cb = B["cases"].get(name)
        if not cb:
            continue
        same, dmax = "yes", 0.0
        for qid, ans in (ca["answers"] or {}).items():
            s, d = answer_diff(ans, (cb["answers"] or {}).get(qid))
            same = max(same, s, key=["yes", "tie", "NO"].index)
            dmax = max(dmax, d or 0.0)
        worst = max(worst, dmax)
        r = cb["ms"]["p50"] / ca["ms"]["p50"]
        st = "/".join({True: "yes", False: "NO", None: "-"}[c.get("answers_stable")] for c in (ca, cb))
        print(f"{name:10} {ca['questions']:>2} {str(ca['input_tokens']):>6}  {ca['ms']['p50']:8.1f} {cb['ms']['p50']:8.1f} "
              f"{r:6.2f}  {ca['ms']['p90']:8.1f} {cb['ms']['p90']:8.1f}  {same:>4}  {dmax:.4f}  {st:>10}")
    ca, cb = A.get("concurrency"), B.get("concurrency")
    if ca and cb:
        print(f"\nconcurrency ({ca['case']}): clients  A p50 / req/s     B p50 / req/s")
        for n, xa in ca["clients"].items():
            xb = cb["clients"].get(n)
            if xb:
                print(f"{'':26}{n:>3}  {xa['ms']['p50']:7.1f} / {xa['req_per_s']:5.2f}   "
                      f"{xb['ms']['p50']:7.1f} / {xb['req_per_s']:5.2f}")
    print(f"\nlargest probability difference across all answers: {worst:.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="benchmark a server")
    r.add_argument("--url", default="http://127.0.0.1:11435")
    r.add_argument("--model", default="jevk5")
    r.add_argument("--runs", type=int, default=20)
    r.add_argument("--warmup", type=int, default=3)
    r.add_argument("--concurrency", type=int, nargs="*", default=[1, 2, 4],
                   help="client counts for the concurrency pass (none to skip)")
    r.add_argument("--timeout", type=float, default=300)
    r.add_argument("--label", help="name for this run (default: hostname)")
    r.add_argument("--out", help="write JSON here (default: stdout)")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare", help="compare two runs")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(fn=cmd_compare)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
