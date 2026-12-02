"""Prefill/decode speed at increasing context lengths (no prompt cache).

Usage: [TARGETS=64,2048,8192] python3 context.py [URL]

Each target must fit in one slot (20k with the default 4 split slots).
"""
import json, os, sys, urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8095"


def post(path, body):
    r = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))


para = ("The history of computing spans centuries, from mechanical calculators to "
        "modern processors with billions of transistors. ")
ntok = len(post("/tokenize", {"content": para})["tokens"])
for target in [int(x) for x in os.environ.get("TARGETS", "64,2048,8192,16384").split(",")]:
    prompt = para * max(1, target // ntok) + "\nWrite a long essay continuing this topic:\n"
    res = post("/completion", {"prompt": prompt, "n_predict": 256, "cache_prompt": False,
                               "ignore_eos": True, "temperature": 0})
    t = res["timings"]
    print(f"ctx={t['prompt_n']:>6}  prefill={t['prompt_per_second']:7.1f} tok/s  "
          f"decode={t['predicted_per_second']:5.1f} tok/s", flush=True)
