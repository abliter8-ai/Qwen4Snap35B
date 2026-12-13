#!/usr/bin/env python3
"""IP-555: short-request speed on a Snap Qwen4 lane on a test port, and swap-in pages while it runs.
usage: short_probe.py <label> [--base http://127.0.0.1:18091]
Six short prompts (code, JSON, prose), each twice, temperature 0, thinking off, 160 tokens. Prints the median decode
tok/s by kind, prefill tok/s, and the pswpin/pswpout deltas of /proc/vmstat. Stdlib only."""
import json, statistics, sys, time, urllib.request

LABEL = sys.argv[1]
BASE = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "http://127.0.0.1:18091"
PROMPTS = {
    "code": ["Write a Python function that merges two sorted lists into one sorted list. Code only.",
             "Write a C function that reverses a singly linked list in place. Code only."],
    "json": ["Return a JSON array of 6 objects with fields id, name, city and age for made-up people. JSON only.",
             "Return a JSON object that describes a bookshop: name, address, opening hours per day, 5 books with title and price. JSON only."],
    "prose": ["Explain in two paragraphs why the sky is blue.",
              "Describe in two paragraphs how a bicycle gear system works."],
}

def vm():
    v = {}
    for line in open("/proc/vmstat"):
        k, n = line.split()
        if k in ("pswpin", "pswpout"): v[k] = int(n)
    return v

def ask(text):
    body = {"model": "qwen4-35b-a3b-iq3xxs", "messages": [{"role": "user", "content": text}], "max_tokens": 160,
            "temperature": 0, "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": False, "stream": False}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        t = json.load(r)["timings"]
    return t["predicted_per_second"], t["prompt_per_second"]

v0 = vm(); t0 = time.time(); dec = {k: [] for k in PROMPTS}; pre = []
for _ in range(2):
    for kind, texts in PROMPTS.items():
        for text in texts:
            d, p = ask(text); dec[kind].append(d); pre.append(p)
v1 = vm()
out = {"label": LABEL, "wall_s": round(time.time() - t0, 1),
       "decode_median": {k: round(statistics.median(v), 2) for k, v in dec.items()},
       "decode_all": {k: [round(x, 1) for x in v] for k, v in dec.items()},
       "prefill_median": round(statistics.median(pre), 1),
       "pswpin_pages": v1["pswpin"] - v0["pswpin"], "pswpout_pages": v1["pswpout"] - v0["pswpout"]}
print(json.dumps(out))
