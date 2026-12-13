#!/usr/bin/env python3
"""IP-549 decode pass: greedy decode panel against a test server on a Snap (port 18091 by default).
usage: decode_prof.py <port> [max_tokens, default 256] [rounds, default 1]
The six greedy fixture prompts of IP-542 (code, JSON, prose; two each), thinking off, temperature 0, no prompt cache.
Prints one JSON line per request (server timings, draft counts) and a median line."""
import json, statistics, sys, time, urllib.request
from pathlib import Path

port = int(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 256; rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 1
L = Path.home() / "inference/qwen4-lane"
fx = json.loads(next(f for f in (L / "bench/scripts/ip538/snap/cpu_panel_fixture.json", L / "qual/cpu_panel_fixture.json") if f.exists()).read_text())
prompts = [x for d in ("code", "json", "prose") for x in [y for y in fx["samples"] if y["domain"] == d][:2]]
tps = []
for r in range(rounds):
    for p in prompts:
        msgs = p["messages"] if "messages" in p else [{"role": "user", "content": p["prompt"]}]
        body = {"model": "x", "max_tokens": n, "temperature": 0, "reasoning_effort": "off", "cache_prompt": False, "messages": msgs}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as resp:
            d = json.load(resp)
        t = d["timings"]
        tps.append(t["predicted_per_second"])
        print(json.dumps({"domain": p["domain"], "n": t["predicted_n"], "tps": round(t["predicted_per_second"], 2),
                          "ms_tok": round(t["predicted_per_token_ms"], 2), "draft_n": t.get("draft_n"),
                          "draft_acc": t.get("draft_n_accepted")}), flush=True)
print(json.dumps({"median_tps": round(statistics.median(tps), 2), "requests": len(tps)}), flush=True)
