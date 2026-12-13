#!/usr/bin/env python3
"""IP-549: prefill speed of a Qwen4 lane server on a Snap for one real 13K-token text (the qualification text real-b.txt).
usage: prefill_probe.py <port> [repeats, default 2]     Prints one JSON line per request (server timings). No prompt cache."""
import json, sys, time, urllib.request
from pathlib import Path
port = int(sys.argv[1]); reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
text = (Path.home() / "inference/qwen4-lane/qual/real-b.txt").read_text()
for i in range(reps):
    body = {"model": "x", "max_tokens": 8, "temperature": 0, "reasoning_effort": "off", "cache_prompt": False,
            "messages": [{"role": "user", "content": f"Run {i} at {time.time():.0f}.\n\n{text}\n\nReply with the single word OK."}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r: d = json.load(r)
    t = d["timings"]
    print(json.dumps({"prefill": True, "prompt_n": t["prompt_n"], "prompt_tps": round(t["prompt_per_second"], 1), "prompt_ms": round(t["prompt_ms"])}), flush=True)
