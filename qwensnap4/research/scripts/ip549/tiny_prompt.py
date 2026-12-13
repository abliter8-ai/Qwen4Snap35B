#!/usr/bin/env python3
"""IP-549 step 8: greedy completions of prompts that are too short for a prompt block (under 8 tokens), with drafts on.
The new prompt-block paths (NPU products, NEON sigmoid sum, top-k selection) do not run for them, so two builds must give
the same bytes. usage: tiny_prompt.py <port> <out.json>   |   tiny_prompt.py --diff a.json b.json"""
import json, sys, urllib.request
if sys.argv[1] == "--diff":
    a, b = (json.load(open(f)) for f in sys.argv[2:4])
    same = sum(x["content"] == y["content"] for x, y in zip(a, b))
    print(f"{same} of {len(a)} tiny-prompt replies are the same bytes")
    sys.exit(0 if same == len(a) else 1)
out = []
for prompt in ("The", "def main", "Once upon a", "{\"name\":"):
    body = {"prompt": prompt, "n_predict": 160, "temperature": 0, "cache_prompt": False}
    req = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r: d = json.load(r)
    out.append({"prompt": prompt, "content": d["content"], "prompt_n": d["timings"]["prompt_n"], "predicted_n": d["timings"]["predicted_n"], "tps": round(d["timings"]["predicted_per_second"], 1)})
    print(json.dumps({k: v for k, v in out[-1].items() if k != "content"}), flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
