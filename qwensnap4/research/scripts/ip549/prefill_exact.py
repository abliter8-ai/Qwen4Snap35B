#!/usr/bin/env python3
"""IP-549 step 8: greedy replies of a Qwen4 lane server for fixed prompts, to compare two engine builds or settings.
usage: prefill_exact.py <port> <out.json>     Each prompt runs twice with no prompt cache (the second run shows if the
server repeats itself), then a follow-up turn that reuses the cached prefix. Compare two files with --diff a.json b.json."""
import json, sys, time, urllib.request
from pathlib import Path
if sys.argv[1] == "--diff":
    a, b = (json.load(open(f)) for f in sys.argv[2:4]); same = 0
    for x, y in zip(a, b):
        eq = x["text"] == y["text"]; same += eq
        n = next((i for i, (c, d) in enumerate(zip(x["text"], y["text"])) if c != d), min(len(x["text"]), len(y["text"])))
        print(f'{x["name"]:22} {"same" if eq else "DIFFERENT at char %d of %d" % (n, len(x["text"]))}  prefill {x["prompt_tps"]} / {y["prompt_tps"]} tok/s  decode {x["tps"]} / {y["tps"]}  drafts {x["draft"]} / {y["draft"]}')
    print(f"{same} of {len(a)} replies are the same"); sys.exit(0 if same == len(a) else 1)
port = int(sys.argv[1]); Q = Path.home() / "inference/qwen4-lane/qual"
def ask(msgs, cache):
    body = {"model": "x", "max_tokens": 200, "temperature": 0, "reasoning_effort": "off", "cache_prompt": cache, "messages": msgs}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r: d = json.load(r)
    t = d["timings"]
    return {"text": d["choices"][0]["message"]["content"], "prompt_n": t["prompt_n"], "prompt_tps": round(t["prompt_per_second"], 1),
            "tps": round(t["predicted_per_second"], 1), "draft": f'{t.get("draft_n_accepted", "?")}/{t.get("draft_n", "?")}'}
docs = [(f.stem, f.read_text()) for f in sorted(Q.glob("real-*.txt"))][:2]
docs += [(n + "-first-third", t[:len(t) // 3]) for n, t in docs[:1]]
prompts = [("short-code", [{"role": "user", "content": "Write a Python function that merges overlapping integer intervals. Then explain its complexity."}]),
           ("short-prose", [{"role": "user", "content": "Explain in plain words why the sea is salty and rivers are not."}])]
for name, text in docs:
    prompts.append((name, [{"role": "user", "content": f"{text}\n\nList the five most important facts of the text above, one line each."}]))
out = []
for name, msgs in prompts:
    for rep in (1, 2):
        r = ask(msgs, False); r["name"] = f"{name}-run{rep}"; out.append(r); print(json.dumps({k: r[k] for k in r if k != "text"}), flush=True)
    r1 = ask(msgs, True)
    r = ask(msgs + [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": "Now give the same answer in two sentences."}], True)
    r["name"] = f"{name}-follow-up"; out.append(r); print(json.dumps({k: r[k] for k in r if k != "text"}), flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
