#!/usr/bin/env python3
"""IP-549 step 10: routed expert use counts of each text of a corpus, on a Qwen4 test server on a Snap.
The server must run with IP540_EXPERT_STATS=<stats file> and IP540_EXPERT_STATS_SEC=2 (the engine then writes the running
total at the first prompt block that comes 2 s or more after the last write).
usage: usage_corpus.py <port> <stats file> <corpus dir> <out dir>
For each <corpus dir>/*.txt: one request with the text as the prompt (no prompt cache, 8 reply tokens), then a short
prompt that makes the engine write the file. Output: <out dir>/<text>.tsv (tensor, expert, count of this text; the
short prompt adds about 0.5 %) and <out dir>/prefill.jsonl (prefill speed of each text)."""
import json, sys, time, urllib.request
from pathlib import Path

port, stats, corpus, out = int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
FLUSH = "List the days of the week, the months of the year and the four seasons in order, one item on each line. " * 3


def ask(content):
    body = {"model": "x", "max_tokens": 8, "temperature": 0, "reasoning_effort": "off", "cache_prompt": False,
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["timings"]


def snap():
    c = {}
    if stats.exists():
        for line in stats.read_text().splitlines():
            p = line.split()
            if len(p) == 3:
                c[(p[0], int(p[1]))] = int(p[2])
    return c


def flush():
    time.sleep(3)
    ask(f"{time.time():.0f} {FLUSH}")
    time.sleep(0.5)
    return snap()


prev = flush()
for f in sorted(corpus.glob("*.txt")):
    t = ask(f"Run at {time.time():.0f}.\n\n{f.read_text()}\n\nReply with the single word OK.")
    cur = flush()
    keys = list(cur)
    delta = {k: cur[k] - prev.get(k, 0) for k in keys}
    (out / f"{f.stem}.tsv").write_text("".join(f"{k[0]}\t{k[1]}\t{n}\n" for k, n in delta.items()))
    row = {"text": f.stem, "prompt_n": t["prompt_n"], "prompt_tps": round(t["prompt_per_second"], 1), "pairs": sum(delta.values())}
    print(json.dumps(row), flush=True)
    with open(out / "prefill.jsonl", "a") as o:
        o.write(json.dumps(row) + "\n")
    prev = cur
