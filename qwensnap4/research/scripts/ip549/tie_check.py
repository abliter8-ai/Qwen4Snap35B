#!/usr/bin/env python3
"""IP-549: the margin between the two most likely tokens where two greedy replies part.
usage: tie_check.py <port> <prompt> <char offset>
Asks the test server for the greedy reply with the top-5 log-probabilities of each token and prints the tokens around
the character offset where another build's reply differs. A near tie (a small gap between rank 1 and rank 2) means
a last-bit change in the logits can choose the other token."""
import json, math, sys, urllib.request

port, prompt, off = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
body = {"model": "x", "max_tokens": 200, "temperature": 0, "reasoning_effort": "off", "cache_prompt": False,
        "logprobs": True, "top_logprobs": 5, "messages": [{"role": "user", "content": prompt}]}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
d = json.load(urllib.request.urlopen(req, timeout=600))
pos = 0
for t in d["choices"][0]["logprobs"]["content"]:
    end = pos + len(t["token"])
    if end >= off - 12 and pos <= off + 4:
        tops = [(x["token"], round(math.exp(x["logprob"]), 4)) for x in t["top_logprobs"][:3]]
        print(f"chars {pos}-{end} {t['token']!r}: {tops}")
    pos = end
