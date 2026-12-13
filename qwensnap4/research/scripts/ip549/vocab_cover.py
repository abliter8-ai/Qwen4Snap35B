#!/usr/bin/env python3
"""IP-549 decode pass: how much of real text a cut draft vocabulary covers.
usage: vocab_cover.py <port> <out counts.tsv> <text file> ...
Tokenizes each file with the test server's /tokenize (the engine's own tokenizer), counts token ids, and prints for each
cut the share of token occurrences it covers: the first K ids, and the first K ids plus every id seen in the files."""
import collections, json, sys, urllib.request
from pathlib import Path

port, out, files = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]


def tok(text):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize", json.dumps({"content": text}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["tokens"]


cnt = collections.Counter()
per = {}
for f in files:
    text = Path(f).read_text(errors="replace")
    ids = []
    for i in range(0, len(text), 20000):
        ids += tok(text[i:i + 20000])
    c = collections.Counter(ids)
    per[Path(f).name] = c
    cnt.update(c)
tot = sum(cnt.values())
print(f"{tot} tokens, {len(cnt)} distinct ids, max id {max(cnt)}")
for k in (8192, 16384, 24576, 32768, 49152, 65536, 98304):
    print(f"ids < {k:6d}: {100 * sum(v for i, v in cnt.items() if i < k) / tot:7.3f} %   "
          + "  ".join(f"{n[:14]} {100 * sum(v for i, v in c.items() if i < k) / sum(c.values()):6.2f}" for n, c in per.items()))
out.write_text("".join(f"{i}\t{v}\n" for i, v in sorted(cnt.items())))
