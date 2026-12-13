#!/usr/bin/env python3
"""IP-549 decode pass, step 15: the token ids of the draft head's cut output table (draft-vocab.txt, patch 0015).
usage: draft_vocab.py <model gguf, first part> <counts.tsv from vocab_cover.py> <out> [id cut, default 65536]
The set: every id below the cut (Qwen's ids follow the tokenizer's merge order, so low ids are the common tokens),
every id seen in the local text corpus (vocab_cover.py), and every token made only of ASCII punctuation, spaces and
digits (the structure of JSON and code). The engine adds every control and user-defined token itself.
Measured on the greedy panel (snap3, 11 December): the first 32,768 ids + the corpus gave 35K rows and lost JSON
drafts; + punctuation 37.5K rows; with the cut at 65,536 67.5K rows (113 MB as q6_k_r4) and JSON acceptance as with
the full table. Plain Python (the Snaps have no numpy): reads the GGUF header itself."""
import re, struct, sys

gguf, counts, out = sys.argv[1:4]
cut = int(sys.argv[4]) if len(sys.argv) > 4 else 65536
f = open(gguf, "rb")
rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
SZ = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def s():
    return f.read(rd("Q"))


def val(t):
    if t == 8:
        return s()
    if t == 9:
        et, n = rd("I"), rd("Q")
        return [val(et) for _ in range(n)]
    return rd(SZ[t])


assert f.read(4) == b"GGUF"
rd("I"); rd("Q"); nkv = rd("Q")
toks = None
for _ in range(nkv):
    k = s().decode(); t = rd("I")
    if k == "tokenizer.ggml.tokens":
        toks = [x.decode("utf-8", "replace") for x in val(t)]
        break
    val(t)
norm = lambda t: t.replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")
keep = set(range(min(cut, len(toks))))
keep |= {int(l.split()[0]) for l in open(counts) if l.strip()}
keep |= {i for i, t in enumerate(toks) if all(ord(c) < 128 for c in norm(t)) and re.fullmatch(r"[\s\W\d_]+", norm(t))}
keep = sorted(i for i in keep if i < len(toks))
open(out, "w").write("".join(f"{i}\n" for i in keep))
print(f"{len(keep)} of {len(toks)} ids")
