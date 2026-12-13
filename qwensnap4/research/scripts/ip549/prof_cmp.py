#!/usr/bin/env python3
"""IP-549: compare two node profiles (IP540_PROF output: phase, op, weight, type, microseconds, calls).
usage: prof_cmp.py <a.tsv> <b.tsv> [phase, default P] [rows, default 30]
Prints the total of each file and the rows (op + weight) with the largest difference in seconds."""
import sys
from collections import defaultdict


def load(path, phase):
    d = defaultdict(lambda: [0.0, 0])
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if len(f) < 6 or f[0] != phase:
            continue
        key = f[1] + (" " + f[2] if f[2] else "")
        d[key][0] += float(f[4]) / 1e6
        d[key][1] += int(f[5])
    return d


a, b = sys.argv[1], sys.argv[2]
phase = sys.argv[3] if len(sys.argv) > 3 else "P"
rows = int(sys.argv[4]) if len(sys.argv) > 4 else 30
A, B = load(a, phase), load(b, phase)
ta, tb = sum(v[0] for v in A.values()), sum(v[0] for v in B.values())
print(f"total {phase}: {ta:.2f} s vs {tb:.2f} s ({tb - ta:+.2f})")
keys = sorted(set(A) | set(B), key=lambda k: -abs(B.get(k, [0, 0])[0] - A.get(k, [0, 0])[0]))
print(f"{'op weight':48s} {'a s':>8s} {'b s':>8s} {'diff':>8s} {'calls a':>8s} {'calls b':>8s}")
for k in keys[:rows]:
    va, vb = A.get(k, [0.0, 0]), B.get(k, [0.0, 0])
    print(f"{k[:48]:48s} {va[0]:8.2f} {vb[0]:8.2f} {vb[0] - va[0]:+8.2f} {va[1]:8d} {vb[1]:8d}")
