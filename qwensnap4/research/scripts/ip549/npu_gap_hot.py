#!/usr/bin/env python3
"""IP-549 step 12: the DSP's own time for each hot expert dispatch (MUL_MAT_ID) in a coprocessor log made with
GGML_HEXAGON_PROFILE=1. The host's mean time is in the line "closing: N id runs" of the same log.
usage: npu_gap_hot.py <npud.log> <first line> <last line>"""
import re, sys
# hot expert dispatches (MUL_MAT_ID): the DSP's own time for each batch (the OPBATCH line comes before the lines of its
# operations); the host mean is in the "closing: N id runs" line
first, last = int(sys.argv[2]), int(sys.argv[3]); b = None; hot = []
for i, line in enumerate(open(sys.argv[1], errors="replace"), 1):
    if i < first or i > last: continue
    m = re.search(r"profile-op (\w+)[ |].*\|usec (\d+) cycles", line)
    if not m: continue
    if m.group(1) == "OPBATCH": b = int(m.group(2)) / 1000.0
    elif m.group(1) == "MUL_MAT_ID" and b is not None:
        e = re.search(r"\|(\d+):(\d+):(\d+):1 x \d+:1:(\d+):1 x", line)
        hot.append((b, int(m.group(2)) / 1000.0, int(e.group(2)), int(e.group(3)), int(e.group(4)))); b = None
n = len(hot); g = sorted(h[0] for h in hot)
print(f"{n} hot batches; DSP batch ms: mean {sum(g) / n:.3f}, median {g[n // 2]:.3f}, p90 {g[9 * n // 10]:.3f}, max {g[-1]:.1f}; operation mean {sum(h[1] for h in hot) / n:.3f}")
for rows_, label in ((1024, "up+gate"), (2048, "down")):
    v = [h for h in hot if h[2] == rows_]
    if v: print(f"  {label}: {len(v)} batches, DSP mean {sum(h[0] for h in v) / len(v):.3f} ms, experts in the stack {sum(h[3] for h in v) / len(v):.1f}, pairs {sum(h[4] for h in v) / len(v):.0f}")
