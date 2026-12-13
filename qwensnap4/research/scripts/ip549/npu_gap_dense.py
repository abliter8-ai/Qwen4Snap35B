#!/usr/bin/env python3
"""IP-549 step 12: the round trip of each dense NPU dispatch. Reads a coprocessor log made with GGML_HEXAGON_PROFILE=1 and
NPUD_VERBOSE=1 and pairs the host time of each compute call (the "npud: run" line) with the DSP's own time for the batch
(the OPBATCH line before it). Prints the distribution of the gap and where the large gaps are.
usage: npu_gap_dense.py <npud.log> <first line> <last line>"""
import re, sys, collections
rows = []; batch = None; first = int(sys.argv[2]); last = int(sys.argv[3]); seq = 0
for i, line in enumerate(open(sys.argv[1], errors="replace"), 1):
    if i < first or i > last: continue
    m = re.search(r"profile-op OPBATCH\|.*usec (\d+) cycles", line)
    if m: batch = int(m.group(1)) / 1000.0; continue
    m = re.search(r"npud: run n (\d+) cols (\d+) products (\d+) first (\S+): set [0-9.]+ compute ([0-9.]+) ", line)
    if m and batch is not None:
        seq += 1
        rows.append((seq, m.group(4), int(m.group(1)), float(m.group(5)) - batch, float(m.group(5)))); batch = None
g = sorted(r[3] for r in rows); n = len(g)
print(f"{n} dispatches; gap ms: median {g[n // 2]:.3f}, p75 {g[3 * n // 4]:.3f}, p90 {g[9 * n // 10]:.3f}, p95 {g[95 * n // 100]:.3f}, p99 {g[99 * n // 100]:.3f}, max {g[-1]:.1f}; mean {sum(g) / n:.3f}")
for lim in (0.3, 1, 3, 10):
    big = [x for x in g if x > lim]
    print(f"  gaps over {lim} ms: {len(big)} dispatches, {sum(big) / 1000:.2f} s of {sum(g) / 1000:.2f} s")
print("the 30 largest gaps: sequence number, weight, tokens, gap ms")
for r in sorted(rows, key=lambda r: -r[3])[:30]: print(f"  {r[0]:5d} {r[1]:34} {r[2]:5d} {r[3]:8.2f}")
by = collections.defaultdict(lambda: [0, 0.0])
for r in rows:
    if r[3] > 1:
        k = re.sub(r"blk\.\d+\.", "", r[1]); by[k][0] += 1; by[k][1] += r[3]
print("gaps over 1 ms by weight kind:", {k: (v[0], round(v[1] / 1000, 2)) for k, v in by.items()})
lay = collections.Counter(int(re.search(r"blk\.(\d+)\.", r[1]).group(1)) for r in rows if r[3] > 1 and "blk." in r[1])
print("gaps over 1 ms by layer:", sorted(lay.items()))
blk = collections.Counter((r[0] - 1) // 321 for r in rows if r[3] > 1)
print("gaps over 1 ms by prompt block (321 dispatches each):", sorted(blk.items()))
