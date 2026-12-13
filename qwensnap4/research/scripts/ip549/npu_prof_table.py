#!/usr/bin/env python3
"""IP-549 step 9: where the time of an NPU dispatch goes. Reads a coprocessor log made with GGML_HEXAGON_PROFILE=1
(the backend then prints the DSP's own time for each operation and each batch) and NPUD_VERBOSE=1 (the coprocessor
prints the host's time for each dispatch).   usage: npu_prof_table.py <npud.log> [first line to read, default 1]
Output: operations by kind (count, mean and total DSP time), batches (count, mean DSP time), dispatches on the host."""
import collections, re, sys

ops = collections.defaultdict(lambda: [0, 0]); batch = [0, 0]; host = collections.defaultdict(lambda: [0, 0.0])
first = int(sys.argv[2]) if len(sys.argv) > 2 else 1
for i, line in enumerate(open(sys.argv[1], errors="replace"), 1):
    if i < first:
        continue
    m = re.search(r"profile-op (.*)\|usec (\d+) cycles", line)
    if m:
        f = m.group(1).split("|")
        if f[0] == "OPBATCH":
            batch[0] += 1; batch[1] += int(m.group(2))
        else:
            key = f[0] + " " + (f[2] if len(f) > 2 else "")
            ops[key][0] += 1; ops[key][1] += int(m.group(2))
        continue
    m = re.search(r"npud: run n (\d+) cols (\d+) products (\d+) .*compute ([0-9.]+) ", line)
    if m:
        host["dense, %s products" % m.group(3)][0] += 1; host["dense, %s products" % m.group(3)][1] += float(m.group(4))
print("DSP time by operation:")
for k, (n, us) in sorted(ops.items(), key=lambda kv: -kv[1][1])[:25]:
    print(f"  {k[:70]:70} {n:7d} calls  {us / n / 1000:7.3f} ms each  {us / 1e6:7.2f} s")
if batch[0]:
    print(f"batches: {batch[0]}, mean DSP time {batch[1] / batch[0] / 1000:.3f} ms, total {batch[1] / 1e6:.2f} s")
for k, (n, ms) in sorted(host.items()):
    print(f"host, {k}: {n} dispatches, mean {ms / n:.3f} ms, total {ms / 1000:.2f} s")
