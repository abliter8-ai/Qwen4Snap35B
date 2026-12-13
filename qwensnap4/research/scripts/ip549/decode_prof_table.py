#!/usr/bin/env python3
"""IP-549 decode pass: summary of an IP540_PROF file for the decode graphs (class D).
usage: decode_prof_table.py <arm.prof.tsv> [top, default 30]
Rows: op, weight (layer number removed), weight type, total ms, calls, us per call, share of D time.
Each node's time includes the thread barrier after it, so small nodes show the cost of the barrier."""
import collections, sys

top = int(sys.argv[2]) if len(sys.argv) > 2 else 30
rows = []
for line in open(sys.argv[1]):
    p = line.rstrip("\n").split("\t")
    if len(p) != 6 or p[0] != "D":
        continue
    rows.append((p[1], p[2], p[3], int(p[4]), int(p[5])))
tot = sum(r[3] for r in rows)
calls = sum(r[4] for r in rows)
heads = sum(r[4] for r in rows if r[0] == "MUL_MAT" and r[1].startswith("output"))
print(f"D time {tot/1e3:.0f} ms, {calls} node calls, {tot/max(calls,1):.1f} us per node; output-head products {heads}")
small = [r for r in rows if r[3] / max(r[4], 1) < 40]
print(f"nodes under 40 us: {sum(r[4] for r in small)} calls, {sum(r[3] for r in small)/1e3:.0f} ms ({100*sum(r[3] for r in small)/tot:.1f} %)")
by_op = collections.Counter()
by_op_n = collections.Counter()
for r in rows:
    by_op[r[0]] += r[3]; by_op_n[r[0]] += r[4]
print("\nby op:")
for op, us in by_op.most_common(15):
    print(f"  {op:28s} {us/1e3:9.0f} ms {by_op_n[op]:8d} calls {us/by_op_n[op]:8.1f} us  {100*us/tot:5.1f} %")
print("\nby op and weight:")
for r in sorted(rows, key=lambda r: -r[3])[:top]:
    print(f"  {r[0]:22s} {r[1][:34]:34s} {r[2]:8s} {r[3]/1e3:8.0f} ms {r[4]:7d} {r[3]/max(r[4],1):8.1f} us {100*r[3]/tot:5.1f} %")
