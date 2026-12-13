#!/usr/bin/env python3
"""usage: prof_table.py <profile.tsv> [P|D]   Groups the IP-540 node profile into dense, expert and other work."""
import collections
import sys

STATE = ("FLASH_ATTN_EXT", "INDEXER_TOPK", "DELTA_NET", "SSM_CONV", "MASK_TO_IDX", "MASK_TOPK")
rows = []
for line in open(sys.argv[1]):
    cls, op, leaf, typ, us, n = line.rstrip("\n").split("\t")
    rows.append((cls, op, leaf, typ, int(us), int(n)))
want = sys.argv[2] if len(sys.argv) > 2 else "P"
rows = [r for r in rows if r[0] == want]
total = sum(r[4] for r in rows)
print(f"class {want}: {total / 1e6:.2f} s in graph nodes")
groups = collections.Counter()
for cls, op, leaf, typ, us, n in rows:
    if "_exps" in leaf:
        g = "routed experts"
    elif leaf == "output.weight":
        g = "output head"
    elif op in ("MUL_MAT", "FUSED_UP_GATE") and leaf:
        g = "dense products (weight x input)"
    elif op in STATE:
        g = "attention and state ops"
    else:
        g = "other ops"
    groups[g] += us
for g, us in groups.most_common():
    print(f"  {us / 1e6:9.2f} s  {100 * us / total:5.1f} %  {g}")
print()
for cls, op, leaf, typ, us, n in sorted(rows, key=lambda r: -r[4])[:40]:
    print(f"  {us / 1e6:9.2f} s  {100 * us / total:5.1f} %  n={n:7d}  {us / n:9.0f} us  {op:24s} {leaf:32s} {typ}")
