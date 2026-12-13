#!/usr/bin/env python3
"""IP-549 step 17: where in physical memory a process's large mappings are. Run as root.
usage: hugemap.py <pid>
For each mapping of 1 GiB or more: its name, size, and the share of its resident 2 MiB parts in each memory half of a
Snap (low region below 4 GiB, half A 34 to 48 GiB, half B 48 to 64 GiB), from /proc/<pid>/pagemap. For huge-page
mappings also the physical GiB of each 1 GiB part."""
import struct, sys

pid = sys.argv[1]
pm = open(f"/proc/{pid}/pagemap", "rb")
G, M2 = 1 << 30, 2 << 20


def pfn_at(va):
    pm.seek((va // 4096) * 8)
    e = struct.unpack("<Q", pm.read(8))[0]
    return (e & ((1 << 55) - 1)) * 4096 if e >> 63 else None


for line in open(f"/proc/{pid}/maps"):
    f = line.split()
    lo, hi = (int(x, 16) for x in f[0].split("-"))
    name = f[5] if len(f) > 5 else "[anon]"
    if hi - lo < G:
        continue
    n = {"low": 0, "A": 0, "B": 0, "none": 0}
    for va in range(lo, hi, M2):
        pa = pfn_at(va)
        n["none" if pa is None else "low" if pa < 4 * G else "A" if pa < 48 * G else "B"] += 1
    tot = sum(n.values()) - n["none"]
    share = " ".join(f"{k} {100 * v / tot:.1f}%" for k, v in n.items() if k != "none" and tot) if tot else "not resident"
    extra = ""
    if "huge" in name:
        extra = " parts: " + " ".join(f"{pfn_at(va) / G:.2f}" if pfn_at(va) is not None else "-" for va in range(lo, hi, G))
    print(f"{f[0]} {name} {(hi - lo) / G:.2f} GiB, resident {tot * 2 / 1024:.2f} GiB: {share}{extra}")
