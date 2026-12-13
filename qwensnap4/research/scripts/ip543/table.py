#!/usr/bin/env python3
"""IP-543: one markdown table from the result lines of draft bench runs.  usage: table.py <run.out> [...]"""
import json, sys
print("| Session | Greedy | code | JSON | prose | Greedy thinking | Thinking (1.0) | No thinking (0.7) | Accepted thinking |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for path in sys.argv[1:]:
    for line in open(path):
        d = json.loads(line)
        if "session" not in d or not any(k in d for k in ("greedy", "think", "nothink", "gthink")):
            continue
        acc = d.get("think_acc", "")
        if acc and "/" in acc and int(acc.split("/")[1]):
            acc = f"{int(acc.split('/')[0]) / int(acc.split('/')[1]):.0%}"
        print("| " + " | ".join(str(x) for x in [d["session"], d.get("greedy", ""), d.get("code", ""), d.get("json", ""), d.get("prose", ""), d.get("gthink", ""),
                                               d.get("think", ""), d.get("nothink", ""), acc]) + " |")
