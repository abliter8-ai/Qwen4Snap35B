#!/usr/bin/env python3
"""IP-543: compares the output distribution of two draft bench sessions on the "exact" panel (three random digits).
Sampled drafts with the accept/resample rule must leave the target's distribution unchanged. Prints, per digit position
and for the whole answer, the two-sample chi-square statistic with its degrees of freedom and p-value.
usage: exact_check.py <run dir> <reference session> <session> [session ...]"""
import json, re, sys
from collections import Counter
from pathlib import Path
from scipy.stats import chi2_contingency

run = Path(sys.argv[1])


def answers(name):
    rs = [r for r in json.loads((run / f"{name}.json").read_text())["requests"] if r["panel"] == "exact"]
    out = []
    for r in rs:
        m = re.fullmatch(r"\s*(\d) (\d) (\d)\s*", r["content"])
        out.append(m.groups() if m else None)
    return out


ref = answers(sys.argv[2])
print(f"{sys.argv[2]}: {len(ref)} samples, {sum(a is None for a in ref)} not in the three-digit form")
for name in sys.argv[3:]:
    cur = answers(name)
    print(f"{name}: {len(cur)} samples, {sum(a is None for a in cur)} not in the three-digit form")
    for label, key in (("digit 1", lambda a: a[0]), ("digit 2", lambda a: a[1]), ("digit 3", lambda a: a[2]), ("answer", lambda a: " ".join(a))):
        ca, cb = Counter(key(a) for a in ref if a), Counter(key(a) for a in cur if a)
        cats = [c for c in sorted(set(ca) | set(cb)) if ca[c] + cb[c] >= 10]
        rest = (sum(v for c, v in ca.items() if c not in cats), sum(v for c, v in cb.items() if c not in cats))
        table = [[ca[c] for c in cats] + [rest[0]], [cb[c] for c in cats] + [rest[1]]]
        if rest == (0, 0):
            table = [row[:-1] for row in table]
        stat, pval, dof, _ = chi2_contingency(table)
        top = ", ".join(f"{c}: {ca[c]}/{cb[c]}" for c in sorted(cats, key=lambda c: -(ca[c] + cb[c]))[:6])
        print(f"  {label:8s} chi2 {stat:6.1f}  dof {dof:2d}  p {pval:.3f}   counts ref/this: {top}")
