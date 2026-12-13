#!/usr/bin/env python3
"""IP-543: output distribution of draft settings on the "exact2" panel (eight random digits, no separators).
Compares each session with a reference (no drafts): the digit at each position, all digits pooled, and adjacent pairs
(a pair statistic sees a dependence between consecutive draws). Two-sample chi-square; cells under 10 counts are merged.
usage: exact2_check.py <run dir> <reference session> <session> [session ...]"""
import json, re, sys
from collections import Counter
from pathlib import Path
from scipy.stats import chi2_contingency

run = Path(sys.argv[1])


def answers(name):
    rs = [r for r in json.loads((run / f"{name}.json").read_text())["requests"] if r["panel"] == "exact2"]
    ok = [r["content"].strip() for r in rs if re.fullmatch(r"\s*\d{8}\s*", r["content"])]
    acc = (sum(r["draft_n_accepted"] or 0 for r in rs), sum(r["draft_n"] or 0 for r in rs))
    return ok, len(rs), acc


def test(ca, cb):
    cats = [c for c in sorted(set(ca) | set(cb)) if ca[c] + cb[c] >= 10]
    rest = (sum(v for c, v in ca.items() if c not in cats), sum(v for c, v in cb.items() if c not in cats))
    table = [[ca[c] for c in cats], [cb[c] for c in cats]]
    if rest[0] + rest[1] >= 10:
        table[0].append(rest[0])
        table[1].append(rest[1])
    stat, pval, dof, _ = chi2_contingency(table)
    return stat, dof, pval


ref, n, _ = answers(sys.argv[2])
print(f"{sys.argv[2]}: {len(ref)} of {n} answers have eight digits; repeated adjacent digit {sum(a[i] == a[i + 1] for a in ref for i in range(7)) / (7 * len(ref)):.3f}")
for name in sys.argv[3:]:
    cur, n, acc = answers(name)
    print(f"{name}: {len(cur)} of {n} answers have eight digits; drafts accepted {acc[0]}/{acc[1]}; repeated adjacent digit "
          f"{sum(a[i] == a[i + 1] for a in cur for i in range(7)) / (7 * len(cur)):.3f}")
    worst = min((test(Counter(a[i] for a in ref), Counter(a[i] for a in cur)) + (i + 1,) for i in range(1, 8)), key=lambda t: t[2])
    print(f"  digit by position (2..8): lowest p {worst[2]:.4f} at position {worst[3]} (chi2 {worst[0]:.1f}, dof {worst[1]}); with 7 tests a p under 0.007 is a finding")
    for label, key in (("all digits pooled (positions 2..8)", lambda a: [a[i] for i in range(1, 8)]),
                       ("adjacent pairs", lambda a: [a[i:i + 2] for i in range(7)])):
        stat, dof, pval = test(Counter(x for a in ref for x in key(a)), Counter(x for a in cur for x in key(a)))
        print(f"  {label}: chi2 {stat:.1f}, dof {dof}, p {pval:.4f}")
