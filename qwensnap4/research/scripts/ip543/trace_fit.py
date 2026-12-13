#!/usr/bin/env python3
"""IP-543: reads draft bench sessions (JSON + engine trace) and prints, per session and panel:
  - the cost model of a decode step (least squares on the step time):
        step_ms = base + v1*[a draft was sent] + v2*(more drafts sent) + d*(head decodes) + r*[a draft was rejected] + u*(drafts accepted)
  - acceptance of the first draft and of deeper drafts per head-probability bin
usage: trace_fit.py <run dir> [session ...]"""
import json, sys
from pathlib import Path
import numpy as np

run = Path(sys.argv[1])
names = sys.argv[2:] or sorted(p.stem for p in run.glob("*.json"))
NB = 10


def load(name):
    res = json.loads((run / f"{name}.json").read_text())
    rows = []
    for line in (run / f"{name}.trace").read_text().splitlines():
        head, _, rest = line.partition(" s")
        sent, _, dropped = rest.partition(" d")
        t, td, nd, ns, na = head.split()
        rows.append({"t": int(t), "td": int(td), "nd": int(nd), "ns": int(ns), "na": int(na), "sent": [float(x) for x in sent.split()],
                     "dropped": [float(x) for x in dropped.split()]})
    # the warm-up request comes first; then the bench requests in order
    out, start = {}, None
    ends = [r["trace_end"] for r in res["requests"]]
    prev = None
    for req, end in zip(res["requests"], ends):
        if prev is None:
            # lines of the warm-up are before the first bench request: find them by the time gap
            first = 0
            for i in range(1, end):
                if rows[i]["t"] - rows[i - 1]["t"] > 400_000:
                    first = i
            prev = first
        steps = rows[prev:end]
        for a, b in zip(steps, steps[1:]):
            a["ms"] = (b["t"] - a["t"]) / 1000.0
        out.setdefault(req["panel"], []).extend(s for s in steps[2:-1] if "ms" in s and s["ms"] < 400)
        prev = end
    return res, out


for name in names:
    if not (run / f"{name}.trace").exists():
        continue
    res, panels = load(name)
    print(f"== {name}  {' '.join(res['args'][1:2])} {res.get('env') or ''}")
    for panel, steps in panels.items():
        if len(steps) < 30:
            continue
        X = np.array([[1, 1 if s["ns"] > 0 else 0, max(s["ns"] - 1, 0), s["nd"], 1 if 0 <= s["na"] < s["ns"] else 0, max(s["na"], 0)] for s in steps], float)
        y = np.array([s["ms"] for s in steps])
        keep = [i for i in range(X.shape[1]) if X[:, i].std() > 0 or i == 0]
        coef, *_ = np.linalg.lstsq(X[:, keep], y, rcond=None)
        full = dict(zip(["base", "v1", "v2", "d", "rej", "acc"], [None] * 6))
        for k, c in zip(keep, coef):
            full[list(full)[k]] = round(float(c), 1)
        resid = y - X[:, keep] @ coef
        toks = sum(1 + max(s["na"], 0) for s in steps)
        print(f"  {panel:8s} steps {len(steps):5d}  tok/step {toks / len(steps):.2f}  ms/step {y.mean():.1f}  tok/s {toks / y.sum() * 1000:.1f}  cost {full}  rms {resid.std():.1f}")
        for cls, label in ((0, "first"), (1, "deeper")):
            hit, tot = [0] * NB, [0] * NB
            for s in steps:
                for i, p in enumerate(s["sent"]):
                    if (i > 0) != bool(cls) or i > s["na"] or s["na"] < 0:
                        continue
                    b = min(int(p * NB), NB - 1)
                    tot[b] += 1
                    hit[b] += 1 if i < s["na"] else 0
            cells = " ".join(f"{(hit[b] / tot[b]):.2f}/{tot[b]}" if tot[b] else "-" for b in range(NB))
            n = sum(tot)
            print(f"           {label:6s} acceptance by probability bin 0.0..1.0: {cells}   all {sum(hit) / n if n else 0:.2f}/{n}")
