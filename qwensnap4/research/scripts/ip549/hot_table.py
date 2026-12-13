#!/usr/bin/env python3
"""IP-549 step 10: the table of routed expert use (hot-usage.tsv) from the lanes' own counts.

A Qwen4 lane counts, for each prompt block, how many tokens each routed expert takes (engine variable
IP540_EXPERT_STATS, a running total in ~/inference/qwen4-lane/stats/expert-use.tsv; lines: tensor, expert, count).
At its start the engine ranks the experts of the table by count per megabyte and puts the top of the list on the NPU.

  hot_table.py collect <out dir> [snap ...]       copies each lane's count file to <out dir>/<snap>.tsv
  hot_table.py build <out.tsv> <counts.tsv> ...   sum of count files; each file can have a weight: file.tsv:2.5
                                                  (file.tsv:-1 takes an earlier reading of the same lane out)
  hot_table.py mix <out.tsv> <counts.tsv> ...     as build, but each file counts the same (its counts are divided by
                                                  its total first): for a corpus of text kinds
  hot_table.py cover <tensors.tsv> <table.tsv> <counts.tsv> [MB, default 900]
                                                  share of the pairs of <counts> that the hot set of <table> takes
  hot_table.py matrix <tensors.tsv> <MB> <a.tsv> <b.tsv> ...
                                                  cover of each file as the table (rows) on each file as the use (columns),
                                                  then for each file the table made from all the other files
tensors.tsv is the output of gguf_types.py for the model files (types and sizes of the expert stacks)."""
import collections, subprocess, sys
from pathlib import Path

MAX_K = 128


def read(path):
    c = collections.OrderedDict()
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) == 3:
            c[(p[0], int(p[1]))] = c.get((p[0], int(p[1])), 0) + int(p[2])
    return c


def tensors(path):
    t = {}
    for line in Path(path).read_text().splitlines():
        n, ty, d, _ = line.split("\t")
        t[n] = (ty, [int(x) for x in d.split("x")])
    return t


def expert_mb(T, down):
    """Megabytes of one expert of a layer on the NPU, as the engine counts them (IP540_HOT_TYPE=auto)."""
    b = lambda ty: 0.625 if ty in ("iq3_s", "q4_K") else 1.0625
    base = down[:down.index("ffn_down_exps")]
    d = T[down][1]
    return d[0] * d[1] * (2 * b(T[base + "ffn_up_exps.weight"][0]) + b(T[down][0])) / 1048576


def hot_set(T, table, mb):
    """The engine's choice: by count per megabyte, at most MAX_K experts of a layer, inside the budget."""
    cost = {n: expert_mb(T, n) for n in {k[0] for k in table}}
    rows = sorted(table.items(), key=lambda kv: -(kv[1] / cost[kv[0][0]]))  # stable, as std::stable_sort on file order
    used, k, pick = 0.0, collections.Counter(), set()
    for (name, e), n in rows:
        if n == 0:
            break
        if k[name] >= MAX_K or used + cost[name] > mb:
            continue
        used += cost[name]; k[name] += 1; pick.add((name, e))
    return pick


def cover(T, table, use, mb):
    pick = hot_set(T, table, mb)
    total = sum(use.values())
    return sum(n for k, n in use.items() if k in pick) / total if total else 0.0


def merge(files):
    out = collections.OrderedDict()
    for f in files:
        f, _, w = str(f).partition(":")
        w = float(w) if w else 1.0
        for k, n in read(f).items():
            out[k] = out.get(k, 0) + n * w
    return out


SKIP = ("blk.40.",)  # the draft layer: its products do not go to the NPU (IP540_NPU_SKIP), so its experts stay out of the table


def write(path, c):
    Path(path).write_text("".join(f"{k[0]}\t{k[1]}\t{max(0, int(round(n)))}\n" for k, n in c.items() if not k[0].startswith(SKIP)))


cmd = sys.argv[1]
if cmd == "collect":
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    for h in sys.argv[3:] or ["snap1", "snap2", "snap3"]:
        r = subprocess.run(["ssh", "-o", "ConnectTimeout=8", h, "cat ~/inference/qwen4-lane/stats/expert-use.tsv"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout:
            (out / f"{h}.tsv").write_text(r.stdout)
            print(h, sum(int(l.split()[2]) for l in r.stdout.splitlines() if len(l.split()) == 3), "pairs")
        else:
            print(h, "no count file")
elif cmd == "build":
    c = merge(sys.argv[3:]); write(sys.argv[2], c)
    print(sys.argv[2], len(c), "lines,", int(sum(c.values())), "pairs")
elif cmd == "mix":
    c = collections.OrderedDict()
    for f in sys.argv[3:]:
        f, _, w = str(f).partition(":")
        w = float(w) if w else 1.0
        t = read(f)
        tot = sum(t.values()) or 1
        for k, n in t.items():
            c[k] = c.get(k, 0) + w * n / tot * 1e7
    write(sys.argv[2], c)
    print(sys.argv[2], len(c), "keys read,", len([k for k in c if not k[0].startswith(SKIP)]), "written")
elif cmd == "cover":
    T = tensors(sys.argv[2]); mb = float(sys.argv[5]) if len(sys.argv) > 5 else 900
    print(f"{100 * cover(T, read(sys.argv[3]), read(sys.argv[4]), mb):.1f} % of the pairs at {mb:.0f} MB")
elif cmd == "matrix":
    T = tensors(sys.argv[2]); mb = float(sys.argv[3]); files = sys.argv[4:]
    C = [read(f) for f in files]; names = [Path(f).stem for f in files]
    w = max(len(n) for n in names) + 2
    print(" " * w + "".join(f"{n[:9]:>10}" for n in names))
    for i, t in enumerate(C):
        print(f"{names[i]:<{w}}" + "".join(f"{100 * cover(T, t, u, mb):>10.1f}" for u in C))
    loo = []
    for j, u in enumerate(C):
        m = collections.OrderedDict()
        for i, t in enumerate(C):
            if i == j:
                continue
            tot = sum(t.values()) or 1
            for k, n in t.items():
                m[k] = m.get(k, 0) + n / tot  # each text counts the same
        loo.append(100 * cover(T, m, u, mb))
    print(f"{'all others':<{w}}" + "".join(f"{v:>10.1f}" for v in loo))
else:
    sys.exit(__doc__)
