#!/usr/bin/env python3
"""IP-549 step 22 sizing: how many expert pairs the NPU covers under the served hot-copy sizes
against native NPU copies, and the CPU expert time that follows (per-pair costs from the step 21 profile)."""
import sys, os, glob, collections, struct

GT = {0: "f32", 1: "f16", 2: "q4_0", 8: "q8_0", 12: "q4_k", 13: "q5_k", 14: "q6_k", 16: "iq2_xxs", 17: "iq2_xs",
      18: "iq3_xxs", 20: "iq4_nl", 21: "iq3_s", 22: "iq2_s", 23: "iq4_xs", 29: "iq1_m", 30: "bf16"}

def gguf_tensor_types(path):
    with open(path, "rb") as fh:
        def rd(fmt):
            return struct.unpack("<" + fmt, fh.read(struct.calcsize("<" + fmt)))[0]
        def rs():
            return fh.read(rd("Q")).decode("utf-8", "replace")
        SZ = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        def rv(t):
            if t == 8:
                return rs()
            if t == 9:
                et, n = rd("I"), rd("Q")
                for _ in range(n):
                    rv(et)
                return None
            return rd(SZ[t])
        assert fh.read(4) == b"GGUF"
        rd("I"); nt, nkv = rd("Q"), rd("Q")
        for _ in range(nkv):
            rs(); rv(rd("I"))
        out = {}
        for _ in range(nt):
            name = rs(); nd = rd("I")
            for _ in range(nd):
                rd("Q")
            t = rd("I"); rd("Q")
            out[name] = GT.get(t, str(t))
        return out

LANE = os.path.expanduser("~/inference/qwen4-lane")
prof_path, sel_path, eval_path = sys.argv[1], sys.argv[2], sys.argv[3]
BUDGET = float(os.environ.get("HOT_MB", "3420"))
SPLIT, MAXK, NL, NE = 20, 256, 40, 256
PARAMS = 2048 * 512  # one expert matrix

types = {}
for f in sorted(glob.glob(LANE + "/model/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-*.gguf")):
    for n, t in gguf_tensor_types(f).items():
        if "_exps.weight" in n:
            types[n] = t

def ty(l, k):
    return types[f"blk.{l}.ffn_{k}_exps.weight"]

def load(p):
    u = collections.defaultdict(lambda: [0] * NE)
    for line in open(p):
        n, e, c = line.split()
        if n.startswith("blk.") and int(n.split(".")[1]) < NL:
            u[int(n.split(".")[1])][int(e)] = int(c)
    return u

sel, ev = load(sel_path), load(eval_path)

NATIVE = {"iq2_xxs": 2.0625, "iq2_xs": 2.3125, "iq2_s": 2.5625, "iq3_xxs": 3.0625, "iq3_s": 3.4375,
          "iq1_m": 1.75, "q4_k": 4.5, "iq4_xs": 4.25, "q5_k": 5.5, "q6_k": 6.5625, "q8_0": 8.5}

REAL = {"q4_k": 0.625, "q8_0": 1.125, "q6_k": 0.875, "iq2_xxs": 0.625, "iq2_xs": 0.625, "iq2_s": 0.625, "iq3_xxs": 1.0}
TIGHT = {"iq2_xxs": 0.375, "iq2_xs": 0.375, "iq2_s": 0.375, "iq3_xxs": 0.5}
def served(t):  # NPU bytes per param of the served upload ("auto"): padded tiles of Q4_K and Q8_0
    return REAL["q4_k"] if t in ("iq3_s", "q4_k") else REAL["q8_0"]

def scen(native_set, over=None):
    def b(t):
        if over and t in over:
            return over[t]
        return REAL[t] if t in native_set else served(t)
    return b

def pick(bpp):
    mb = {l: PARAMS * (2 * bpp(ty(l, "up")) + bpp(ty(l, "down"))) / 1048576 for l in range(NL)}
    rows = [(sel[l][e] / mb[l], l, e) for l in range(NL) for e in range(NE) if sel[l][e] > 0]
    rows.sort(key=lambda r: -r[0])
    used = [0.0, 0.0]; per = BUDGET / 2
    hot = collections.defaultdict(set)
    for _, l, e in rows:
        s = 0 if l < SPLIT else 1
        if len(hot[l]) >= MAXK or used[s] + mb[l] > per:
            continue
        hot[l].add(e); used[s] += mb[l]
    cov = {}
    for l in range(NL):
        tot = sum(ev[l]) or 1
        cov[l] = sum(ev[l][e] for e in hot[l]) / tot
    return cov, sum(len(v) for v in hot.values()), used

# per-call CPU cost of the expert nodes by type, step 21 profile (2 requests, 26 halves per layer)
calls = collections.defaultdict(lambda: [0.0, 0])
for line in open(prof_path):
    f = line.rstrip("\n").split("\t")
    if f[0] != "P" or f[1] not in ("MOE_FUSED_UP_GATE", "MUL_MAT_ID") or not f[2].startswith("ffn_"):
        continue
    k = ("up" if f[1] == "MOE_FUSED_UP_GATE" else "down", f[3].replace("_r4", "").replace("_r8", ""))
    calls[k][0] += float(f[4]) / 1e6; calls[k][1] += int(f[5])

HALVES = 26; PAIRS = 1024 * 8
cov0, n0, used0 = pick(scen(set()))
# per-pair CPU seconds by (kind, type), from the served coverage
work = collections.defaultdict(float)
for l in range(NL):
    for k in ("up", "down"):
        work[(k, ty(l, k))] += (1 - cov0[l]) * HALVES * PAIRS
ppc = {k: calls[k][0] / work[k] for k in calls if work.get(k)}

def cpu_s(cov):
    return sum(ppc.get((k, ty(l, k)), 0) * (1 - cov[l]) * HALVES * PAIRS for l in range(NL) for k in ("up", "down"))

base = cpu_s(cov0)
print(f"layer types (up/down): " + " ".join(f"{l}:{ty(l,'up')}/{ty(l,'down')}" for l in range(NL)))
print(f"per-pair CPU us: " + ", ".join(f"{k[0]}-{k[1]} {v*1e6:.2f}" for k, v in sorted(ppc.items())))
print(f"profile expert CPU time (2 requests): {sum(c[0] for c in calls.values()):.1f} s; model of it {base:.1f} s")
SC = [("served", set()),
      ("iq2_xxs native (runtime has it)", {"iq2_xxs"}),
      ("+ iq2_xs, iq2_s, iq3_xxs (fork kernels)", {"iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs"}),
      ("same, tight tiles (no scratch in DDR)", set(), dict(TIGHT)),
]
for sc in SC:
    name, ns, over = sc[0], sc[1], (sc[2] if len(sc) > 2 else None)
    cov, n, used = pick(scen(ns, over))
    allp = sum(cov[l] for l in range(NL)) / NL
    c = cpu_s(cov)
    print(f"{name:32s} experts {n:5d}  MB {used[0]:.0f}+{used[1]:.0f}  pairs on NPU {allp*100:5.1f} %  "
          f"CPU expert s {c:6.1f} ({c-base:+.1f})  min/max layer cov {min(cov.values())*100:.0f}/{max(cov.values())*100:.0f} %")
