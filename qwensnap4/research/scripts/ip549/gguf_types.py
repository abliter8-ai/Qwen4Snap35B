#!/usr/bin/env python3
"""IP-549 step 9: tensor inventory of a GGUF file set without the gguf package (header only; no weight is read).
usage: gguf_types.py <file.gguf> [more split files]      Prints one TSV line per tensor: name, type, dims, weights."""
import struct, sys

TYPES = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0", 9: "q8_1", 10: "q2_K", 11: "q3_K",
         12: "q4_K", 13: "q5_K", 14: "q6_K", 15: "q8_K", 16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs", 19: "iq1_s",
         20: "iq4_nl", 21: "iq3_s", 22: "iq2_s", 23: "iq4_xs", 24: "i8", 25: "i16", 26: "i32", 27: "i64", 28: "f64",
         29: "iq1_m", 30: "bf16"}


def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def rstr(f):
    return f.read(rd(f, "Q")).decode("utf-8", "replace")


def skip(f, t):
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t == 8:
        f.seek(rd(f, "Q"), 1)
    elif t == 9:
        et, n = rd(f, "I"), rd(f, "Q")
        if et == 8:
            for _ in range(n):
                f.seek(rd(f, "Q"), 1)
        else:
            f.seek(size[et] * n, 1)
    else:
        f.seek(size[t], 1)


for path in sys.argv[1:]:
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        rd(f, "I")
        n_t, n_kv = rd(f, "Q"), rd(f, "Q")
        for _ in range(n_kv):
            rstr(f)
            skip(f, rd(f, "I"))
        for _ in range(n_t):
            name = rstr(f)
            dims = [rd(f, "Q") for _ in range(rd(f, "I"))]
            t = rd(f, "I")
            rd(f, "Q")
            n = 1
            for d in dims:
                n *= d
            print(f"{name}\t{TYPES.get(t, t)}\t{'x'.join(map(str, dims))}\t{n}")
