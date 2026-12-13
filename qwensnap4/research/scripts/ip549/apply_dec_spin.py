#!/usr/bin/env python3
"""IP-549 step 16 (test builds only): IP549_DEC_SPIN=1 makes graphs of 32 tokens or fewer (decode) wait at the engine's
own spin barrier instead of the OpenMP barrier (prompt blocks use the spin barrier already).
usage: apply_dec_spin.py <source tree>"""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "ggml/src/ggml.c"
s = p.read_text()
a = "    if (shared && shared->n_batch > 32) {\n        ggml_barrier_impl(shared);\n        return;\n    }\n    #pragma omp barrier\n"
assert s.count(a) == 1
s = s.replace(a, "    static int ip549_dec_spin = -1;\n"
                 "    if (ip549_dec_spin < 0) { const char * e = getenv(\"IP549_DEC_SPIN\"); ip549_dec_spin = e && *e == '1'; }\n"
                 "    if (shared && (shared->n_batch > 32 || ip549_dec_spin)) {\n        ggml_barrier_impl(shared);\n        return;\n    }\n"
                 "    #pragma omp barrier\n")
p.write_text(s)
print("dec spin applied")
