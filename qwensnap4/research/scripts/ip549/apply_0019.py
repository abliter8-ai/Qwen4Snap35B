#!/usr/bin/env python3
"""IP-549 step 22 (patch 0019): hot experts in their own IQ type on the NPU.

With IP549_HOT_NATIVE=1 or 2 the engine sends the IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS expert stacks to the
coprocessor in their own type (the Hexagon runtime of step 22 has kernels for them) instead of converting them to Q8_0.
Mode 1 counts every upload at its size in memory (0.26 to 0.38 bytes per weight for the IQ types, 0.5625 for Q4_K).
Mode 2 (served) counts the IQ types at the size of their VTCM tile (0.625 bytes per weight for the IQ2 types, 1.0 for
IQ3_XXS) and the others as patch 0008: the hot set leaves the slower IQ2 pairs on the cores, so that the NPU part of
a dispatch ends before the CPU part (step 22 sweep), and the NPU sessions are about 380 MB smaller than with 0008.
Without the variable the selection and the upload are those of patch 0008.
usage: apply_0019.py <ik_llama.cpp source tree>"""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "src/llama.cpp"
s = p.read_text()

old_want = """            auto hot_want_of = [&](const ggml_tensor * t) {
                if (!hot_auto) return hot_want;
"""
new_want = """            // IP-549 step 22: IQ2 and IQ3_XXS experts in their own type (native NPU kernels), counted at their NPU size
            static const int hot_native = getenv("IP549_HOT_NATIVE") ? atoi(getenv("IP549_HOT_NATIVE")) : 0;
            auto hot_is_native = [](int t) {
                return hot_native > 0 && (t == (int) GGML_TYPE_IQ2_XXS || t == (int) GGML_TYPE_IQ2_XS || t == (int) GGML_TYPE_IQ2_S ||
                                      t == (int) GGML_TYPE_IQ3_XXS);
            };
            auto hot_want_of = [&](const ggml_tensor * t) {
                if (!hot_auto) return hot_want;
                if (hot_is_native((int) t->type)) return (int) t->type;
"""
old_bytes = """            auto hot_bytes = [](int want) { return want == (int) GGML_TYPE_Q4_K ? 0.625 : want == (int) GGML_TYPE_Q4_0 ? 0.5625 : 1.0625; };"""
new_bytes = """            auto hot_bytes = [&](int want) {
                if (hot_native == 1) return (double) ggml_type_size((ggml_type) want) / (double) ggml_blck_size((ggml_type) want);
                if (hot_is_native(want)) return want == (int) GGML_TYPE_IQ3_XXS ? 1.0 : 0.625;
                return want == (int) GGML_TYPE_Q4_K ? 0.625 : want == (int) GGML_TYPE_Q4_0 ? 0.5625 : 1.0625;
            };"""
old_log = """            LLAMA_LOG_INFO("%s: IP-540 hot experts: %d experts in %d layers sent (%.0f MB as %s) from %s\\n", __func__, n_hot, n_layers, used, hot_type.c_str(), hot_file);"""
new_log = """            LLAMA_LOG_INFO("%s: IP-540 hot experts: %d experts in %d layers sent (%.0f MB as %s%s) from %s\\n", __func__, n_hot, n_layers, used, hot_type.c_str(),
                           hot_native == 1 ? ", IQ types native, own size" : hot_native > 0 ? ", IQ types native" : "", hot_file);"""

if "IP549_HOT_NATIVE" in s:
    print("0019 already applied")
    sys.exit(0)
for a, b in ((old_want, new_want), (old_bytes, new_bytes), (old_log, new_log)):
    n = s.count(a)
    assert n == 1, (a[:60], n)
    s = s.replace(a, b)
p.write_text(s)
print("0019 applied")
