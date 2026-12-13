#!/usr/bin/env python3
"""IP-549 step 19: in the llama.cpp Hexagon backend (cc063c92), choose the W8A8 integer-HMX product per product kind.
usage: apply_hex_w8a8_min.py <llama.cpp tree>

- Dense products take W8A8 only when their input width and output rows are both at least GGML_HEXAGON_W8A8_MIN
  (default 1024); smaller products take the fp16 HMX path. Measured on snap3 (npu_mm_bench, 1,024 tokens): 8192x2048
  products W8A8 1.8-2.3 ms against fp16 3.5 ms; the hyper-connection products (8192 to 256 and 256 to 8192) W8A8 2.10
  and 1.19 ms against fp16 1.23 and 0.85 ms.
- Expert products (MUL_MAT_ID) take W8A8 unless GGML_HEXAGON_W8A8_ID=0.
GGML_HEXAGON_MM_SELECT=2 (upstream) turns W8A8 off for all products."""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "ggml/src/ggml-hexagon/htp-kparams.cpp"
s = p.read_text()
a = "    if (is_tiled && htp_is_hmx_w8a8_weight_type((int) wtype) && allow_w8a8 &&\n        ne00_padded >= (int) min_k && (ne00_padded % min_k) == 0) {\n"
assert s.count(a) == 1
s = s.replace(a,
    "    static const int ip549_w8a8_min = getenv(\"GGML_HEXAGON_W8A8_MIN\") ? atoi(getenv(\"GGML_HEXAGON_W8A8_MIN\")) : 1024;\n"
    "    static const int ip549_w8a8_id  = getenv(\"GGML_HEXAGON_W8A8_ID\")  ? atoi(getenv(\"GGML_HEXAGON_W8A8_ID\"))  : 1;\n"
    "    if (is_tiled && htp_is_hmx_w8a8_weight_type((int) wtype) && allow_w8a8 &&\n"
    "        ne00_padded >= (int) min_k && (ne00_padded % min_k) == 0 &&\n"
    "        (is_matmul_id ? ip549_w8a8_id != 0 : (ne00_padded >= ip549_w8a8_min && ne01_padded >= ip549_w8a8_min))) {\n")
if "#include <cstdlib>" not in s:
    s = "#include <cstdlib>\n" + s
p.write_text(s)
print("w8a8 selection applied")
