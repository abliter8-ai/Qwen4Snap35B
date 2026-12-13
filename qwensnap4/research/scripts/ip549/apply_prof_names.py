#!/usr/bin/env python3
"""IP-549 step 13 (test builds only): IP540_PROF rows of nodes without a weight carry the node's graph name.
usage: apply_prof_names.py <source tree>    IP549_PROF_NAMES=1 turns it on; the layer number ("-12") is dropped."""
import sys
from pathlib import Path
p = Path(sys.argv[1]) / "ggml/src/ggml.c"
s = p.read_text()
old = '    snprintf(key, sizeof(key), "%c\\t%s\\t%s\\t%s", cls, ggml_op_desc(node), leaf, lt);\n'
new = ('    char ip549_nm[64];\n'
       '    static int ip549_names = -1;\n'
       '    if (ip549_names < 0) ip549_names = getenv("IP549_PROF_NAMES") != NULL;\n'
       '    if (!*leaf && ip549_names) {\n'
       '        snprintf(ip549_nm, sizeof(ip549_nm), "%s", node->name);\n'
       '        char * d = strrchr(ip549_nm, \'-\');\n'
       '        if (d && d[1] >= \'0\' && d[1] <= \'9\') *d = 0;\n'
       '        leaf = ip549_nm;\n'
       '    }\n' + old)
assert s.count(old) == 1, s.count(old)
p.write_text(s.replace(old, new))
print("profiler: node names for rows without a weight")
