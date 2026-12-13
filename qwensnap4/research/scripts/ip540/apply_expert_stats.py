#!/usr/bin/env python3
"""IP-540 step 5: counts how often each routed expert is used, per layer, in ik (on top of apply_npu_client.py).
usage: apply_expert_stats.py <ik_llama.cpp root>
IP540_EXPERT_STATS=<file>: at exit the server writes one line per layer and expert: tensor name, expert, rows.
Only blocks of 32 tokens or more are counted (prompt work), as for the NPU client."""
import sys

root = sys.argv[1].rstrip("/")
p = root + "/ggml/src/ggml.c"
s = open(p).read()
assert "ip540_stats_add" not in s

helper = r'''
// IP-540 step 5: expert use count (see scripts/ip540/apply_expert_stats.py).
#define IP540_STATS_LAYERS 96
#define IP540_STATS_EXPERTS 1024
static struct { char name[GGML_MAX_NAME]; uint64_t rows[IP540_STATS_EXPERTS]; int n; } * ip540_stats = NULL;
static int ip540_stats_n = 0, ip540_stats_state = 0; // 0 not read, 1 on, -1 off
static void ip540_stats_dump(void) {
    const char * path = getenv("IP540_EXPERT_STATS");
    FILE * f = path ? fopen(path, "w") : NULL;
    if (!f) return;
    for (int l = 0; l < ip540_stats_n; l++)
        for (int e = 0; e < ip540_stats[l].n; e++)
            fprintf(f, "%s\t%d\t%llu\n", ip540_stats[l].name, e, (unsigned long long) ip540_stats[l].rows[e]);
    fclose(f);
}
// Called by thread 0 only.
static void ip540_stats_add(const char * name, const int64_t * counts, int n) {
    if (ip540_stats_state == 0) {
        ip540_stats_state = getenv("IP540_EXPERT_STATS") ? 1 : -1;
        if (ip540_stats_state > 0) { ip540_stats = calloc(IP540_STATS_LAYERS, sizeof(*ip540_stats)); atexit(ip540_stats_dump); }
    }
    if (ip540_stats_state < 0 || !ip540_stats || n > IP540_STATS_EXPERTS) return;
    int l = 0;
    while (l < ip540_stats_n && strcmp(ip540_stats[l].name, name) != 0) l++;
    if (l == ip540_stats_n) {
        if (l >= IP540_STATS_LAYERS) return;
        snprintf(ip540_stats[l].name, GGML_MAX_NAME, "%s", name);
        ip540_stats[l].n = n; ip540_stats_n++;
    }
    for (int e = 0; e < n; e++) ip540_stats[l].rows[e] += (uint64_t) counts[e];
}

'''
f0 = s.index("static void ggml_compute_forward_mul_mat_id(\n")
s = s[:f0] + helper + s[f0:]
f0 = s.index("static void ggml_compute_forward_mul_mat_id(\n")
a = "                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};\n                matrix_row_counts[i02] += 1;\n            }\n        }\n    }\n"
i = s.index(a, f0)
assert i - f0 < 8000
s = s[:i + len(a)] + "    if (ith == 0 && ids->ne[1] >= 32) ip540_stats_add(src0->name, matrix_row_counts, n_as);\n" + s[i + len(a):]
open(p, "w").write(s)
print("patched", p)
