#!/usr/bin/env python3
"""Adds the IP-540 node profiler to ik_llama.cpp ggml.c (c1ff7dc1). usage: apply_prof.py <ggml.c>"""
import sys
p = sys.argv[1]
s = open(p).read()
assert "IP540_PROF" not in s
head = "static thread_ret_t ggml_graph_compute_thread(void * data) {\n"
assert s.count(head) == 1
helper = r'''// IP-540 sizing: wall time per node class on thread 0. Enabled by env IP540_PROF=<output file>.
#define IP540_MAXK 1024
static struct { char key[128]; int64_t us; int64_t n; } g_ip540[IP540_MAXK];
static int g_ip540_n = 0;
static int g_ip540_on = -1;
static const char * g_ip540_path = NULL;
static int64_t g_ip540_last = 0;
static void ip540_dump(void) {
    if (!g_ip540_path) return;
    FILE * f = fopen(g_ip540_path, "w");
    if (!f) return;
    for (int i = 0; i < g_ip540_n; i++) fprintf(f, "%s\t%lld\t%lld\n", g_ip540[i].key, (long long)g_ip540[i].us, (long long)g_ip540[i].n);
    fclose(f);
}
static void ip540_add(const struct ggml_tensor * node, char cls, int64_t us) {
    char key[128];
    const char * leaf = ""; const char * lt = "";
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const struct ggml_tensor * s = node->src[i];
        if (!s) continue;
        if (!strncmp(s->name, "blk.", 4) || !strncmp(s->name, "output", 6) || !strncmp(s->name, "token_embd", 10)) {
            leaf = s->name; lt = ggml_type_name(s->type);
            if (!strncmp(leaf, "blk.", 4)) { leaf += 4; while (*leaf >= '0' && *leaf <= '9') leaf++; if (*leaf == '.') leaf++; }
            break;
        }
    }
    snprintf(key, sizeof(key), "%c\t%s\t%s\t%s", cls, ggml_op_desc(node), leaf, lt);
    for (int i = 0; i < g_ip540_n; i++) if (!strcmp(g_ip540[i].key, key)) { g_ip540[i].us += us; g_ip540[i].n++; return; }
    if (g_ip540_n < IP540_MAXK) { strcpy(g_ip540[g_ip540_n].key, key); g_ip540[g_ip540_n].us = us; g_ip540[g_ip540_n].n = 1; g_ip540_n++; }
}

'''
s = s.replace(head, helper + head)
a = "    for (int node_n = 0; node_n < cgraph->n_nodes; node_n++) {\n        struct ggml_tensor * node = cgraph->nodes[node_n];\n\n        if (ggml_is_noop(node)) continue;\n\n#if IK_PRINT_TIMING\n        int64_t tim1 = ggml_time_us();\n#endif\n        node_n = ggml_compute_forward(&params, node, cgraph, node_n);\n"
assert s.count(a) == 1
pre = r'''    char ip540_cls = 'D';
    if (state->ith == 0) {
        if (g_ip540_on < 0) { g_ip540_path = getenv("IP540_PROF"); g_ip540_on = g_ip540_path != NULL; if (g_ip540_on) atexit(ip540_dump); }
        if (g_ip540_on > 0) {
            for (int i = 0; i < cgraph->n_nodes; i++) {
                const struct ggml_tensor * t = cgraph->nodes[i];
                if (t->op == GGML_OP_MUL_MAT && t->src[0] && !strncmp(t->src[0]->name, "blk.", 4) && t->ne[1] >= 32) { ip540_cls = 'P'; break; }
            }
        }
    }
'''
a2 = a.replace("        if (ggml_is_noop(node)) continue;\n\n", "        if (ggml_is_noop(node)) continue;\n        const int64_t ip540_t1 = (state->ith == 0 && g_ip540_on > 0) ? ggml_time_us() : 0;\n\n")
s = s.replace(a, pre + a2)
b = "        ggml_barrier(state->shared);\n\n        if (state->shared->ec != GGML_STATUS_SUCCESS) {\n            break;\n        }\n    }\n#if IK_PRINT_TIMING\n    int64_t t_end = ggml_time_us();"
assert s.count(b) == 1
s = s.replace(b, b.replace("        ggml_barrier(state->shared);\n", "        ggml_barrier(state->shared);\n        if (ip540_t1) ip540_add(node, ip540_cls, ggml_time_us() - ip540_t1);\n").replace("    }\n#if IK_PRINT_TIMING\n    int64_t t_end", "    }\n    if (state->ith == 0 && g_ip540_on > 0 && ggml_time_us() - g_ip540_last > 5000000) { g_ip540_last = ggml_time_us(); ip540_dump(); }\n#if IK_PRINT_TIMING\n    int64_t t_end"))
open(p, "w").write(s)
print("patched", p)
