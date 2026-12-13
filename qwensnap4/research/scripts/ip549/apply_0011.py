#!/usr/bin/env python3
"""IP-549 step 12: no copy between the graph and the NPU data buffer when the graph allows it (patch 0011), on top of
0004 to 0010.   usage: apply_0011.py <source tree>

A dense product on the NPU copied its input into the NPU data buffer and its outputs back into the graph's memory:
about 230 MB for each layer of a 1,024-token block, 3 to 4 s of a 13K prefill. The input is computed by the node directly
before the product, and most outputs are read only by the nodes directly after it. So for a planned graph the engine
now makes those tensors live in the NPU data buffer:

- The data buffer of a coprocessor has four regions: three for groups of products, used in turn (group k, k+1, k+2,
  k, ...), and one for hot expert dispatches. IP549_ZC_MB is the size of a group region (default 57) and
  IP549_ZC_REGIONS their number (3; with 2 a region has 64 MB).
- The input of a group goes to the buffer (no copy in) when it is a whole tensor computed in this graph after the
  previous group of the same coprocessor, and every node that reads it runs before the group two places later of
  that coprocessor (the group three places later uses the region again, and its input is written after that one).
- An output goes to the buffer (no copy out) under the same rule for its readers, and at least one node reads it.
- A tensor that goes to the buffer gets its data pointer, and the pointers of its views, changed for the time of this
  graph computation; ip540_free_plan puts them back. A tensor that does not meet the rule is copied as before.
- A tensor does not go to the buffer when the allocator has put another node's result on its memory, or its own
  result on the memory of one of its sources: such an operation can depend on working in place (the expert router's
  scores gave wrong routes without this rule).
- A tensor does not go to the buffer when it, or a view of it, has the input or output flag: the caller reads it after
  the computation, when the pointers are back (the wide stream for the draft layer is such a view; without this rule
  the draft layer got stale rows and fewer drafts were accepted).
- If a group does not fit a region, the plan keeps the old layout and copies everything.
- The hot expert region is what the three group regions leave: with a 240 MB buffer 69 MB, and the 13 largest dispatches
  of an 18K text did not fit and ran on the CPU. serve.sh asks for 256 MB (IP540_NPU_IO_MB); the engine prints how many
  dispatches did not fit.
IP549_ZC=0 turns it off (1: inputs only, 2: outputs only; IP549_ZC_SKIP=name,name keeps the copies of products by weight
name: for tests). IP549_PLAN_DUMP=1 prints the megabytes of each block that are not copied."""
import sys
from pathlib import Path

root = Path(sys.argv[1])
p = root / "ggml/src/ggml.c"
s = p.read_text()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:90], s.count(old))
    s = s.replace(old, new)


rep("    int i0;                             // node index of the first product\n};\n",
    "    int i0;                             // node index of the first product\n"
    "    // IP-549 step 12: tensors of the group that live in the NPU data buffer for this graph (no copy)\n"
    "    int zc_x;\n"
    "    int8_t zc_y[IP540_MAX_GROUP];\n"
    "};\n")
rep('''struct ip540_plan {
    int mt;           // IP-549 step 9: all threads take part in a planned node (copies, and the cores' tokens)
''', '''struct ip549_patch { struct ggml_tensor * t; void * old; };
struct ip540_plan {
    int mt;           // IP-549 step 9: all threads take part in a planned node (copies, and the cores' tokens)
    struct ip549_patch * patches;   // IP-549 step 12: data pointers changed for this graph computation
    int n_patches;
''')
rep('''static void ip540_free_plan(struct ip540_plan * plan) {
    if (!plan) return;
''', '''static void ip540_free_plan(struct ip540_plan * plan) {
    if (!plan) return;
    for (int i = plan->n_patches - 1; i >= 0; i--) plan->patches[i].t->data = plan->patches[i].old;
    free(plan->patches);
''')

rep("static uint64_t g_split_runs = 0, g_split_tok_cpu = 0, g_split_tok_npu = 0;\n",
    "static uint64_t g_split_runs = 0, g_split_tok_cpu = 0, g_split_tok_npu = 0;\n"
    "// IP-549 step 12: tensors of a planned graph in the NPU data buffer\n"
    "static int      g_zc = -1;                         // IP549_ZC\n"
    "static size_t   g_zc_region = (size_t) 57 << 20;   // IP549_ZC_MB: one region for a group of products\n"
    "static int      g_zc_regions = 3;                  // IP549_ZC_REGIONS: regions that the groups of a coprocessor use in turn\n"
    "static uint64_t g_zc_plans = 0, g_zc_bytes = 0, g_zc_copy_bytes = 0;\n")

# the plan
rep('''    if (plan && g_split_mt > 0) {
        plan->mt = 1;
        if (g_split_pct > 0 || g_split_by) {
''', '''    if (plan && g_split_mt > 0) {
        plan->mt = 1;
        if (g_zc < 0) {
            const char * e = getenv("IP549_ZC");
            g_zc = e ? atoi(e) : 3;
            if (g_zc < 0 || g_zc > 3) g_zc = 3;
            e = getenv("IP549_ZC_REGIONS");
            if (e && atoi(e) >= 2 && atoi(e) <= 3) g_zc_regions = atoi(e);
            if (g_zc_regions == 2) g_zc_region = (size_t) 64 << 20;
            e = getenv("IP549_ZC_MB");
            if (e && atoi(e) > 0) g_zc_region = (size_t) atoi(e) << 20;
        }
        if (g_zc > 0 && !(g_split_pct > 0 || g_split_by)) ip549_zc_plan(plan, cgraph);
        if (g_split_pct > 0 || g_split_by) {
''')
rep("static struct ip540_plan * ip540_make_plan(const struct ggml_cgraph * cgraph, size_t work_size) {\n", r'''// ---------------- IP-549 step 12: tensors of a planned graph in the NPU data buffer ----------------
struct ip549_cand { struct ggml_tensor * t; int def, last, inplace; };
static struct ggml_tensor * ip549_root(struct ggml_tensor * t) { while (t->view_src) t = t->view_src; return t; }
static int ip549_cand_find(const struct ip549_cand * c, int cap, const struct ggml_tensor * t) {
    unsigned h = (unsigned) ((((uintptr_t) t >> 4) * 0x9E3779B97F4A7C15ull) >> 40) % (unsigned) cap;
    for (int i = 0; i < cap; i++) {
        const unsigned k = (h + (unsigned) i) % (unsigned) cap;
        if (c[k].t == t) return (int) k;
        if (c[k].t == NULL) return -1;
    }
    return -1;
}
static int ip549_cand_add(struct ip549_cand * c, int cap, struct ggml_tensor * t, int def) {
    unsigned h = (unsigned) ((((uintptr_t) t >> 4) * 0x9E3779B97F4A7C15ull) >> 40) % (unsigned) cap;
    for (int i = 0; i < cap; i++) {
        const unsigned k = (h + (unsigned) i) % (unsigned) cap;
        if (c[k].t == t) return (int) k;
        if (c[k].t == NULL) { c[k].t = t; c[k].def = def; c[k].last = -1; c[k].inplace = 0; return (int) k; }
    }
    return -1;
}
static int ip549_zc_ok(const struct ggml_tensor * t) {
    return t && t->data && t->type == GGML_TYPE_F32 && t->view_src == NULL && t->op != GGML_OP_NONE && ggml_is_contiguous(t) &&
           !(t->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT));
}

static void ip549_zc_plan(struct ip540_plan * plan, const struct ggml_cgraph * cgraph) {
    const int G = plan->n_groups, N = cgraph->n_nodes;
    if (G == 0) return;
    // 1. a region for each group; the groups of a coprocessor use the two regions in turn
    int turn[IP549_MAX_SESS] = { 0, 0, 0, 0 };
    int last_g[IP549_MAX_SESS] = { -1, -1, -1, -1 }, last2_g[IP549_MAX_SESS] = { -1, -1, -1, -1 };
    const int R = g_zc_regions;
    uint64_t * off = malloc(sizeof(uint64_t) * (size_t) G * (IP540_MAX_GROUP + 1));
    int * next_i0 = malloc(sizeof(int) * (size_t) G), * prev_i0 = malloc(sizeof(int) * (size_t) G);
    const int cap = 4 * G * (IP540_MAX_GROUP + 1) + 64;
    struct ip549_cand * cand = calloc((size_t) cap, sizeof(*cand));
    int ok = off && next_i0 && prev_i0 && cand;
    for (int gi = 0; gi < G && ok; gi++) {
        const struct ip540_group * g = &plan->groups[gi];
        const int c = g->sess;
        if (c < 0 || c >= IP549_MAX_SESS || (c == 0 && !g_npu_io) || g->base_size < (size_t) (R + 1) * g_zc_region) { ok = 0; break; }
        uint64_t o = (uint64_t) (turn[c]++ % R) * g_zc_region;
        const uint64_t end = o + g_zc_region;
        off[(size_t) gi * (IP540_MAX_GROUP + 1)] = o;
        o += ((uint64_t) g->cols * g->n_tokens * sizeof(float) + 4095) & ~(uint64_t) 4095;
        for (int i = 0; i < g->n; i++) {
            off[(size_t) gi * (IP540_MAX_GROUP + 1) + 1 + i] = o;
            o += ((uint64_t) g->node[i]->ne[0] * g->node[i]->ne[1] * sizeof(float) + 4095) & ~(uint64_t) 4095;
        }
        if (o > end) { ok = 0; break; }
        // next_i0: the node where the region of this group can be written again, less one group: with R regions the
        // group R places later uses it, and that group's input is written after the group before it (R - 1 places later)
        prev_i0[gi] = last_g[c] >= 0 ? plan->groups[last_g[c]].i0 : -1;
        next_i0[gi] = N;
        const int back = R == 2 ? last_g[c] : last2_g[c];
        if (back >= 0) next_i0[back] = g->i0;
        last2_g[c] = last_g[c];
        last_g[c] = gi;
    }
    if (!ok) { free(off); free(next_i0); free(prev_i0); free(cand); return; }
    // 2. the tensors that may go to the buffer: the input of each group (the whole tensor that the product reads) and
    //    each output
    for (int gi = 0; gi < G; gi++) {
        struct ip540_group * g = &plan->groups[gi];
        struct ggml_tensor * x = (struct ggml_tensor *) g->x;
        struct ggml_tensor * rx = ip549_root(x);
        if (ip549_zc_ok(rx) && rx->data == x->data && ggml_nbytes(rx) == (size_t) g->cols * g->n_tokens * sizeof(float)) {
            int def = -1;
            for (int j = g->i0 - 1; j >= 0 && j > prev_i0[gi]; j--) if (cgraph->nodes[j] == rx) { def = j; break; }
            if (def >= 0) ip549_cand_add(cand, cap, rx, def);
        }
        for (int i = 0; i < g->n; i++) {
            struct ggml_tensor * y = g->node[i];
            if (ip549_zc_ok(y) && y->nb[1] == (size_t) y->ne[0] * sizeof(float)) ip549_cand_add(cand, cap, y, -2);
        }
    }
    // 3. the last node that reads each of them (through any view). The allocator can put a node's result on the memory
    //    of one of its sources (same data pointer, no view): such an operation can depend on working in place (the
    //    router's scores did), so neither tensor of such a pair goes to the buffer.
    static int allow_inplace = -1;
    if (allow_inplace < 0) { const char * e = getenv("IP549_ZC_INPLACE"); allow_inplace = e && e[0] == '1'; }
    for (int j = 0; j < N; j++) {
        struct ggml_tensor * node = cgraph->nodes[j];
        // a tensor that the caller reads after the computation (or writes before it) can be a view: its data pointer is
        // put back after the computation, so the tensor under it must stay in the graph's memory (the wide stream for
        // the draft layer is a reshape with the output flag)
        if (node->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) {
            const int cf = ip549_cand_find(cand, cap, ip549_root(node));
            if (cf >= 0) cand[cf].inplace = 1;
        }
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            if (!node->src[k]) continue;
            struct ggml_tensor * rs = ip549_root(node->src[k]);
            if (node->src[k]->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) {
                const int cf = ip549_cand_find(cand, cap, rs);
                if (cf >= 0) cand[cf].inplace = 1;
            }
            const int ci = ip549_cand_find(cand, cap, rs);
            if (ci >= 0 && j > cand[ci].last) cand[ci].last = j;
            if (!allow_inplace && node->view_src == NULL && rs != node && rs->data && rs->data == node->data) {
                if (ci >= 0) cand[ci].inplace = 1;
                const int cn = ip549_cand_find(cand, cap, node);
                if (cn >= 0) cand[cn].inplace = 1;
            }
        }
    }
    // 4. the choice for each group, then the new offsets and data pointers
    int n_tensors = 0;
    for (int gi = 0; gi < G; gi++) {
        struct ip540_group * g = &plan->groups[gi];
        const int ci = ip549_cand_find(cand, cap, ip549_root((struct ggml_tensor *) g->x));
        // the input must be computed after the previous group of this coprocessor (that group's region is this one's
        // neighbour, and the group before it used this region), and all its readers must run before the next group
        g->zc_x = ci >= 0 && !cand[ci].inplace && cand[ci].def > prev_i0[gi] && cand[ci].def >= 0 && cand[ci].last >= g->i0 && cand[ci].last < next_i0[gi];
        if (!(g_zc & 1) || (getenv("IP549_ZC_SKIP") && ip540_in_list(g->node[0]->src[0]->name, getenv("IP549_ZC_SKIP")))) g->zc_x = 0;
        n_tensors += g->zc_x;
        for (int i = 0; i < g->n; i++) {
            const int cy = ip549_cand_find(cand, cap, g->node[i]);
            g->zc_y[i] = cy >= 0 && !cand[cy].inplace && cand[cy].def == -2 && cand[cy].last >= 0 && cand[cy].last < next_i0[gi];
            if (!(g_zc & 2) || (getenv("IP549_ZC_SKIP") && ip540_in_list(g->node[i]->src[0]->name, getenv("IP549_ZC_SKIP")))) g->zc_y[i] = 0;
            n_tensors += g->zc_y[i];
        }
        for (int i = 0; i <= g->n; i++) g->off[i] = off[(size_t) gi * (IP540_MAX_GROUP + 1) + i];
    }
    // a tensor that is the input of one group and the output of another keeps one home: the output wins (the input is copied)
    for (int gi = 0; gi < G; gi++) {
        struct ip540_group * g = &plan->groups[gi];
        if (!g->zc_x) continue;
        const struct ggml_tensor * rx = ip549_root((struct ggml_tensor *) g->x);
        const int ci = ip549_cand_find(cand, cap, rx);
        if (ci >= 0 && cand[ci].def == -2) { g->zc_x = 0; n_tensors--; }
    }
    // the patches: each chosen tensor and every tensor of the graph that is a view of it
    struct ip549_cand * moved = calloc((size_t) cap, sizeof(*moved));   // root -> (def = group, last = slot or -1 for the input)
    void ** old_root = calloc((size_t) cap, sizeof(void *));
    size_t cap_p = 1024;
    plan->patches = malloc(sizeof(struct ip549_patch) * cap_p);
    plan->n_patches = 0;
    if (!moved || !plan->patches || !old_root) { free(moved); moved = NULL; free(plan->patches); plan->patches = NULL; n_tensors = 0; for (int gi = 0; gi < G; gi++) { plan->groups[gi].zc_x = 0; memset(plan->groups[gi].zc_y, 0, sizeof(plan->groups[gi].zc_y)); } }
    uint64_t bytes = 0, copied = 0;
    for (int gi = 0; gi < G && moved; gi++) {
        struct ip540_group * g = &plan->groups[gi];
        const uint64_t xb = (uint64_t) g->cols * g->n_tokens * sizeof(float);
        if (g->zc_x) {
            const int k = ip549_cand_add(moved, cap, ip549_root((struct ggml_tensor *) g->x), gi);
            if (k >= 0) { moved[k].last = -1; old_root[k] = moved[k].t->data; bytes += xb; } else g->zc_x = 0;
        }
        if (!g->zc_x) copied += xb;
        for (int i = 0; i < g->n; i++) {
            const uint64_t yb = (uint64_t) g->node[i]->ne[0] * g->node[i]->ne[1] * sizeof(float);
            if (g->zc_y[i]) {
                const int k = ip549_cand_add(moved, cap, g->node[i], gi);
                if (k >= 0) { moved[k].last = i; old_root[k] = moved[k].t->data; bytes += yb; } else g->zc_y[i] = 0;
            }
            if (!g->zc_y[i]) copied += yb;
        }
    }
    if (moved && n_tensors > 0) {
        // every tensor of the graph once: nodes and their sources
        struct ip549_cand * seen = calloc((size_t) (8 * N + 64), sizeof(*seen));
        const int cap_s = 8 * N + 64;
        for (int j = 0; j < N && seen; j++) {
            for (int k = -1; k < GGML_MAX_SRC; k++) {
                struct ggml_tensor * t = k < 0 ? cgraph->nodes[j] : cgraph->nodes[j]->src[k];
                if (!t || !t->data) continue;
                struct ggml_tensor * r = ip549_root(t);
                const int m = ip549_cand_find(moved, cap, r);
                if (m < 0) continue;
                if (ip549_cand_find(seen, cap_s, t) >= 0) continue;
                ip549_cand_add(seen, cap_s, t, 0);
                const struct ip540_group * g = &plan->groups[moved[m].def];
                uint8_t * const home = g->base + g->off[moved[m].last < 0 ? 0 : 1 + moved[m].last];
                if ((size_t) plan->n_patches == cap_p) {
                    cap_p *= 2;
                    struct ip549_patch * np = realloc(plan->patches, sizeof(struct ip549_patch) * cap_p);
                    if (!np) break;
                    plan->patches = np;
                }
                plan->patches[plan->n_patches].t = t;
                plan->patches[plan->n_patches].old = t->data;
                plan->n_patches++;
                t->data = home + ((char *) t->data - (char *) old_root[m]);   // a view keeps its offset inside the tensor
            }
        }
        free(seen);
    }
    g_zc_plans++; g_zc_bytes += bytes; g_zc_copy_bytes += copied;
    if (getenv("IP549_PLAN_DUMP") && g_zc_plans == 1) {
        fprintf(stderr, "ip549-zc: %d groups, %d tensors in the NPU buffer: %.0f MB not copied, %.0f MB copied, %d data pointers changed\n",
                G, n_tensors, bytes / 1048576.0, copied / 1048576.0, plan->n_patches);
        for (int gi = 0; gi < G; gi++) {
            const struct ip540_group * g = &plan->groups[gi];
            char ys[40]; int o = 0;
            for (int i = 0; i < g->n && o < 30; i++) ys[o++] = g->zc_y[i] ? '1' : '0';
            ys[o] = 0;
            const int ci = ip549_cand_find(cand, cap, ip549_root((struct ggml_tensor *) g->x));
            fprintf(stderr, "ip549-zc: group %d %s input %d (last read at node %d) outputs %s, product at node %d, next group at %d\n",
                    gi, g->node[0]->src[0]->name, g->zc_x, ci >= 0 ? cand[ci].last : -9, ys, g->i0, next_i0[gi]);
        }
    }
    free(moved); free(old_root); free(off); free(next_i0); free(prev_i0); free(cand);
}

static struct ip540_plan * ip540_make_plan(const struct ggml_cgraph * cgraph, size_t work_size) {
''')

# the dispatch: no copy for the tensors in the buffer
rep("        if (g_npu_state > 0 && b > a) memcpy(g->base + g->off[0] + a, (const char *) node->src[1]->data + a, b - a);\n",
    "        if (g_npu_state > 0 && b > a && !g->zc_x) memcpy(g->base + g->off[0] + a, (const char *) node->src[1]->data + a, b - a);\n")
rep('''    {
        const size_t t0 = (size_t) n_npu * ith / nth, t1 = (size_t) n_npu * (ith + 1) / nth;
        if (t1 > t0) memcpy((char *) node->data + t0 * rb, g->base + g->off[1 + slot] + t0 * rb, (t1 - t0) * rb);
    }
''', '''    if (!g->zc_y[slot]) {
        const size_t t0 = (size_t) n_npu * ith / nth, t1 = (size_t) n_npu * (ith + 1) / nth;
        if (t1 > t0) memcpy((char *) node->data + t0 * rb, g->base + g->off[1 + slot] + t0 * rb, (t1 - t0) * rb);
    }
''')
# the old dispatch path copies always: it must not see a plan with tensors in the buffer (mt is set with them)

# hot expert dispatches use the third region
rep("    const size_t off_x = ((size_t) P * 4 + 4095) & ~(size_t) 4095;\n    const size_t off_y = off_x + (((size_t) P * cols * 4 + 4095) & ~(size_t) 4095);\n",
    "    const size_t off_ix = g_zc > 0 && shared->npu_plan->mt ? (size_t) g_zc_regions * g_zc_region : 0;   // IP-549 step 12: after the group regions\n"
    "    const size_t off_x = off_ix + (((size_t) P * 4 + 4095) & ~(size_t) 4095);\n    const size_t off_y = off_x + (((size_t) P * cols * 4 + 4095) & ~(size_t) 4095);\n")
rep("    g_hot_job.off_ix = 0; g_hot_job.off_x = off_x; g_hot_job.off_y = off_y;\n", "    g_hot_job.off_ix = off_ix; g_hot_job.off_x = off_x; g_hot_job.off_y = off_y;\n")
rep('''    if (g_split_runs) {
        fprintf(stderr, "ip549: dense split:''', '''    if (g_zc_plans) {
        fprintf(stderr, "ip549: tensors in the NPU buffer: %llu blocks, %.0f MB not copied and %.0f MB copied for each block\\n",
                (unsigned long long) g_zc_plans, g_zc_bytes / 1048576.0 / g_zc_plans, g_zc_copy_bytes / 1048576.0 / g_zc_plans);
    }
    if (g_split_runs) {
        fprintf(stderr, "ip549: dense split:''')
# a hot expert dispatch that does not fit its region runs on the CPU: count it (the region is smaller now)
rep("static uint64_t g_hot_runs = 0, g_hot_pairs_n = 0, g_hot_cpu = 0;\n", "static uint64_t g_hot_runs = 0, g_hot_pairs_n = 0, g_hot_cpu = 0, g_hot_noroom = 0;\n")
rep("    if (!base || off_y + (size_t) P * rows * 4 > base_size) return;\n", "    if (!base || off_y + (size_t) P * rows * 4 > base_size) { g_hot_noroom++; return; }\n")
rep("""static void ip540_hot_report(void) {
    if (g_hot_runs) {
""", """static void ip540_hot_report(void) {
    if (g_hot_noroom) fprintf(stderr, "ip549: %llu hot expert dispatches did not fit the data buffer and ran on the CPU (raise IP540_NPU_IO_MB)\\n", (unsigned long long) g_hot_noroom);
    if (g_hot_runs) {
""")
p.write_text(s)
print("0011: tensors of a planned graph in the NPU data buffer")
