#!/usr/bin/env python3
"""IP-549 step 9: the engine side of the NPU dense split and the running expert use count (patch 0009), on top of
0004 to 0008.   usage: apply_0009.py <source tree>

1. Dense products of a prompt block, split between the NPU and the cores. The NPU computed every token of a group of
   products while the 8 cores waited. Now the NPU takes the first tokens of the block and the cores compute the last
   IP549_SPLIT percent of them (same products, the CPU's own kernels) in the same time. IP549_SPLIT_BY=name:pct[,...]
   gives a percent by a part of the weight name of the first product of a group. 0 is no split.
2. The copies to and from the NPU buffer run on all threads (one thread copied 8 MB per dispatch while 7 waited).
   IP549_DISPATCH_1T=1 gives the old dispatch path.
3. IP540_EXPERT_STATS=<file>: the use count of routed experts in prompt blocks is now a running total. The engine reads
   the file at the start, adds to it, and writes it again each minute (to a temporary name, then a rename) and at
   exit. Before, it wrote once at exit and started from zero. IP540_EXPERT_STATS_SEC sets the seconds between writes."""
import sys
from pathlib import Path

root = Path(sys.argv[1])
p = root / "ggml/src/ggml.c"
s = p.read_text()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:80], s.count(old))
    s = s.replace(old, new)


# ---------- 3. running use count ----------
rep('''static void ip540_stats_dump(void) {
    const char * path = getenv("IP540_EXPERT_STATS");
    FILE * f = path ? fopen(path, "w") : NULL;
    if (!f) return;
    for (int l = 0; l < ip540_stats_n; l++)
        for (int e = 0; e < ip540_stats[l].n; e++)
            fprintf(f, "%s\\t%d\\t%llu\\n", ip540_stats[l].name, e, (unsigned long long) ip540_stats[l].rows[e]);
    fclose(f);
}
''', '''static int64_t ip540_stats_last = 0, ip540_stats_every = 60000000;
static int ip540_stats_dirty = 0;
static void ip540_stats_dump(void) {
    const char * path = getenv("IP540_EXPERT_STATS");
    if (!path || !ip540_stats || !ip540_stats_dirty) return;
    char tmp[1024];
    if (snprintf(tmp, sizeof(tmp), "%s.tmp", path) >= (int) sizeof(tmp)) return;
    FILE * f = fopen(tmp, "w");
    if (!f) return;
    for (int l = 0; l < ip540_stats_n; l++)
        for (int e = 0; e < ip540_stats[l].n; e++)
            fprintf(f, "%s\\t%d\\t%llu\\n", ip540_stats[l].name, e, (unsigned long long) ip540_stats[l].rows[e]);
    if (fclose(f) == 0 && rename(tmp, path) == 0) ip540_stats_dirty = 0;
}
// IP-549: the counts of earlier runs are the start of this one.
static void ip540_stats_load(void) {
    const char * path = getenv("IP540_EXPERT_STATS");
    FILE * f = path ? fopen(path, "r") : NULL;
    if (!f) return;
    char name[GGML_MAX_NAME]; int e; unsigned long long n;
    while (fscanf(f, "%63s %d %llu", name, &e, &n) == 3) {
        if (e < 0 || e >= IP540_STATS_EXPERTS) continue;
        int l = 0;
        while (l < ip540_stats_n && strcmp(ip540_stats[l].name, name) != 0) l++;
        if (l == ip540_stats_n) {
            if (l >= IP540_STATS_LAYERS) continue;
            snprintf(ip540_stats[l].name, GGML_MAX_NAME, "%s", name);
            ip540_stats_n++;
        }
        ip540_stats[l].rows[e] = n;
        if (e + 1 > ip540_stats[l].n) ip540_stats[l].n = e + 1;
    }
    fclose(f);
}
''')
rep('''        if (ip540_stats_state > 0) { ip540_stats = calloc(IP540_STATS_LAYERS, sizeof(*ip540_stats)); atexit(ip540_stats_dump); }
''', '''        if (ip540_stats_state > 0) {
            ip540_stats = calloc(IP540_STATS_LAYERS, sizeof(*ip540_stats));
            if (ip540_stats) {
                ip540_stats_load(); atexit(ip540_stats_dump); ip540_stats_last = ggml_time_us();
                const char * e = getenv("IP540_EXPERT_STATS_SEC");
                if (e && atoi(e) > 0) ip540_stats_every = (int64_t) atoi(e) * 1000000;
            }
        }
''')
rep('''        ip540_stats[l].n = n; ip540_stats_n++;
    }
    for (int e = 0; e < n; e++) ip540_stats[l].rows[e] += (uint64_t) counts[e];
}
''', '''        ip540_stats[l].n = n; ip540_stats_n++;
    }
    if (n > ip540_stats[l].n) ip540_stats[l].n = n;
    for (int e = 0; e < n; e++) ip540_stats[l].rows[e] += (uint64_t) counts[e];
    ip540_stats_dirty = 1;
    if (ggml_time_us() - ip540_stats_last > ip540_stats_every) { ip540_stats_last = ggml_time_us(); ip540_stats_dump(); }
}
''')

# ---------- 1 and 2. the dispatch of a group of dense products ----------
rep('''    int sess;                           // IP-549: the NPU session of the group's weights and its data buffer
    uint8_t * base;
    size_t base_size;
};
''', '''    int sess;                           // IP-549: the NPU session of the group's weights and its data buffer
    uint8_t * base;
    size_t base_size;
    // IP-549 step 9: the cores compute the last n_cpu tokens of the block while the NPU computes the first ones
    struct ggml_tensor * node[IP540_MAX_GROUP];
    int n_cpu;
    struct ggml_tensor * ft;            // views for the cores: [0] the input rows, [1 + i] the output of product i
    int sent;
    int64_t t_send;
};
''')
rep('''struct ip540_plan {
    int8_t  * kind;   // per node: 0 CPU, 1 planned
''', '''struct ip540_plan {
    int mt;           // IP-549 step 9: all threads take part in a planned node (copies, and the cores' tokens)
    int8_t  * kind;   // per node: 0 CPU, 1 planned
''')
rep('''static uint64_t g_npu_runs = 0, g_npu_products = 0;
static double   g_npu_ms = 0, g_npu_dsp_ms = 0;
''', '''static uint64_t g_npu_runs = 0, g_npu_products = 0;
static double   g_npu_ms = 0, g_npu_dsp_ms = 0;
// IP-549 step 9
static int      g_split_mt = -1;      // 1: all threads at a planned node
static int      g_split_pct = 0;      // IP549_SPLIT: percent of a block's tokens that the cores compute
static const char * g_split_by = NULL; // IP549_SPLIT_BY
static uint8_t * g_split_side = NULL; // the cores' outputs of the later products of the group in work
static size_t   g_split_side_cap = 0;
static uint64_t g_split_runs = 0, g_split_tok_cpu = 0, g_split_tok_npu = 0;
static double   g_split_cpu_ms = 0, g_split_wait_ms = 0, g_split_dsp_ms = 0;
''')
rep('''static void ip540_report(void) {
    if (g_npu_runs) {
        fprintf(stderr, "ip540: %llu dispatches, %llu products, mean %.2f ms per dispatch (coprocessor %.2f ms)\\n",
                (unsigned long long) g_npu_runs, (unsigned long long) g_npu_products, g_npu_ms / g_npu_runs, g_npu_dsp_ms / g_npu_runs);
    }
''', '''static void ip540_report(void) {
    if (g_npu_runs) {
        fprintf(stderr, "ip540: %llu dispatches, %llu products, mean %.2f ms per dispatch (coprocessor %.2f ms)\\n",
                (unsigned long long) g_npu_runs, (unsigned long long) g_npu_products, g_npu_ms / g_npu_runs, g_npu_dsp_ms / g_npu_runs);
    }
    if (g_split_runs) {
        fprintf(stderr, "ip549: dense split: %llu dispatches, cores %.1f %% of the tokens, mean ms: cores %.2f, coprocessor %.2f, wait after the cores' part %.2f\\n",
                (unsigned long long) g_split_runs, 100.0 * (double) g_split_tok_cpu / (double) (g_split_tok_cpu + g_split_tok_npu),
                g_split_cpu_ms / g_split_runs, g_split_dsp_ms / g_split_runs, g_split_wait_ms / g_split_runs);
    }
''')

# the plan: remember the nodes, then decide the split of each group
rep("static struct ip540_plan * ip540_make_plan(const struct ggml_cgraph * cgraph) {\n",
    '''// IP-549 step 9: the cores' share of a group: the last n_cpu tokens of the block. Returns the bytes that the cores'
// outputs of the later products need (they wait in a side buffer until their node comes up).
static size_t ip549_plan_split(struct ip540_group * g, size_t work_size) {
    g->n_cpu = 0; g->ft = NULL;
    int pct = g_split_pct;
    if (g_split_by) {
        const char * name = g->node[0]->src[0]->name;
        for (const char * q = g_split_by; *q; ) {
            const char * c = strchr(q, ':');
            if (!c) break;
            char part[64];
            const size_t n = (size_t) (c - q);
            if (n > 0 && n < sizeof(part)) { memcpy(part, q, n); part[n] = 0; if (strstr(name, part)) { pct = atoi(c + 1); break; } }
            q = strchr(c, ',');
            if (!q) break;
            q++;
        }
    }
    if (pct <= 0 || g->sess != 0) return 0;
    if (pct > 90) pct = 90;
    const int n_cpu = (int) ((int64_t) g->n_tokens * pct / 100) & ~31;
    const int n_npu = g->n_tokens - n_cpu;
    if (n_cpu < 32 || n_npu < g_npu_min_n) return 0;
    size_t side = 0;
    for (int i = 0; i < g->n; i++) {
        const struct ggml_tensor * w = g->node[i]->src[0];
        if (!w->data || g->node[i]->nb[1] != (size_t) g->node[i]->ne[0] * sizeof(float)) return 0;
        const enum ggml_type vdt = ggml_mul_mat_vec_dot_type(w, n_cpu, GGML_OP_MUL_MAT);
        if (vdt != GGML_TYPE_F32 && ggml_row_size(vdt, g->cols) * (size_t) n_cpu > work_size) return 0;
        if (i > 0) side += ((size_t) g->node[i]->ne[0] * n_cpu * sizeof(float) + 63) & ~(size_t) 63;
    }
    g->n_cpu = n_cpu;
    return side;
}
// The views that let the CPU product run on the cores' tokens. The side buffer is in place.
static void ip549_plan_views(struct ip540_group * g) {
    const int n_cpu = g->n_cpu, n_npu = g->n_tokens - g->n_cpu;
    g->n_cpu = 0;
    g->ft = malloc(sizeof(struct ggml_tensor) * (size_t) (g->n + 1));
    if (!g->ft) return;
    const struct ggml_tensor * x = g->x;
    g->ft[0] = *x;
    g->ft[0].ne[1] = n_cpu;
    g->ft[0].nb[2] = g->ft[0].nb[1] * (size_t) n_cpu; g->ft[0].nb[3] = g->ft[0].nb[2];
    g->ft[0].data = (char *) x->data + (size_t) n_npu * x->nb[1];
    size_t off = 0;
    for (int i = 0; i < g->n; i++) {
        struct ggml_tensor * y = &g->ft[1 + i];
        *y = *g->node[i];
        y->ne[1] = n_cpu;
        y->nb[2] = y->nb[1] * (size_t) n_cpu; y->nb[3] = y->nb[2];
        y->src[1] = &g->ft[0];
        if (i == 0) y->data = (char *) g->node[0]->data + (size_t) n_npu * y->nb[1];   // the first product: straight into its node
        else { y->data = g_split_side + off; off += ((size_t) y->ne[0] * n_cpu * sizeof(float) + 63) & ~(size_t) 63; }
    }
    g->n_cpu = n_cpu;
}

static struct ip540_plan * ip540_make_plan(const struct ggml_cgraph * cgraph, size_t work_size) {
    if (g_split_mt < 0) {
        const char * e = getenv("IP549_DISPATCH_1T");
        g_split_mt = !(e && e[0] == '1');
        e = getenv("IP549_SPLIT");
        g_split_pct = e ? atoi(e) : 0;
        g_split_by = getenv("IP549_SPLIT_BY");
    }
''')
rep('''        g->wid[g->n] = g_npu_w[k].id;
        if (g->n + 2 <= IP540_MAX_GROUP) g->off[g->n + 2] = g->off[g->n + 1] + yb;
''', '''        g->wid[g->n] = g_npu_w[k].id;
        g->node[g->n] = cgraph->nodes[i];
        if (g->n + 2 <= IP540_MAX_GROUP) g->off[g->n + 2] = g->off[g->n + 1] + yb;
''')
rep('''        plan->grp[i] = cur;
        g->n++;
    }
    return plan;
}
''', '''        plan->grp[i] = cur;
        g->n++;
    }
    if (plan && g_split_mt > 0) {
        plan->mt = 1;
        if (g_split_pct > 0 || g_split_by) {
            size_t side = 0;
            for (int gi = 0; gi < plan->n_groups; gi++) {
                const size_t sg = ip549_plan_split(&plan->groups[gi], work_size);
                if (sg > side) side = sg;
            }
            if (side > g_split_side_cap) {   // one buffer for the group in work; groups do not overlap in the node order
                free(g_split_side);
                g_split_side = NULL; g_split_side_cap = 0;
                void * mem = NULL;
                if (posix_memalign(&mem, 64, side + (side >> 2)) == 0) { g_split_side = (uint8_t *) mem; g_split_side_cap = side + (side >> 2); }
            }
            for (int gi = 0; gi < plan->n_groups; gi++) {
                struct ip540_group * g = &plan->groups[gi];
                if (g->n_cpu > 0 && side <= g_split_side_cap) ip549_plan_views(g); else g->n_cpu = 0;
            }
        }
    }
    return plan;
}
''')
rep('''    if (!plan) return;
    free(plan->kind); free(plan->slot); free(plan->grp); free(plan->groups); free(plan);
''', '''    if (!plan) return;
    for (int gi = 0; gi < plan->n_groups; gi++) free(plan->groups[gi].ft);
    free(plan->kind); free(plan->slot); free(plan->grp); free(plan->groups); free(plan);
''')

# the new dispatch, after the old one
rep('''    if (!g->done) return 0;
    memcpy(node->data, g->base + g->off[1 + slot], (size_t) node->ne[0] * node->ne[1] * sizeof(float));
    return 1;
}
''', '''    if (!g->done) return 0;
    memcpy(node->data, g->base + g->off[1 + slot], (size_t) node->ne[0] * node->ne[1] * sizeof(float));
    return 1;
}

static int ggml_compute_forward_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst, const struct ggml_cgraph * cgraph, int node_n);

// IP-549 step 9. Every thread, at a planned node of a plan with mt set. Returns 0 for "use the CPU".
// Slot 0: the threads copy the NPU's tokens of the input, thread 0 sends the group, the threads compute the cores'
// tokens of every product of the group, thread 0 reads the reply. Every slot: the threads copy the node's output.
static int ip549_node(const struct ggml_compute_params * params, struct ggml_compute_state * state, const struct ggml_cgraph * cgraph, int node_n) {
    struct ip540_plan * plan = params->shared->npu_plan;
    struct ip540_group * g = &plan->groups[plan->grp[node_n]];
    const int slot = plan->slot[node_n], ith = params->ith, nth = params->nth;
    struct ggml_tensor * node = cgraph->nodes[node_n];
    const int n_npu = g->n_tokens - g->n_cpu;
    if (slot == 0) {
        const size_t xb = (size_t) g->cols * n_npu * sizeof(float);
        const size_t a = (xb * (size_t) ith / nth) & ~(size_t) 63, b = ith + 1 == nth ? xb : ((xb * (size_t) (ith + 1) / nth) & ~(size_t) 63);
        if (g_npu_state > 0 && b > a) memcpy(g->base + g->off[0] + a, (const char *) node->src[1]->data + a, b - a);
        ggml_barrier(params->shared);
        if (ith == 0) {
            g->sent = 0;
            g->t_send = ggml_time_us();
            pthread_mutex_lock(&g_npu_mutex);
            if (g_npu_state > 0) {
                struct ip540_msg m;
                memset(&m, 0, sizeof(m));
                m.op = IP540_RUN;
                m.d = g->sess > 0 || g_npu_io ? 1 : 0;
                m.a = (uint32_t) n_npu;
                m.b = (uint32_t) g->cols;
                m.c = (uint32_t) g->n;
                for (int i = 0; i < g->n; i++) { m.ids[i] = g->wid[i]; m.off[1 + i] = g->off[1 + i]; }
                m.off[0] = g->off[0];
                ssize_t r;
                do { r = send(g_npu_fd, &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);
                if (r == (ssize_t) sizeof(m)) g->sent = 1; else ip540_off("dispatch failed");
            }
            pthread_mutex_unlock(&g_npu_mutex);
        }
        for (int i = 0; i < g->n && g->n_cpu > 0; i++) {
            ggml_compute_forward_mul_mat(params, &g->ft[1 + i], NULL, 0);
            ggml_barrier(params->shared);
        }
        if (ith == 0) {
            const int64_t t1 = ggml_time_us();
            if (g->sent) {
                struct ip540_msg m;
                ssize_t r;
                do { r = recv(g_npu_fd, &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);
                if (r == (ssize_t) sizeof(m) && m.status >= 0) {
                    g->done = 1;
                    g_npu_runs++;
                    g_npu_products += (uint64_t) g->n;
                    g_npu_dsp_ms += m.t[3];
                    g_npu_ms += (ggml_time_us() - g->t_send) / 1e3;
                    if (g->n_cpu > 0) {
                        g_split_runs++;
                        g_split_tok_cpu += (uint64_t) g->n_cpu; g_split_tok_npu += (uint64_t) n_npu;
                        g_split_cpu_ms += (t1 - g->t_send) / 1e3;
                        g_split_wait_ms += (ggml_time_us() - t1) / 1e3;
                        g_split_dsp_ms += m.t[3];
                    }
                } else {
                    pthread_mutex_lock(&g_npu_mutex);
                    ip540_off("dispatch failed");
                    pthread_mutex_unlock(&g_npu_mutex);
                }
            }
            atomic_fetch_add(&params->shared->npu_done, 1);
            syscall(SYS_futex, &params->shared->npu_done, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
        }
        // thread 0 has read the reply of this group when the count is above the groups that this thread has passed
        const int seen = state->ip540_seen++;
        if (ith != 0) {
            int v;
            while ((v = atomic_load(&params->shared->npu_done)) <= seen) {
                struct timespec ts = { 0, 2000000 };
                syscall(SYS_futex, &params->shared->npu_done, FUTEX_WAIT_PRIVATE, v, &ts, NULL, 0);
            }
        }
        ggml_barrier(params->shared);
    }
    if (!g->done) return 0;
    const size_t rb = (size_t) node->ne[0] * sizeof(float);
    {
        const size_t t0 = (size_t) n_npu * ith / nth, t1 = (size_t) n_npu * (ith + 1) / nth;
        if (t1 > t0) memcpy((char *) node->data + t0 * rb, g->base + g->off[1 + slot] + t0 * rb, (t1 - t0) * rb);
    }
    if (slot > 0 && g->n_cpu > 0) {
        const size_t t0 = (size_t) g->n_cpu * ith / nth, t1 = (size_t) g->n_cpu * (ith + 1) / nth;
        if (t1 > t0) memcpy((char *) node->data + ((size_t) n_npu + t0) * rb, (const char *) g->ft[1 + slot].data + t0 * rb, (t1 - t0) * rb);
    }
    return 1;
}
''')

# the thread loop
rep('''        if (state->shared->npu_plan && state->shared->npu_plan->kind[node_n]) {
            if (state->ith == 0) {
''', '''        if (state->shared->npu_plan && state->shared->npu_plan->kind[node_n] && state->shared->npu_plan->mt) {
            ip540_skip = ip549_node(&params, state, cgraph, node_n);
        } else if (state->shared->npu_plan && state->shared->npu_plan->kind[node_n]) {
            if (state->ith == 0) {
''')
rep("    state_shared.npu_plan = ip540_make_plan(cgraph);\n", "    state_shared.npu_plan = ip540_make_plan(cgraph, cplan->work_size);\n")
p.write_text(s)
print("0009: dense split, threaded copies and the running use count added")
