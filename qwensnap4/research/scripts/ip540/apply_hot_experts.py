#!/usr/bin/env python3
"""IP-540 step 5: hot routed experts on the NPU, for ik_llama.cpp c1ff7dc1 with apply_npu_client.py and
apply_expert_stats.py already applied. usage: apply_hot_experts.py <ik source root>

Env at run time (the client of IP540_NPU must be on):
  IP540_HOT_FILE=<tsv>     expert use counts (written by IP540_EXPERT_STATS); turns the hot path on
  IP540_HOT_MB=1000        memory for hot experts on the NPU, at the upload type
  IP540_HOT_TYPE=q8_0      upload type: q8_0 (default) or q4_0
  IP540_HOT_MAX_K=64       most hot experts in one layer
  IP540_HOT_MIN_PAIRS=64   fewest hot (token, expert) pairs in a block for the NPU to take them

The most used experts over all layers are chosen until the memory is used. At load, before -rtr, their up, gate and
down matrices go to the coprocessor as two stacks per layer ([up; gate] and down). In a prompt block, thread 0 takes the
(token, expert) pairs of hot experts out of the CPU work, sends their input rows to the coprocessor, and joins the CPU
work on the other experts. When the CPU part of the node is done it reads the reply and writes the rows of the result.
The activation between the two products stays on the CPU. If the coprocessor fails, the pairs are computed on the CPU
and the client turns itself off."""
import sys
from pathlib import Path

root = Path(sys.argv[1])

# ---------------- ggml.h ----------------
p = root / "ggml/include/ggml.h"
s = p.read_text()
assert "ggml_ip540_hot_add" not in s
a = "    GGML_API int ggml_ip540_commit(void);\n"
assert s.count(a) == 1
s = s.replace(a, a + "    GGML_API int ggml_ip540_hot_add(const struct ggml_tensor * up, const struct ggml_tensor * gate, const struct ggml_tensor * down,\n"
                     "                                    const int * experts, int n, int want_type);\n")
p.write_text(s)

# ---------------- ggml.c ----------------
p = root / "ggml/src/ggml.c"
s = p.read_text()
assert "ip540_hot_begin" not in s and "ip540_stats_add" in s and "ip540_make_plan" in s

fwd = r'''
// IP-540 step 5: hot routed experts on the NPU (defined with the client, below)
struct ip540_hot_args {
    int kind;                         // 0: up and gate (fused), 1: down
    const struct ggml_tensor * w;     // up or down
    const struct ggml_tensor * w2;    // gate (kind 0)
    const struct ggml_tensor * src1;
    struct ggml_tensor * dst;
    int64_t * counts;                 // rows per expert in this block
    const void * rows;                // (slot, token) of each row, by expert
    int64_t stride;                   // rows of one expert in that table
    int n_as;
    int vec_dot_type;                 // for the CPU path if the coprocessor fails
    const void * wdata;
    size_t row_size;
    int ok;                           // the node has the form the hot path knows
};
static void ip540_hot_begin(const struct ip540_hot_args * a, struct ggml_compute_state_shared * shared);
static void ip540_hot_send(void);
static void ip540_hot_finish(const struct ggml_compute_params * params, struct ggml_tensor * dst);

'''
f_down = s.index("static void ggml_compute_forward_mul_mat_id(\n")
s = s[:f_down] + fwd + s[f_down:]

group_end = "                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};\n                matrix_row_counts[i02] += 1;\n            }\n        }\n    }\n"
barrier = "    ggml_barrier(params->shared);\n"


def hook(s, fname, next_fname, begin_code):
    f0 = s.index(fname)
    f1 = s.index(next_fname, f0)
    body = s[f0:f1]
    i = body.index(group_end) + len(group_end)
    stats = "    if (ith == 0 && ids->ne[1] >= 32) ip540_stats_add(src0->name, matrix_row_counts, n_as);\n"
    if body[i:].startswith(stats):
        i += len(stats)
    head, tail = body[:i], body[i:]
    assert tail.count(barrier) >= 1
    tail = tail.replace(barrier, barrier + "    if (ith == 0) ip540_hot_send();\n")
    return s[:f0] + head + begin_code + tail + s[f1:]


s = hook(s, "static void ggml_compute_forward_mul_mat_id(\n", "static void ggml_compute_forward_mul_mat_id_up_gate(\n", r'''    if (ith == 0) {
        const struct ip540_hot_args ha = { 1, src0, NULL, src1, dst, matrix_row_counts, matrix_rows, ne12, n_as, (int) vec_dot_type,
                                           (src1->type == vec_dot_type) ? src1->data : params->wdata, ggml_row_size(vec_dot_type, ne10), 1 };
        ip540_hot_begin(&ha, params->shared);
    }
''')
s = hook(s, "static void ggml_compute_forward_mul_mat_id_up_gate(\n", "static void ggml_compute_forward_mul_mat_up_gate(\n", r'''    if (ith == 0) {
        const struct ip540_hot_args ha = { 0, src0_1, src0_2, src1, dst, matrix_row_counts, matrix_rows, ne12, n_as, (int) vec_dot_type,
                                           (src1->type == vec_dot_type) ? src1->data : params->wdata, ggml_row_size(vec_dot_type, ne10),
                                           src0_2 && !up_b && !gate_b && dst->op_params[0] == GGML_UNARY_OP_SILU };
        ip540_hot_begin(&ha, params->shared);
    }
''')

for call in ("                ggml_compute_forward_mul_mat_id(params, tensor);\n", "                ggml_compute_forward_mul_mat_id_up_gate(params, tensor);\n"):
    assert s.count(call) == 1, call
    s = s.replace(call, call + "                if (params->ith == 0) ip540_hot_finish(params, tensor);\n")

hot = r'''
// ---------------- IP-540 step 5: hot routed experts ----------------
#define IP540_HOT_LAYERS 96
#define IP540_HOT_EXPERTS 1024
struct ip540_rowmap { int32_t i1; int32_t i2; };
struct ip540_hot_layer {
    const struct ggml_tensor * up, * down;
    int n_hot;
    int wid[2];                        // stacks: [up; gate], down
    int ok;
    int16_t map[IP540_HOT_EXPERTS];    // expert -> place in the stacks, or -1
};
static struct ip540_hot_layer * g_hot = NULL;
static int g_hot_n = 0, g_hot_min_pairs = 64;
static struct {
    int state;                         // 0 none, 1 pairs taken from the CPU work, 2 sent
    struct ip540_hot_args a;
    struct ip540_hot_layer * L;
    int P, cols, rows;
    size_t off_ix, off_x, off_y;
    int64_t t0;
} g_hot_job;
static int64_t g_hot_saved[IP540_HOT_EXPERTS];
static struct ip540_rowmap * g_hot_pairs = NULL;
static int g_hot_pairs_cap = 0;
static float * g_hot_tmp = NULL;
static int g_hot_tmp_cap = 0;
static uint64_t g_hot_runs = 0, g_hot_pairs_n = 0, g_hot_cpu = 0;
static double g_hot_ms = 0, g_hot_dsp_ms = 0, g_hot_gather_ms = 0, g_hot_wait_ms = 0, g_hot_scatter_ms = 0;

static void ip540_hot_report(void) {
    if (g_hot_runs) {
        fprintf(stderr, "ip540: hot experts: %llu dispatches, %.0f pairs per dispatch, mean ms: gather %.2f, coprocessor %.2f, wait after the CPU part %.2f, write back %.2f; %llu CPU fallbacks\n",
                (unsigned long long) g_hot_runs, (double) g_hot_pairs_n / g_hot_runs, g_hot_gather_ms / g_hot_runs, g_hot_dsp_ms / g_hot_runs,
                g_hot_wait_ms / g_hot_runs, g_hot_scatter_ms / g_hot_runs, (unsigned long long) g_hot_cpu);
    }
}

// Sends the matrices of n experts of one layer as two stacks. Call before -rtr and before ggml_ip540_commit. Returns 1 when sent.
int ggml_ip540_hot_add(const struct ggml_tensor * up, const struct ggml_tensor * gate, const struct ggml_tensor * down,
                       const int * experts, int n, int want_type) {
    if (!ggml_ip540_enabled() || !up || !gate || !down || !up->data || !gate->data || !down->data) return 0;
    if (n < 2 || n > IP540_HOT_EXPERTS || up->type != gate->type || (int) up->type >= 44 || (int) down->type >= 44) return 0;
    if (up->ne[0] != gate->ne[0] || up->ne[1] != gate->ne[1] || up->ne[2] != gate->ne[2] || up->ne[2] != down->ne[2] ||
        up->ne[2] > IP540_HOT_EXPERTS || down->ne[0] != up->ne[1] || down->ne[1] != up->ne[0] || up->ne[3] != 1 || down->ne[3] != 1) return 0;
    if (!ggml_is_contiguous(up) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(down)) return 0;
    const size_t ub = up->nb[2], db = down->nb[2];
    if ((size_t) n * 2 * ub > g_npu_shm_size || (size_t) n * db > g_npu_shm_size) return 0;
    pthread_mutex_lock(&g_npu_mutex);
    int sent = 0;
    if (g_npu_state > 0) {
        if (!g_hot) {
            g_hot = calloc(IP540_HOT_LAYERS, sizeof(*g_hot));
            const char * e = getenv("IP540_HOT_MIN_PAIRS");
            if (e && atoi(e) > 0) g_hot_min_pairs = atoi(e);
            atexit(ip540_hot_report);
        }
        if (g_hot && g_hot_n < IP540_HOT_LAYERS) {
            struct ip540_hot_layer * L = &g_hot[g_hot_n];
            memset(L, 0, sizeof(*L));
            for (int e = 0; e < IP540_HOT_EXPERTS; e++) L->map[e] = -1;
            int bad = 0;
            for (int i = 0; i < n; i++) {
                if (experts[i] < 0 || experts[i] >= up->ne[2] || L->map[experts[i]] >= 0) { bad = 1; break; }
                L->map[experts[i]] = (int16_t) i;
                memcpy(g_npu_shm + (size_t) i * 2 * ub,      (const char *) up->data   + (size_t) experts[i] * ub, ub);
                memcpy(g_npu_shm + (size_t) i * 2 * ub + ub, (const char *) gate->data + (size_t) experts[i] * ub, ub);
            }
            struct ip540_msg m;
            if (!bad) {
                memset(&m, 0, sizeof(m));
                m.op = IP540_WEIGHT; m.a = (uint32_t) up->type; m.b = (uint32_t) (2 * up->ne[1]); m.c = (uint32_t) up->ne[0]; m.d = (uint32_t) n;
                m.u = (uint64_t) n * 2 * ub; m.v = (uint64_t) want_type;
                snprintf(m.name, sizeof(m.name), "%.100s#upgate", up->name);
                if (ip540_rpc(&m) == 0) L->wid[0] = m.status; else bad = 1;
            }
            if (!bad) {
                for (int i = 0; i < n; i++) memcpy(g_npu_shm + (size_t) i * db, (const char *) down->data + (size_t) experts[i] * db, db);
                memset(&m, 0, sizeof(m));
                m.op = IP540_WEIGHT; m.a = (uint32_t) down->type; m.b = (uint32_t) down->ne[1]; m.c = (uint32_t) down->ne[0]; m.d = (uint32_t) n;
                m.u = (uint64_t) n * db; m.v = (uint64_t) want_type;
                snprintf(m.name, sizeof(m.name), "%.100s#hot", down->name);
                if (ip540_rpc(&m) == 0) L->wid[1] = m.status; else bad = 1;
            }
            if (!bad) {
                L->up = up; L->down = down; L->n_hot = n;
                g_hot_n++;
                g_npu_sent += 2;
                sent = 1;
            }
        }
    }
    pthread_mutex_unlock(&g_npu_mutex);
    return sent;
}

// After a commit: which stacks are on the NPU.
static void ip540_hot_commit(const int32_t * ok) {
    int n = 0, e = 0;
    for (int l = 0; l < g_hot_n; l++) {
        g_hot[l].ok = ok[g_hot[l].wid[0]] != 0 && ok[g_hot[l].wid[1]] != 0;
        if (g_hot[l].ok) { n++; e += g_hot[l].n_hot; }
    }
    if (g_hot_n) fprintf(stderr, "ip540: hot experts on the NPU: %d in %d layers (%d layers sent)\n", e, n, g_hot_n);
}

// Thread 0, when the rows of a block are grouped by expert and before the threads start on them: takes the pairs of
// hot experts out of the CPU work.
static void ip540_hot_begin(const struct ip540_hot_args * a, struct ggml_compute_state_shared * shared) {
    g_hot_job.state = 0;
    if (!g_hot_n || g_npu_state <= 0 || !shared->npu_plan || !a->ok) return;
    if (a->dst->ne[2] < g_npu_min_n || a->src1->type != GGML_TYPE_F32 || a->dst->type != GGML_TYPE_F32 || a->n_as > IP540_HOT_EXPERTS) return;
    struct ip540_hot_layer * L = NULL;
    for (int l = 0; l < g_hot_n; l++) {
        if ((a->kind == 0 ? g_hot[l].up : g_hot[l].down) == a->w) { L = &g_hot[l]; break; }
    }
    if (!L || !L->ok) return;
    int P = 0;
    for (int e = 0; e < a->n_as; e++) if (L->map[e] >= 0) P += (int) a->counts[e];
    if (P < g_hot_min_pairs) return;
    const int cols = (int) a->w->ne[0];
    const int rows = a->kind == 0 ? 2 * (int) a->w->ne[1] : (int) a->w->ne[1];
    const size_t off_x = ((size_t) P * 4 + 4095) & ~(size_t) 4095;
    const size_t off_y = off_x + (((size_t) P * cols * 4 + 4095) & ~(size_t) 4095);
    if (off_y + (size_t) P * rows * 4 > g_npu_shm_size) return;
    if (P > g_hot_pairs_cap) {
        free(g_hot_pairs);
        g_hot_pairs_cap = P + 1024;
        g_hot_pairs = malloc(sizeof(*g_hot_pairs) * (size_t) g_hot_pairs_cap);
        if (!g_hot_pairs) { g_hot_pairs_cap = 0; return; }
    }
    for (int e = 0; e < a->n_as; e++) {
        g_hot_saved[e] = 0;
        if (L->map[e] >= 0) { g_hot_saved[e] = a->counts[e]; a->counts[e] = 0; }
    }
    g_hot_job.a = *a; g_hot_job.L = L; g_hot_job.P = P; g_hot_job.cols = cols; g_hot_job.rows = rows;
    g_hot_job.off_ix = 0; g_hot_job.off_x = off_x; g_hot_job.off_y = off_y;
    g_hot_job.state = 1;
}

// Thread 0, when the other threads have started on the CPU part: copies the input rows and sends the request.
static void ip540_hot_send(void) {
    if (g_hot_job.state != 1) return;
    const struct ip540_hot_args * a = &g_hot_job.a;
    const struct ip540_hot_layer * L = g_hot_job.L;
    const struct ip540_rowmap * map = (const struct ip540_rowmap *) a->rows;
    const int64_t t0 = ggml_time_us();
    int32_t * ix = (int32_t *) (g_npu_shm + g_hot_job.off_ix);
    float * x = (float *) (g_npu_shm + g_hot_job.off_x);
    const size_t rb = (size_t) g_hot_job.cols * sizeof(float);
    const int64_t ne11 = a->src1->ne[1];
    int p = 0;
    for (int e = 0; e < a->n_as; e++) {
        for (int64_t k = 0; k < g_hot_saved[e]; k++) {
            const struct ip540_rowmap rm = map[e * a->stride + k];
            memcpy((char *) x + (size_t) p * rb, (const char *) a->src1->data + (rm.i1 % ne11) * a->src1->nb[1] + (size_t) rm.i2 * a->src1->nb[2], rb);
            ix[p] = L->map[e];
            g_hot_pairs[p] = rm;
            p++;
        }
    }
    struct ip540_msg m;
    memset(&m, 0, sizeof(m));
    m.op = IP540_RUNID;
    m.a = (uint32_t) g_hot_job.P; m.b = (uint32_t) g_hot_job.cols; m.c = (uint32_t) (a->dst->ne[1] * a->dst->ne[2]);
    m.ids[0] = L->wid[a->kind];
    m.off[0] = g_hot_job.off_x; m.off[1] = g_hot_job.off_y; m.v = g_hot_job.off_ix;
    g_hot_job.t0 = t0;
    ssize_t r;
    do { r = send(g_npu_fd, &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);
    g_hot_gather_ms += (ggml_time_us() - t0) / 1e3;
    if (r == (ssize_t) sizeof(m)) g_hot_job.state = 2;
}

// Thread 0, after its CPU part of the node: reads the reply and writes the rows of the result.
static void ip540_hot_finish(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    (void) params;
    if (g_hot_job.state == 0 || g_hot_job.a.dst != dst) return;
    const struct ip540_hot_args * a = &g_hot_job.a;
    int ok = 0;
    struct ip540_msg m;
    if (g_hot_job.state == 2) {
        const int64_t tw = ggml_time_us();
        ssize_t r;
        do { r = recv(g_npu_fd, &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);
        g_hot_wait_ms += (ggml_time_us() - tw) / 1e3;
        ok = r == (ssize_t) sizeof(m) && m.status >= 0;
        if (!ok) ip540_off("hot expert dispatch failed");
    }
    const int64_t ts = ggml_time_us();
    if (ok) {
        const float * y = (const float *) (g_npu_shm + g_hot_job.off_y);
        const int rows = g_hot_job.rows;
        if (a->kind == 1) {
            for (int p = 0; p < g_hot_job.P; p++) {
                memcpy((char *) dst->data + g_hot_pairs[p].i1 * dst->nb[1] + (size_t) g_hot_pairs[p].i2 * dst->nb[2], y + (size_t) p * rows, (size_t) rows * sizeof(float));
            }
        } else {
            const int n_ff = rows / 2;
            const float limit = *(const float *) (dst->op_params + 1);
            if (n_ff > g_hot_tmp_cap) { free(g_hot_tmp); g_hot_tmp = malloc(sizeof(float) * (size_t) n_ff); g_hot_tmp_cap = g_hot_tmp ? n_ff : 0; }
            for (int p = 0; p < g_hot_job.P && g_hot_tmp; p++) {
                const float * up = y + (size_t) p * rows;
                float * out = (float *) ((char *) dst->data + g_hot_pairs[p].i1 * dst->nb[1] + (size_t) g_hot_pairs[p].i2 * dst->nb[2]);
                ggml_vec_silu_f32(n_ff, g_hot_tmp, up + n_ff);
                if (limit > 1e-6f) {
                    for (int j = 0; j < n_ff; j++) out[j] = MAX(-limit, MIN(limit, up[j])) * MIN(g_hot_tmp[j], limit);
                } else {
                    for (int j = 0; j < n_ff; j++) out[j] = up[j] * g_hot_tmp[j];
                }
            }
        }
        g_hot_runs++;
        g_hot_pairs_n += (uint64_t) g_hot_job.P;
        g_hot_dsp_ms += m.t[3];
        g_hot_ms += (ggml_time_us() - g_hot_job.t0) / 1e3;
    } else {
        // the CPU computes the pairs that were taken out, on this thread
        const struct ggml_tensor * w = a->w;
        for (int e = 0; e < a->n_as; e++) {
            if (g_hot_saved[e] <= 0) continue;
            const char * rmap = (const char *) a->rows + (size_t) e * a->stride * sizeof(struct ip540_rowmap);
            if (a->kind == 1) {
                if (!iqk_mul_mat_moe(w->ne[1], g_hot_saved[e], w->ne[0], a->src1->ne[1], w->type, (const char *) w->data + e * w->nb[2], w->nb[1],
                                     a->vec_dot_type, (const char *) a->wdata, a->row_size, (float *) dst->data, dst->nb[1], dst->nb[2], rmap, 0, 1)) GGML_ABORT("ip540: hot expert CPU path");
            } else {
                if (!iqk_moe_fused_up_gate(w->ne[1], g_hot_saved[e], w->ne[0], a->src1->ne[1], dst->op_params[0], w->type,
                                           (const char *) w->data + e * w->nb[2], (const char *) a->w2->data + e * a->w2->nb[2], w->nb[1],
                                           a->vec_dot_type, (const char *) a->wdata, a->row_size, NULL, NULL, (float *) dst->data, dst->nb[1], dst->nb[2], rmap,
                                           *(const float *) (dst->op_params + 1), *(const float *) (dst->op_params + 2), *(const float *) (dst->op_params + 3), 0, 1)) GGML_ABORT("ip540: hot expert CPU path");
            }
        }
        g_hot_cpu++;
    }
    g_hot_scatter_ms += (ggml_time_us() - ts) / 1e3;
    g_hot_job.state = 0;
}
'''
stub_head = "#else\nint ggml_ip540_enabled(void) { return 0; }\n"
assert s.count(stub_head) == 1
s = s.replace(stub_head, hot + stub_head + r'''int ggml_ip540_hot_add(const struct ggml_tensor * up, const struct ggml_tensor * gate, const struct ggml_tensor * down, const int * experts, int n, int want_type) {
    (void) up; (void) gate; (void) down; (void) experts; (void) n; (void) want_type; return 0;
}
static void ip540_hot_begin(const struct ip540_hot_args * a, struct ggml_compute_state_shared * shared) { (void) a; (void) shared; }
static void ip540_hot_send(void) {}
static void ip540_hot_finish(const struct ggml_compute_params * params, struct ggml_tensor * dst) { (void) params; (void) dst; }
''')

# the protocol copy in ggml.c gets the per-row product request
a = "    IP540_BYE    = 5,\n"
assert s.count(a) == 1
s = s.replace(a, a + "    IP540_RUNID  = 6, // see scripts/ip540/ip540_proto.h\n")

# the commit also reads the result for the stacks
a = "        g_npu_ready = 1;\n"
assert s.count(a) == 1
s = s.replace(a, "        ip540_hot_commit(ok);\n" + a)
a = "static void ip540_off(const char * why) {\n"
assert s.count(a) == 1
s = s.replace(a, "static void ip540_hot_commit(const int32_t * ok);\n\n" + a)
p.write_text(s)

# ---------------- llama.cpp ----------------
p = root / "src/llama.cpp"
s = p.read_text()
assert "ggml_ip540_hot_add" not in s
a = "        const int n_npu = ggml_ip540_commit();\n"
assert s.count(a) == 1
s = s.replace(a, r'''        if (const char * hot_file = getenv("IP540_HOT_FILE")) {
            const double hot_mb = getenv("IP540_HOT_MB") ? atof(getenv("IP540_HOT_MB")) : 1000.0;
            const int hot_max_k = getenv("IP540_HOT_MAX_K") ? atoi(getenv("IP540_HOT_MAX_K")) : 64;
            const bool q4 = getenv("IP540_HOT_TYPE") && std::string(getenv("IP540_HOT_TYPE")) == "q4_0";
            struct hot_row { std::string name; int expert; unsigned long long n; };
            std::vector<hot_row> rows;
            if (FILE * f = fopen(hot_file, "r")) {
                char name[256]; int e; unsigned long long n;
                while (fscanf(f, "%255s %d %llu", name, &e, &n) == 3) rows.push_back({name, e, n});
                fclose(f);
            }
            std::stable_sort(rows.begin(), rows.end(), [](const hot_row & x, const hot_row & y) { return x.n > y.n; });
            std::map<std::string, ggml_tensor *> by_name;
            for (auto & it : model.tensors_by_name) by_name[it.first] = it.second;
            std::map<std::string, std::vector<int>> pick;
            double used = 0;
            for (auto & r : rows) {
                if (r.n == 0) break;
                auto d = by_name.find(r.name);
                if (d == by_name.end() || !d->second->data || !ggml_backend_buffer_is_host(d->second->buffer)) continue;
                const double mb = 3.0 * d->second->ne[0] * d->second->ne[1] * (q4 ? 0.5625 : 1.0625) / 1048576.0;
                auto & v = pick[r.name];
                if ((int) v.size() >= hot_max_k) continue;
                if (used + mb > hot_mb) break;
                v.push_back(r.expert);
                used += mb;
            }
            int n_layers = 0, n_hot = 0;
            for (auto & it : pick) {
                const std::string base = it.first.substr(0, it.first.find("ffn_down_exps"));
                auto up = by_name.find(base + "ffn_up_exps.weight"), gate = by_name.find(base + "ffn_gate_exps.weight");
                if (up == by_name.end() || gate == by_name.end()) continue;
                std::sort(it.second.begin(), it.second.end());
                if (ggml_ip540_hot_add(up->second, gate->second, by_name[it.first], it.second.data(), (int) it.second.size(),
                                       q4 ? (int) GGML_TYPE_Q4_0 : (int) GGML_TYPE_Q8_0)) {
                    n_layers++;
                    n_hot += (int) it.second.size();
                }
            }
            LLAMA_LOG_INFO("%s: IP-540 hot experts: %d experts in %d layers sent (%.0f MB as %s) from %s\n", __func__, n_hot, n_layers, used, q4 ? "q4_0" : "q8_0", hot_file);
        }
''' + a)
for inc in ("#include <map>\n", "#include <algorithm>\n"):
    if inc not in s:
        first = s.index("#include ")
        s = s[:first] + inc + s[first:]
p.write_text(s)
print("patched", root)
