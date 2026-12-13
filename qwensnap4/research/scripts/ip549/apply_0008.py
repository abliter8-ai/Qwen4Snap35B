#!/usr/bin/env python3
"""IP-549 step 8c: the engine side of "more routed experts on the NPU" (patch 0008), on top of 0004 to 0007.
usage: apply_0008.py <source tree>
1. IP540_HOT_TYPE=q4_k: the hot stacks go up as Q4_K (IQ3_S experts without loss, see apply_npud_ip549.py).
2. The coprocessor can use more than one NPU session (one session maps about 3 GB). COMMIT gives 1 + session for each
   weight; the client maps one data buffer per session, and a product uses the buffer of its weight's session.
3. IP549_LAYER_SPLIT=a[,b]: the coprocessor keeps all the weights of a layer in one session (layers below a in session
   0, below b in session 1, the rest in the last). A switch between sessions costs about 11 ms on the NPU, so a session
   must not change inside a layer. The hot expert budget IP540_HOT_MB is then divided equally between the sessions.
4. All threads write the rows of a hot result (one thread took 4 ms for 8,000 pairs while the others waited).
5. IP540_HOT_TYPE=auto: a stack goes up in a type that holds its weights: IQ3_S as Q4_K (same values), Q4_K as it is,
   every other type as Q8_0. The hot set is then ranked by use per megabyte."""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def edit(rel, pairs):
    p = root / rel
    s = p.read_text()
    for old, new, count in pairs:
        assert s.count(old) == count, (rel, old[:70], s.count(old))
        s = s.replace(old, new)
    p.write_text(s)


llama = root / "src/llama.cpp"
if 'hot_type == "q4_k"' not in llama.read_text():
    edit("src/llama.cpp", [
        ("""            const bool q4 = getenv("IP540_HOT_TYPE") && std::string(getenv("IP540_HOT_TYPE")) == "q4_0";""",
         """            const std::string hot_type = getenv("IP540_HOT_TYPE") ? getenv("IP540_HOT_TYPE") : "q8_0";
            const bool q4 = hot_type == "q4_0" || hot_type == "q4_k";   // q4_k (IP-549): IQ3_S experts go up without loss
            const int hot_want = hot_type == "q4_k" ? (int) GGML_TYPE_Q4_K : q4 ? (int) GGML_TYPE_Q4_0 : (int) GGML_TYPE_Q8_0;""", 1),
        ("""                                       q4 ? (int) GGML_TYPE_Q4_0 : (int) GGML_TYPE_Q8_0)) {""",
         """                                       hot_want)) {""", 1),
        ("""used, q4 ? "q4_0" : "q8_0", hot_file);""", """used, hot_type.c_str(), hot_file);""", 1),
    ])
if "IP549_LAYER_SPLIT" not in llama.read_text():
    edit("src/llama.cpp", [
        ("""            double used = 0;
            for (auto & r : rows) {""",
         """            double used = 0;
            // IP-549: the coprocessor keeps a layer in one NPU session (IP549_LAYER_SPLIT); each session has its own budget
            std::vector<int> hot_split;
            if (const char * e = getenv("IP549_LAYER_SPLIT")) {
                for (const char * q = e; *q; ) { hot_split.push_back(atoi(q)); q = strchr(q, ','); if (!q) break; q++; }
            }
            auto hot_sess = [&hot_split](const std::string & name) {
                const size_t b = name.find("blk.");
                const int l = b == std::string::npos ? 0 : atoi(name.c_str() + b + 4);
                int s = 0;
                while (s < (int) hot_split.size() && l >= hot_split[s]) s++;
                return s;
            };
            std::vector<double> used_s(hot_split.size() + 1, 0.0);
            const double hot_mb_s = hot_mb / (double) (hot_split.size() + 1);
            for (auto & r : rows) {""", 1),
        ("""                if (used + mb > hot_mb) break;
                v.push_back(r.expert);
                used += mb;""",
         """                const int hs = hot_sess(r.name);
                if (used_s[hs] + mb > hot_mb_s) continue;
                v.push_back(r.expert);
                used += mb;
                used_s[hs] += mb;""", 1),
    ])

# 5. per-type copies ("auto"): the low 16 bits of want_type are the type of the up and gate stack, the high 16 bits that
#    of the down stack (0: the same)
edit("src/llama.cpp", [
    ("""            std::stable_sort(rows.begin(), rows.end(), [](const hot_row & x, const hot_row & y) { return x.n > y.n; });
            std::map<std::string, ggml_tensor *> by_name;
            for (auto & it : model.tensors_by_name) by_name[it.first] = it.second;
""",
     """            std::map<std::string, ggml_tensor *> by_name;
            for (auto & it : model.tensors_by_name) by_name[it.first] = it.second;
            // IP-549 "auto": the upload type of a stack by the type of its weights, and megabytes of one expert of a layer
            const bool hot_auto = hot_type == "auto";
            auto hot_want_of = [&](const ggml_tensor * t) {
                if (!hot_auto) return hot_want;
                return t->type == GGML_TYPE_IQ3_S || t->type == GGML_TYPE_Q4_K ? (int) GGML_TYPE_Q4_K : (int) GGML_TYPE_Q8_0;
            };
            auto hot_bytes = [](int want) { return want == (int) GGML_TYPE_Q4_K ? 0.625 : want == (int) GGML_TYPE_Q4_0 ? 0.5625 : 1.0625; };
            auto hot_expert_mb = [&](const std::string & down_name) {
                auto d = by_name.find(down_name);
                const std::string base = down_name.substr(0, down_name.find("ffn_down_exps"));
                auto u = by_name.find(base + "ffn_up_exps.weight");
                if (d == by_name.end() || u == by_name.end()) return 0.0;
                return (double) d->second->ne[0] * d->second->ne[1] * (2.0 * hot_bytes(hot_want_of(u->second)) + hot_bytes(hot_want_of(d->second))) / 1048576.0;
            };
            if (hot_auto) {
                std::map<std::string, double> mb_of;
                for (auto & r : rows) if (!mb_of.count(r.name)) mb_of[r.name] = hot_expert_mb(r.name);
                std::stable_sort(rows.begin(), rows.end(), [&mb_of](const hot_row & x, const hot_row & y) {
                    const double mx = mb_of[x.name], my = mb_of[y.name];
                    return (mx > 0 ? x.n / mx : 0.0) > (my > 0 ? y.n / my : 0.0);
                });
            } else {
                std::stable_sort(rows.begin(), rows.end(), [](const hot_row & x, const hot_row & y) { return x.n > y.n; });
            }
""", 1),
    ("""                const double mb = 3.0 * d->second->ne[0] * d->second->ne[1] * (q4 ? 0.5625 : 1.0625) / 1048576.0;
""", """                const double mb = hot_auto ? hot_expert_mb(r.name) : 3.0 * d->second->ne[0] * d->second->ne[1] * (q4 ? 0.5625 : 1.0625) / 1048576.0;
                if (mb <= 0) continue;
""", 1),
    ("""                                       hot_want)) {""",
     """                                       hot_auto ? (hot_want_of(up->second) | (hot_want_of(by_name[it.first]) << 16)) : hot_want)) {""", 1),
])

edit("ggml/src/ggml.c", [
    ("""                m.u = (uint64_t) n * 2 * ub; m.v = (uint64_t) want_type;""",
     """                m.u = (uint64_t) n * 2 * ub; m.v = (uint64_t) (want_type & 0xffff);""", 1),
    ("""                m.u = (uint64_t) n * db; m.v = (uint64_t) want_type;""",
     """                m.u = (uint64_t) n * db; m.v = (uint64_t) ((want_type >> 16) ? (want_type >> 16) : (want_type & 0xffff));""", 1),
    ("""static struct { const struct ggml_tensor * t; int id; int rows; int cols; int ok; } g_npu_w[IP540_HASH];""",
     """static struct { const struct ggml_tensor * t; int id; int rows; int cols; int ok; int sess; } g_npu_w[IP540_HASH];""", 1),
    ("""    const struct ggml_tensor * x;
    int n_tokens, cols;
    int done;
};""", """    const struct ggml_tensor * x;
    int n_tokens, cols;
    int done;
    int sess;                           // IP-549: the NPU session of the group's weights and its data buffer
    uint8_t * base;
    size_t base_size;
};""", 1),
    ("""            if (g_npu_w[k].t) {
                g_npu_w[k].ok = ok[g_npu_w[k].id] != 0;
                n += g_npu_w[k].ok;
            }
        }
        ip540_hot_commit(ok);""",
     """            if (g_npu_w[k].t) {
                const int o = ok[g_npu_w[k].id];
                g_npu_w[k].ok = o > 0 && o <= IP549_MAX_SESS;
                g_npu_w[k].sess = g_npu_w[k].ok ? o - 1 : 0;
            }
        }
        ip540_hot_commit(ok);
        // IP-549: a weight in an extra session needs the data buffer of that session (ok[] is in the shm region; the
        // IOBUF exchange does not write there)
        for (int k = 0; k < IP540_HASH; k++) {
            if (g_npu_w[k].t && g_npu_w[k].ok) {
                if (g_npu_w[k].sess > 0 && !ip549_sess_io(g_npu_w[k].sess)) g_npu_w[k].ok = 0;
                n += g_npu_w[k].ok;
            }
        }""", 1),
    ("""        if (!g || g->x != x || g->n >= IP540_MAX_GROUP || g->off[1 + g->n] + yb > IP540_DATA_SIZE) {
            if (xb + yb > IP540_DATA_SIZE) continue;""",
     """        const int ws = g_npu_w[k].sess;
        uint8_t * const wbase = ws > 0 ? g_npu_io_s[ws] : IP540_DATA;
        const size_t wsize = ws > 0 ? g_npu_io_s_size[ws] : IP540_DATA_SIZE;
        if (!g || g->x != x || g->sess != ws || g->n >= IP540_MAX_GROUP || g->off[1 + g->n] + yb > wsize) {
            if (!wbase || xb + yb > wsize) continue;""", 1),
    ("""            g->off[1] = xb; // the first output starts after the input
""", """            g->off[1] = xb; // the first output starts after the input
            g->sess = ws; g->base = wbase; g->base_size = wsize;
""", 1),
    ("""            memcpy(IP540_DATA + g->off[0], node->src[1]->data, (size_t) g->cols * g->n_tokens * sizeof(float));""",
     """            memcpy(g->base + g->off[0], node->src[1]->data, (size_t) g->cols * g->n_tokens * sizeof(float));""", 1),
    ("""            m.op = IP540_RUN;
            m.d = g_npu_io ? 1 : 0;""", """            m.op = IP540_RUN;
            m.d = g->sess > 0 || g_npu_io ? 1 : 0;""", 1),
    ("""    memcpy(node->data, IP540_DATA + g->off[1 + slot], (size_t) node->ne[0] * node->ne[1] * sizeof(float));""",
     """    memcpy(node->data, g->base + g->off[1 + slot], (size_t) node->ne[0] * node->ne[1] * sizeof(float));""", 1),
    ("""static size_t   g_npu_io_size = 0;
""",
     """static size_t   g_npu_io_size = 0;
#define IP549_MAX_SESS 4
static uint8_t * g_npu_io_s[IP549_MAX_SESS];      // IP-549: data buffers of the extra NPU sessions (stacks of routed experts)
static size_t   g_npu_io_s_size[IP549_MAX_SESS];
""", 1),
    ("""static void ip540_io_setup(void) {
""", """static void ip540_io_setup_sess(int sess) {
""", 1),
    ("""    m.op = IP540_IOBUF;
    m.a = (uint32_t) mb;
""", """    m.op = IP540_IOBUF;
    m.a = (uint32_t) mb;
    m.b = (uint32_t) sess;
""", 1),
    ("""    g_npu_io = (uint8_t *) io;
    g_npu_io_size = (size_t) m.u;
    fprintf(stderr, "ip540: data buffer on the NPU mapped, %.0f MB\\n", (double) g_npu_io_size / 1048576.0);
}
""", """    if (sess == 0) { g_npu_io = (uint8_t *) io; g_npu_io_size = (size_t) m.u; }
    else { g_npu_io_s[sess] = (uint8_t *) io; g_npu_io_s_size[sess] = (size_t) m.u; }
    fprintf(stderr, "ip540: data buffer on the NPU mapped, %.0f MB (session %d)\\n", (double) m.u / 1048576.0, sess);
}
static void ip540_io_setup(void) { ip540_io_setup_sess(0); }
// Maps the data buffer of an extra session once. Returns 1 when it is there.
static int ip549_sess_io(int s) {
    static int tried[IP549_MAX_SESS];
    if (s <= 0 || s >= IP549_MAX_SESS) return 0;
    if (!tried[s]) { tried[s] = 1; ip540_io_setup_sess(s); }
    return g_npu_io_s[s] != NULL;
}
""", 1),
    ("""    int wid[2];                        // stacks: [up; gate], down
""", """    int wid[2];                        // stacks: [up; gate], down
    int sess[2];                       // IP-549: the NPU session of each stack
""", 1),
    ("""    size_t off_ix, off_x, off_y;
    int64_t t0;
} g_hot_job;""", """    size_t off_ix, off_x, off_y;
    int64_t t0;
    uint8_t * base;                    // IP-549: the data buffer of the stack's session
    int io;
} g_hot_job;""", 1),
    ("""    int n = 0, e = 0;
    for (int l = 0; l < g_hot_n; l++) {
        g_hot[l].ok = ok[g_hot[l].wid[0]] != 0 && ok[g_hot[l].wid[1]] != 0;
        if (g_hot[l].ok) { n++; e += g_hot[l].n_hot; }
    }
    if (g_hot_n) fprintf(stderr, "ip540: hot experts on the NPU: %d in %d layers (%d layers sent)\\n", e, n, g_hot_n);""",
     """    int n = 0, e = 0, n_ext = 0;
    for (int l = 0; l < g_hot_n; l++) {
        const int o0 = ok[g_hot[l].wid[0]], o1 = ok[g_hot[l].wid[1]];
        g_hot[l].ok = o0 > 0 && o1 > 0 && o0 <= IP549_MAX_SESS && o1 <= IP549_MAX_SESS;
        g_hot[l].sess[0] = g_hot[l].ok ? o0 - 1 : 0;
        g_hot[l].sess[1] = g_hot[l].ok ? o1 - 1 : 0;
    }
    for (int l = 0; l < g_hot_n; l++) {
        for (int k = 0; k < 2 && g_hot[l].ok; k++) {
            if (g_hot[l].sess[k] > 0 && !ip549_sess_io(g_hot[l].sess[k])) g_hot[l].ok = 0;
        }
        if (g_hot[l].ok) { n++; e += g_hot[l].n_hot; n_ext += g_hot[l].sess[0] > 0; }
    }
    if (g_hot_n) fprintf(stderr, "ip540: hot experts on the NPU: %d in %d layers (%d layers sent, %d in extra sessions)\\n", e, n, g_hot_n, n_ext);""", 1),
    ("""    if (off_y + (size_t) P * rows * 4 > IP540_DATA_SIZE) return;
""", """    const int sess = L->sess[a->kind];
    uint8_t * const base = sess > 0 ? g_npu_io_s[sess] : IP540_DATA;
    const size_t base_size = sess > 0 ? g_npu_io_s_size[sess] : IP540_DATA_SIZE;
    if (!base || off_y + (size_t) P * rows * 4 > base_size) return;
    g_hot_job.base = base;
    g_hot_job.io = sess > 0 || g_npu_io ? 1 : 0;
""", 1),
    ("""    int32_t * ix = (int32_t *) (IP540_DATA + g_hot_job.off_ix);
    float * x = (float *) (IP540_DATA + g_hot_job.off_x);""",
     """    int32_t * ix = (int32_t *) (g_hot_job.base + g_hot_job.off_ix);
    float * x = (float *) (g_hot_job.base + g_hot_job.off_x);""", 1),
    ("""    m.op = IP540_RUNID;
    m.d = g_npu_io ? 1 : 0;""", """    m.op = IP540_RUNID;
    m.d = g_hot_job.io;""", 1),
    ("""        const float * y = (const float *) (IP540_DATA + g_hot_job.off_y);""",
     """        const float * y = (const float *) (g_hot_job.base + g_hot_job.off_y);""", 1),
    ("""    uint8_t * base;                    // IP-549: the data buffer of the stack's session
    int io;
} g_hot_job;""", """    uint8_t * base;                    // IP-549: the data buffer of the stack's session
    int io;
    int ok;                            // IP-549: the reply was read and is good
    double dsp_ms;
} g_hot_job;""", 1),
    ("""static void ip540_hot_finish(const struct ggml_compute_params * params, struct ggml_tensor * dst);
""", """static void ip540_hot_finish(const struct ggml_compute_params * params, struct ggml_tensor * dst);
static void ip549_hot_finish_mt(const struct ggml_compute_params * params, struct ggml_tensor * dst);
""", 1),
    ("""                ggml_compute_forward_mul_mat_id(params, tensor);
                if (params->ith == 0) ip540_hot_finish(params, tensor);""",
     """                ggml_compute_forward_mul_mat_id(params, tensor);
                ip549_hot_finish_mt(params, tensor);""", 1),
    ("""                ggml_compute_forward_mul_mat_id_up_gate(params, tensor);
                if (params->ith == 0) ip540_hot_finish(params, tensor);""",
     """                ggml_compute_forward_mul_mat_id_up_gate(params, tensor);
                ip549_hot_finish_mt(params, tensor);""", 1),
    ("""#else
int ggml_ip540_enabled(void) { return 0; }""",
     """// IP-549: the end of a hot job with all threads. Thread 0 reads the reply; then each thread writes its share of the
// rows. Every thread of the node calls this after the node's own work. IP549_HOT_FINISH_1T=1 gives the old path.
static void ip549_hot_finish_mt(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (g_hot_job.state == 0 || g_hot_job.a.dst != dst) return;
    static int one_thread = -1;
    if (one_thread < 0) { const char * e = getenv("IP549_HOT_FINISH_1T"); one_thread = e && e[0] == '1'; }
    const struct ip540_hot_args * a = &g_hot_job.a;
    const int rows = g_hot_job.rows, P = g_hot_job.P, n_ff = rows / 2;
    if (one_thread || params->nth < 2 || (a->kind == 0 && n_ff > 1024)) {
        if (params->ith == 0) ip540_hot_finish(params, dst);
        return;
    }
    if (params->ith == 0) {
        g_hot_job.ok = 0;
        if (g_hot_job.state == 2) {
            struct ip540_msg m;
            const int64_t tw = ggml_time_us();
            ssize_t r;
            do { r = recv(g_npu_fd, &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);
            g_hot_wait_ms += (ggml_time_us() - tw) / 1e3;
            g_hot_job.ok = r == (ssize_t) sizeof(m) && m.status >= 0;
            if (g_hot_job.ok) g_hot_job.dsp_ms = m.t[3];
            else ip540_off("hot expert dispatch failed");
        }
    }
    ggml_barrier(params->shared);
    const int64_t ts = ggml_time_us();
    if (g_hot_job.ok) {
        const float * y = (const float *) (g_hot_job.base + g_hot_job.off_y);
        const int p0 = (int) ((int64_t) P * params->ith / params->nth), p1 = (int) ((int64_t) P * (params->ith + 1) / params->nth);
        if (a->kind == 1) {
            for (int p = p0; p < p1; p++) {
                memcpy((char *) dst->data + g_hot_pairs[p].i1 * dst->nb[1] + (size_t) g_hot_pairs[p].i2 * dst->nb[2], y + (size_t) p * rows, (size_t) rows * sizeof(float));
            }
        } else {
            float tmp[1024];
            const float limit = *(const float *) (dst->op_params + 1);
            for (int p = p0; p < p1; p++) {
                const float * up = y + (size_t) p * rows;
                float * out = (float *) ((char *) dst->data + g_hot_pairs[p].i1 * dst->nb[1] + (size_t) g_hot_pairs[p].i2 * dst->nb[2]);
                ggml_vec_silu_f32(n_ff, tmp, up + n_ff);
                if (limit > 1e-6f) {
                    for (int j = 0; j < n_ff; j++) out[j] = MAX(-limit, MIN(limit, up[j])) * MIN(tmp[j], limit);
                } else {
                    for (int j = 0; j < n_ff; j++) out[j] = up[j] * tmp[j];
                }
            }
        }
    } else if (params->ith == 0) {
        g_hot_job.state = 1;             // not sent, or the reply was bad: the CPU computes the pairs on this thread
        ip540_hot_finish(params, dst);
    }
    ggml_barrier(params->shared);
    if (params->ith == 0 && g_hot_job.ok) {
        g_hot_runs++;
        g_hot_pairs_n += (uint64_t) P;
        g_hot_dsp_ms += g_hot_job.dsp_ms;
        g_hot_ms += (ggml_time_us() - g_hot_job.t0) / 1e3;
        g_hot_scatter_ms += (ggml_time_us() - ts) / 1e3;
        g_hot_job.state = 0;
    }
}
#else
static void ip549_hot_finish_mt(const struct ggml_compute_params * params, struct ggml_tensor * dst) { (void) params; (void) dst; }
int ggml_ip540_enabled(void) { return 0; }""", 1),
])
print("0008 applied")
