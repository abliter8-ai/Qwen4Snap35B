#include "../llama-build-context.h"
#include "../llama-model.h"
#include "../llama-context.h"
#include "../llama-delta-net.h"
#include "../llama-spec-features-dflash.h"

#include <optional>
#include <algorithm>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

// IP-549 step 21: while build_qwen4exp builds one half of a prompt block: the block's token count and the half's first token
static int32_t g_ip549_full_n = 0;
static int32_t g_ip549_t0     = 0;

static bool ip549_noop_op(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

static bool ip549_product_op(const ggml_tensor * t) {
    return t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID ||
           t->op == GGML_OP_MOE_FUSED_UP_GATE || t->op == GGML_OP_FUSED_UP_GATE;
}

// the index after the end of the next run of products from k (the end of the list when none follows). View nodes
// between products belong to the run (the weights of a product pair can be views of one merged weight).
static int ip549_run_end(const std::vector<ggml_tensor *> & L, int k) {
    const int n = (int) L.size();
    while (k < n && !ip549_product_op(L[k])) k++;
    int e = k;
    while (k < n && (ip549_product_op(L[k]) || ip549_noop_op(L[k]))) {
        k++;
        if (ip549_product_op(L[k - 1])) e = k;
    }
    return e;
}

// Merge the node lists of half A (nodes[a0, a1)) and half B (nodes[a1, b1)) in place. a_bar and b_bar are the first
// nodes of the split layer in each list (a_bar = nA and b_bar = 0 without a split).
static void ip549_merge_halves(ggml_cgraph * gf, int a0, int a1, int b1, int a_bar, int b_bar) {
    const int nA = a1 - a0, nB = b1 - a1;
    std::vector<ggml_tensor *> A(gf->nodes + a0, gf->nodes + a1), B(gf->nodes + a1, gf->nodes + b1);
    std::unordered_map<const ggml_tensor *, int> posA, lastW, lastR;
    auto root = [](const ggml_tensor * t) -> const ggml_tensor * { return t->view_src ? t->view_src : t; };
    for (int i = 0; i < nA; ++i) {
        const ggml_tensor * t = A[i];
        posA[t] = i;
        if (t->view_src && !ip549_noop_op(t)) lastW[t->view_src] = i;
        for (int k = 0; k < GGML_MAX_SRC; ++k) if (t->src[k]) lastR[root(t->src[k])] = i;
    }
    auto need = [&](const ggml_tensor * t) {
        int d = -1;
        auto upd = [&](const std::unordered_map<const ggml_tensor *, int> & m, const ggml_tensor * key) {
            auto it = m.find(key);
            if (it != m.end() && it->second > d) d = it->second;
        };
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * s = t->src[k];
            if (!s) continue;
            upd(posA, s); upd(posA, root(s)); upd(lastW, root(s));
        }
        if (t->view_src) {
            upd(posA, t->view_src); upd(lastW, t->view_src);
            if (!ip549_noop_op(t)) upd(lastR, t->view_src);
        }
        return d;
    };
    std::vector<ggml_tensor *> out;
    out.reserve(nA + nB);
    int i = 0, j = 0, turns = 0, forced = 0;
    while (i < nA || j < nB) {
        // A: up to the end of its next run of products; not into the split layer while B is below it
        if (i < nA && !(i >= a_bar && j < b_bar)) {
            int e = ip549_run_end(A, i);
            if (i < a_bar && e > a_bar && j < b_bar) e = a_bar;
            while (i < e) out.push_back(A[i++]);
        }
        // B: its next run, after every A node it depends on
        if (j < nB) {
            int e = ip549_run_end(B, j);
            if (j < b_bar && e > b_bar) e = b_bar;   // B leaves the layers below the split before A enters it
            int d = -1;
            for (int k = j; k < e; ++k) d = std::max(d, need(B[k]));
            if (d >= i) {
                if (d >= a_bar && j < b_bar) {
                    for (int k = j; k < e; ++k) {
                        const int dk = need(B[k]);
                        if (dk < a_bar) continue;
                        fprintf(stderr, "ip549-pipe2: B node %d %s (%s) needs A node %d %s (%s); srcs:", k, B[k]->name, ggml_op_name(B[k]->op),
                                dk, A[dk]->name, ggml_op_name(A[dk]->op));
                        for (int q = 0; q < GGML_MAX_SRC; ++q) if (B[k]->src[q]) fprintf(stderr, " [%s %s root %s]", B[k]->src[q]->name,
                                ggml_op_name(B[k]->src[q]->op), root(B[k]->src[q])->name);
                        fprintf(stderr, " view_src %s\n", B[k]->view_src ? B[k]->view_src->name : "-");
                        break;
                    }
                    GGML_ABORT("ip549: half B waits for half A past the layer split");
                }
                int ea = i;
                while (ea <= d) ea = ip549_run_end(A, ea);
                if (i < a_bar && ea > a_bar && j < b_bar) ea = std::max(d + 1, a_bar);
                while (i < ea) out.push_back(A[i++]);
                forced++;
            }
            while (j < e) out.push_back(B[j++]);
        }
        turns++;
    }
    GGML_ASSERT((int) out.size() == nA + nB);
    std::copy(out.begin(), out.end(), gf->nodes + a0);
    static const bool dbg = getenv("IP549_PIPE2_DEBUG") != nullptr;
    if (dbg) {
        fprintf(stderr, "ip549-pipe2: merged %d + %d nodes in %d turns (%d with half A moved on first), barrier %d/%d\n",
                nA, nB, turns, forced, a_bar, b_bar);
    }
}

// Costs per node for the scheduled merge (IP549_PIPE2_COSTS=<file>): lines "op<TAB>weight<TAB>type<TAB>microseconds per
// call" in the keys of the node profile (IP540_PROF), measured on 1,024-token blocks of the served profile.
static const std::unordered_map<std::string, double> & ip549_costs() {
    static std::unordered_map<std::string, double> m;
    static bool loaded = false;
    if (!loaded) {
        loaded = true;
        const char * path = getenv("IP549_PIPE2_COSTS");
        FILE * f = path ? fopen(path, "r") : nullptr;
        if (f) {
            char line[512];
            while (fgets(line, sizeof line, f)) {
                char * last = strrchr(line, '\t');
                if (!last) continue;
                *last = 0;
                m[line] = atof(last + 1);
            }
            fclose(f);
        }
    }
    return m;
}

static std::string ip549_cost_key(const ggml_tensor * node) {
    const char * leaf = ""; const char * lt = "";
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * s = node->src[i];
        if (!s) continue;
        if (!strncmp(s->name, "blk.", 4) || !strncmp(s->name, "output", 6) || !strncmp(s->name, "token_embd", 10)) {
            leaf = s->name; lt = ggml_type_name(s->type);
            if (!strncmp(leaf, "blk.", 4)) { leaf += 4; while (*leaf >= '0' && *leaf <= '9') leaf++; if (*leaf == '.') leaf++; }
            break;
        }
    }
    return std::string(ggml_op_desc(node)) + "\t" + leaf + "\t" + lt;
}

// The scheduled merge: at each end of a run of products, simulate the next chunk of each half against one in-order NPU
// queue (a dense NPU product is sent and read at its first reader; a routed-expert node sends its hot job and runs its
// CPU part meanwhile) and emit the chunk that waits less. On a tie half A goes on, up to IP549_PIPE2_LEAD layers
// (default 1) ahead of half B. B still waits for the A nodes it depends on, and the layer split holds as above.
static bool ip549_merge_sched(ggml_cgraph * gf, int a0, int a1, int b1, int a_bar, int b_bar,
        const std::vector<int> & la, const std::vector<int> & lb) {
    const auto & costs = ip549_costs();
    if (costs.empty()) return false;
    static const int    max_lead = getenv("IP549_PIPE2_LEAD") ? atoi(getenv("IP549_PIPE2_LEAD")) : 1;
    static const double disp_us  = getenv("IP549_PIPE2_DISP_US") ? atof(getenv("IP549_PIPE2_DISP_US")) : 80.0;
    static const double hot_us   = getenv("IP549_PIPE2_HOT_US") ? atof(getenv("IP549_PIPE2_HOT_US")) : 7000.0;
    // the region plan of step 12: a group's outputs must be read before the product of the second group after it on its
    // coprocessor (next_i0), so at most IP549_PIPE2_GROUPS (default 1) other NPU groups go between a product and its reader
    static const int    max_groups = getenv("IP549_PIPE2_GROUPS") ? atoi(getenv("IP549_PIPE2_GROUPS")) : 1;
    static std::vector<std::string> npu_w;
    static bool npu_w_init = false;
    if (!npu_w_init) {
        npu_w_init = true;
        const char * e = getenv("IP540_NPU_WEIGHTS");
        std::string all = e ? e : "";
        size_t p = 0;
        while (p < all.size()) {
            size_t q = all.find(',', p);
            if (q == std::string::npos) q = all.size();
            if (q > p) npu_w.push_back(all.substr(p, q - p));
            p = q + 1;
        }
    }
    auto ends_with = [](const char * s, const std::string & suf) {
        const size_t n = strlen(s);
        return n >= suf.size() && !strcmp(s + n - suf.size(), suf.c_str());
    };
    const int nA = a1 - a0, nB = b1 - a1, N = nA + nB;
    std::vector<ggml_tensor *> A(gf->nodes + a0, gf->nodes + a1), B(gf->nodes + a1, gf->nodes + b1);
    auto node_at = [&](int g) { return g < nA ? A[g] : B[g - nA]; };
    auto root = [](const ggml_tensor * t) -> const ggml_tensor * { return t->view_src ? t->view_src : t; };
    // the dependencies of B on A, as in ip549_merge_halves
    std::unordered_map<const ggml_tensor *, int> posA, lastW, lastR;
    for (int i = 0; i < nA; ++i) {
        const ggml_tensor * t = A[i];
        posA[t] = i;
        if (t->view_src && !ip549_noop_op(t)) lastW[t->view_src] = i;
        for (int k = 0; k < GGML_MAX_SRC; ++k) if (t->src[k]) lastR[root(t->src[k])] = i;
    }
    std::vector<int> needB(nB, -1);
    for (int j = 0; j < nB; ++j) {
        const ggml_tensor * t = B[j];
        int d = -1;
        auto upd = [&](const std::unordered_map<const ggml_tensor *, int> & m, const ggml_tensor * key) {
            auto it = m.find(key);
            if (it != m.end() && it->second > d) d = it->second;
        };
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * s = t->src[k];
            if (!s) continue;
            upd(posA, s); upd(posA, root(s)); upd(lastW, root(s));
        }
        if (t->view_src) {
            upd(posA, t->view_src); upd(lastW, t->view_src);
            if (!ip549_noop_op(t)) upd(lastR, t->view_src);
        }
        needB[j] = d;
    }
    // costs, kinds (0 CPU, 1 NPU product, 2 routed experts with a hot job) and the NPU products each node reads
    std::vector<double> cpu(N, 5.0), npu(N, 0.0);
    std::vector<int> kind(N, 0);
    std::unordered_map<const ggml_tensor *, int> prod;
    int n_miss = 0;
    for (int g = 0; g < N; ++g) {
        const ggml_tensor * t = node_at(g);
        if (ip549_noop_op(t)) { cpu[g] = 0.0; continue; }
        auto it = costs.find(ip549_cost_key(t));
        if (it != costs.end()) cpu[g] = it->second; else n_miss++;
        if (t->op == GGML_OP_MUL_MAT && t->src[0]) {
            for (const auto & suf : npu_w) {
                if (ends_with(t->src[0]->name, suf)) { kind[g] = 1; npu[g] = cpu[g]; cpu[g] = disp_us; prod[t] = g; break; }
            }
        } else if ((t->op == GGML_OP_MOE_FUSED_UP_GATE || t->op == GGML_OP_MUL_MAT_ID) && t->src[0] && strstr(t->src[0]->name, "_exps")) {
            kind[g] = 2; npu[g] = hot_us;
        }
    }
    std::vector<std::vector<int>> rd(N);
    for (int g = 0; g < N; ++g) {
        const ggml_tensor * t = node_at(g);
        if (ip549_noop_op(t)) continue;   // views read no data: their readers resolve to the product through the root
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (!t->src[k]) continue;
            auto it = prod.find(root(t->src[k]));
            if (it != prod.end() && it->second != g) rd[g].push_back(it->second);
        }
    }
    std::vector<int> layA(nA + 1, 1 << 20), layB(nB + 1, 1 << 20);
    for (int i = 0, k = 0; i < nA; ++i) { while (k + 1 < (int) la.size() && a0 + i >= la[k + 1]) k++; layA[i] = k; }
    for (int j = 0, k = 0; j < nB; ++j) { while (k + 1 < (int) lb.size() && a1 + j >= lb[k + 1]) k++; layB[j] = k; }
    std::vector<double> done(N, 0.0);
    double t = 0.0, qf = 0.0, idle_all = 0.0;
    auto sim = [&](int g0, int g1, bool commit) {
        double tt = t, qq = qf, idle = 0.0;
        std::vector<std::pair<int, double>> loc;
        for (int g = g0; g < g1; ++g) {
            double w = tt;
            for (int p : rd[g]) {
                double d = done[p];
                for (const auto & x : loc) if (x.first == p) { d = x.second; break; }
                w = std::max(w, d);
            }
            idle += w - tt; tt = w;
            if (kind[g] == 1) {
                const double d = std::max(tt, qq) + npu[g];
                qq = d; loc.push_back({g, d}); tt += cpu[g];
            } else if (kind[g] == 2) {
                const double f = std::max(tt, qq) + npu[g];
                qq = f; tt = std::max(tt + cpu[g], f);
            } else {
                tt += cpu[g];
            }
        }
        if (commit) {
            t = tt; qf = qq; idle_all += idle;
            for (const auto & x : loc) done[x.first] = x.second;
        }
        return idle;
    };
    // NPU groups sent whose first reader is not yet emitted: (group number, products)
    std::vector<std::pair<int, std::vector<int>>> pend;
    int ng = 0, n_illegal = 0;
    // a chunk [g0, g1) is legal when its NPU group (if it sends one) leaves every pending group that the chunk does not
    // read at most max_groups groups behind
    auto legal = [&](int g0, int g1) {
        bool sends = false;
        for (int g = g0; g < g1; ++g) if (kind[g] == 1) { sends = true; break; }
        if (!sends) return true;
        for (const auto & e : pend) {
            bool read = false;
            for (int g = g0; g < g1 && !read; ++g) {
                if (kind[g] == 1) break;   // the reader must come before the chunk's own products
                for (int p : rd[g]) if (std::find(e.second.begin(), e.second.end(), p) != e.second.end()) { read = true; break; }
            }
            if (!read && ng - e.first > max_groups) return false;
        }
        return true;
    };
    auto commit_pend = [&](int g0, int g1) {
        std::vector<int> sent;
        for (int g = g0; g < g1; ++g) {
            for (int p : rd[g]) {
                for (size_t q = 0; q < pend.size(); ++q) {
                    if (std::find(pend[q].second.begin(), pend[q].second.end(), p) != pend[q].second.end()) { pend.erase(pend.begin() + q); break; }
                }
            }
            if (kind[g] == 1) sent.push_back(g);
        }
        if (!sent.empty()) { pend.push_back({ng, sent}); ng++; }
    };
    std::vector<ggml_tensor *> out;
    out.reserve(N);
    int i = 0, j = 0, turnsA = 0, turnsB = 0;
    while (i < nA || j < nB) {
        bool okA = i < nA && !(i >= a_bar && j < b_bar);
        int eA = i;
        if (okA) { eA = ip549_run_end(A, i); if (i < a_bar && eA > a_bar && j < b_bar) eA = a_bar; }
        bool okB = j < nB;
        int eB = j;
        if (okB) {
            eB = ip549_run_end(B, j);
            if (j < b_bar && eB > b_bar) eB = b_bar;
            int d = -1;
            for (int k = j; k < eB; ++k) d = std::max(d, needB[k]);
            if (d >= i) okB = false;
        }
        GGML_ASSERT((okA || okB) && "ip549: no half can go on");
        bool pickA;
        if (!okB) pickA = true;
        else if (!okA) pickA = false;
        else {
            const int lead = layA[i] - layB[j];
            const bool lA = legal(i, eA), lB = legal(nA + j, nA + eB);
            if (lA != lB) { pickA = lA; n_illegal++; }
            else if (lead > max_lead) pickA = false;
            else {
                const double iA = sim(i, eA, false), iB = sim(nA + j, nA + eB, false);
                if (iA + 20.0 < iB) pickA = true;
                else if (iB + 20.0 < iA) pickA = false;
                else pickA = lead < max_lead;
            }
        }
        if (pickA) { sim(i, eA, true); commit_pend(i, eA); while (i < eA) out.push_back(A[i++]); turnsA++; }
        else       { sim(nA + j, nA + eB, true); commit_pend(nA + j, nA + eB); while (j < eB) out.push_back(B[j++]); turnsB++; }
    }
    GGML_ASSERT((int) out.size() == N);
    std::copy(out.begin(), out.end(), gf->nodes + a0);
    static const char * dump = getenv("IP549_PIPE2_DUMP");
    static int dumped = 0;
    if (dump && !dumped++) {
        // the merged order: position, half, kind, noop, op, name, src1 of a product, and the products each node reads
        std::unordered_map<const ggml_tensor *, int> gid;
        for (int g = 0; g < N; ++g) gid[node_at(g)] = g;
        FILE * f = fopen(dump, "w");
        if (f) {
            for (int k = 0; k < N; ++k) {
                const ggml_tensor * t = out[k];
                const int g = gid[t];
                fprintf(f, "%d\t%d\t%c\t%d\t%d\t%s\t%s\t%p\t", k, g, g < nA ? 'A' : 'B', kind[g], ip549_noop_op(t) ? 1 : 0,
                        ggml_op_desc(t), t->name, (void *) (t->op == GGML_OP_MUL_MAT ? t->src[1] : nullptr));
                for (int q : rd[g]) fprintf(f, "%d,", q);
                fprintf(f, "\n");
            }
            fclose(f);
        }
    }
    static const bool dbg = getenv("IP549_PIPE2_DEBUG") != nullptr;
    if (dbg) {
        double t_seq = 0.0;
        for (int g = 0; g < N; ++g) t_seq += kind[g] == 1 ? cpu[g] + npu[g] : kind[g] == 2 ? std::max(cpu[g], npu[g]) : cpu[g];
        fprintf(stderr, "ip549-pipe2: scheduled %d + %d nodes, turns A %d B %d (%d set by the region rule), %d NPU groups, simulated %.1f ms (cores waiting %.1f ms) against %.1f ms in sequence, %d nodes without a cost\n",
                nA, nB, turnsA, turnsB, n_illegal, ng, t / 1e3, idle_all / 1e3, t_seq / 1e3, n_miss);
    }
    return true;
}

static ggml_tensor * qwen4exp_grouped_rms(
        ggml_context        * ctx0,
        const llama_hparams & hparams,
        ggml_tensor         * x,
        ggml_tensor         * w,
        int32_t               hc_dim,
        int32_t               nt) {
    ggml_tensor * t = ggml_reshape_2d(ctx0, x, hc_dim, nt);
    return ggml_fused_grouped_rms_norm(ctx0, t, w, hparams.f_norm_rms_eps, hc_dim / x->ne[0]);
}

// the low-rank down/up pair is a gate over the normalized streams, not a mixing matrix
static ggml_tensor * qwen4exp_hc_mix(
        ggml_context      * ctx0,
        llama_context     & lctx,
        ggml_cgraph       * gf,
        const llama_hparams & hparams,
        ggml_tensor       * x,
        ggml_tensor       * w_norm,
        ggml_tensor       * w_down,
        ggml_tensor       * w_up,
        ggml_tensor       * w_inject,
        ggml_tensor      ** inject,
        int32_t             n_embd,
        int                 il,
        const llm_build_cb & cb) {
    const int32_t hc     = hparams.dsv4_hc_mult;
    const int32_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    ggml_tensor * xn = qwen4exp_grouped_rms(ctx0, hparams, x, w_norm, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = llm_build_context::llm_build_lora_mm(lctx, ctx0, w_down, xn);
    cb(lo, "mix_down", il);
    if (inject) {
        *inject = llm_build_context::llm_build_lora_mm(lctx, ctx0, w_inject, xn);
        cb(*inject, "hc_inject", il);
        ggml_build_forward_expand(gf, lo);
        ggml_build_forward_expand(gf, *inject);
    }
    lo = ggml_scale(ctx0, lo, 1.0f / (float) hc);
    cb(lo, "mix_down_scaled", il);
    lo = ggml_silu(ctx0, lo);
    cb(lo, "mix_down_silu", il);
    auto up = llm_build_context::llm_build_lora_mm(lctx, ctx0, w_up, lo);
    cb(up, "mix_up", il);

    auto mixed = ggml_multi_add_unary_scale(ctx0, up, xn, hc, 1.0f / (float) hc, GGML_UNARY_OP_SIGMOID);
    cb(mixed, "mixed", il);

    return mixed;
}

// the factor of two centers the weights on one, so an untrained injection is a plain
// residual add
static ggml_tensor * qwen4exp_hc_combine(
        ggml_context        * ctx0,
        const llama_hparams & hparams,
        ggml_tensor         * residual,
        ggml_tensor         * block_out,
        ggml_tensor         * inject,
        int32_t               n_embd,
        int                   il,
        const llm_build_cb  & cb) {
    const int32_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    auto inject_scaled = ggml_scale(ctx0, inject, 1.0f / (float) hc);
    cb(inject_scaled, "inject_s", il);
    ggml_tensor * w = ggml_sigmoid(ctx0, inject_scaled);
    w = ggml_scale(ctx0, w, 2.0f);
    cb(w, "hc_w", il);
    w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

    ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);

    ggml_tensor * cur = ggml_fma(ctx0, residual, b, w);
    cb(cur, "hc_combine", il);

    return cur;
}

//   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
//
// the (K-1)*dilation positions reached back live in the tail of this layer's state row.
// Prepending them puts every tap inside the tensor, so none needs a pad or a range test
static ggml_tensor * qwen4exp_ple_conv(
        ggml_context        * ctx0,
        ggml_cgraph         * gf,
        const llama_hparams & hparams,
        const llama_model   & model,
        ggml_tensor         * state_all,
        ggml_tensor         * xt,          // [n_tokens, hc_dim]
        int32_t               hc_dim,
        int32_t               n_tokens,
        uint32_t              slot,
        bool                  reset,
        int                   il,
        const llm_build_cb  & cb,
        ggml_tensor         * per_step_ple) {
    const int32_t kern = hparams.ple_conv_kernel;
    const int32_t dil  = hparams.ple_ngram_size;
    const int32_t hist = hparams.ple_conv_state();

    // the delta-net state occupies the front of the row; this history follows it
    const size_t esz     = ggml_element_size(state_all);
    const size_t row_off = esz * (state_all->ne[0] - hist*hc_dim);

    ggml_tensor * state = ggml_cont(ctx0,
            ggml_view_2d(ctx0, state_all, hist, hc_dim, hist*esz, slot*state_all->nb[1] + row_off));
    if (reset) {
        state = ggml_scale(ctx0, state, 0.0f);
    }
    cb(state, "ple_conv_state", il);

    ggml_tensor * conv_in = ggml_concat(ctx0, state, xt, 0); // [hist + n_tokens, hc_dim]

    if (per_step_ple != nullptr && n_tokens > 1) {
        const int64_t ple_dim = hist * hc_dim;
        GGML_ASSERT(per_step_ple->ne[0] >= (n_tokens - 1) * ple_dim);
        for (int32_t i = 0; i < n_tokens - 1; ++i) {
            ggml_tensor * src = ggml_view_2d(ctx0, conv_in, hist, hc_dim, conv_in->nb[1],
                    (size_t) (i + 1) * conv_in->nb[0]);
            ggml_tensor * dst = ggml_view_1d(ctx0, per_step_ple, ple_dim,
                    (size_t) i * ple_dim * ggml_element_size(per_step_ple));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
        }
    }

    ggml_tensor * conv_out = nullptr;
    for (int32_t k = 0; k < kern; ++k) {
        const int32_t start = hist - (kern - 1 - k)*dil;

        ggml_tensor * shifted = ggml_cont(ctx0,
                ggml_view_2d(ctx0, conv_in, n_tokens, hc_dim, conv_in->nb[1], start*conv_in->nb[0]));

        ggml_tensor * wk = ggml_cont(ctx0,
                ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,
                        model.layers[il].ple_conv1d->nb[1],
                        k * model.layers[il].ple_conv1d->nb[0]));
        wk = ggml_reshape_1d(ctx0, wk, hc_dim);
        if (wk->type != GGML_TYPE_F32) {
            wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
        }

        ggml_tensor * term = ggml_mul(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, shifted)), wk);
        term = ggml_cont(ctx0, ggml_transpose(ctx0, term)); // [n_tokens, hc_dim]

        conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
    }

    // the last `hist` columns are what the next ubatch reaches back into. When the ubatch is
    // shorter than the window they still carry part of the incoming state, which is correct.
    ggml_tensor * tail = ggml_cont(ctx0,
            ggml_view_2d(ctx0, conv_in, hist, hc_dim, conv_in->nb[1],
                    (conv_in->ne[0] - hist) * conv_in->nb[0]));
    ggml_tensor * dst = ggml_view_2d(ctx0, state_all, hist, hc_dim, hist*esz,
            slot*state_all->nb[1] + row_off);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));

    return conv_out;
}

// IP-549 step 13: the same convolution in channel-major layout: x and the result are [hc_dim, n_tokens]
static ggml_tensor * qwen4exp_ple_conv_cm(
        ggml_context        * ctx0,
        ggml_cgraph         * gf,
        const llama_hparams & hparams,
        const llama_model   & model,
        ggml_tensor         * state_all,
        ggml_tensor         * x,
        int32_t               hc_dim,
        int32_t               n_tokens,
        uint32_t              slot,
        bool                  reset,
        int                   il,
        const llm_build_cb  & cb,
        ggml_tensor         * per_step_ple) {
    const int32_t kern = hparams.ple_conv_kernel;
    const int32_t dil  = hparams.ple_ngram_size;
    const int32_t hist = hparams.ple_conv_state();

    const size_t esz     = ggml_element_size(state_all);
    const size_t row_off = esz * (state_all->ne[0] - hist*hc_dim);

    ggml_tensor * state = ggml_cont(ctx0,
            ggml_view_2d(ctx0, state_all, hist, hc_dim, hist*esz, slot*state_all->nb[1] + row_off));
    if (reset) {
        state = ggml_scale(ctx0, state, 0.0f);
    }
    cb(state, "ple_conv_state", il);

    ggml_tensor * conv_in = ggml_concat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, state)), x, 1); // [hc_dim, hist + n_tokens]

    if (per_step_ple != nullptr && n_tokens > 1) {
        const int64_t ple_dim = hist * hc_dim;
        GGML_ASSERT(per_step_ple->ne[0] >= (n_tokens - 1) * ple_dim);
        for (int32_t i = 0; i < n_tokens - 1; ++i) {
            ggml_tensor * src = ggml_transpose(ctx0, ggml_view_2d(ctx0, conv_in, hc_dim, hist, conv_in->nb[1],
                    (size_t) (i + 1) * conv_in->nb[1]));
            ggml_tensor * dst = ggml_view_1d(ctx0, per_step_ple, ple_dim,
                    (size_t) i * ple_dim * ggml_element_size(per_step_ple));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
        }
    }

    ggml_tensor * conv_out = nullptr;
    for (int32_t k = 0; k < kern; ++k) {
        const int32_t start = hist - (kern - 1 - k)*dil;

        ggml_tensor * shifted = ggml_view_2d(ctx0, conv_in, hc_dim, n_tokens, conv_in->nb[1], start*conv_in->nb[1]);

        ggml_tensor * wk = ggml_cont(ctx0,
                ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,
                        model.layers[il].ple_conv1d->nb[1],
                        k * model.layers[il].ple_conv1d->nb[0]));
        wk = ggml_reshape_1d(ctx0, wk, hc_dim);
        if (wk->type != GGML_TYPE_F32) {
            wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
        }

        ggml_tensor * term = ggml_mul(ctx0, shifted, wk); // [hc_dim, n_tokens]

        conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
    }

    ggml_tensor * tail = ggml_cont(ctx0, ggml_transpose(ctx0,
            ggml_view_2d(ctx0, conv_in, hc_dim, hist, conv_in->nb[1], (conv_in->ne[1] - hist) * conv_in->nb[1])));
    ggml_tensor * dst = ggml_view_2d(ctx0, state_all, hist, hc_dim, hist*esz,
            slot*state_all->nb[1] + row_off);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst));

    return conv_out;
}

static ggml_tensor * qwen4exp_ple(
        llm_build_context & bctx,
        ggml_context      * ctx0,
        ggml_cgraph       * gf,
        llama_context     & lctx,
        const llama_model & model,
        const llama_hparams & hparams,
        const delta_net   & delta,
        ggml_tensor       * hidden,
        ggml_tensor       * rows,
        ggml_tensor       * state_all,
        bool                reset_state,
        const std::vector<bool> & reset_pos,
        int32_t             n_embd,
        int32_t             n_tokens,
        int                 il,
        const llm_build_cb & cb,
        ggml_tensor       * per_step_ple) {
    const int32_t hc      = hparams.dsv4_hc_mult;
    const int32_t hc_dim  = hc * n_embd;
    const int32_t n_heads = hparams.ple_n_heads;

    // get_rows lays the head dimension out slowest, which is the flatten order the
    // projections expect
    ggml_tensor * emb = ggml_get_rows(ctx0, model.tok_embd_per_layer, rows);
    cb(emb, "ple_emb", il);
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", il);

    ggml_tensor * key   = llm_build_context::llm_build_lora_mm(lctx, ctx0, model.layers[il].ple_key,   emb);
    cb(key, "ple_k", il);
    ggml_tensor * value = llm_build_context::llm_build_lora_mm(lctx, ctx0, model.layers[il].ple_value, emb);
    cb(key, "ple_k", il);
    cb(value, "ple_v", il);

    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = qwen4exp_grouped_rms(ctx0, hparams,
                ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens), w, hc_dim, n_tokens);
        return ggml_reshape_3d(ctx0, t, n_embd, hc, n_tokens);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    ggml_tensor * conv_out = nullptr;
    static const bool ip549_ple_old = getenv("IP549_PLE_OLD") != nullptr;
    if (delta.batch_shares_one_seq() && !ip549_ple_old) {
        conv_out = ggml_silu(ctx0, qwen4exp_ple_conv_cm(ctx0, gf, hparams, model, state_all, normalized, hc_dim, n_tokens,
                delta.state_slot(0), reset_state, il, cb, per_step_ple));
    } else {
    ggml_tensor * xt = ggml_cont(ctx0, ggml_transpose(ctx0, normalized)); // [n_tokens, hc_dim]
    if (delta.batch_shares_one_seq()) {
        conv_out = qwen4exp_ple_conv(ctx0, gf, hparams, model, state_all, xt, hc_dim, n_tokens,
                delta.state_slot(0), reset_state, il, cb, per_step_ple);
    } else {
        // A mixed-sequence ubatch reads a different history per token, exactly as the
        // delta-net path splits it.
        for (int32_t i = 0; i < n_tokens; ++i) {
            ggml_tensor * x_i = ggml_cont(ctx0,
                    ggml_view_2d(ctx0, xt, 1, hc_dim, xt->nb[1], i*xt->nb[0]));
            ggml_tensor * out_i = qwen4exp_ple_conv(ctx0, gf, hparams, model, state_all, x_i, hc_dim, 1,
                    delta.state_slot(i), reset_pos[i], il, cb, nullptr);
            conv_out = conv_out ? ggml_concat(ctx0, conv_out, out_i, 0) : out_i;
        }
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_cont(ctx0, ggml_transpose(ctx0, conv_out)); // [hc_dim, n_tokens]
    }
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    GGML_UNUSED(bctx);
    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}

// a query keeps a budget of whole blocks plus the incomplete tail it sits in, where a block is
// compress_ratio consecutive cells scored through the mean of its members' indexer keys
static ggml_tensor * qwen4exp_qsa_mask(
        llm_build_context & bctx,
        ggml_context      * ctx0,
        llama_context     & lctx,
        ggml_cgraph       * gf,
        ggml_tensor       * cur,
        ggml_tensor       * inp_pos,
        ggml_tensor       * KQ_mask,
        int                 il,
        const llm_build_cb & cb,
        ggml_tensor      ** top_k_out) {
    const llama_hparams  & hparams = bctx.hparams;
    const llama_model    & model   = bctx.model;
    const llama_kv_cache & kv_self = bctx.kv_self;

    ggml_tensor * kr_cache = il < (int) kv_self.kr_l.size() ? kv_self.kr_l[il] : nullptr;
    ggml_tensor * kp_cache = il < (int) kv_self.kp_l.size() ? kv_self.kp_l[il] : nullptr;
    if (!kr_cache || !kp_cache || !model.layers[il].indexer_k_proj) {
        return KQ_mask;
    }

    const int32_t idx_dim  = hparams.indexer_head_size;
    const int32_t n_idx_h  = hparams.indexer_n_head;
    const int32_t r        = hparams.dsv4_compress_ratios[il];
    const int32_t n_kv     = bctx.n_kv;
    const int32_t n_tokens = bctx.n_tokens;

    // the cached indexer keys are raw: pooling precedes both the norm and the rotation
    ggml_tensor * k_raw = llm_build_context::llm_build_lora_mm(lctx, ctx0, model.layers[il].indexer_k_proj, cur);
    cb(k_raw, "qsa_k", il);
    k_raw = ggml_reshape_2d(ctx0, k_raw, idx_dim, n_tokens);
    cb(k_raw, "qsa_k_raw", il);
    {
        ggml_tensor * kr_view = ggml_view_2d(ctx0, kr_cache, idx_dim, n_tokens,
                ggml_row_size(kr_cache->type, idx_dim),
                ggml_row_size(kr_cache->type, idx_dim) * bctx.kv_head);
        ggml_tensor * kr_cpy = ggml_cpy(ctx0, k_raw, kr_view);
        // the view above bakes kv_head, so register the copy for the offset fixup that
        // update_cache_copies() already applies to the K and V writes of a reused graph
        if (il < (int) lctx.dsa_cache_copies.size()) {
            lctx.dsa_cache_copies[il].cpy  = kr_cpy;
            lctx.dsa_cache_copies[il].step = kr_cache->nb[1];
        }
        ggml_build_forward_expand(gf, kr_cpy);
    }

    const int32_t n_blocks = (n_kv + r - 1)/r;

    // a raw key never changes once written, so only the blocks this ubatch wrote need pooling
    // again: n_tokens consecutive cells span n_tokens/r, plus one when the run straddles
    // IP-549 step 21: the inputs and the pooling window are those of the whole block, also while one half is built
    const int32_t n_full = g_ip549_full_n > 0 ? g_ip549_full_n : n_tokens;
    const int32_t n_win = lctx.qsa_pooled_stale ? n_blocks : std::min(n_blocks, (n_full + r - 1)/r + 1);

    llama_context::qsa_input * inp = nullptr;
    for (auto & q : lctx.inp_qsa) {
        if (q.ratio == (int32_t) r) {
            inp = &q;
            break;
        }
    }
    if (!inp) {
        lctx.inp_qsa.emplace_back();
        inp = &lctx.inp_qsa.back();
        inp->ratio      = (int32_t) r;
        inp->cell_blk   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_kv);
        inp->bias       = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, n_full);
        inp->win_blocks = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_win);
        inp->win_cells  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, r*n_win);
        inp->win_pos    = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, GGML_MROPE_SECTIONS*n_win);
        inp->head_w     = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_full);
        cb(inp->cell_blk,   "qsa_cell_blk",   -1);
        cb(inp->bias,       "qsa_bias",       -1);
        cb(inp->win_blocks, "qsa_win_blocks", -1);
        cb(inp->win_cells,  "qsa_win_cells",  -1);
        cb(inp->win_pos,    "qsa_win_pos",    -1);
        cb(inp->head_w,     "qsa_head_w",     -1);
        for (ggml_tensor * t : {inp->cell_blk, inp->bias, inp->win_blocks, inp->win_cells, inp->win_pos, inp->head_w}) {
            ggml_set_input(t);
            ggml_build_forward_expand(gf, t);
        }
        inp->cut_mask = inp->bias;
    }

    ggml_tensor * k_all = ggml_view_2d(ctx0, kr_cache, idx_dim, n_kv,
            ggml_row_size(kr_cache->type, idx_dim), 0);

    ggml_tensor * members = ggml_get_rows(ctx0, k_all, inp->win_cells);
    cb(members, "k_all", il);
    members = ggml_reshape_3d(ctx0, members, idx_dim, r, n_win);

    // the gather put each block's members contiguously in one row, which is what multi_add sums
    ggml_tensor * pooled = ggml_multi_add(ctx0,
            ggml_view_2d(ctx0, members, idx_dim, n_win, members->nb[2], 0), r);
    pooled = ggml_scale(ctx0, pooled, 1.0f/(float) r);
    cb(pooled, "qsa_k_pooled", il);

    int sections[GGML_MROPE_SECTIONS];
    std::copy(hparams.rope_sections.begin(), hparams.rope_sections.begin() + GGML_MROPE_SECTIONS, sections);

    // rope reads [n_dims, n_head, n_tokens], and a block stands in for one token here
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_win);
    pooled = llm_build_context::llm_build_norm(ctx0, pooled, hparams,
            model.layers[il].indexer_k_norm, nullptr, LLM_NORM_RMS, cb, il);
    pooled = ggml_rope_multi(ctx0, pooled, inp->win_pos, nullptr,
            bctx.n_rot, sections, bctx.rope_type, bctx.n_ctx_orig, bctx.freq_base, bctx.freq_scale,
            bctx.ext_factor, bctx.attn_factor, bctx.beta_fast, bctx.beta_slow);
    pooled = ggml_reshape_2d(ctx0, pooled, idx_dim, n_win);
    cb(pooled, "qsa_k_win", il);

    // score against the scatter's result, not the cache, so the read depends on the write
    // rather than merely following it into the graph
    ggml_tensor * kp_all = ggml_set_rows(ctx0, kp_cache, pooled, inp->win_blocks);
    cb(kp_all, "qsa_k_scatter", il);

    pooled = ggml_view_2d(ctx0, kp_all, idx_dim, n_blocks,
            ggml_row_size(kp_cache->type, idx_dim), 0);
    cb(pooled, "qsa_k", il);

    // at n_kv the cut keeps every cell and scoring cannot change the mask. The pooling above
    // still had to run: it is the only chance these blocks get to enter the cache
    const int32_t top_k_cells = lctx.cparams.dsa_top_k > 0 ? lctx.cparams.dsa_top_k : (int32_t) hparams.indexer_top_k;
    const int32_t width = top_k_cells + r - 1;
    if (width >= n_kv) {
        ggml_build_forward_expand(gf, kp_all);
        return KQ_mask;
    }

    ggml_tensor * q = llm_build_context::llm_build_lora_mm(lctx, ctx0, model.layers[il].indexer_q_proj, cur);
    cb(q, "qsa_q", il);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = llm_build_context::llm_build_norm(ctx0, q, hparams,
            model.layers[il].indexer_q_norm, nullptr, LLM_NORM_RMS, cb, il);
    q = ggml_rope_multi(ctx0, q, inp_pos, nullptr,
            bctx.n_rot, sections, bctx.rope_type, bctx.n_ctx_orig, bctx.freq_base, bctx.freq_scale,
            bctx.ext_factor, bctx.attn_factor, bctx.beta_fast, bctx.beta_slow);
    cb(q, "qsa_q", il);

    auto cut_mask = inp->cut_mask;
    GGML_ASSERT(cut_mask);
    ggml_tensor * head_w = inp->head_w;
    if (g_ip549_full_n > 0) {
        cut_mask = ggml_view_2d(ctx0, cut_mask, cut_mask->ne[0], n_tokens, cut_mask->nb[1], (size_t) g_ip549_t0 * cut_mask->nb[1]);
        head_w   = ggml_view_2d(ctx0, head_w, head_w->ne[0], n_tokens, head_w->nb[1], (size_t) g_ip549_t0 * head_w->nb[1]);
    }

    // top-k selects cells, not blocks: every cell carries its own block's pooled key, so the
    // causal mask can still drop cells inside a selected block. The op scores and sorts
    // internally, so the n_kv by n_tokens score matrix is never materialized.
    if (lctx.cparams.fused_idx_topk) {
        ggml_tensor * fused = ggml_indexer_topk(ctx0, pooled, q, head_w, cut_mask, inp->cell_blk,
                GGML_UNARY_OP_RELU, width, r, false, nullptr);
        cb(fused, "qsa_top_k", il);
        ggml_build_forward_expand(gf, fused);
        ggml_tensor * mask = ggml_indexer_mask(ctx0, KQ_mask, fused);
        cb(mask, "qsa_mask", il);
        *top_k_out = fused;
        return mask;
    }

    ggml_tensor * score = ggml_mul_mat(ctx0, pooled,
            ggml_reshape_2d(ctx0, ggml_cont(ctx0, q), idx_dim, n_idx_h*n_tokens));
    cb(score, "score", il);
    score = ggml_reshape_3d(ctx0, score, n_blocks, n_idx_h, n_tokens);
    score = ggml_relu(ctx0, score);
    score = ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3));
    score = ggml_sum_rows(ctx0, score);
    score = ggml_reshape_2d(ctx0, score, n_blocks, n_tokens);
    cb(score, "qsa_score", il);

    // expanding the block indices instead would need an integer multiply-add ggml has no op
    // for. get_rows gathers rows, so the scores are transposed first
    ggml_tensor * expanded = ggml_get_rows(ctx0,
            ggml_cont(ctx0, ggml_transpose(ctx0, score)), inp->cell_blk);
    cb(expanded, "expanded", il);
    expanded = ggml_cont(ctx0, ggml_transpose(ctx0, expanded));

    expanded = ggml_add(ctx0, expanded, cut_mask);
    cb(expanded, "qsa_score_cells", il);

    ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, expanded, width));
    cb(top_k, "qsa_top_k", il);

    ggml_tensor * mask = ggml_indexer_mask(ctx0, KQ_mask, top_k);
    cb(mask, "qsa_mask", il);
    *top_k_out = top_k;

    return mask;
}

static bool qwen4exp_qsa_gather(
        llm_build_context & bctx,
        ggml_context      * ctx0,
        ggml_tensor       * top_k,
        int32_t             n_pad,
        ggml_tensor       * KQ_mask,
        int                 il,
        const llm_build_cb & cb,
        ggml_tensor      ** k_out,
        ggml_tensor      ** v_out,
        ggml_tensor      ** mask_out) {
    *k_out = *v_out = nullptr;

    const llama_hparams  & hparams = bctx.hparams;
    const llama_kv_cache & kv_self = bctx.kv_self;

    ggml_tensor * k_cache = kv_self.k_l[il];
    ggml_tensor * v_cache = kv_self.v_l[il];

    if (bctx.n_tokens != 1 || !bctx.cparams.flash_attn || k_cache->extra || v_cache->extra) {
        return false;
    }

    const int32_t n_head_kv     = hparams.n_head_kv(il);
    const int32_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int32_t n_embd_head_v = hparams.n_embd_head_v(il);
    // K cache is [n_embd_head_k, n_head_kv*cells]; one cell is n_head_kv rows
    const size_t  k_cell = k_cache->nb[1]*n_head_kv;
    const size_t  v_cell = ggml_row_size(v_cache->type, hparams.n_embd_v_gqa(il));

    const int32_t n_cells = kv_self.rows(il);
    const int32_t width   = top_k->ne[0];

    // not worth the extra copy until the cache is a few times the selection width
    if (3*n_pad > bctx.n_kv) {
        return false;
    }

    // pad the indices to the FA granularity; extra entries hit cell 0 and get masked. No I32 PAD, but it only copies
    ggml_tensor * idx = ggml_reshape_1d(ctx0, top_k, width);
    if (n_pad != width) {
        idx = ggml_reshape_4d_ext(ctx0, idx, GGML_TYPE_F32, width, 1, 1, 1);
        idx = ggml_pad(ctx0, idx, n_pad - width, 0, 0, 0);
        idx = ggml_reshape_1d(ctx0, ggml_reshape_4d_ext(ctx0, idx, GGML_TYPE_I32, n_pad, 1, 1, 1), n_pad);
    }

    ggml_tensor * k = ggml_reshape_4d_ext(ctx0, k_cache, GGML_TYPE_F32, k_cell/sizeof(float), n_cells, 1, 1);
    k = ggml_get_rows(ctx0, k, idx);
    cb(k, "gather_k", il);
    k = ggml_reshape_4d_ext(ctx0, k, k_cache->type, n_embd_head_k, n_head_kv, n_pad, 1);
    *k_out = ggml_view_3d(ctx0, k, n_embd_head_k, n_pad, n_head_kv, k->nb[2], k->nb[1], 0);
    cb(*k_out, "qsa_k_sel", il);

    ggml_tensor * v = ggml_reshape_4d_ext(ctx0, v_cache, GGML_TYPE_F32, v_cell/sizeof(float), n_cells, 1, 1);
    v = ggml_get_rows(ctx0, v, idx);
    cb(v, "gather_v", il);
    v = ggml_reshape_4d_ext(ctx0, v, v_cache->type, n_embd_head_v, n_head_kv, n_pad, 1);
    *v_out = ggml_view_3d(ctx0, v, n_embd_head_v, n_pad, n_head_kv, v->nb[2], v->nb[1], 0);
    cb(*v_out, "qsa_v_sel", il);

    // gather the mask too: a selected cell can belong to another sequence or lie past its end
    ggml_tensor * m = ggml_view_2d(ctx0, KQ_mask, 1, bctx.n_kv, ggml_element_size(KQ_mask), 0);
    m = ggml_get_rows(ctx0, m, ggml_reshape_1d(ctx0, top_k, width));
    cb(m, "gather_m", il);
    ggml_tensor * tail = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_pad*KQ_mask->ne[1] - width);
    tail = ggml_fill_inplace(ctx0, tail, -INFINITY);
    m = ggml_concat(ctx0, ggml_reshape_1d(ctx0, m, width), tail, 0);
    m = ggml_cast(ctx0, m, GGML_TYPE_F16);
    *mask_out = ggml_reshape_2d(ctx0, m, n_pad, KQ_mask->ne[1]);
    cb(*mask_out, "qsa_mask_sel", il);

    return true;
}

ggml_cgraph * llm_build_context::build_qwen4exp() {

    ggml_cgraph * gf = new_graph_custom();

    const bool is_mtp = lctx.cparams.mtp_op_type != MTP_OP_NONE;
    const bool emit_logits = lctx.cparams.mtp_op_type == MTP_OP_DRAFT_GEN ||
            lctx.cparams.mtp_op_type == MTP_OP_UPDATE_ACCEPTED;

    // the MTP pass walks only the QSA tail: no recurrent state, so the draft
    // context has zero qnext state slots and the delta-net ctor must not run
    std::optional<delta_net> delta_opt;
    if (!is_mtp) {
        delta_opt.emplace(lctx, batch);
    }

    const int32_t n_embd_head = hparams.n_embd_head_v(0);
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k(0));

    const int32_t hc = hparams.dsv4_hc_mult;

    const int n_layer_begin = is_mtp ? n_layer - hparams.nextn_predict_layers : 0;
    const int n_layer_end   = is_mtp ? n_layer : n_layer - hparams.nextn_predict_layers;

    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * inp_out_ids = (is_mtp || n_tokens > 1) ? build_inp_out_ids() : nullptr;
    ggml_tensor * KQ_mask = build_inp_KQ_mask();

    float KQ_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    ggml_tensor * res_hc = nullptr;
    if (is_mtp) {
        // the fill sites assert on these buffers; the MTP graph consumes neither
        lctx.inp_s_seq_qnext = nullptr;
        lctx.inp_ple_rows    = nullptr;

        const int32_t hc_dim = hc * n_embd;
        ggml_tensor * hidden = build_inp_mtp_states(hc_dim);       // target's pre-mixer wide stream
        ggml_tensor * tok    = build_inp_embd_mtp(model.tok_embd); // [n_embd, n_tokens]
        const auto & nextn = model.layers[n_layer_begin].nextn;

        // normalize the embedding (n_embd) and the wide hidden stream (hc*n_embd)
        ggml_tensor * e = ggml_rms_norm(ctx0, tok, hparams.f_norm_rms_eps);
        e = ggml_mul(ctx0, e, nextn.enorm);

        ggml_tensor * h = ggml_rms_norm(ctx0, hidden, hparams.f_norm_rms_eps);
        h = ggml_mul(ctx0, h, nextn.hnorm);

        // eh_proj is [fc_embedding | fc_hidden] along its input dimension.
        // Concatenating e_norm and h_norm per stream therefore preserves the old
        // fc_embedding@e_norm + fc_hidden@h_norm entry result in one matmul.
        e = ggml_repeat_4d(ctx0,
                ggml_reshape_3d(ctx0, e, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
        h = ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens);
        ggml_tensor * eh = ggml_concat(ctx0, e, h, 0);
        cb(eh, "mtp_eh_concat", n_layer_begin);

        res_hc = llm_build_lora_mm(lctx, ctx0, nextn.eh_proj, eh);
        cb(res_hc, "mtp_eh_proj", n_layer_begin);
    } else {
        ggml_tensor * inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);

        lctx.inp_s_seq_qnext = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_tokens);
        cb(lctx.inp_s_seq_qnext, "inp_s_seq_qnext", -1);
        ggml_set_input(lctx.inp_s_seq_qnext);

        // the wide residual starts as hc identical copies of the embedding
        res_hc = ggml_repeat_4d(ctx0,
                ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
                n_embd, hc, n_tokens, 1);
        cb(res_hc, "hc_residual", -1);

        if (hparams.ple_n_heads > 0) {
            lctx.inp_ple_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, hparams.ple_n_heads * n_tokens);
            cb(lctx.inp_ple_rows, "inp_ple_rows", -1);
            ggml_set_input(lctx.inp_ple_rows);
        } else {
            lctx.inp_ple_rows = nullptr;
        }
    }

    // the same test the delta-net path uses for its own state
    const bool ple_reset_state = batch.pos != nullptr && batch.pos[0] == 0;
    std::vector<bool> ple_reset_pos(n_tokens, false);
    for (int32_t i = 0; i < n_tokens && batch.pos != nullptr; ++i) {
        ple_reset_pos[i] = batch.pos[i] == 0;
    }

    // IP-549 step 21 (IP549_PIPE2=<n>): a prompt block of more than n tokens in two halves through every layer, so
    // that the NPU computes one half's products while the cores run the other half (see ip549_merge_halves)
    static const int ip549_pipe2  = getenv("IP549_PIPE2") ? atoi(getenv("IP549_PIPE2")) : 0;
    static const int ip549_lsplit = getenv("IP549_LAYER_SPLIT") ? atoi(getenv("IP549_LAYER_SPLIT")) : -1;
    bool ip549_done = false;
    if (!is_mtp && ip549_pipe2 > 0 && n_tokens > ip549_pipe2 && ip549_pipe2 % GGML_KQ_MASK_PAD == 0 &&
            delta_opt->batch_shares_one_seq() && !lctx.dflash.capture &&
            !(lctx.kv_self.save_per_step_ssm && n_tokens <= lctx.kv_self.ckpt.per_step_max_allocated)) {
        const int32_t n_full = n_tokens, kv_head_full = kv_head;
        const int32_t nh[2]  = { ip549_pipe2, n_full - ip549_pipe2 };
        const int64_t npos   = inp_pos->ne[0] / n_full;
        // what both halves read enters the graph first
        ggml_build_forward_expand(gf, res_hc);
        ggml_build_forward_expand(gf, KQ_mask);
        ggml_tensor * res_h[2];
        std::vector<int> lstart[2];
        int h_begin[2], h_end[2];
        for (int h = 0; h < 2; ++h) {
            const int32_t nt = nh[h], t0 = h ? nh[0] : 0;
            n_tokens = nt;
            kv_head  = kv_head_full + t0;
            g_ip549_full_n = n_full;
            g_ip549_t0     = t0;
            ggml_tensor * r = ggml_view_3d(ctx0, res_hc, n_embd, hc, nt, res_hc->nb[1], res_hc->nb[2], (size_t) t0 * res_hc->nb[2]);
            ggml_tensor * pos_h = npos == 1
                ? ggml_view_1d(ctx0, inp_pos, nt, (size_t) t0 * inp_pos->nb[0])
                : ggml_reshape_1d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, inp_pos, nt, npos,
                        (size_t) n_full * inp_pos->nb[0], (size_t) t0 * inp_pos->nb[0])), nt * npos);
            ggml_tensor * mask_h = ggml_view_2d(ctx0, KQ_mask, KQ_mask->ne[0], GGML_PAD(nt, GGML_KQ_MASK_PAD),
                    KQ_mask->nb[1], (size_t) t0 * KQ_mask->nb[1]);
            ggml_tensor * rows_h = lctx.inp_ple_rows ? ggml_view_1d(ctx0, lctx.inp_ple_rows, (int64_t) hparams.ple_n_heads * nt,
                    (size_t) t0 * hparams.ple_n_heads * ggml_element_size(lctx.inp_ple_rows)) : nullptr;
            ggml_tensor * sseq_h = ggml_view_2d(ctx0, lctx.inp_s_seq_qnext, lctx.inp_s_seq_qnext->ne[0], nt,
                    lctx.inp_s_seq_qnext->nb[1], (size_t) t0 * lctx.inp_s_seq_qnext->nb[1]);
            // the second half continues the recurrent and PLE state of the first
            const bool reset_h = h == 0 && ple_reset_state;
            h_begin[h] = gf->n_nodes;
            for (int il = n_layer_begin; il < n_layer_end; ++il) {
                lstart[h].push_back(gf->n_nodes);
                ggml_tensor * inject = nullptr;
                if (hparams.is_ple(il)) {
                    r = qwen4exp_ple(*this, ctx0, gf, lctx, model, hparams, *delta_opt, r, rows_h,
                            kv_self.s_l[il], reset_h, ple_reset_pos, n_embd, nt, il, cb, nullptr);
                }
                ggml_tensor * cur = qwen4exp_hc_mix(ctx0, lctx, gf, hparams, r,
                        model.layers[il].hc_attn_norm, model.layers[il].hc_attn_down,
                        model.layers[il].hc_attn_up,   model.layers[il].hc_attn_inject,
                        &inject, n_embd, il, cb);
                if (hparams.is_recurrent(il)) {
                    cur = delta_opt->build_layer_attn_linear_core(ctx0, gf, cur, sseq_h, nullptr, delta_opt->state_slot(0),
                            reset_h, il, cb, /* external_residual */ true,
                            hparams.ssm_output_gate_silu ? GGML_UNARY_OP_SILU : GGML_UNARY_OP_SIGMOID);
                } else {
                    ggml_tensor * top_k = nullptr;
                    ggml_tensor * mask = hparams.is_qsa(il)
                        ? qwen4exp_qsa_mask(*this, ctx0, lctx, gf, cur, pos_h, mask_h, il, cb, &top_k)
                        : mask_h;
                    const int32_t n_pad = top_k
                        ? GGML_PAD(top_k->ne[0], llama_kv_cache::get_padding(cparams.flash_attn)) : 0;
                    ggml_tensor * selected = nullptr;
                    if (top_k && flash_attn && !kv_self.k_l[il]->extra && !kv_self.v_l[il]->extra) {
                        static const float ip549_gather_x2 = getenv("IP549_QSA_GATHER_X") ? (float) atof(getenv("IP549_QSA_GATHER_X")) : 1.5f;
                        int n_kv_min = ggml_backend_buffer_is_host(kv_self.k_l[il]->buffer) ? (int) (ip549_gather_x2*n_pad) : 8*n_pad;
                        if (n_kv_min <= n_kv) {
                            selected = ggml_indexer_mask_to_index(ctx0, mask_h, top_k, n_pad);
                            cb(selected, "qsa_mask_idx", il);
                            ggml_build_forward_expand(gf, selected);
                            mask = nullptr;
                        }
                    }
                    const int n_nodes0 = gf->n_nodes;
                    cur = build_std_attention(gf, nullptr, cur, pos_h, nullptr, nullptr,
                            mask, nullptr, nullptr, KQ_scale, 0.0f, 0, il, true, false,
                            /* add_input */ false, /* is_norm */ false, /* is_multi */ true,
                            nullptr, -1, 0.0f, nullptr, nullptr, nullptr);
                    if (selected) {
                        for (int i = n_nodes0; i < gf->n_nodes; ++i) {
                            ggml_tensor * node = gf->nodes[i];
                            if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[3] == mask) {
                                node->src[5] = selected;
                            }
                        }
                    }
                }
                r = qwen4exp_hc_combine(ctx0, hparams, r, cur, inject, n_embd, il, cb);
                cur = qwen4exp_hc_mix(ctx0, lctx, gf, hparams, r,
                        model.layers[il].hc_ffn_norm, model.layers[il].hc_ffn_down,
                        model.layers[il].hc_ffn_up,   model.layers[il].hc_ffn_inject,
                        &inject, n_embd, il, cb);
                if (model.layers[il].ffn_gate_inp) {
                    cur = llm_build_std_moe_ffn(ctx0, lctx, nullptr, cur,
                            model.layers[il].ffn_gate_inp,  nullptr,
                            model.layers[il].ffn_up_exps,   nullptr,
                            model.layers[il].ffn_gate_exps, nullptr,
                            model.layers[il].ffn_down_exps, nullptr,
                            nullptr,
                            model.layers[il].ffn_up_shexp,    nullptr,
                            model.layers[il].ffn_gate_shexp,  nullptr,
                            model.layers[il].ffn_down_shexp,  nullptr,
                            n_expert, n_expert_used,
                            LLM_FFN_SILU, true, false, 0.0f,
                            LLM_EXPERT_GATING_FUNC_SOFTMAX,
                            LLM_FFN_SILU, cb, il, gf, /* add_input */ false, model.layers[il].ffn_up_gate_exps, nullptr,
                            model.layers[il].ffn_gate_inp_shexp);
                } else {
                    cur = llm_build_ffn(ctx0, lctx, nullptr, cur,
                            model.layers[il].ffn_up,   nullptr, nullptr,
                            model.layers[il].ffn_gate, nullptr, nullptr,
                            model.layers[il].ffn_down, nullptr, nullptr,
                            nullptr,
                            LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf);
                }
                r = qwen4exp_hc_combine(ctx0, hparams, r, cur, inject, n_embd, il, cb);
                r = lctx.cvec.apply_to(ctx0, r, il);
                cb(r, "l_out", il);
                ggml_build_forward_expand(gf, r);
            }
            h_end[h] = gf->n_nodes;
            res_h[h] = r;
        }
        n_tokens = n_full;
        kv_head  = kv_head_full;
        g_ip549_full_n = 0;
        g_ip549_t0     = 0;
        GGML_ASSERT(h_end[0] == h_begin[1]);
        const int ks = ip549_lsplit - n_layer_begin;
        const bool bar = ks > 0 && ks < (int) lstart[0].size();
        const int a_bar = bar ? lstart[0][ks] - h_begin[0] : h_end[0] - h_begin[0];
        const int b_bar = bar ? lstart[1][ks] - h_begin[1] : 0;
        if (!ip549_merge_sched(gf, h_begin[0], h_end[0], h_end[1], a_bar, b_bar, lstart[0], lstart[1])) {
            ip549_merge_halves(gf, h_begin[0], h_end[0], h_end[1], a_bar, b_bar);
        }
        res_hc = ggml_concat(ctx0, res_h[0], res_h[1], 2);
        cb(res_hc, "ip549_joined", -1);
        ip549_done = true;
    }

    for (int il = n_layer_begin; il < n_layer_end && !ip549_done; ++il) {
        ggml_tensor * inject = nullptr;

        ggml_tensor * per_step_ple = nullptr;
        if (!is_mtp && lctx.kv_self.save_per_step_ssm && n_tokens > 1 &&
                n_tokens <= lctx.kv_self.ckpt.per_step_max_allocated &&
                il < (int) lctx.kv_self.ckpt.per_step_ple.size() &&
                !lctx.kv_self.ckpt.per_step_ple[il].empty()) {
            per_step_ple = lctx.kv_self.ckpt.per_step_ple[il][0];
        }

        if (hparams.is_ple(il)) {
            res_hc = qwen4exp_ple(*this, ctx0, gf, lctx, model, hparams, *delta_opt, res_hc, lctx.inp_ple_rows,
                    kv_self.s_l[il], ple_reset_state, ple_reset_pos, n_embd, n_tokens, il, cb, per_step_ple);
        }

        ggml_tensor * cur = qwen4exp_hc_mix(ctx0, lctx, gf, hparams, res_hc,
                model.layers[il].hc_attn_norm, model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,   model.layers[il].hc_attn_inject,
                &inject, n_embd, il, cb);
        if (!is_mtp && lctx.dflash.capture && lctx.dflash.capture->attn_input && il > 0 &&
                llama_dflash_capture_layer_requested(lctx.dflash.capture->layer_ids, il - 1)) {
            cb(cur, "l_out", il - 1);
        }

        if (hparams.is_recurrent(il)) {
            cur = delta_opt->build_layer_attn_linear(ctx0, gf, cur, nullptr, il, cb, /* external_residual */ true,
                    hparams.ssm_output_gate_silu ? GGML_UNARY_OP_SILU : GGML_UNARY_OP_SIGMOID);
        } else {
            // the indexer reads the same block input as q/k/v, and returns the causal mask
            // itself when the layer carries no compression ratio
            ggml_tensor * top_k = nullptr;
            ggml_tensor * mask = hparams.is_qsa(il)
                ? qwen4exp_qsa_mask(*this, ctx0, lctx, gf, cur, inp_pos, KQ_mask, il, cb, &top_k)
                : KQ_mask;

            ggml_tensor * k_sel = nullptr;
            ggml_tensor * v_sel = nullptr;
            const int32_t n_pad = top_k
                ? GGML_PAD(top_k->ne[0], llama_kv_cache::get_padding(cparams.flash_attn)) : 0;
            const bool gathered = top_k &&
                qwen4exp_qsa_gather(*this, ctx0, top_k, n_pad, KQ_mask, il, cb, &k_sel, &v_sel, &mask);

            ggml_tensor * selected = nullptr;
            if (top_k && !gathered && flash_attn && !kv_self.k_l[il]->extra && !kv_self.v_l[il]->extra) {
                static const float ip549_gather_x = getenv("IP549_QSA_GATHER_X") ? (float) atof(getenv("IP549_QSA_GATHER_X")) : 1.5f;
                int n_kv_min = ggml_backend_buffer_is_host(kv_self.k_l[il]->buffer) ? (int) (ip549_gather_x*n_pad) : 8*n_pad;
                if (n_kv_min <= n_kv) {
                    selected = ggml_indexer_mask_to_index(ctx0, KQ_mask, top_k, n_pad);
                    cb(selected, "qsa_mask_idx", il);
                    ggml_build_forward_expand(gf, selected);
                    mask = nullptr;
                }
            }

            const int n_nodes = gf->n_nodes;
            cur = build_std_attention(gf, nullptr, cur, inp_pos, nullptr, nullptr,
                    mask, nullptr, nullptr, KQ_scale, 0.0f, 0, il, true, false,
                    /* add_input */ false, /* is_norm */ false, /* is_multi */ true,
                    nullptr, -1, 0.0f, nullptr, gathered ? &k_sel : nullptr, gathered ? &v_sel : nullptr);
            if (selected) {
                for (int i = n_nodes; i < gf->n_nodes; ++i) {
                    ggml_tensor * node = gf->nodes[i];
                    if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[3] == mask) {
                        node->src[5] = selected;
                    }
                }
            }
        }

        res_hc = qwen4exp_hc_combine(ctx0, hparams, res_hc, cur, inject, n_embd, il, cb);

        cur = qwen4exp_hc_mix(ctx0, lctx, gf, hparams, res_hc,
                model.layers[il].hc_ffn_norm, model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,   model.layers[il].hc_ffn_inject,
                &inject, n_embd, il, cb);

        if (model.layers[il].ffn_gate_inp) {
            cur = llm_build_std_moe_ffn(ctx0, lctx, nullptr, cur,
                    model.layers[il].ffn_gate_inp,  nullptr,
                    model.layers[il].ffn_up_exps,   nullptr,
                    model.layers[il].ffn_gate_exps, nullptr,
                    model.layers[il].ffn_down_exps, nullptr,
                    nullptr,
                    model.layers[il].ffn_up_shexp,    nullptr,
                    model.layers[il].ffn_gate_shexp,  nullptr,
                    model.layers[il].ffn_down_shexp,  nullptr,
                    n_expert, n_expert_used,
                    LLM_FFN_SILU, true, false, 0.0f,
                    LLM_EXPERT_GATING_FUNC_SOFTMAX,
                    LLM_FFN_SILU, cb, il, gf, /* add_input */ false, model.layers[il].ffn_up_gate_exps, nullptr,
                    model.layers[il].ffn_gate_inp_shexp);
        } else {
            cur = llm_build_ffn(ctx0, lctx, nullptr, cur,
                    model.layers[il].ffn_up,   nullptr, nullptr,
                    model.layers[il].ffn_gate, nullptr, nullptr,
                    model.layers[il].ffn_down, nullptr, nullptr,
                    nullptr,
                    LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf);
        }

        res_hc = qwen4exp_hc_combine(ctx0, hparams, res_hc, cur, inject, n_embd, il, cb);
        res_hc = lctx.cvec.apply_to(ctx0, res_hc, il);
        const bool tap = !is_mtp && lctx.dflash.capture &&
                llama_dflash_capture_layer_requested(lctx.dflash.capture->layer_ids, il);
        if (tap && !lctx.dflash.capture->attn_input) {
            ggml_tensor * capture = llama_dflash_hc_mean_for_capture(ctx0, res_hc, hparams.dsv4_hc_mult);
            cb(capture, "l_out", il);
            ggml_build_forward_expand(gf, capture);
        } else {
            cb(res_hc, tap ? "l_hc" : "l_out", il);
        }
    }

    if (is_mtp) {
        // wide stream out: the next draft step's hidden input (scheme A)
        ggml_tensor * flat = ggml_reshape_2d(ctx0, res_hc, hc * n_embd, n_tokens);

        if (!emit_logits) {
            ggml_build_forward_expand(gf, flat);
            return gf;
        }

        ggml_tensor * h_next = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
        cb(h_next, "result_mtp_embd", -1);
        ggml_set_output(h_next);
        ggml_build_forward_expand(gf, h_next);

        // exit mixer is hc_head-shaped: per-stream norm + low-rank gate, no inject
        const auto & nextn = model.layers[n_layer_begin].nextn;
        ggml_tensor * cur = qwen4exp_hc_mix(ctx0, lctx, gf, hparams,
                ggml_reshape_3d(ctx0, h_next, n_embd, hc, h_next->ne[1]),
                nextn.hc_head_norm, nextn.hc_head_down, nextn.hc_head_up,
                nullptr, nullptr, n_embd, -1, cb);

        // IP-549: the cut output table when the engine has one (IP549_DRAFT_VOCAB)
        cur = llm_build_lora_mm(lctx, ctx0, model.ip549_draft_out ? model.ip549_draft_out : model.output, cur);
        cb(cur, "result_output", -1);
        ggml_build_forward_expand(gf, cur);
        return gf;
    }

    if (lctx.cparams.mtp && hparams.n_embd_out > hparams.n_embd) {
        // hand the draft the pre-mixer wide stream for its first step
        ggml_tensor * flat = ggml_reshape_2d(ctx0, res_hc, hc * n_embd, n_tokens);
        cb(flat, "result_mtp_embd", -1);
        ggml_set_output(flat);
        ggml_build_forward_expand(gf, flat);

        if (n_outputs == 0) {
            return gf;
        }
    }

    ggml_tensor * cur = qwen4exp_hc_mix(ctx0, lctx, gf, hparams, res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, n_embd, -1, cb);

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    // name the mixed stream for append_pooling (the nextn tail needs a named embd)
    cb(cur, "result_embd", -1);

    cur = llm_build_lora_mm(lctx, ctx0, model.output, cur);
    cb(cur, "result_output", -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
