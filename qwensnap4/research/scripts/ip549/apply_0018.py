#!/usr/bin/env python3
"""IP-549 step 21: two prompt halves in flight through all layers (patch 0018), on top of 0004 to 0015 and 0017.
usage: apply_0018.py <source tree>

1. build_qwen4exp (IP549_PIPE2=<n>, e.g. 1024 with -ub 2048): a prompt block of more than n tokens is built as two
   halves (the first n tokens, then the rest) through every layer: half A for all layers, then half B. Each half reads
   row views of the block's inputs (positions, mask, PLE rows, sequence ids, QSA inputs), writes its own KV cells
   (kv_head moves to the half) and continues the recurrent and PLE state of the half before it. The two node lists are
   then merged: each turn emits one half up to the end of its next run of products, so the NPU computes them
   (asynchronous groups of patch 0017) while the cores run the other half. The engine fuses some runs of nodes by type
   alone, so a turn ends only after a run of products, where no fused run continues. A B node waits for every A node
   that writes a tensor it reads in place (KV, recurrent and PLE state, indexer keys), and a B node that writes one waits
   for every A node that reads or writes it. With two NPU processes (IP549_LAYER_SPLIT) half A starts the split layer
   only after half B has left the layers below it, so the products do not alternate between the processes (11 ms per
   change). The two halves are joined after the last layer. Graph reuse is off for such blocks.
2. ggml.c (IP549_ASYNC_WINSTOP=1): the wait for an asynchronous group looks for readers up to 9 nodes ahead (fused
   runs); it now stops at the end of a run of products, where no fused run continues, so a short chunk of the other
   half is not spent waiting."""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def edit(rel, pairs):
    p = root / rel
    s = p.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, (rel, old[:90], s.count(old))
        s = s.replace(old, new)
    p.write_text(s)


edit("src/llama-build-context.h", [
("    const int32_t n_tokens;\n    int32_t n_tokens_seg;",
 "    int32_t n_tokens;       // IP-549 step 21: a half's count while build_qwen4exp builds that half\n    int32_t n_tokens_seg;"),
("    const int32_t kv_head;  // index of where we store new KV data in the cache\n",
 "    int32_t kv_head;        // index of where we store new KV data in the cache (IP-549 step 21: the half's first cell)\n"),
])

edit("src/llama.cpp", [
("    if (!cparams.graph_reuse) return false;\n    if (qsa_pooled_stale) return false;",
 "    if (!cparams.graph_reuse) return false;\n"
 "    {   // IP-549 step 21: a block built in two halves registers only the second half's cache copies\n"
 "        static const int ip549_pipe2 = getenv(\"IP549_PIPE2\") ? atoi(getenv(\"IP549_PIPE2\")) : 0;\n"
 "        if (ip549_pipe2 > 0 && u_batch.n_tokens > ip549_pipe2) return false;\n"
 "    }\n"
 "    if (qsa_pooled_stale) return false;"),
])

MERGE = r'''#include <optional>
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
'''

edit("src/graphs/build_qwen4exp.cpp", [
("#include <optional>\n", MERGE),
# QSA: the inputs and the pooling window of the whole block, row views for a half
("    const int32_t n_win = lctx.qsa_pooled_stale ? n_blocks : std::min(n_blocks, (n_tokens + r - 1)/r + 1);\n",
 "    // IP-549 step 21: the inputs and the pooling window are those of the whole block, also while one half is built\n"
 "    const int32_t n_full = g_ip549_full_n > 0 ? g_ip549_full_n : n_tokens;\n"
 "    const int32_t n_win = lctx.qsa_pooled_stale ? n_blocks : std::min(n_blocks, (n_full + r - 1)/r + 1);\n"),
("        inp->bias       = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, n_tokens);\n",
 "        inp->bias       = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, n_full);\n"),
("        inp->head_w     = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens);\n",
 "        inp->head_w     = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_full);\n"),
("    auto cut_mask = inp->cut_mask;\n    GGML_ASSERT(cut_mask);\n",
 "    auto cut_mask = inp->cut_mask;\n    GGML_ASSERT(cut_mask);\n"
 "    ggml_tensor * head_w = inp->head_w;\n"
 "    if (g_ip549_full_n > 0) {\n"
 "        cut_mask = ggml_view_2d(ctx0, cut_mask, cut_mask->ne[0], n_tokens, cut_mask->nb[1], (size_t) g_ip549_t0 * cut_mask->nb[1]);\n"
 "        head_w   = ggml_view_2d(ctx0, head_w, head_w->ne[0], n_tokens, head_w->nb[1], (size_t) g_ip549_t0 * head_w->nb[1]);\n"
 "    }\n"),
("ggml_indexer_topk(ctx0, pooled, q, inp->head_w, cut_mask, inp->cell_blk,",
 "ggml_indexer_topk(ctx0, pooled, q, head_w, cut_mask, inp->cell_blk,"),
# the split path, before the layer loop
("    for (int il = n_layer_begin; il < n_layer_end; ++il) {\n        ggml_tensor * inject = nullptr;\n\n        ggml_tensor * per_step_ple = nullptr;\n",
 r'''    // IP-549 step 21 (IP549_PIPE2=<n>): a prompt block of more than n tokens in two halves through every layer, so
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
'''),
])

edit("ggml/src/ggml.c", [
("static int      g_async_early = 10;                // IP549_ASYNC_EARLY: nodes before the first reader (fusions reach 9 ahead)\n",
 "static int      g_async_early = 10;                // IP549_ASYNC_EARLY: nodes before the first reader (fusions reach 9 ahead)\n"
 "static int      g_async_winstop = 0;               // IP-549 step 21: IP549_ASYNC_WINSTOP=1\n"
 "static inline int ip549_prod_op(const struct ggml_tensor * t) {\n"
 "    return t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID || t->op == GGML_OP_MOE_FUSED_UP_GATE || t->op == GGML_OP_FUSED_UP_GATE;\n"
 "}\n"),
("        e = getenv(\"IP549_ASYNC_EARLY\"); if (e) g_async_early = atoi(e);\n",
 "        e = getenv(\"IP549_ASYNC_EARLY\"); if (e) g_async_early = atoi(e);\n"
 "        e = getenv(\"IP549_ASYNC_WINSTOP\"); if (e) g_async_winstop = atoi(e);\n"),
("            for (int r = node_n; r < cgraph->n_nodes && r <= node_n + 9 && nw < 32; r++) {\n",
 "            for (int r = node_n; r < cgraph->n_nodes && r <= node_n + 9 && nw < 32; r++) {\n"
 "                // IP-549 step 21: no fused run continues past the end of a run of products; a reader after one is\n"
 "                // waited for at its own run (IP549_ASYNC_WINSTOP=1)\n"
 "                if (r > node_n && g_async_winstop && ip549_prod_op(cgraph->nodes[r - 1]) && !ip549_prod_op(cgraph->nodes[r])) break;\n"),
])
edit("ggml/src/ggml.c", [
# hot expert jobs (IP549_HOT_NODRAIN=1): sent behind the pending asynchronous products of their coprocessor; those
# replies are read just before the job's own reply, so thread 0 does not wait for them before its share of the CPU part
("    ssize_t r;\n    ip549_async_drain_all();\n    do { r = send(g_hot_job.fd, &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);\n",
 "    ssize_t r;\n"
 "    static int nodrain = -1;\n"
 "    if (nodrain < 0) { const char * e = getenv(\"IP549_HOT_NODRAIN\"); nodrain = e && e[0] == '1'; }\n"
 "    if (!nodrain) ip549_async_drain_all();\n"
 "    do { r = send(g_hot_job.fd, &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);\n"),
("        const int64_t tw = ggml_time_us();\n        ssize_t r;\n        do { r = recv(g_hot_job.fd, &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);\n        g_hot_wait_ms += (ggml_time_us() - tw) / 1e3;\n        ok = r == (ssize_t) sizeof(m) && m.status >= 0;\n",
 "        const int64_t tw = ggml_time_us();\n        ssize_t r;\n"
 "        ip549_async_drain(g_hot_job.L->sess[g_hot_job.a.kind], -1);\n"
 "        do { r = recv(g_hot_job.fd, &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);\n        g_hot_wait_ms += (ggml_time_us() - tw) / 1e3;\n        ok = r == (ssize_t) sizeof(m) && m.status >= 0;\n"),
("            const int64_t tw = ggml_time_us();\n            ssize_t r;\n            do { r = recv(g_hot_job.fd, &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);\n            g_hot_wait_ms += (ggml_time_us() - tw) / 1e3;\n            g_hot_job.ok = r == (ssize_t) sizeof(m) && m.status >= 0;\n",
 "            const int64_t tw = ggml_time_us();\n            ssize_t r;\n"
 "            ip549_async_drain(g_hot_job.L->sess[g_hot_job.a.kind], -1);\n"
 "            do { r = recv(g_hot_job.fd, &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);\n            g_hot_wait_ms += (ggml_time_us() - tw) / 1e3;\n            g_hot_job.ok = r == (ssize_t) sizeof(m) && m.status >= 0;\n"),
])
edit("ggml/src/ggml.c", [
# more regions (IP549_ZC_REGIONS up to 6): two halves in flight keep a group's input over two other groups
("            if (e && atoi(e) >= 2 && atoi(e) <= 3) g_zc_regions = atoi(e);\n",
 "            if (e && atoi(e) >= 2 && atoi(e) <= 6) g_zc_regions = atoi(e);   // IP-549 step 21: up to 6\n"),
("    int last_g[IP549_MAX_SESS] = { -1, -1, -1, -1 }, last2_g[IP549_MAX_SESS] = { -1, -1, -1, -1 };\n",
 "    int last_g[IP549_MAX_SESS] = { -1, -1, -1, -1 }, last2_g[IP549_MAX_SESS] = { -1, -1, -1, -1 };\n"
 "    int hist[IP549_MAX_SESS][8];   // IP-549 step 21: the last groups of each coprocessor, newest first\n"
 "    for (int c = 0; c < IP549_MAX_SESS; c++) for (int q = 0; q < 8; q++) hist[c][q] = -1;\n"),
("        const int back = R == 2 ? last_g[c] : last2_g[c];\n        if (back >= 0) next_i0[back] = g->i0;\n        last2_g[c] = last_g[c];\n        last_g[c] = gi;\n",
 "        const int back = R == 2 ? last_g[c] : R == 3 ? last2_g[c] : hist[c][R - 2];\n        if (back >= 0) next_i0[back] = g->i0;\n"
 "        for (int q = 7; q > 0; q--) hist[c][q] = hist[c][q - 1];\n        hist[c][0] = gi;\n"
 "        last2_g[c] = last_g[c];\n        last_g[c] = gi;\n"),
])
print("0018 applied")
