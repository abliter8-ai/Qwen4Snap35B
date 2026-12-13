#!/usr/bin/env python3
"""IP-549 step 13, REJECTED (test only, not in the lane): sparse attention of a prompt block reads the selected cells
once for a group of tokens, on top of 0004 to 0012.
usage: apply_qsa_group.py <source tree>
Result (snap2, 11 December, 13K text, requests 1 and 2): 0012 223.0, 237.3 tok/s; G=4 207.1, 212.9; G=8 197.2, 205.0;
G=16 188.0, 197.7. The union of 16 consecutive tokens is 4,859 cells against 2,050 for one token: consecutive tokens
share too few cells, and attention over the larger union costs more than the copies it saves.

In a prompt block the layers with the sparse indexer give each query token a list of about 2,050 cells (top-k blocks
of 4 cells, sorted). The CPU path copies the K and V rows of each token's list into a work buffer (2.3 MB for each
token, 2.3 GB for each 1,024-token block and layer) and then runs attention over them. Consecutive tokens select
mostly the same blocks. Now a thread takes G consecutive tokens, merges their lists (the union), copies the K and V
rows of the union once and runs the attention of each token over the union with its own mask (-inf for the cells it
did not select). A group stops growing when its union would pass 4 lists.
The cells that a token uses and their order do not change; the masked cells add exact zeros. The blocks of 32 cells
of the online softmax fall at other places, so the result differs at rounding level.
IP549_QSA_GROUP=<G> (default 8; 1 = the old path). IP549_QSA_STATS=1 prints the mean list and union sizes at exit."""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def edit(rel, pairs):
    p = root / rel
    s = p.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, (rel, old[:80], s.count(old))
        s = s.replace(old, new)
    p.write_text(s)


edit("ggml/src/iqk/iqk_flash_attn.cpp", [
("#include <unordered_set>\n",
 "#include <unordered_set>\n#include <atomic>\n#include <cstdlib>\n"
 "\n// IP-549 step 13: sparse attention of a prompt block, one copy of the selected cells for a group of tokens\n"
 "struct Ip549QsaStats {\n"
 "    std::atomic<uint64_t> tokens{0}, groups{0}, listed{0}, covered{0};\n"
 "    ~Ip549QsaStats() {\n"
 "        if (getenv(\"IP549_QSA_STATS\") && tokens > 0)\n"
 "            fprintf(stderr, \"ip549: sparse attention groups: %llu tokens in %llu groups, mean list %.0f cells, mean union %.0f cells\\n\",\n"
 "                    (unsigned long long) tokens.load(), (unsigned long long) groups.load(), (double) listed / tokens, (double) covered / tokens);\n"
 "    }\n"
 "};\n"
 "static Ip549QsaStats g_ip549_qsa;\n"
 "static int ip549_qsa_group() {\n"
 "    static const int g = getenv(\"IP549_QSA_GROUP\") ? atoi(getenv(\"IP549_QSA_GROUP\")) : 8;\n"
 "    return g;\n"
 "}\n"),
("            auto work_m = (ggml_fp16_t *)(work_v + row_size_v*indexer->ne[0]);\n",
 "            auto work_m = (ggml_fp16_t *)(work_v + row_size_v*indexer->ne[0]);\n"
 "            if (ip549_qsa_group() > 1 && k != v) {\n"
 "                thread_local std::vector<int> uni, tmp;\n"
 "                thread_local std::vector<char> gbuf;\n"
 "                thread_local std::vector<ggml_fp16_t> gm;\n"
 "                const int G = ip549_qsa_group(), cap = 4*nkv;\n"
 "                uint64_t n_tok = 0, n_grp = 0, n_list = 0, n_cov = 0;\n"
 "                auto list_len = [&](const int * idx) { int n = 0; while (n < nkv && idx[n] >= 0) ++n; return n; };\n"
 "                for (int iq0 = first; iq0 < first + neq1_this_thread; ) {\n"
 "                    // the group: up to G tokens while the union stays within cap cells\n"
 "                    uni.clear();\n"
 "                    int iq1 = iq0;\n"
 "                    while (iq1 < first + neq1_this_thread && iq1 - iq0 < G) {\n"
 "                        auto idx = (const int *)((const char *)indexer->data + iq1*indexer->nb[1]);\n"
 "                        const int n = list_len(idx);\n"
 "                        tmp.resize(uni.size() + n);\n"
 "                        auto e = std::set_union(uni.begin(), uni.end(), idx, idx + n, tmp.begin());\n"
 "                        if (iq1 > iq0 && 32*(((e - tmp.begin()) + 31)/32) > cap) break;\n"
 "                        tmp.resize(e - tmp.begin());\n"
 "                        uni.swap(tmp);\n"
 "                        n_list += n;\n"
 "                        ++iq1;\n"
 "                    }\n"
 "                    const int U = (int) uni.size(), Up = 32*((U + 31)/32);\n"
 "                    n_tok += iq1 - iq0; n_grp++; n_cov += (uint64_t) U*(iq1 - iq0);\n"
 "                    if (U == 0) { iq0 = iq1; continue; }\n"
 "                    const size_t need = (row_size_k + row_size_v)*size_t(Up) + 64;\n"
 "                    if (gbuf.size() < need) gbuf.resize(need);\n"
 "                    char * gk = (char *)(((uintptr_t) gbuf.data() + 63) & ~(uintptr_t) 63);\n"
 "                    char * gv = gk + row_size_k*Up;\n"
 "                    for (int j = 0; j < U; ++j) {\n"
 "                        std::memcpy(gk + row_size_k*j, (const char *)k + size_t(uni[j])*stride_k, row_size_k);\n"
 "                        std::memcpy(gv + row_size_v*j, (const char *)v + size_t(uni[j])*stride_v, row_size_v);\n"
 "                    }\n"
 "                    if (Up > U) {\n"
 "                        std::memset(gk + row_size_k*U, 0, row_size_k*(Up - U));\n"
 "                        std::memset(gv + row_size_v*U, 0, row_size_v*(Up - U));\n"
 "                    }\n"
 "                    if ((int) gm.size() < Up) gm.resize(Up);\n"
 "                    for (int iq = iq0; iq < iq1; ++iq) {\n"
 "                        auto idx = (const int *)((const char *)indexer->data + iq*indexer->nb[1]);\n"
 "                        auto M = mask ? (const ggml_fp16_t *)((const char *)mask + iq*size_t(stride_m)) : nullptr;\n"
 "                        for (int j = 0; j < Up; ++j) gm[j] = h_inf;\n"
 "                        int p = 0, last = -1;\n"
 "                        const int n = list_len(idx);\n"
 "                        for (int j = 0; j < n; ++j) {\n"
 "                            while (uni[p] != idx[j]) ++p;\n"
 "                            gm[p] = M ? M[idx[j]] : h_zero;\n"
 "                            last = p;\n"
 "                        }\n"
 "                        if (last < 0) continue;\n"
 "                        const int this_nkv = 32*((last + 1 + 31)/32);\n"
 "                        auto this_q = (const char *)q + iq*stride_q;\n"
 "                        auto this_qkv = qkv + iq*ne1*nb1/sizeof(float);\n"
 "                        for (int ik2 = 0; ik2 < nek2; ++ik2) {\n"
 "                            if (!iqk_flash_attn_impl(int_type_k_in, int_type_v,\n"
 "                                        Dk, Dv, neq2/nek2, this_nkv, nbq2, row_size_k, row_size_v, 0, Dv,\n"
 "                                        (const float *)(this_q + ik2*(neq2/nek2)*nbq2),\n"
 "                                        gk + ik2*row_size_k/nek2, gv + ik2*row_size_v/nek2,\n"
 "                                        gm.data(), (const float *)sinks, 1, scale, softcap,\n"
 "                                        this_qkv + ik2*(neq2/nek2)*nb1/sizeof(float), nullptr, nullptr)) return false;\n"
 "                        }\n"
 "                    }\n"
 "                    iq0 = iq1;\n"
 "                }\n"
 "                g_ip549_qsa.tokens += n_tok; g_ip549_qsa.groups += n_grp; g_ip549_qsa.listed += n_list; g_ip549_qsa.covered += n_cov;\n"
 "                return true;\n"
 "            }\n"),
])
print("0013: sparse attention, one copy of the selected cells for a group of tokens")
