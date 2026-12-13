#!/usr/bin/env python3
"""IP-549 step 14: sparse attention of a prompt block reads the selected cells in place (patch 0014), on top of 0004 to
0013.
usage: apply_0014.py <source tree>

The prompt path of the sparse layers (iqk_flash_attn_noalibi, one index list for each query token) copied the K and V
rows of each token's list (about 2,080 rows of 544 bytes each for K and for V, 2.3 MB for each token) into a work
buffer and then ran attention over the buffer. Now the K and V helpers of the attention kernel take a table of row
pointers: the table names the rows in the KV cache (padding rows point to a zero row) and every read of a row goes
through it, the K repack too. The same values are read in the same order, so the result is the same bytes.
Used for q8_0 K and V, head size 256 and 8 query heads for each KV head (the branch of the kernel that repacks K for
each block of cells); other shapes keep the copy. The kernel's other product paths refuse a row table.
IP549_QSA_INPLACE=0 gives the copy path."""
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


edit("ggml/src/iqk/iqk_flash_impl.h", [
("#include <cstddef>\n",
 "#include <cstddef>\n\n"
 "// IP-549 step 14: a K or V helper built on one of these data pointers reads its rows through the table\n"
 "struct Ip549RowsTL {\n"
 "    const char * k_data = nullptr;\n"
 "    const char * v_data = nullptr;\n"
 "    const char * const * k_rows = nullptr;\n"
 "    const char * const * v_rows = nullptr;\n"
 "};\n"
 "inline thread_local Ip549RowsTL ip549_rows_tl;\n"),
])

edit("ggml/src/iqk/fa/iqk_fa_templates.h", [
("struct BaseHelper {\n"
 "    BaseHelper(const char * data, int stride) : data(data), block(data), stride(stride) {}\n\n"
 "    //inline void set_block(int k1) { block = data + k1*k_step*stride; }\n"
 "    inline void reset_block() { block = data; }\n"
 "    inline void next_block(int step) { block += step*stride; }\n"
 "    inline const char * lblock(int l1) const { return block + l1*stride; }\n\n"
 "    const char * data;\n"
 "    const char * block;\n"
 "    int stride;\n\n"
 "};\n",
 "struct BaseHelper {\n"
 "    BaseHelper(const char * data, int stride) : data(data), block(data), stride(stride) {\n"
 "        // IP-549 step 14: rows in place through a table of row pointers\n"
 "        if (data && data == ip549_rows_tl.k_data) rows = ip549_rows_tl.k_rows;\n"
 "        else if (data && data == ip549_rows_tl.v_data) rows = ip549_rows_tl.v_rows;\n"
 "    }\n\n"
 "    //inline void set_block(int k1) { block = data + k1*k_step*stride; }\n"
 "    inline void reset_block() { block = data; rpos = 0; }\n"
 "    inline void next_block(int step) { block += step*stride; rpos += step; }\n"
 "    inline const char * lblock(int l1) const { return rows ? rows[rpos + l1] : block + l1*stride; }\n\n"
 "    const char * data;\n"
 "    const char * block;\n"
 "    int stride;\n"
 "    const char * const * rows = nullptr;\n"
 "    int rpos = 0;\n\n"
 "};\n"),
("    static void repack(int nk, const char * q8_data, int q8_stride, block_q8_0_r8 * y) {\n"
 "        constexpr int nblock = D/QK8_0;\n"
 "        const block_q8_0 * x8[8];\n",
 "    static void repack(int nk, const char * q8_data, int q8_stride, block_q8_0_r8 * y, const char * const * rows = nullptr) {\n"
 "        constexpr int nblock = D/QK8_0;\n"
 "        const block_q8_0 * x8[8];\n"),
("            for (int k = 0; k < 8; ++k) x8[k] = (const block_q8_0 *)(q8_data + (row + k)*q8_stride);\n",
 "            for (int k = 0; k < 8; ++k) x8[k] = (const block_q8_0 *)(rows ? rows[row + k] : q8_data + (row + k)*q8_stride);\n"),
("                HelperQ80R8<Dk>::repack(k_step, kh.block, kh.stride, q8r8);\n",
 "                HelperQ80R8<Dk>::repack(k_step, kh.block, kh.stride, q8r8, kh.rows ? kh.rows + kh.rpos : nullptr);\n"),
("            fqkv.normalize_and_store(fms, stride_qkv, qkv, sinkf, sink_stride, M, S);\n"
 "            return;\n"
 "        }\n"
 "    }\n"
 "#if FA_TIMING\n"
 "    Perf perf(false);\n",
 "            fqkv.normalize_and_store(fms, stride_qkv, qkv, sinkf, sink_stride, M, S);\n"
 "            return;\n"
 "        }\n"
 "    }\n"
 "    // IP-549 step 14: the paths below read K through block and stride, not through a row table\n"
 "    GGML_ASSERT(!kh.rows && !vh.rows);\n"
 "#if FA_TIMING\n"
 "    Perf perf(false);\n"),
])

edit("ggml/src/iqk/iqk_flash_attn.cpp", [
("            auto work_m = (ggml_fp16_t *)(work_v + row_size_v*indexer->ne[0]);\n",
 "            auto work_m = (ggml_fp16_t *)(work_v + row_size_v*indexer->ne[0]);\n"
 "            static const bool ip549_inplace = !getenv(\"IP549_QSA_INPLACE\") || atoi(getenv(\"IP549_QSA_INPLACE\")) != 0;\n"
 "            if (ip549_inplace && k != v && neq2/nek2 == 8 && Dk == 256 && Dv == 256 &&\n"
 "                int_type_k_in == GGML_TYPE_Q8_0 && int_type_v == GGML_TYPE_Q8_0) {\n"
 "                // IP-549 step 14: the selected rows are read in place through row tables\n"
 "                thread_local std::vector<const char *> rows;\n"
 "                thread_local std::vector<char> zero;\n"
 "                const size_t rk = row_size_k/nek2, rv = row_size_v/nek2;\n"
 "                if (zero.size() < std::max(rk, rv)) zero.assign(std::max(rk, rv), 0);\n"
 "                rows.resize(2*size_t(nkv));\n"
 "                const char ** rows_k = rows.data();\n"
 "                const char ** rows_v = rows_k + nkv;\n"
 "                for (int iq = first; iq < first + neq1_this_thread; ++iq) {\n"
 "                    auto idx = (const int *)((const char *)indexer->data + iq*indexer->nb[1]);\n"
 "                    auto M = mask ? (const ggml_fp16_t *)((const char *)mask + iq*size_t(stride_m)) : nullptr;\n"
 "                    int last_found = -1;\n"
 "                    for (int j = 0; j < nkv; ++j) {\n"
 "                        if (idx[j] >= 0) {\n"
 "                            work_m[j] = M ? M[idx[j]] : h_zero;\n"
 "                            last_found = j;\n"
 "                        } else {\n"
 "                            work_m[j] = h_inf;\n"
 "                        }\n"
 "                    }\n"
 "                    if (last_found < 0) continue;\n"
 "                    ++last_found;\n"
 "                    const int this_nkv = 32*((last_found + 31)/32);\n"
 "                    GGML_ASSERT(this_nkv <= nkv);\n"
 "                    auto this_q = (const char *)q + iq*stride_q;\n"
 "                    auto this_qkv = qkv + iq*ne1*nb1/sizeof(float);\n"
 "                    for (int ik2 = 0; ik2 < nek2; ++ik2) {\n"
 "                        for (int j = 0; j < this_nkv; ++j) {\n"
 "                            if (idx[j] >= 0) {\n"
 "                                rows_k[j] = (const char *)k + size_t(idx[j])*stride_k + ik2*rk;\n"
 "                                rows_v[j] = (const char *)v + size_t(idx[j])*stride_v + ik2*rv;\n"
 "                            } else {\n"
 "                                rows_k[j] = zero.data();\n"
 "                                rows_v[j] = zero.data();\n"
 "                            }\n"
 "                        }\n"
 "                        ip549_rows_tl.k_data = (const char *) rows_k; ip549_rows_tl.k_rows = rows_k;\n"
 "                        ip549_rows_tl.v_data = (const char *) rows_v; ip549_rows_tl.v_rows = rows_v;\n"
 "                        const bool ok = iqk_flash_attn_impl(int_type_k_in, int_type_v,\n"
 "                                    Dk, Dv, neq2/nek2, this_nkv, nbq2, row_size_k, row_size_v, 0, Dv,\n"
 "                                    (const float *)(this_q + ik2*(neq2/nek2)*nbq2),\n"
 "                                    (const char *) rows_k, (const char *) rows_v,\n"
 "                                    work_m, (const float *)sinks, 1, scale, softcap,\n"
 "                                    this_qkv + ik2*(neq2/nek2)*nb1/sizeof(float), nullptr, nullptr);\n"
 "                        ip549_rows_tl = Ip549RowsTL{};\n"
 "                        if (!ok) return false;\n"
 "                    }\n"
 "                }\n"
 "                return true;\n"
 "            }\n"),
])
print("0014: sparse attention of a prompt block reads the selected cells in place")
