#!/usr/bin/env python3
"""IP-549 step 8b: writes the CPU prefill changes of patch 0007 into an ik_llama.cpp tree (pin c1ff7dc1 + 0004 + 0005 + 0006).
usage: apply_0007.py <source tree>
1. Indexer top-k of prompt blocks: selection (nth_element + one pass) in place of a heap sort of all cells.
   The result is the same set of cells; equal scores at the cut go to the lowest cell numbers. Output is in cell order.
2. MASK_TO_IDX: no qsort when the cells are in order already.
3. NEON path for the sum of up * sigmoid(gate) in prompt blocks of 32 rows or more (it called scalar expf).
   Smaller batches (decode, drafts) keep the scalar path, so decode gives the same bits as before.
IP549_OLD=<bits> gives the old path: 1 = top-k, 2 = sigmoid sum."""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def edit(rel, pairs):
    p = root / rel
    s = p.read_text()
    for old, new, count in pairs:
        assert s.count(old) == count, (rel, old[:60], s.count(old))
        s = s.replace(old, new)
    p.write_text(s)


edit("ggml/src/iqk/iqk_mul_mat.cpp", [
    ("""size_t iqk_idx_topk_work_buffer_size(const struct ggml_tensor * dst, int nthread) {""",
     """// IP-549: the cells with the ntop largest values, in increasing cell order. Equal values at the cut go to the
// lowest cells. out has room for n entries and is also the work area.
static inline void iqk_select_topk(int n, int ntop, const float * v, int32_t * out) {
    auto tmp = (float *)out;
    std::memcpy(tmp, v, n*sizeof(float));
    std::nth_element(tmp, tmp + ntop - 1, tmp + n, std::greater<float>());
    const float t = tmp[ntop-1];
    int n_gt = 0;
    for (int j = 0; j < ntop - 1; ++j) n_gt += tmp[j] > t;
    int ties = ntop - n_gt;
    int k = 0;
    for (int j = 0; j < n; ++j) {
        const float x = v[j];
        const int eq = x == t;
        out[k] = j;
        k += int(x > t) | (eq & int(ties > 0));
        ties -= eq;
    }
    for (; k < ntop; ++k) out[k] = 0;
}
static bool ip549_old(int bit) {
    static const int old = [] { const char * e = getenv("IP549_OLD"); return e ? atoi(e) : 0; }();
    return (old & bit) != 0;
}

size_t iqk_idx_topk_work_buffer_size(const struct ggml_tensor * dst, int nthread) {""", 1),
    ("""            for (int j = 0; j < n_kv; ++j) sorted[j] = j;
            if (c) {
                iqk_indexer_mask_row(m, iq, 0, n_kv, score_c);
                auto idx = (const int32_t *)c->data;
                for (int j = 0; j < n_kv; ++j) score_c[j] += score[idx[j]];
                std::partial_sort(sorted, sorted + n_top_k, sorted + n_kv, [score_c] (int32_t l, int32_t r) -> bool { return score_c[l] > score_c[r]; });
            } else {
                std::partial_sort(sorted, sorted + n_top_k, sorted + n_kv, [score] (int32_t l, int32_t r) -> bool { return score[l] > score[r]; });
            }
""",
     """            if (c) {
                iqk_indexer_mask_row(m, iq, 0, n_kv, score_c);
                auto idx = (const int32_t *)c->data;
                for (int j = 0; j < n_kv; ++j) score_c[j] += score[idx[j]];
            }
            if (!ip549_old(1)) {
                iqk_select_topk(n_kv, n_top_k, score_c, sorted);
            } else {
                for (int j = 0; j < n_kv; ++j) sorted[j] = j;
                std::partial_sort(sorted, sorted + n_top_k, sorted + n_kv, [score_c] (int32_t l, int32_t r) -> bool { return score_c[l] > score_c[r]; });
            }
""", 1),
])

edit("ggml/src/ggml.c", [
    ("""static void ggml_compute_forward_mask_topk_to_idx(const struct ggml_compute_params * params,""",
     """// IP-549: the top-k of prompt blocks arrives in cell order, so the sort is not necessary
static inline void ip549_sort_i32(int32_t * a, int n) {
    for (int j = 1; j < n; ++j) {
        if (a[j-1] > a[j]) { qsort(a, n, sizeof(int32_t), ggml_compare_i32); return; }
    }
}

static void ggml_compute_forward_mask_topk_to_idx(const struct ggml_compute_params * params,""", 1),
    ("""            qsort(cols, nc, sizeof(int32_t), ggml_compare_i32);""", """            ip549_sort_i32(cols, nc);""", 1),
    ("""        qsort(cols, nc, sizeof(int32_t), ggml_compare_i32);
        for (int j = 0; j < nc; ++j) y[idx++] = ne00 + cols[j];""",
     """        ip549_sort_i32(cols, nc);
        for (int j = 0; j < nc; ++j) y[idx++] = ne00 + cols[j];""", 1),
])

edit("ggml/src/iqk/iqk_cpu_ops.cpp", [
    ("""void iqk_op_multiadd_unary_scale(struct ggml_tensor * dst, int ith, int nth) {
""",
     """#if defined(__ARM_NEON) && defined(__aarch64__)
namespace {
// IP-549: the non-AVX2 path above calls scalar expf 64 times per block
inline void multi_add_unary_64_neon(int ne0, int nsum, const float * gate, const float * up, float * dst, float scale) {
    float32x4_t acc[16];
    for (int j = 0; j < 16; ++j) acc[j] = vdupq_n_f32(0.0f);
    const auto one = vdupq_n_f32(1.0f);
    for (int row = 0; row < nsum; ++row) {
        for (int j = 0; j < 16; ++j) {
            auto g = vaddq_f32(one, v_expf(vnegq_f32(vld1q_f32(gate + 4*j))));
            acc[j] = vaddq_f32(acc[j], vdivq_f32(vld1q_f32(up + 4*j), g));
        }
        gate += ne0;
        up   += ne0;
    }
    const auto vs = vdupq_n_f32(scale);
    for (int j = 0; j < 16; ++j) vst1q_f32(dst + 4*j, vmulq_f32(vs, acc[j]));
}
}
#endif

void iqk_op_multiadd_unary_scale(struct ggml_tensor * dst, int ith, int nth) {
""", 1),
    ("""    for (int i = first; i < last; i += 64) {
        int row = i / ne0;
        int i0  = i - row*ne0;
        multi_add_unary_64(ne0, nused, x + row*ne0*nused + i0, y + row*ne0*nused + i0, z + i, scale);
    }
""",
     """#if defined(__ARM_NEON) && defined(__aarch64__)
    // IP-549: prompt blocks (32 rows or more) take the NEON path. Smaller batches (decode, drafts) keep the scalar
    // path, so their results are the same bits as before.
    static const bool old_path = [] { const char * e = getenv("IP549_OLD"); return e && (atoi(e) & 2); }();
    if (dst->ne[1] >= 32 && !old_path) {
        for (int i = first; i < last; i += 64) {
            int row = i / ne0;
            int i0  = i - row*ne0;
            multi_add_unary_64_neon(ne0, nused, x + row*ne0*nused + i0, y + row*ne0*nused + i0, z + i, scale);
        }
        return;
    }
#endif
    for (int i = first; i < last; i += 64) {
        int row = i / ne0;
        int i0  = i - row*ne0;
        multi_add_unary_64(ne0, nused, x + row*ne0*nused + i0, y + row*ne0*nused + i0, z + i, scale);
    }
""", 1),
])
print("0007 applied")
