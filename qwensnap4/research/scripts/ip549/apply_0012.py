#!/usr/bin/env python3
"""IP-549 step 13: the recurrent layers of a prompt block on ARM (patch 0012), on top of 0004 to 0011.
usage: apply_0012.py <source tree>

1. SSM convolution (iqk_ssm_conv4, 4 taps over time for each of 8,192 rows). The NEON code took 16 rows and walked all
   tokens of the block for them: each step is 32 KB further in the input and in the output, so every load and store
   is a cache miss (6.8 ms for a 1,024-token block). Now a thread takes its rows token by token: the three earlier
   tokens of its rows are still in the first-level cache and the input and output are read and written in order.
   The arithmetic of each element is the same (one product, three fused multiply-adds, in the same order), so the
   result is the same bytes. The old path stays for an output that overlaps the input.
2. Delta-net recurrence (iqk_fused_delta_net, 32 heads with a 128 x 128 state). The x86 path already splits the work
   over (head, 32 rows of the state): the rows are independent, the slice stays in the first-level cache and there are
   more tasks than heads. The NEON path did not have it. The row form alone gave no gain on the Snaps (the old code was
   at the limit of floating-point operations for each cycle: 24,600 vector operations for each token and head). So
   the NEON row form also keeps the state as sigma * S: the decay of a token changes sigma only, the update is one
   fused multiply-add for each element, and it runs in the same pass as the two products of the next token (12,300
   vector operations). The limits of +-1e6 are kept through a bound on the largest element; a slice that comes near
   them goes back to the plain form. The result differs from the old NEON path at rounding level.
IP549_REC_OLD=1 gives the old convolution, =2 the old delta-net, =3 both."""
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


edit("ggml/src/iqk/iqk_cpu_ops.cpp", [(
'''#elif defined __ARM_NEON
    if (nt <= 32 || nc != 4 || nr%16 != 0) {
        return false;
    }
''', '''#elif defined __ARM_NEON
    if (nt <= 32 || nc != 4 || nr%16 != 0) {
        return false;
    }
    {
        // IP-549 step 13: token by token for the rows of this thread (see scripts/ip549/apply_0012.py)
        static int old_path = -1;
        if (old_path < 0) { const char * e = getenv("IP549_REC_OLD"); old_path = e ? (atoi(e) & 1) : 0; }
        const float * out_base = dst_silu ? dst_silu : dst;
        const size_t xstep = nb11/sizeof(float);
        const float * in_end  = x0_in + (size_t)(nt - 1)*xstep + nr;
        const bool overlap = !(out_base + (size_t)nr*nt <= x0_in || out_base >= in_end) ||
                             !(dst + (size_t)nr*nt + (size_t)nc*nr <= x0_in || dst >= in_end);
        if (!old_path && !overlap && nb10 == sizeof(float) && nr <= 16384) {
            const int nr16s = nr/16;
            const int dr16s = (nr16s + nth - 1)/nth;
            const int r0 = 16*std::min(nr16s, ith*dr16s);
            const int r1 = 16*std::min(nr16s, ith*dr16s + dr16s);
            const int n  = r1 - r0;
            if (n <= 0) return true;
            static thread_local std::vector<float> buf;
            if ((int)buf.size() < 7*n + 16) buf.resize(7*n + 16);
            float * c0 = buf.data(), * c1 = c0 + n, * c2 = c1 + n, * c3 = c2 + n;
            float * h0 = c3 + n, * h1 = h0 + n, * h2 = h1 + n;   // the three inputs before the block, oldest first
            const size_t cstep = nb21/sizeof(float), sstep = nb01/sizeof(float);
            for (int r = 0; r < n; ++r) {
                const float * cr = c_in + (size_t)(r0 + r)*cstep;
                c0[r] = cr[0]; c1[r] = cr[1]; c2[r] = cr[2]; c3[r] = cr[3];
                const float * sr = s0_in + (size_t)(r0 + r)*sstep;
                h0[r] = sr[0]; h1[r] = sr[1]; h2[r] = sr[2];
            }
            const int nt4 = 4*(nt/4);   // the old code sums the last nt%4 tokens from zero: keep that, the bytes stay the same
            for (int t = 0; t < nt; ++t) {
                const float * xt = x0_in + r0 + (size_t)t*xstep;
                const float * pa = t >= 3 ? xt - 3*xstep : t == 0 ? h0 : t == 1 ? h1 : h2;
                const float * pb = t >= 2 ? xt - 2*xstep : t == 0 ? h1 : h2;
                const float * pc = t >= 1 ? xt - 1*xstep : h2;
                float * o = (float *)out_base + r0 + (size_t)t*nr;
                const bool from_zero = t >= nt4;
                for (int r = 0; r < n; r += 4) {
                    float32x4_t s = from_zero ? vfmaq_f32(vdupq_n_f32(0.0f), vld1q_f32(pa + r), vld1q_f32(c0 + r))
                                              : vmulq_f32(vld1q_f32(pa + r), vld1q_f32(c0 + r));
                    s = vfmaq_f32(s, vld1q_f32(pb + r), vld1q_f32(c1 + r));
                    s = vfmaq_f32(s, vld1q_f32(pc + r), vld1q_f32(c2 + r));
                    s = vfmaq_f32(s, vld1q_f32(xt + r), vld1q_f32(c3 + r));
                    if (dst_silu) s = v_silu(s);
                    vst1q_f32(o + r, s);
                }
            }
            // the state for the next block: the last four inputs of each row, oldest first
            float * s = dst + (size_t)nr*nt;
            for (int r = 0; r < n; ++r) {
                float * sr = s + (size_t)(r0 + r)*cstep;
                for (int ic = 0; ic < 4; ++ic) sr[ic] = x0_in[r0 + r + (size_t)(nt - 4 + ic)*xstep];
            }
            return true;
        }
    }
''')])

edit("ggml/src/iqk/iqk_mul_mat.cpp", [(
'''template <int head_dim>
void iqk_fused_delta_net_impl(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth) {
#ifdef __ARM_NEON
''', '''#ifdef __ARM_NEON
} // namespace
#include <atomic>
namespace {
// IP-549 step 13: counts for IP549_REC_STATS=1 (tokens of a slice in the sigma form and in the plain form)
struct Ip549DnStats {
    std::atomic<uint64_t> lazy{0}, plain{0}, clamped{0};
    ~Ip549DnStats() {
        if (getenv("IP549_REC_STATS") && lazy + plain > 0)
            fprintf(stderr, "ip549: delta-net slices: %llu token steps in the sigma form, %llu in the plain form (%llu of them near the limits)\\n",
                    (unsigned long long) lazy.load(), (unsigned long long) plain.load(), (unsigned long long) clamped.load());
    }
};
static Ip549DnStats g_ip549_dn;
// IP-549 step 13: the row form of the prompt path for NEON (see the AVX2 function above and scripts/ip549/apply_0012.py).
// A task is (head, kRows rows of the state). The slice is kept as S[col*kRows + row], 16 KB for head_dim 128.
template <int head_dim>
IQK_NOINLINE void iqk_fused_delta_net_rows_neon(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, int ith, int nth) {
    constexpr int kRows = 32;
    constexpr int kV = kRows/4;
    static_assert(head_dim % kRows == 0);
    constexpr int nblock = head_dim/kRows;
    const int ntask = n_heads * n_seqs * nblock;
    const int tasks_per_thread = (ntask + nth - 1)/nth;
    const int first = ith*tasks_per_thread;
    const int last  = std::min(ntask, first + tasks_per_thread);

    const float scale = 1.0f / sqrtf((float) head_dim);

    alignas(64) float S[head_dim*kRows];
    uint64_t n_lazy = 0, n_plain = 0, n_clamped = 0;

    for (int task = first; task < last; ++task) {
        const int h_idx = task / nblock;
        const int r0    = (task % nblock) * kRows;
        const int batch_idx = h_idx / n_heads;
        const int head_idx  = h_idx % n_heads;
        const int head_idx_kq = repeat_type == 0 ? head_idx / gqa_ratio : head_idx % (n_heads/gqa_ratio);

        const int qkv_head_offset_kq  = batch_idx * (head_dim * n_tokens * n_heads/gqa_ratio) + head_idx_kq * (head_dim * n_tokens);
        const int qkv_token_stride = head_dim;
        const int g_batch_offset   = batch_idx * n_tokens * n_heads;
        const int state_head_offset = batch_idx * (head_dim * head_dim * n_heads) + head_idx * (head_dim * head_dim);
        const int out_head_offset  = batch_idx * (head_dim * n_heads * n_tokens) + head_idx * head_dim + r0;
        const int out_token_stride = head_dim * n_heads;

        for (int col = 0; col < head_dim; ++col) {
            std::memcpy(S + col*kRows, state_in + state_head_offset + col*head_dim + r0, kRows*sizeof(float));
        }

        const auto vmin = vdupq_n_f32(-1e6f);
        const auto vmax = vdupq_n_f32( 1e6f);

        // The state is kept as sigma * S: a token's decay then changes sigma only, and the update of the slice is one
        // fused multiply-add for each element (it was a product, a fused multiply-add and two limits). The limits of
        // +-1e6 are kept by a bound: bound >= the largest |state| of the slice. While the bound is under 1e6 no element
        // can pass the limit. If it ever gets there, the slice goes back to the plain form with the limits (clamped).
        float sigma = 1.0f;
        bool clamped = false;
        float bound;
        {
            auto vb = vdupq_n_f32(0.0f);
            for (int i = 0; i < head_dim*kRows; i += 4) vb = vmaxq_f32(vb, vabsq_f32(vld1q_f32(S + i)));
            bound = vmaxvq_f32(vb);
            if (!(bound < 5e5f)) clamped = true;
        }

        const float * q_base = q_data + qkv_head_offset_kq;
        const float * k_base = k_data + qkv_head_offset_kq;

        // the sums of the first token: S times k and S times q
        float32x4_t vp[kV], ov[kV];
        for (int j = 0; j < kV; ++j) { vp[j] = vdupq_n_f32(0.0f); ov[j] = vdupq_n_f32(0.0f); }
        for (int col = 0; col < head_dim; ++col) {
            const auto kc = vld1q_dup_f32(k_base + col);
            const auto qc = vld1q_dup_f32(q_base + col);
            const float * sc = S + col*kRows;
            for (int j = 0; j < kV; ++j) {
                const auto u = vld1q_f32(sc + 4*j);
                vp[j] = vfmaq_f32(vp[j], u, kc);
                ov[j] = vfmaq_f32(ov[j], u, qc);
            }
        }

        for (int t = 0; t < n_tokens; ++t) {
            const float * q_t = q_base + t * qkv_token_stride;
            const float * k_t = k_base + t * qkv_token_stride;
            const float * v_t = v_data + batch_idx * vnb3 + head_idx * vnb2 + t * vnb1 + r0;

            const float g_val    = g_data[g_batch_offset + t * n_heads + head_idx];
            const float beta_raw = beta_data[g_batch_offset + t * n_heads + head_idx];

            auto vqksum = vdupq_n_f32(0.0f);
            auto vkmax  = vdupq_n_f32(0.0f);
            for (int i = 0; i < head_dim; i += 4) {
                const auto vk = vld1q_f32(k_t + i);
                vqksum = vfmaq_f32(vqksum, vld1q_f32(q_t + i), vk);
                vkmax  = vmaxq_f32(vkmax, vabsq_f32(vk));
            }
            const float kq_sum = vaddvq_f32(vqksum);
            const float k_max  = vmaxvq_f32(vkmax);

            const float beta_val = 1.0f / (1.0f + expf(-beta_raw));
            const float decay    = expf(fminf(g_val, 50.0f));
            const float attn_score = kq_sum * scale;

            float * out_t = out_data + out_head_offset + t * out_token_stride;

            const auto vsig  = vdupq_n_f32(sigma);
            const auto vbeta = vdupq_n_f32(beta_val);
            const auto vd    = vdupq_n_f32(decay);
            const auto vsc   = vdupq_n_f32(scale);
            const auto vas   = vdupq_n_f32(attn_score);
            float32x4_t vn[kV];
            auto vnmax = vdupq_n_f32(0.0f);
            for (int j = 0; j < kV; ++j) {
                // v_new = v * beta - v_prime * beta * decay;   out = out_val * decay * scale + v_new * attn_score
                const auto sk = vmulq_f32(vp[j], vsig);
                const auto sq = vmulq_f32(ov[j], vsig);
                vn[j] = vfmsq_f32(vmulq_f32(vld1q_f32(v_t + 4*j), vbeta), vmulq_f32(sk, vbeta), vd);
                vst1q_f32(out_t + 4*j, vfmaq_f32(vmulq_f32(vmulq_f32(sq, vd), vsc), vn[j], vas));
                vnmax = vmaxq_f32(vnmax, vabsq_f32(vn[j]));
            }

            const bool has_next = t + 1 < n_tokens;
            const float * k_n = has_next ? k_t + qkv_token_stride : k_t;
            const float * q_n = has_next ? q_t + qkv_token_stride : q_t;
            for (int j = 0; j < kV; ++j) { vp[j] = vdupq_n_f32(0.0f); ov[j] = vdupq_n_f32(0.0f); }

            if (!clamped) {
                bound = decay * bound + vmaxvq_f32(vnmax) * k_max;
                if (!(bound < 5e5f)) clamped = true;
            }
            float sigma_new = sigma * decay;
            if (clamped || !(sigma_new > 1e-12f && sigma_new < 1e12f)) {
                // plain form for this token: S = sigma * slice first, then S = limit(S * decay + v_new (x) k)
                for (int col = 0; col < head_dim; ++col) {
                    const auto kc = vld1q_dup_f32(k_t + col);
                    const auto kn = vld1q_dup_f32(k_n + col);
                    const auto qn = vld1q_dup_f32(q_n + col);
                    float * sc = S + col*kRows;
                    for (int j = 0; j < kV; ++j) {
                        auto u = vmulq_f32(vld1q_f32(sc + 4*j), vsig);
                        u = vfmaq_f32(vmulq_f32(u, vd), vn[j], kc);
                        u = vmaxq_f32(vminq_f32(u, vmax), vmin);
                        vst1q_f32(sc + 4*j, u);
                        vp[j] = vfmaq_f32(vp[j], u, kn);
                        ov[j] = vfmaq_f32(ov[j], u, qn);
                    }
                }
                sigma = 1.0f;
                n_plain++; n_clamped += clamped;
            } else {
                // slice += (v_new / sigma_new) (x) k, and the sums of the next token in the same pass
                const auto vinv = vdupq_n_f32(1.0f / sigma_new);
                float32x4_t w[kV];
                for (int j = 0; j < kV; ++j) w[j] = vmulq_f32(vn[j], vinv);
                for (int col = 0; col < head_dim; ++col) {
                    const auto kc = vld1q_dup_f32(k_t + col);
                    const auto kn = vld1q_dup_f32(k_n + col);
                    const auto qn = vld1q_dup_f32(q_n + col);
                    float * sc = S + col*kRows;
                    for (int j = 0; j < kV; ++j) {
                        const auto u = vfmaq_f32(vld1q_f32(sc + 4*j), w[j], kc);
                        vst1q_f32(sc + 4*j, u);
                        vp[j] = vfmaq_f32(vp[j], u, kn);
                        ov[j] = vfmaq_f32(ov[j], u, qn);
                    }
                }
                sigma = sigma_new;
                n_lazy++;
            }
        }

        // back to the plain form, inside the limits
        {
            const auto vsig = vdupq_n_f32(sigma);
            for (int i = 0; i < head_dim*kRows; i += 4) {
                vst1q_f32(S + i, vmaxq_f32(vminq_f32(vmulq_f32(vld1q_f32(S + i), vsig), vmax), vmin));
            }
        }

        for (int col = 0; col < head_dim; ++col) {
            std::memcpy(state_out + state_head_offset + col*head_dim + r0, S + col*kRows, kRows*sizeof(float));
        }
    }
    g_ip549_dn.lazy += n_lazy; g_ip549_dn.plain += n_plain; g_ip549_dn.clamped += n_clamped;
}
#endif
template <int head_dim>
void iqk_fused_delta_net_impl(int n_heads, int gqa_ratio, int repeat_type, int n_tokens, int n_seqs,
        size_t vnb1, size_t vnb2, size_t vnb3,
        const float * q_data, const float * k_data, const float * v_data, const float * g_data, const float * beta_data,
        const float * state_in, float * out_data, float * state_out, float * saved_steps, int state_step_stride, int ith, int nth) {
#ifdef __ARM_NEON
    {
        static int old_path = -1;
        if (old_path < 0) { const char * e = getenv("IP549_REC_OLD"); old_path = e ? (atoi(e) & 2) : 0; }
        if (!old_path && n_tokens >= 32 && !saved_steps) {
            iqk_fused_delta_net_rows_neon<head_dim>(n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs, vnb1, vnb2, vnb3,
                    q_data, k_data, v_data, g_data, beta_data, state_in, out_data, state_out, ith, nth);
            return;
        }
    }
''')])

# IP549_DISPATCH_LOG=<n>: one line for each of the first n NPU dispatches of the process (dense and hot expert): the
# coprocessor, the idle time since the last dispatch ended, the round trip on the host and the coprocessor's own time.
edit("ggml/src/ggml.c", [
("static uint64_t g_zc_plans = 0, g_zc_bytes = 0, g_zc_copy_bytes = 0;\n",
 "static uint64_t g_zc_plans = 0, g_zc_bytes = 0, g_zc_copy_bytes = 0;\n"
 "// IP-549 step 13: dispatch log\n"
 "static int      g_dlog = -1;\n"
 "static int64_t  g_dlog_last_end = 0;\n"
 "static void ip549_dlog(const char * kind, int sess, const char * name, int n, int64_t t_send, double dsp_ms) {\n"
 "    if (g_dlog < 0) { const char * e = getenv(\"IP549_DISPATCH_LOG\"); g_dlog = e ? atoi(e) : 0; }\n"
 "    const int64_t now = ggml_time_us();\n"
 "    if (g_dlog > 0) {\n"
 "        g_dlog--;\n"
 "        fprintf(stderr, \"ip549-d: %s cop %d %-28s n %5d idle %7.2f ms round trip %6.2f ms coprocessor %6.2f ms\\n\", kind, sess, name, n,\n"
 "                g_dlog_last_end ? (t_send - g_dlog_last_end) / 1e3 : 0.0, (now - t_send) / 1e3, dsp_ms);\n"
 "    }\n"
 "    g_dlog_last_end = now;\n"
 "}\n"),
("                    g_npu_ms += (ggml_time_us() - g->t_send) / 1e3;\n                    if (g->n_cpu > 0) {",
 "                    g_npu_ms += (ggml_time_us() - g->t_send) / 1e3;\n                    ip549_dlog(\"dense\", g->sess, node->src[0]->name, g->n_tokens, g->t_send, m.t[3]);\n                    if (g->n_cpu > 0) {"),
("            g_hot_job.ok = r == (ssize_t) sizeof(m) && m.status >= 0;\n            if (g_hot_job.ok) g_hot_job.dsp_ms = m.t[3];\n",
 "            g_hot_job.ok = r == (ssize_t) sizeof(m) && m.status >= 0;\n            if (g_hot_job.ok) g_hot_job.dsp_ms = m.t[3];\n"
 "            if (g_hot_job.ok) ip549_dlog(\"hot  \", g_hot_job.L->sess[g_hot_job.a.kind], g_hot_job.a.w->name, g_hot_job.P, g_hot_job.t0, m.t[3]);\n"),
])

# Sparse attention of a prompt block: the graph gathers the selected cells (top-k lists) only when the cache holds
# 3 lists or more (6,240 cells); below that it computes attention over every cell with a mask. On the Snap the gather
# path costs 74 ms for a block of 1,024 tokens and the masked path 22 ms for each 1,024 cells in the cache (11 December),
# so the gather path is faster from 3,400 cells. IP549_QSA_GATHER_X sets the factor: default 1.5 (3,120 cells);
# 3 is the upstream value.
edit("src/graphs/build_qwen4exp.cpp", [
("                int n_kv_min = ggml_backend_buffer_is_host(kv_self.k_l[il]->buffer) ? 3*n_pad : 8*n_pad;\n",
 "                static const float ip549_gather_x = getenv(\"IP549_QSA_GATHER_X\") ? (float) atof(getenv(\"IP549_QSA_GATHER_X\")) : 1.5f;\n"
 "                int n_kv_min = ggml_backend_buffer_is_host(kv_self.k_l[il]->buffer) ? (int) (ip549_gather_x*n_pad) : 8*n_pad;\n"),
])
print("0012: SSM convolution token by token, delta-net row form for NEON, sparse attention gather from 1.5 lists, dispatch log")
