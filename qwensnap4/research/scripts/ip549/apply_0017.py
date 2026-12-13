#!/usr/bin/env python3
"""IP-549 step 20, phase 1: NPU products that run while the cores work (patch 0017), on top of 0004 to 0015.
usage: apply_0017.py <source tree>

1. Asynchronous NPU product groups (ggml.c, IP549_ASYNC=1). The plan of a prompt block finds, for each group of NPU
   products, the first node that reads one of its outputs (through any view). A group whose first reader comes before
   its buffer region can be written again (next_i0 of the step 12 region plan) is sent at its product node and its
   reply is read at that reader: the cores run the nodes in between. Replies are read in the order of the sends for each
   coprocessor; a synchronous group or a hot expert job first reads every pending reply. A failed reply computes the
   group's products on the cores from the input copy in the group's region. Without IP549_ASYNC=1 nothing changes.
2. Recurrent layers in two halves (llama-delta-net.cpp, IP549_REC_SPLIT=<n>, e.g. 256): a block of n tokens or more
   builds the layer as two halves in the order: input norm, QKV and gate products (NPU) and beta/gate of half A, then
   of half B; then convolution and delta-net of A, its output product (NPU); convolution and delta-net of B, its output
   product; the two outputs joined. With asynchronous groups the NPU computes B's QKV while the cores run A's
   recurrence, and A's output product while they run B's. B starts from the state that A wrote (no reset). Blocks with
   per-step checkpoints (decode, drafts) keep the one-piece path."""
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


edit("ggml/src/ggml.c", [
# group and plan fields
("    int zc_x;\n    int8_t zc_y[IP540_MAX_GROUP];\n};\n",
 "    int zc_x;\n    int8_t zc_y[IP540_MAX_GROUP];\n"
 "    // IP-549 step 20: sent at its product node, its reply read at its first reader (wait_at)\n"
 "    int async;\n    int a_state;                        // 0 not sent, 1 sent, 2 reply read, -1 failed\n"
 "    int next_i0;                        // node from which the group's region can be written again\n"
 "    int wait_at;\n    int64_t t_send_a;\n};\n"),
("    struct ip540_group * groups;\n    int n_groups;\n};\n",
 "    struct ip540_group * groups;\n    int n_groups;\n"
 "    int zc_ok;                          // IP-549 step 20: the region plan of step 12 gave every group its region\n"
 "    int32_t * wait_head;                // per node: the first asynchronous group whose first reader is that node, or -1\n"
 "    int32_t * wait_next;                // per group: the next group with the same first reader\n"
 "    uint8_t * waited;                   // per thread and group: this thread has read the group's reply\n"
 "    int n_th;\n};\n"),
# stats globals next to the zero-copy ones
("static size_t   g_zc_region = (size_t) 57 << 20;   // IP549_ZC_MB: one region for a group of products\n",
 "static size_t   g_zc_region = (size_t) 57 << 20;   // IP549_ZC_MB: one region for a group of products\n"
 "static int      g_async = -1;                      // IP-549 step 20: IP549_ASYNC=1\n"
 "static int      g_async_early = 10;                // IP549_ASYNC_EARLY: nodes before the first reader (fusions reach 9 ahead)\n"
 "static uint64_t g_async_groups = 0, g_async_fail = 0;\n"
 "static double   g_async_wait_ms = 0;               // time thread 0 waited for replies at the readers\n"),
# report
("    if (g_zc_plans) {\n        fprintf(stderr, \"ip549: tensors in the NPU buffer:",
 "    if (g_async_groups) {\n"
 "        fprintf(stderr, \"ip549: %llu asynchronous groups, %.1f ms waited at their readers in all, %llu failed\\n\",\n"
 "                (unsigned long long) g_async_groups, g_async_wait_ms, (unsigned long long) g_async_fail);\n"
 "    }\n"
 "    if (g_zc_plans) {\n        fprintf(stderr, \"ip549: tensors in the NPU buffer:"),
# region plan: keep next_i0 and say that the regions are in place
("        for (int i = 0; i <= g->n; i++) g->off[i] = off[(size_t) gi * (IP540_MAX_GROUP + 1) + i];\n",
 "        for (int i = 0; i <= g->n; i++) g->off[i] = off[(size_t) gi * (IP540_MAX_GROUP + 1) + i];\n"
 "        g->next_i0 = next_i0[gi];\n"),
("    g_zc_plans++; g_zc_bytes += bytes; g_zc_copy_bytes += copied;\n",
 "    plan->zc_ok = 1;\n    g_zc_plans++; g_zc_bytes += bytes; g_zc_copy_bytes += copied;\n"),
# the async plan and the reply queue, before the plan builder
("static struct ip540_plan * ip540_make_plan(const struct ggml_cgraph * cgraph, size_t work_size) {\n",
 r'''static int ggml_compute_forward_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst, const struct ggml_cgraph * cgraph, int node_n);

// IP-549 step 20: replies of asynchronous groups, in the order of the sends, for each coprocessor
#define IP549_AQ 32
static int g_aq[IP549_MAX_SESS][IP549_AQ];
static int g_aq_h[IP549_MAX_SESS], g_aq_n[IP549_MAX_SESS];
static struct ip540_plan * g_aq_plan = NULL;

// Thread 0: reads the replies on coprocessor c until the reply of group gi is read (gi < 0: every pending reply).
static void ip549_async_drain(int c, int gi) {
    while (g_aq_n[c] > 0 && g_aq_plan) {
        const int h = g_aq[c][g_aq_h[c]];
        struct ip540_group * g = &g_aq_plan->groups[h];
        struct ip540_msg m;
        ssize_t r;
        do { r = recv(g_npu_fds[c], &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);
        g_aq_h[c] = (g_aq_h[c] + 1) % IP549_AQ;
        g_aq_n[c]--;
        if (r == (ssize_t) sizeof(m) && m.status >= 0) {
            g->a_state = 2;
            g_npu_runs++;
            g_npu_products += (uint64_t) g->n;
            g_npu_dsp_ms += m.t[3];
            g_npu_ms += (ggml_time_us() - g->t_send_a) / 1e3;
            ip549_dlog("dense", g->sess, g->node[0]->src[0]->name, g->n_tokens, g->t_send_a, m.t[3]);
        } else {
            g->a_state = -1;
            g_async_fail++;
            pthread_mutex_lock(&g_npu_mutex);
            ip540_off("dispatch failed");
            pthread_mutex_unlock(&g_npu_mutex);
        }
        if (h == gi) return;
    }
}

static void ip549_async_drain_all(void) {
    for (int c = 0; c < IP549_MAX_SESS; c++) if (g_aq_n[c] > 0) ip549_async_drain(c, -1);
}

// The first reader of each group's outputs; a group whose reader comes before its region can be written again goes
// asynchronous.
static void ip549_async_plan(struct ip540_plan * plan, const struct ggml_cgraph * cgraph) {
    if (g_async < 0) {
        const char * e = getenv("IP549_ASYNC"); g_async = e && e[0] == '1';
        e = getenv("IP549_ASYNC_EARLY"); if (e) g_async_early = atoi(e);
    }
    if (!g_async || !plan || !plan->mt) return;
    if (!plan->zc_ok) {
        static int said = 0;
        if (!said && getenv("IP549_ASYNC_DEBUG")) { said = 1; fprintf(stderr, "ip549-async: a plan without the region plan of step 12 (%d groups): no asynchronous groups\n", plan->n_groups); }
        return;
    }
    const int G = plan->n_groups, N = cgraph->n_nodes;
    const int cap = 4 * G * (IP540_MAX_GROUP + 1) + 64;
    struct ip549_cand * outs = calloc((size_t) cap, sizeof(*outs));
    int * first = malloc(sizeof(int) * (size_t) G);
    plan->wait_head = malloc(sizeof(int32_t) * (size_t) N);
    plan->wait_next = malloc(sizeof(int32_t) * (size_t) G);
    plan->n_th = 64;
    plan->waited = calloc((size_t) G * plan->n_th, 1);
    if (!outs || !first || !plan->wait_head || !plan->wait_next || !plan->waited) {
        free(outs); free(first); free(plan->wait_head); free(plan->wait_next); free(plan->waited);
        plan->wait_head = NULL; plan->wait_next = NULL; plan->waited = NULL; return;
    }
    for (int j = 0; j < N; j++) plan->wait_head[j] = -1;
    for (int gi = 0; gi < G; gi++) {
        first[gi] = N;
        plan->wait_next[gi] = -1;
        for (int i = 0; i < plan->groups[gi].n; i++) ip549_cand_add(outs, cap, plan->groups[gi].node[i], gi);
    }
    for (int j = 0; j < N; j++) {
        const struct ggml_tensor * node = cgraph->nodes[j];
        // views, reshapes and permutes read no data; their readers resolve through them to the output
        if (ggml_is_noop((struct ggml_tensor *) node)) continue;
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            if (!node->src[k]) continue;
            const int ci = ip549_cand_find(outs, cap, ip549_root(node->src[k]));
            if (ci < 0) continue;
            const int gi = outs[ci].def;
            if (j > plan->groups[gi].i0 && j < first[gi]) first[gi] = j;
        }
    }
    int n_noreader = 0, n_late = 0, n_noown = 0, n_async = 0;
    for (int gi = 0; gi < G; gi++) {
        struct ip540_group * g = &plan->groups[gi];
        g->async = 0;
        if (first[gi] >= N || g->n_cpu > 0) { n_noreader++; continue; }
        if (first[gi] >= g->next_i0) { n_late++; continue; }
        // The engine computes some runs of nodes in one call (fused operations, e.g. the router's softmax, top-k and
        // gathers; the longest reaches 9 nodes ahead), and the wait is checked only at the first node of a run: read the
        // reply IP549_ASYNC_EARLY nodes (default 10) before the first reader.
        const int w = first[gi] - g_async_early > g->i0 + 1 ? first[gi] - g_async_early : g->i0 + 1;
        // only worth it when the cores have work of their own before that node
        int own = 0;
        for (int j = g->i0 + 1; j < w; j++) {
            if (ggml_is_noop(cgraph->nodes[j]) || (plan->kind[j] && plan->grp[j] == gi)) continue;
            own++;
        }
        if (own == 0) { n_noown++; continue; }
        g->async = 1;
        g->wait_at = first[gi];
        plan->wait_next[gi] = plan->wait_head[first[gi]];
        plan->wait_head[first[gi]] = gi;
        n_async++;
    }
    static int dbg = -1;
    if (dbg < 0) { const char * e = getenv("IP549_ASYNC_DEBUG"); dbg = e && e[0] == '1' ? 3 : 0; }
    if (dbg > 0) {
        dbg--;
        fprintf(stderr, "ip549-async: plan of %d nodes, %d groups: %d asynchronous, %d without a reader, %d read after their region is reused, %d without own work before the reader\n",
                N, G, n_async, n_noreader, n_late, n_noown);
    }
    free(outs); free(first);
}

// Every thread, at a node where asynchronous groups are read: thread 0 reads the replies, the threads copy the outputs
// that are not in the buffer; a failed group is computed on the cores from its input copy in its region.
static void ip549_async_wait(const struct ggml_compute_params * params, struct ggml_compute_state * state, const int * list, int n_list) {
    struct ip540_plan * plan = params->shared->npu_plan;
    const int ith = params->ith, nth = params->nth;
    if (ith == 0) {
        const int64_t t0 = ggml_time_us();
        for (int k = 0; k < n_list; k++) {
            if (plan->groups[list[k]].a_state == 1) ip549_async_drain(plan->groups[list[k]].sess, list[k]);
        }
        g_async_wait_ms += (ggml_time_us() - t0) / 1e3;
    }
    ggml_barrier(params->shared);
    for (int k = 0; k < n_list; k++) {
        struct ip540_group * g = &plan->groups[list[k]];
        if (g->a_state == 2) {
            for (int i = 0; i < g->n; i++) {
                if (g->zc_y[i]) continue;
                struct ggml_tensor * y = g->node[i];
                const size_t rb = (size_t) y->ne[0] * sizeof(float);
                const size_t t0 = (size_t) g->n_tokens * ith / nth, t1 = (size_t) g->n_tokens * (ith + 1) / nth;
                if (t1 > t0) memcpy((char *) y->data + t0 * rb, g->base + g->off[1 + i] + t0 * rb, (t1 - t0) * rb);
            }
        } else if (g->a_state == -1) {
            struct ggml_tensor xin = *g->x;
            xin.data = g->base + g->off[0];
            for (int i = 0; i < g->n; i++) {
                struct ggml_tensor y = *g->node[i];
                y.src[1] = &xin;
                ggml_compute_forward_mul_mat(params, &y, NULL, 0);
                ggml_barrier(params->shared);
            }
        }
    }
    ggml_barrier(params->shared);
    (void) state;
}

static struct ip540_plan * ip540_make_plan(const struct ggml_cgraph * cgraph, size_t work_size) {
'''),
("        if (g_zc > 0 && !(g_split_pct > 0 || g_split_by)) ip549_zc_plan(plan, cgraph);\n",
 "        if (g_zc > 0 && !(g_split_pct > 0 || g_split_by)) ip549_zc_plan(plan, cgraph);\n"
 "        ip549_async_plan(plan, cgraph);\n"),
("static void ip540_free_plan(struct ip540_plan * plan) {\n    if (!plan) return;\n",
 "static void ip540_free_plan(struct ip540_plan * plan) {\n    if (!plan) return;\n"
 "    ip549_async_drain_all();\n    if (g_aq_plan == plan) g_aq_plan = NULL;\n"
 "    free(plan->wait_head); free(plan->wait_next); free(plan->waited);\n"),
# hot experts: read pending replies first
("    ssize_t r;\n    do { r = send(g_hot_job.fd, &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);\n",
 "    ssize_t r;\n    ip549_async_drain_all();\n    do { r = send(g_hot_job.fd, &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);\n"),
# ip549_node: asynchronous send at slot 0, nothing at the other slots
("    const int n_npu = g->n_tokens - g->n_cpu;\n    if (slot == 0) {\n",
 r'''    const int n_npu = g->n_tokens - g->n_cpu;
    if (g->async) {
        if (slot != 0) return g->a_state != 0;
        if (!g->zc_x && g_npu_state > 0) {
            const size_t xb = (size_t) g->cols * g->n_tokens * sizeof(float);
            const size_t a = (xb * (size_t) ith / nth) & ~(size_t) 63, b = ith + 1 == nth ? xb : ((xb * (size_t) (ith + 1) / nth) & ~(size_t) 63);
            if (b > a) memcpy(g->base + g->off[0] + a, (const char *) node->src[1]->data + a, b - a);
        }
        ggml_barrier(params->shared);
        if (ith == 0) {
            pthread_mutex_lock(&g_npu_mutex);
            if (g_npu_state > 0) {
                if (g_aq_n[g->sess] >= IP549_AQ) ip549_async_drain(g->sess, -1);
                struct ip540_msg m;
                memset(&m, 0, sizeof(m));
                m.op = IP540_RUN;
                m.d = g->sess > 0 || g_npu_io ? 1 : 0;
                m.a = (uint32_t) g->n_tokens;
                m.b = (uint32_t) g->cols;
                m.c = (uint32_t) g->n;
                for (int i = 0; i < g->n; i++) { m.ids[i] = g->wid[i]; m.off[1 + i] = g->off[1 + i]; }
                m.off[0] = g->off[0];
                g->t_send_a = ggml_time_us();
                ssize_t r;
                do { r = send(g_npu_fds[g->sess], &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);
                if (r == (ssize_t) sizeof(m)) {
                    g_aq_plan = plan;
                    g_aq[g->sess][(g_aq_h[g->sess] + g_aq_n[g->sess]) % IP549_AQ] = plan->grp[node_n];
                    g_aq_n[g->sess]++;
                    g->a_state = 1;
                    g_async_groups++;
                } else {
                    ip540_off("dispatch failed");
                }
            }
            pthread_mutex_unlock(&g_npu_mutex);
        }
        ggml_barrier(params->shared);
        return g->a_state == 1;
    }
    if (slot == 0) {
        if (ith == 0) ip549_async_drain(g->sess, -1);
'''),
# compute loop: the readers of asynchronous groups
("        int ip540_skip = 0;\n#ifdef IP540_CLIENT\n",
 "        int ip540_skip = 0;\n#ifdef IP540_CLIENT\n"
 "        // IP-549 step 20: before a node (the first of a fused run: runs reach 9 nodes ahead), read the replies of the\n"
 "        // asynchronous groups whose first reader is this node or one of the next 9; every thread decides alike\n"
 "        if (state->shared->npu_plan && state->shared->npu_plan->waited && state->ith < state->shared->npu_plan->n_th) {\n"
 "            struct ip540_plan * wp = state->shared->npu_plan;\n"
 "            int wl[32], nw = 0;\n"
 "            for (int r = node_n; r < cgraph->n_nodes && r <= node_n + 9 && nw < 32; r++) {\n"
 "                for (int gi = wp->wait_head[r]; gi >= 0 && nw < 32; gi = wp->wait_next[gi]) {\n"
 "                    uint8_t * f = &wp->waited[(size_t) state->ith * wp->n_groups + gi];\n"
 "                    if (!*f && wp->groups[gi].i0 < node_n) { *f = 1; wl[nw++] = gi; }\n"
 "                }\n"
 "            }\n"
 "            if (nw > 0) ip549_async_wait(&params, state, wl, nw);\n"
 "        }\n"),
])

edit("src/llama-delta-net.cpp", [
("    auto [qkv_mixed, z] = build_qkvz(lctx, ctx0, model.layers[il].wqkv, model.layers[il].wqkv_gate, model.layers[il].ssm_in,\n"
 "            head_k_dim, num_k_heads, head_v_dim, num_v_heads, cur, il, cb, gf);\n",
 r'''    // IP-549 step 20: a prompt block in two halves, so that the NPU computes one half's products while the cores run
    // the other half's recurrence (the products are asynchronous with IP549_ASYNC=1)
    static const int ip549_rec_split = getenv("IP549_REC_SPLIT") ? atoi(getenv("IP549_REC_SPLIT")) : 0;
    const bool ip549_per_step = save_per_step_states &&
        ((il < (int) kv_self.ckpt.per_step_ssm.size() && !kv_self.ckpt.per_step_ssm[il].empty()) ||
         (il < (int) kv_self.ckpt.per_step_conv.size() && !kv_self.ckpt.per_step_conv[il].empty()));
    if (ip549_rec_split > 0 && n_tok >= ip549_rec_split && !ip549_per_step && !model.layers[il].ssm_in) {
        const int64_t nA = n_tok / 2;
        const int64_t nh[2] = { nA, n_tok - nA };
        ggml_tensor * q_h[2], * z_h[2], * b_h[2], * g_h[2], * o_h[2];
        for (int h = 0; h < 2; ++h) {
            ggml_tensor * c = ggml_view_2d(ctx0, input, input->ne[0], nh[h], input->nb[1], (size_t) (h ? nA : 0) * input->nb[1]);
            if (model.layers[il].attn_norm) {
                auto norm = model.layers[il].attn_norm->extra ? ((ggml_split_tensor_t *)model.layers[il].attn_norm->extra)->splits[idx] : model.layers[il].attn_norm;
                c = llm_build_context::llm_build_norm(ctx0, c, hparams, norm, nullptr, LLM_NORM_RMS, cb, il);
            }
            auto [q, z] = build_qkvz(lctx, ctx0, model.layers[il].wqkv, model.layers[il].wqkv_gate, model.layers[il].ssm_in,
                    head_k_dim, num_k_heads, head_v_dim, num_v_heads, c, il, cb, gf);
            auto [b, g] = build_beta_gate(lctx, ctx0, model.layers[il].ssm_beta_alpha, model.layers[il].ssm_beta, model.layers[il].ssm_alpha,
                    model.layers[il].ssm_dt, model.layers[il].ssm_a, num_k_heads, num_v_heads, n_seqs, c, il, cb, gf);
            q_h[h] = q; z_h[h] = z; b_h[h] = b; g_h[h] = g;
            ggml_build_forward_expand(gf, q);
            ggml_build_forward_expand(gf, z);
            ggml_build_forward_expand(gf, b);
            ggml_build_forward_expand(gf, g);
        }
        for (int h = 0; h < 2; ++h) {
            auto out = build_qkv(ctx0, kv_self.s_l[il], model.layers[il].ssm_conv1d,
                    q_h[h], ggml_view_2d(ctx0, inp_s_seq_qnext, inp_s_seq_qnext->ne[0], nh[h], inp_s_seq_qnext->nb[1],
                            (size_t) (h ? nA : 0) * inp_s_seq_qnext->nb[1]), b_h[h], g_h[h],
                    head_k_dim, num_k_heads, head_v_dim, num_v_heads, hparams.ssm_d_conv,
                    state_seq_id_local, qnext_state_slots, h == 0 ? reset_state_local : false, hparams.f_norm_rms_eps,
                    model.layers[il].ssm_beta_alpha ? 0 : 1, il, cb, gf, nullptr, nullptr);
            o_h[h] = build_gated_output(lctx, ctx0, model.layers[il].ssm_norm, model.layers[il].ssm_out, out, z_h[h], head_v_dim, num_v_heads, nh[h], il, cb, gate_op);
            ggml_build_forward_expand(gf, o_h[h]);
        }
        ggml_tensor * gated_split = ggml_concat(ctx0, o_h[0], o_h[1], 1);
        if (inp_out_ids) {
            gated_split = ggml_get_rows(ctx0, gated_split, inp_out_ids);
            input       = ggml_get_rows(ctx0, input, inp_out_ids);
        }
        ggml_tensor * res = external_residual ? gated_split : ggml_add(ctx0, gated_split, input);
        cb(res, "ssm_output", il);
        return res;
    }

    auto [qkv_mixed, z] = build_qkvz(lctx, ctx0, model.layers[il].wqkv, model.layers[il].wqkv_gate, model.layers[il].ssm_in,
            head_k_dim, num_k_heads, head_v_dim, num_v_heads, cur, il, cb, gf);
'''),
])
print("0017 applied")
