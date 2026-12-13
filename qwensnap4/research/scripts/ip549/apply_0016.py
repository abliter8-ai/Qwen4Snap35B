#!/usr/bin/env python3
"""IP-549 decode pass, step 16: one product for the hyper-connection down and inject weights in decode graphs (patch
0016), on top of 0004 to 0015.
usage: apply_0016.py <source tree>

Each layer mixes its hyper-connection streams twice (before attention and before the FFN). Each mix ran the down
product (8192 to 256, q8_0, a row view of the file tensor, so not repacked: 59 to 69 GB/s), the inject product (8192 to
4, the other rows of the same file tensor, 9 us of overhead), a scale of the down output by 1/hc and, in the combine
step, a scale of the inject output by 1/hc: 4 nodes over the same input.
At load the engine now copies the down rows and the inject rows of each mix into one tensor (padded with zero rows to a
multiple of 8) and repacks the copy. A decode graph (16 tokens or fewer) runs one product and one scale by 1/hc over
it, and takes the down and inject outputs as row views of the scaled output: 2 nodes in place of 4. (Folding 1/hc into
the q8_0 block scales is not exact: 7,349 of the scales become fp16 subnormals at 1/4.) Prompt blocks keep the old
graph (their products go to the NPU coprocessor). IP549_HC_MERGE=0 gives the old graph. Cost: 2.3 MB for each mix,
about 185 MB in all."""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def edit(rel, pairs):
    p = root / rel
    s = p.read_text()
    for old, new, n in pairs:
        assert s.count(old) == n, (rel, old[:80], s.count(old))
        s = s.replace(old, new)
    p.write_text(s)


edit("src/llama-model.h", [
("    struct ggml_tensor * hc_attn_inject   = nullptr;\n",
 "    struct ggml_tensor * hc_attn_inject   = nullptr;\n"
 "    // IP-549 step 16: down and inject rows in one repacked tensor (decode graphs)\n"
 "    struct ggml_tensor * ip549_hc_attn_di = nullptr;\n"
 "    struct ggml_tensor * ip549_hc_ffn_di  = nullptr;\n", 1),
])

edit("src/llama.cpp", [
("    // Skipped aliases inside; result always prints with -rtr to expose lost flags.\n    if (ml.repack_tensors) {\n",
 r'''    // IP-549 step 16: the hyper-connection down and inject rows of each mix in one tensor for decode graphs.
    if (const char * hm = getenv("IP549_HC_MERGE"); !(hm && *hm == '0') && model.arch == LLM_ARCH_QWEN4EXP &&
            model.hparams.dsv4_hc_mult > 0) {
        // the down and inject weights are row views of one file tensor; at this point only that tensor has its data
        auto ip549_data = [](const ggml_tensor * t) -> const char * {
            if (t->data) return (const char *) t->data;
            if (t->view_src && t->view_src->data) return (const char *) t->view_src->data + t->view_offs;
            return nullptr;
        };
        auto ip549_host = [](const ggml_tensor * t) {
            ggml_backend_buffer_t b = t->buffer ? t->buffer : (t->view_src ? t->view_src->buffer : nullptr);
            return b != nullptr && ggml_backend_buffer_is_host(b);
        };
        struct pair_t { ggml_tensor * down; ggml_tensor * inject; ggml_tensor ** dst; };
        std::vector<pair_t> pairs;
        for (auto & layer : model.layers) {
            pair_t a = { layer.hc_attn_down, layer.hc_attn_inject, &layer.ip549_hc_attn_di };
            pair_t f = { layer.hc_ffn_down,  layer.hc_ffn_inject,  &layer.ip549_hc_ffn_di  };
            for (const auto & p : { a, f }) {
                if (p.down && p.inject && ip549_data(p.down) && ip549_data(p.inject) &&
                        p.down->type == GGML_TYPE_Q8_0 && p.inject->type == GGML_TYPE_Q8_0 &&
                        ip549_host(p.down) && ip549_host(p.inject) &&
                        p.down->ne[0] == p.inject->ne[0] && p.down->ne[0] % ggml_blck_size(GGML_TYPE_Q8_0) == 0) {
                    pairs.push_back(p);
                }
            }
        }
        if (pairs.empty() && !model.layers.empty()) {
            const auto & l0 = model.layers[0];
            LLAMA_LOG_INFO("%s: IP-549 hyper-connection merge: no pair (layer 0 down %s %s data %d host %d, inject %s %s data %d)\n", __func__,
                    l0.hc_attn_down ? ggml_type_name(l0.hc_attn_down->type) : "none", l0.hc_attn_down ? l0.hc_attn_down->name : "",
                    l0.hc_attn_down && l0.hc_attn_down->data ? 1 : 0,
                    l0.hc_attn_down && l0.hc_attn_down->buffer ? (int) ggml_backend_buffer_is_host(l0.hc_attn_down->buffer) : -1,
                    l0.hc_attn_inject ? ggml_type_name(l0.hc_attn_inject->type) : "none", l0.hc_attn_inject ? l0.hc_attn_inject->name : "",
                    l0.hc_attn_inject && l0.hc_attn_inject->data ? 1 : 0);
        }
        if (!pairs.empty()) {
            ggml_init_params ip = { (pairs.size() + 1)*ggml_tensor_overhead(), nullptr, true };
            ggml_context * hctx = ggml_init(ip);
            std::vector<ggml_tensor *> out;
            for (const auto & p : pairs) {
                const int64_t rows = GGML_PAD(p.down->ne[1] + p.inject->ne[1], 8);
                out.push_back(ggml_new_tensor_2d(hctx, GGML_TYPE_Q8_0, p.down->ne[0], rows));
            }
            ggml_backend_buffer_t hbuf = ggml_backend_alloc_ctx_tensors_from_buft(hctx, ggml_backend_cpu_buffer_type());
            ggml_backend_buffer_set_usage(hbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (size_t k = 0; k < pairs.size(); ++k) {
                const auto & p = pairs[k];
                ggml_tensor * t = out[k];
                const size_t rs = ggml_row_size(GGML_TYPE_Q8_0, t->ne[0]);
                memset(t->data, 0, ggml_nbytes(t));
                int64_t r = 0;
                for (ggml_tensor * src : { p.down, p.inject }) {
                    for (int64_t i = 0; i < src->ne[1]; ++i, ++r) {
                        memcpy((char *) t->data + r*rs, ip549_data(src) + i*src->nb[1], rs);
                    }
                }
            }
            for (size_t k = 0; k < pairs.size(); ++k) {
                ggml_set_name(out[k], "ip549_hc_down_inject.weight");
                if (ml.repack_tensors) iqk_repack_tensor(out[k]);
                *pairs[k].dst = out[k];
            }
            model.ctxs.push_back(hctx);
            model.bufs.push_back(hbuf);
            LLAMA_LOG_INFO("%s: IP-549 hyper-connection down+inject merged for decode: %zu tensors as %s, %.1f MB\n",
                    __func__, pairs.size(), ggml_type_name(out[0]->type), ggml_backend_buffer_get_size(hbuf)/1e6);
        }
    }

    // Skipped aliases inside; result always prints with -rtr to expose lost flags.
    if (ml.repack_tensors) {
''', 1),
])

edit("src/graphs/build_qwen4exp.cpp", [
("        ggml_tensor      ** inject,\n        int32_t             n_embd,\n        int                 il,\n        const llm_build_cb & cb) {\n"
 "    const int32_t hc     = hparams.dsv4_hc_mult;\n",
 "        ggml_tensor      ** inject,\n        int32_t             n_embd,\n        int                 il,\n        const llm_build_cb & cb,\n"
 "        ggml_tensor       * w_di = nullptr,\n        bool              * inject_pre = nullptr) {\n"
 "    const int32_t hc     = hparams.dsv4_hc_mult;\n", 1),
("    ggml_tensor * lo = llm_build_context::llm_build_lora_mm(lctx, ctx0, w_down, xn);\n"
 "    cb(lo, \"mix_down\", il);\n"
 "    if (inject) {\n",
 "    // IP-549 step 16: decode graphs run down and inject as one product and one scale\n"
 "    const bool merged = w_di && inject && inject_pre && nt <= 16;\n"
 "    if (inject_pre) *inject_pre = merged;\n"
 "    ggml_tensor * lo = nullptr;\n"
 "    if (merged) {\n"
 "        ggml_tensor * di = llm_build_context::llm_build_lora_mm(lctx, ctx0, w_di, xn);\n"
 "        cb(di, \"mix_down_inject\", il);\n"
 "        di = ggml_scale(ctx0, di, 1.0f / (float) hc);\n"
 "        cb(di, \"mix_down_inject_scaled\", il);\n"
 "        lo = ggml_view_2d(ctx0, di, w_down->ne[1], di->ne[1], di->nb[1], 0);\n"
 "        *inject = ggml_view_2d(ctx0, di, w_inject->ne[1], di->ne[1], di->nb[1], w_down->ne[1]*ggml_element_size(di));\n"
 "    } else {\n"
 "    lo = llm_build_context::llm_build_lora_mm(lctx, ctx0, w_down, xn);\n"
 "    cb(lo, \"mix_down\", il);\n"
 "    }\n"
 "    if (inject && !merged) {\n", 1),
("    lo = ggml_scale(ctx0, lo, 1.0f / (float) hc);\n    cb(lo, \"mix_down_scaled\", il);\n",
 "    if (!merged) {\n    lo = ggml_scale(ctx0, lo, 1.0f / (float) hc);\n    cb(lo, \"mix_down_scaled\", il);\n    }\n", 1),
("        int                   il,\n        const llm_build_cb  & cb) {\n    const int32_t hc = hparams.dsv4_hc_mult;\n    const int64_t nt = residual->ne[2];\n\n"
 "    auto inject_scaled = ggml_scale(ctx0, inject, 1.0f / (float) hc);\n",
 "        int                   il,\n        const llm_build_cb  & cb,\n        bool                  inject_pre = false) {\n"
 "    const int32_t hc = hparams.dsv4_hc_mult;\n    const int64_t nt = residual->ne[2];\n\n"
 "    auto inject_scaled = inject_pre ? inject : ggml_scale(ctx0, inject, 1.0f / (float) hc);\n", 1),
("        ggml_tensor * inject = nullptr;\n", "        ggml_tensor * inject = nullptr;\n        bool inject_pre = false;\n", 1),
("                model.layers[il].hc_attn_up,   model.layers[il].hc_attn_inject,\n                &inject, n_embd, il, cb);\n",
 "                model.layers[il].hc_attn_up,   model.layers[il].hc_attn_inject,\n                &inject, n_embd, il, cb, model.layers[il].ip549_hc_attn_di, &inject_pre);\n", 1),
("                model.layers[il].hc_ffn_up,   model.layers[il].hc_ffn_inject,\n                &inject, n_embd, il, cb);\n",
 "                model.layers[il].hc_ffn_up,   model.layers[il].hc_ffn_inject,\n                &inject, n_embd, il, cb, model.layers[il].ip549_hc_ffn_di, &inject_pre);\n", 1),
("        res_hc = qwen4exp_hc_combine(ctx0, hparams, res_hc, cur, inject, n_embd, il, cb);\n",
 "        res_hc = qwen4exp_hc_combine(ctx0, hparams, res_hc, cur, inject, n_embd, il, cb, inject_pre);\n", 2),
])
print("0016 applied")
