#!/usr/bin/env python3
"""IP-549 decode pass, step 15: a cut output table for the MTP draft head (patch 0015), on top of 0004 to 0014.
usage: apply_0015.py <source tree>

Every draft-head call (a new draft, and the update after each verification) read the full output table: 248,320 rows
of Q6_K, 415 MB, 3.9 ms on the 8 cores. That was 11 of 76 s of the greedy decode panel (decode/served.prof.tsv).
With IP549_DRAFT_VOCAB=<file of token ids> the engine copies the rows of those ids (plus every control, user-defined
and unknown token, padded to a multiple of 16 rows) out of the plain Q6_K table at load, before the repack, and
repacks the copy the same way. The draft graph of qwen4exp uses the copy; the logits copy puts each value at its
vocabulary id and -inf at every other id. The kept ids get the same logits as before (same rows, same kernel), so a
draft only changes when the full head would have drafted a token outside the set. Every draft is still verified by
the main model with the full table: greedy output does not change, and a sampled draft is accepted against the
distribution it was drawn from. Without the variable nothing changes."""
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


edit("src/llama-model.h", [
("    struct ggml_tensor * output_mtp = nullptr;\n",
 "    struct ggml_tensor * output_mtp = nullptr;\n"
 "    // IP-549: the draft head's cut output table and the vocabulary id of each of its rows\n"
 "    struct ggml_tensor * ip549_draft_out = nullptr;\n"
 "    std::vector<int32_t> ip549_draft_ids;\n"),
])

edit("src/llama.cpp", [
("    // Skipped aliases inside; result always prints with -rtr to expose lost flags.\n    if (ml.repack_tensors) {\n",
 r'''    // IP-549: the draft head's cut output table, copied from the plain table before the repack.
    if (const char * dv = getenv("IP549_DRAFT_VOCAB"); dv && *dv && model.output && model.output->data &&
            ggml_backend_buffer_is_host(model.output->buffer) && model.hparams.nextn_predict_layers > 0 &&
            (ggml_type) iqk_repacked_type(model.output) != model.output->type) {
        const int64_t nv = model.output->ne[1];
        std::vector<char> keep((size_t) nv, 0);
        int n_file = 0;
        if (FILE * f = fopen(dv, "r")) {
            long v;
            while (fscanf(f, "%ld", &v) == 1) {
                if (v >= 0 && v < nv && !keep[v]) { keep[v] = 1; n_file++; }
            }
            fclose(f);
        }
        for (int64_t i = 0; i < nv; i++) {
            const int a = (int) llama_token_get_attr(&model, (llama_token) i);
            if (a & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN)) keep[i] = 1;
        }
        size_t n_keep = 0;
        for (int64_t i = 0; i < nv; i++) n_keep += keep[i];
        for (int64_t i = 0; n_keep % 16 != 0 && i < nv; i++) {
            if (!keep[i]) { keep[i] = 1; n_keep++; }
        }
        if (n_file > 0 && (int64_t) n_keep < nv) {
            std::vector<int32_t> ids;
            ids.reserve(n_keep);
            for (int64_t i = 0; i < nv; i++) if (keep[i]) ids.push_back((int32_t) i);
            ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
            ggml_context * dctx = ggml_init(ip);
            ggml_tensor * t = ggml_new_tensor_2d(dctx, model.output->type, model.output->ne[0], (int64_t) ids.size());
            ggml_set_name(t, "ip549_draft_output.weight");
            ggml_backend_buffer_t db = ggml_backend_alloc_ctx_tensors_from_buft(dctx, ggml_backend_cpu_buffer_type());
            ggml_backend_buffer_set_usage(db, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            const size_t rs = ggml_row_size(model.output->type, model.output->ne[0]);
            for (size_t k = 0; k < ids.size(); k++) {
                memcpy((char *) t->data + k*rs, (const char *) model.output->data + (size_t) ids[k]*rs, rs);
            }
            const ggml_type t0 = t->type;
            if (ml.repack_tensors) iqk_repack_tensor(t);
            model.ctxs.push_back(dctx);
            model.bufs.push_back(db);
            model.ip549_draft_out = t;
            model.ip549_draft_ids = std::move(ids);
            LLAMA_LOG_INFO("%s: IP-549 draft head output: %zu of %lld rows (%d from %s), %s as %s, %.1f MB\n", __func__,
                    model.ip549_draft_ids.size(), (long long) nv, n_file, dv, ggml_type_name(t0), ggml_type_name(t->type),
                    ggml_nbytes(t)/1e6);
        }
    }

    // Skipped aliases inside; result always prints with -rtr to expose lost flags.
    if (ml.repack_tensors) {
'''),
("                    GGML_ASSERT((n_outputs_prev + n_outputs_new)*n_vocab <= (int64_t) lctx.logits_size);\n\n"
 "                    if (res->ne[1] == n_tokens && n_outputs_new < n_tokens) {\n",
 r'''                    GGML_ASSERT((n_outputs_prev + n_outputs_new)*n_vocab <= (int64_t) lctx.logits_size);

                    if (res->ne[0] != n_vocab) {
                        // IP-549: the draft head's cut table; each value goes to its vocabulary id, -inf elsewhere
                        const auto & dids = lctx.model.ip549_draft_ids;
                        const int64_t nk = res->ne[0];
                        GGML_ASSERT((size_t) nk == dids.size());
                        ggml_backend_synchronize(backend_res);
                        std::vector<float> tmp((size_t) ggml_nelements(res));
                        ggml_backend_tensor_get(res, tmp.data(), 0, ggml_nbytes(res));
                        std::vector<int64_t> rows;
                        if (res->ne[1] == n_tokens && n_outputs_new < n_tokens) {
                            if (u_batch.logits && !embd_pooled) {
                                for (uint32_t i = 0; i < n_tokens; i++) if (u_batch.logits[i]) rows.push_back(i);
                            } else if (cur_token + n_tokens >= n_tokens_all) {
                                rows.push_back(n_tokens - 1);
                            }
                        } else {
                            for (int32_t i = 0; i < n_outputs_new; i++) rows.push_back(i);
                        }
                        for (size_t r = 0; r < rows.size(); r++) {
                            float * d = logits_out + r*n_vocab;
                            std::fill(d, d + n_vocab, -INFINITY);
                            const float * s = tmp.data() + rows[r]*nk;
                            for (int64_t k = 0; k < nk; k++) d[dids[k]] = s[k];
                        }
                    } else if (res->ne[1] == n_tokens && n_outputs_new < n_tokens) {
'''),
])

edit("src/graphs/build_qwen4exp.cpp", [
("                nullptr, nullptr, n_embd, -1, cb);\n\n        cur = llm_build_lora_mm(lctx, ctx0, model.output, cur);\n",
 "                nullptr, nullptr, n_embd, -1, cb);\n\n"
 "        // IP-549: the cut output table when the engine has one (IP549_DRAFT_VOCAB)\n"
 "        cur = llm_build_lora_mm(lctx, ctx0, model.ip549_draft_out ? model.ip549_draft_out : model.output, cur);\n"),
])
print("0015 applied")
