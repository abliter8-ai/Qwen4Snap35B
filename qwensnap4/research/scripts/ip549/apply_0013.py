#!/usr/bin/env python3
"""IP-549 step 13: the per-layer-embedding convolution without transposes (patch 0013), on top of 0004 to 0012.
usage: apply_0013.py <source tree>

qwen4exp_ple_conv is a causal convolution over time (4 taps, dilation 3) on 8,192 channels. The graph kept time as the
fast axis, so for each tap it made the shifted input contiguous, transposed it to channel-major to multiply by the
weight of each channel, and transposed the product back; the input and the output were transposed once more. A block
of 1,024 tokens had 10 copies of 32 MB (2.5 s for a 13K prompt on a Snap, 24 ms for each transpose).
In channel-major layout a shift in time is a view at a row offset. Now the block input stays [hc_dim, n_tokens], the
history state (3 columns) is transposed to it, each tap is one broadcast multiply of a view and the sum stays
channel-major. The products and the order of the additions are the same, so the result is the same bytes.
The history copies (the state of the next block, the per-step states of draft checks) read transposed views.
IP549_PLE_OLD=1 builds the old graph."""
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


CM = r'''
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
'''

edit("src/graphs/build_qwen4exp.cpp", [
("\nstatic ggml_tensor * qwen4exp_ple(\n", CM),
("    ggml_tensor * xt = ggml_cont(ctx0, ggml_transpose(ctx0, normalized)); // [n_tokens, hc_dim]\n\n"
 "    ggml_tensor * conv_out = nullptr;\n"
 "    if (delta.batch_shares_one_seq()) {\n",
 "    ggml_tensor * conv_out = nullptr;\n"
 "    static const bool ip549_ple_old = getenv(\"IP549_PLE_OLD\") != nullptr;\n"
 "    if (delta.batch_shares_one_seq() && !ip549_ple_old) {\n"
 "        conv_out = ggml_silu(ctx0, qwen4exp_ple_conv_cm(ctx0, gf, hparams, model, state_all, normalized, hc_dim, n_tokens,\n"
 "                delta.state_slot(0), reset_state, il, cb, per_step_ple));\n"
 "    } else {\n"
 "    ggml_tensor * xt = ggml_cont(ctx0, ggml_transpose(ctx0, normalized)); // [n_tokens, hc_dim]\n"
 "    if (delta.batch_shares_one_seq()) {\n"),
("    conv_out = ggml_silu(ctx0, conv_out);\n"
 "    conv_out = ggml_cont(ctx0, ggml_transpose(ctx0, conv_out)); // [hc_dim, n_tokens]\n",
 "    conv_out = ggml_silu(ctx0, conv_out);\n"
 "    conv_out = ggml_cont(ctx0, ggml_transpose(ctx0, conv_out)); // [hc_dim, n_tokens]\n"
 "    }\n"),
])
print("0013: per-layer-embedding convolution in channel-major layout")
