#!/usr/bin/env python3
"""IP-549 step 8c: two changes to the NPU coprocessor source (a copy of scripts/ip540/npud.c).
usage: apply_npud_ip549.py <npud.c>   (edits the file in place)

1. IQ3_S to Q4_K without loss. An IQ3_S sub-block of 32 weights holds d (2s+1) g with odd g from -15 to 15: 16 levels at
   equal steps. Q4_K stores a sub-block as d4 sc q - dmin m with q from 0 to 15, so d4 = 2 d, dmin = 15 d, sc = m = 2s+1
   and q = (g+15)/2 give the same weights (dmin is rounded to a 16-bit float). Other types use ggml's Q4_K quantizer.
2. More than one NPU session. One session maps about 3.5 GB. NPUD_HOT_DEVICES=HTP0:1,HTP0:2 opens extra sessions (the
   backend needs GGML_HEXAGON_DEVICES=HTP0:0,HTP0:1,HTP0:2). Stacks of routed experts go to the extra sessions
   (NPUD_HOT_MAX_MB each, default 2600); session 0 keeps the dense weights. COMMIT replies 1 + session for each weight,
   IOBUF takes the session in b, and RUN and RUNID compute in the session of their weights.
   IP549_LAYER_SPLIT=a[,b] puts every weight of a layer in one session (layers below a in session 0, below b in session
   1, the rest in the last): a switch between sessions costs about 11 ms, so a layer must not use two. NPUD_MAX_MB is
   then the budget of each session and NPUD_HOT_MAX_MB (default 1800) the part of it that stacks may take.
3. Compute calls go through npud_guard.cpp: a buffer that does not map gives an error reply, not the end of the process.
4. IQ4_XS to IQ4_NL (IP-549 step 11). The backend has no IQ4_XS product, so these weights went up as Q8_0 copies (8.5
   bits per weight, values rounded to 255 levels). IQ4_NL holds the same 4-bit codes and the same value table with one
   16-bit scale for each 32 weights: the copy is d (ls - 32) as the scale and the 16 code bytes as they are (4.5 bits
   per weight). NPUD_NO_IQ4NL=1 gives the Q8_0 copy."""
import sys
from pathlib import Path

p = Path(sys.argv[1])
s = p.read_text()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:70], s.count(old))
    s = s.replace(old, new)


# ---------- 1. IQ3_S to Q4_K ----------
q4k = r'''// IP-549: IQ3_S to Q4_K without loss (see apply_npud_ip549.py). Returns NULL when a weight is not on the IQ3_S grid.
static void * iq3s_to_q4k(const weight_t * w, size_t * out_bytes) {
    const struct ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_IQ3_S);
    const struct ggml_type_traits * t4 = ggml_get_type_traits(GGML_TYPE_Q4_K);
    const int rows_all = w->rows * (w->depth > 1 ? w->depth : 1), nb = w->cols / 256;
    const size_t rs = ggml_row_size(GGML_TYPE_IQ3_S, w->cols), ro = ggml_row_size(GGML_TYPE_Q4_K, w->cols);
    if (!tr || !tr->to_float || !t4 || !t4->to_float || rs != (size_t) nb * 110 || ro != (size_t) nb * 144) return NULL;
    uint8_t * out = calloc((size_t) rows_all, ro);
    float * f = malloc((size_t) w->cols * sizeof(float) * 2);
    if (!out || !f) { free(out); free(f); return NULL; }
    long bad = 0; double max_err = 0, max_abs = 0;
    for (int r = 0; r < rows_all; r++) {
        const uint8_t * src = (const uint8_t *) w->staged + (size_t) r * rs;
        tr->to_float(src, f, w->cols);
        for (int b = 0; b < nb; b++) {
            const uint8_t * ib = src + (size_t) b * 110;
            uint8_t * ob = out + (size_t) r * ro + (size_t) b * 144;
            ggml_fp16_t dh; memcpy(&dh, ib, 2);
            const float d = ggml_fp16_to_fp32(dh);
            const uint8_t * sc4 = ib + 2 + 64 + 8 + 32;
            const ggml_fp16_t d4 = ggml_fp32_to_fp16(2.0f * d), dm = ggml_fp32_to_fp16(15.0f * d);
            memcpy(ob, &d4, 2); memcpy(ob + 2, &dm, 2);
            uint8_t * scales = ob + 4, * qs = ob + 16;
            for (int j = 0; j < 8; j++) {
                const int v = 2 * ((sc4[j / 2] >> (4 * (j % 2))) & 0xf) + 1;
                const float u = d * (float) v;
                if (j < 4) { scales[j] |= (uint8_t) v; scales[j + 4] |= (uint8_t) v; }
                else { scales[j + 4] = (uint8_t) ((v & 0xF) | ((v & 0xF) << 4)); scales[j - 4] |= (uint8_t) ((v >> 4) << 6); scales[j] |= (uint8_t) ((v >> 4) << 6); }
                for (int l = 0; l < 32; l++) {
                    int q = 0;
                    if (u != 0.0f) {
                        const long g = lrintf(f[b * 256 + j * 32 + l] / u);
                        if (g < -15 || g > 15 || !(g & 1)) bad++;
                        q = (int) ((g + 15) / 2);
                        if (q < 0) q = 0;
                        if (q > 15) q = 15;
                    }
                    qs[(j / 2) * 32 + l] |= (uint8_t) ((j % 2) ? (q << 4) : q);
                }
            }
        }
        if (r % 97 == 0) { // a sample of rows is read back and compared with the source values
            t4->to_float(out + (size_t) r * ro, f + w->cols, w->cols);
            for (int i = 0; i < w->cols; i++) {
                const double e = fabs((double) f[i] - (double) f[w->cols + i]), a = fabs((double) f[i]);
                if (e > max_err) max_err = e;
                if (a > max_abs) max_abs = a;
            }
        }
    }
    free(f);
    if (bad) { LOG("%s: %ld weights are not on the IQ3_S grid, no Q4_K copy\n", w->name, bad); free(out); return NULL; }
    if (g_verbose || max_err > 1e-3 * max_abs) LOG("%s: iq3_s to q4_K, largest difference %.3g (largest weight %.3g)\n", w->name, max_err, max_abs);
    *out_bytes = (size_t) rows_all * ro;
    return out;
}

'''
anchor = "// Converts a staged weight to the upload type. Returns a new buffer (caller frees) or NULL.\nstatic void * convert(const weight_t * w, size_t * out_bytes) {\n"
rep(anchor, q4k + anchor +
    "    if (w->up == GGML_TYPE_Q4_K && w->type == GGML_TYPE_IQ3_S && w->cols % 256 == 0) {\n"
    "        void * q = iq3s_to_q4k(w, out_bytes);\n"
    "        if (q) return q;\n"
    "    }\n")
rep("#include <errno.h>\n", "#include <errno.h>\n#include <math.h>\n#include <pthread.h>\n")
# the quantizer of a copy runs on 8 threads (a Q4_K copy of 700 experts took 47 s on one)
rep("        else ggml_quantize_chunk(w->up, f, q, 0, rows_all, w->cols, NULL);\n",
    "        else quantize_mt(w->up, f, q, rows_all, w->cols);\n")
rep("// IP-549: IQ3_S to Q4_K without loss",
    r'''struct qjob { enum ggml_type t; const float * f; void * q; int64_t r0, n; int cols; };
static void * qjob_run(void * p) {
    struct qjob * j = p;
    ggml_quantize_chunk(j->t, j->f, j->q, j->r0 * j->cols, j->n, j->cols, NULL);
    return NULL;
}
static void quantize_mt(enum ggml_type t, const float * f, void * q, int64_t rows, int cols) {
    int nt = getenv("NPUD_THREADS") ? atoi(getenv("NPUD_THREADS")) : 8;
    if (nt > 16) nt = 16;
    if (rows < 64 || nt < 2) { ggml_quantize_chunk(t, f, q, 0, rows, cols, NULL); return; }
    pthread_t th[16]; struct qjob jb[16]; int started[16];
    for (int i = 0; i < nt; i++) {
        jb[i] = (struct qjob) { t, f, q, rows * i / nt, rows * (i + 1) / nt - rows * i / nt, cols };
        started[i] = pthread_create(&th[i], NULL, qjob_run, &jb[i]) == 0;
        if (!started[i]) qjob_run(&jb[i]);
    }
    for (int i = 0; i < nt; i++) if (started[i]) pthread_join(th[i], NULL);
}

// IP-549: IQ3_S to Q4_K without loss''')

# ---------- 2. sessions ----------
rep("    struct ggml_tensor * t;\n    int ok;\n} weight_t;",
    "    struct ggml_tensor * t;\n    int ok;\n    int sess;            // IP-549: the NPU session that holds it\n    size_t nb_up;        // bytes as uploaded\n} weight_t;")
rep("static size_t iosize = 0;\n",
    "static size_t iosize = 0;\n"
    "// IP-549: extra NPU sessions for stacks of routed experts; index 0 is the session above\n"
    "#define MAX_SESS 4\n"
    "static int nS = 1;\n"
    "static ggml_backend_t be_s[MAX_SESS];\n"
    "static ggml_backend_buffer_type_t buft_s[MAX_SESS];\n"
    "static ggml_backend_buffer_t iobuf_s[MAX_SESS];\n"
    "static uint8_t * iobase_s[MAX_SESS];\n"
    "static size_t iosize_s[MAX_SESS], max_s[MAX_SESS];\n"
    "static int split_at[MAX_SESS], n_split = 0;   // IP549_LAYER_SPLIT\n"
    "static size_t hot_max = 0;\n"
    "static int layer_sess(const char * name) {\n"
    "    const char * b = strstr(name, \"blk.\");\n"
    "    const int l = b ? atoi(b + 4) : 0;\n"
    "    int ses = 0;\n"
    "    while (ses < n_split && l >= split_at[ses]) ses++;\n"
    "    return ses < nS ? ses : nS - 1;\n"
    "}\n")

a = s.index("static int commit(struct ip540_msg * m) {")
b = s.index("static uint64_t n_runs = 0;")
commit = r'''static int commit(struct ip540_msg * m) {
    size_t buf_bytes = (size_t) (getenv("NPUD_BUF_MB") ? atol(getenv("NPUD_BUF_MB")) : 240) << 20;
    static size_t total = 0, plan_s[MAX_SESS], hot_s[MAX_SESS]; // over all commits
    int n_ok = 0, n_copy = 0;
    double t0 = now_ms();
    // The session of each staged weight: products of whole blocks in session 0; stacks of routed experts in the extra
    // sessions when there are any (session 0 keeps its room for the weights that arrive at the first block).
    for (int k = 0; k < nW; k++) {
        weight_t * w = &W[k];
        if (!w->staged) continue;
        w->up = (w->want != GGML_TYPE_COUNT && w->want != w->type && w->cols % 32 == 0 && type_ok(w->want)) ? w->want : upload_type(w->type, w->cols);
        const size_t nb = w->up == GGML_TYPE_COUNT ? 0 : ggml_row_size(w->up, w->cols) * w->rows * (w->depth > 1 ? w->depth : 1);
        int ses = -1;
        if (w->up != GGML_TYPE_COUNT) {
            if (n_split > 0) { // every weight in the session of its layer
                const int t = layer_sess(w->name);
                if (plan_s[t] + nb <= max_s[t] && (w->depth <= 1 || hot_s[t] + nb <= hot_max)) ses = t;
            }
            else if (w->depth > 1 && nS > 1) { for (int t = 1; t < nS; t++) if (plan_s[t] + nb <= max_s[t]) { ses = t; break; } }
            else if (plan_s[0] + nb <= max_s[0]) ses = 0;
        }
        if (ses < 0) { free(w->staged); w->staged = NULL; continue; }
        w->sess = ses; w->nb_up = nb; plan_s[ses] += nb + 4096;
        if (w->depth > 1) hot_s[ses] += nb;
    }
    for (int ses = 0; ses < nS && !g_stop; ses++) {
        int i = 0;
        while (i < nW && !g_stop) {
            // one buffer: the weights of this session in i..j-1
            int j = i; size_t sz = 0;
            while (j < nW) {
                weight_t * w = &W[j];
                if (!w->staged || w->sess != ses) { j++; continue; }
                if (sz > 0 && sz + w->nb_up > buf_bytes) break;
                sz += w->nb_up + 4096; j++;
            }
            if (sz == 0) { i = j; continue; }
            if (n_wbuf >= 64) break;
            struct ggml_init_params p = { ggml_tensor_overhead() * (size_t) (j - i + 1), NULL, true };
            struct ggml_context * c = ggml_init(p);
            for (int k = i; k < j; k++) if (W[k].staged && W[k].sess == ses) {
                W[k].t = W[k].depth > 1 ? ggml_new_tensor_3d(c, W[k].up, W[k].cols, W[k].rows, W[k].depth) : ggml_new_tensor_2d(c, W[k].up, W[k].cols, W[k].rows);
                ggml_set_name(W[k].t, W[k].name);
            }
            ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(c, buft_s[ses]);
            if (!b) {
                LOG("weight buffer of %.0f MB refused in session %d; its weights stay on the CPU\n", sz / 1048576.0, ses);
                ggml_free(c);
                for (int k = i; k < j; k++) if (W[k].staged && W[k].sess == ses) { free(W[k].staged); W[k].staged = NULL; W[k].t = NULL; }
                i = j; continue;
            }
            ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (int k = i; k < j; k++) {
                weight_t * w = &W[k];
                if (!w->staged || w->sess != ses) continue;
                if (w->up == w->type) ggml_backend_tensor_set(w->t, w->staged, 0, ggml_nbytes(w->t));
                else {
                    size_t nb = 0; void * q = convert(w, &nb);
                    if (!q || nb != ggml_nbytes(w->t)) { free(q); free(w->staged); w->staged = NULL; w->t = NULL; continue; }
                    ggml_backend_tensor_set(w->t, q, 0, nb); free(q); n_copy++;
                }
                free(w->staged); w->staged = NULL; w->ok = 1; n_ok++;
            }
            wctx[n_wbuf] = c; wbuf[n_wbuf] = b; n_wbuf++;
            total += ggml_backend_buffer_get_size(b);
            i = j;
        }
    }
    int32_t * okv = (int32_t *) shm;
    for (int k = 0; k < nW; k++) okv[k] = W[k].ok ? 1 + W[k].sess : 0;
    int n_all = 0;
    for (int k = 0; k < nW; k++) n_all += W[k].ok;
    LOG("commit: %d new weights (%d as copies); %d of %d on the NPU, %.0f MB in %d buffers, %d sessions, %.1f s\n", n_ok, n_copy, n_all, nW, total / 1048576.0, n_wbuf, nS, (now_ms() - t0) / 1e3);
    m->a = (uint32_t) n_all; m->u = total;
    return 0;
}

'''
s = s[:a] + commit + s[b:]

# RUNID: compute in the session of the stack
a = s.index("static int run_id(struct ip540_msg * m) {")
b = s.index("int main(int argc, char ** argv) {")
f = s[a:b]
for old, new, n in [
    ("    const int io = m->d == 1 && iobuf;\n    const size_t lim = io ? iosize : shm_size;",
     "    const int ses = W[id].sess;\n    const int io = m->d == 1 && iobuf_s[ses];\n    if (ses > 0 && !io) return -4;\n    const size_t lim = io ? iosize_s[ses] : shm_size;", 1),
    ("ggml_backend_tensor_alloc(iobuf, ", "ggml_backend_tensor_alloc(iobuf_s[ses], ", 3),
    ("iobase + m->", "iobase_s[ses] + m->", 3),
    ("ggml_backend_graph_compute(be, gr)", "ggml_backend_graph_compute(be_s[ses], gr)", 2),
]:
    assert f.count(old) == n, (old, f.count(old))
    f = f.replace(old, new)
s = s[:a] + f + s[b:]

# RUN: compute in the session of the weights
a = s.index("static int run(struct ip540_msg * m) {")
b = s.index("// One product per input row", a)
f = s[a:b]
for old, new, n in [
    ("    int n = (int) m->a, cols = (int) m->b, np = (int) m->c;\n",
     "    int n = (int) m->a, cols = (int) m->b, np = (int) m->c;\n    const int ses = (np >= 1 && m->ids[0] >= 0 && m->ids[0] < nW) ? W[m->ids[0]].sess : 0;\n", 1),
    ("|| W[id].depth > 1) { rc = -3; break; }", "|| W[id].depth > 1 || W[id].sess != ses) { rc = -3; break; }", 1),
    ("(m->d == 1 && iobuf ? iosize : shm_size)", "(m->d == 1 && iobuf_s[ses] ? iosize_s[ses] : shm_size)", 1),
    ("    const int io = m->d == 1 && iobuf;\n    const size_t lim = io ? iosize : shm_size;",
     "    const int io = m->d == 1 && iobuf_s[ses];\n    const size_t lim = io ? iosize_s[ses] : shm_size;\n    if (!rc && ses > 0 && !io) rc = -4;", 1),
    ("ggml_backend_tensor_alloc(iobuf, ", "ggml_backend_tensor_alloc(iobuf_s[ses], ", 2),
    ("iobase + m->", "iobase_s[ses] + m->", 2),
    ("ggml_backend_graph_compute(be, gr)", "ggml_backend_graph_compute(be_s[ses], gr)", 1),
]:
    assert f.count(old) == n, (old, f.count(old))
    f = f.replace(old, new)
s = s[:a] + f + s[b:]

# IOBUF: one data buffer per session
a = s.index("        case IP540_IOBUF: {")
b = s.index("            struct iovec iov = { &m, sizeof(m) };", a)
iobuf = r'''        case IP540_IOBUF: {
            // one buffer per NPU session for inputs and outputs; the client maps the same memory through its fd. b = session
            int iofd = -1;
            m.status = -1;
            const int ses = (int) m.b < nS ? (int) m.b : -1;
            if (ses >= 0 && !iobuf_s[ses]) {
                size_t want = (size_t) (m.a ? m.a : 240) << 20;
                void * h = dlopen("libcdsprpc.so", RTLD_NOW);
                int (* to_fd)(void *) = h ? (int (*)(void *)) dlsym(h, "rpcmem_to_fd") : NULL;
                iobuf_s[ses] = to_fd ? ggml_backend_buft_alloc_buffer(buft_s[ses], want) : NULL;
                if (iobuf_s[ses]) {
                    iobase_s[ses] = (uint8_t *) ggml_backend_buffer_get_base(iobuf_s[ses]);
                    iosize_s[ses] = want;
                    iofd = to_fd(iobase_s[ses]);
                    if (iofd < 0) { ggml_backend_buffer_free(iobuf_s[ses]); iobuf_s[ses] = NULL; iobase_s[ses] = NULL; iosize_s[ses] = 0; }
                }
                if (ses == 0) { iobuf = iobuf_s[0]; iobase = iobase_s[0]; iosize = iosize_s[0]; }
            }
            if (ses >= 0 && iobuf_s[ses] && iofd >= 0) { m.status = 0; m.u = iosize_s[ses]; }
            LOG("data buffer on the NPU, session %d: %s, %.0f MB\n", ses, m.status == 0 ? "ok" : "not available", ses >= 0 ? iosize_s[ses] / 1048576.0 : 0.0);
'''
s = s[:a] + iobuf + s[b:]

rep("    ga_id[1] = ggml_gallocr_new(buft);\n",
    '''    ga_id[1] = ggml_gallocr_new(buft);
    be_s[0] = be; buft_s[0] = buft;
    max_s[0] = (size_t) (getenv("NPUD_MAX_MB") ? atol(getenv("NPUD_MAX_MB")) : 1900) << 20;
    if (getenv("NPUD_HOT_DEVICES")) {
        char list[256];
        strncpy(list, getenv("NPUD_HOT_DEVICES"), sizeof(list) - 1); list[sizeof(list) - 1] = 0;
        for (char * tok = strtok(list, ","); tok && nS < MAX_SESS; tok = strtok(NULL, ",")) {
            ggml_backend_dev_t d2 = NULL;
            for (size_t i = 0; i < ggml_backend_dev_count(); i++) if (!strcmp(ggml_backend_dev_name(ggml_backend_dev_get(i)), tok)) d2 = ggml_backend_dev_get(i);
            ggml_backend_t b2 = d2 ? ggml_backend_dev_init(d2, NULL) : NULL;
            if (!b2) { LOG("no session on %s\\n", tok); continue; }
            be_s[nS] = b2; buft_s[nS] = ggml_backend_dev_buffer_type(d2);
            max_s[nS] = (size_t) (getenv("NPUD_HOT_MAX_MB") ? atol(getenv("NPUD_HOT_MAX_MB")) : 2600) << 20;
            LOG("session %d on %s, %.0f MB\\n", nS, tok, max_s[nS] / 1048576.0);
            nS++;
        }
    }
    hot_max = (size_t) (getenv("NPUD_HOT_MAX_MB") ? atol(getenv("NPUD_HOT_MAX_MB")) : 1800) << 20;
    if (getenv("IP549_LAYER_SPLIT")) {
        for (const char * q = getenv("IP549_LAYER_SPLIT"); *q && n_split < MAX_SESS - 1; ) { split_at[n_split++] = atoi(q); q = strchr(q, ','); if (!q) break; q++; }
        for (int i = 1; i < nS; i++) max_s[i] = max_s[0];
        LOG("layers by session: %d sessions, %d cuts, first cut at layer %d; %.0f MB per session, %.0f MB of it for stacks\\n", nS, n_split, split_at[0], max_s[0] / 1048576.0, hot_max / 1048576.0);
    }
''')
rep("    for (int i = 0; i < n_wbuf; i++) { ggml_backend_buffer_free(wbuf[i]); ggml_free(wctx[i]); }\n",
    "    for (int i = 0; i < n_wbuf; i++) { ggml_backend_buffer_free(wbuf[i]); ggml_free(wctx[i]); }\n"
    "    for (int i = 1; i < nS; i++) { if (iobuf_s[i]) ggml_backend_buffer_free(iobuf_s[i]); ggml_backend_free(be_s[i]); }\n")
# 3. a buffer that does not map must not end the process inside the FastRPC call (npud_guard.cpp)
n = s.count("ggml_backend_graph_compute(")
assert n == 3, n
s = s.replace("ggml_backend_graph_compute(", "npud_compute(")
rep("static volatile sig_atomic_t g_stop = 0;\n",
    "static volatile sig_atomic_t g_stop = 0;\nextern int npud_failed;\nint npud_compute(ggml_backend_t be, struct ggml_cgraph * gr); // npud_guard.cpp\n")
rep("        case IP540_RUN:    m.status = shm ? run(&m) : -1; break;\n        case IP540_RUNID:  m.status = shm ? run_id(&m) : -1; break;\n",
    "        case IP540_RUN:    m.status = shm && !npud_failed ? run(&m) : -1; break;\n        case IP540_RUNID:  m.status = shm && !npud_failed ? run_id(&m) : -1; break;\n")
# ---------- 4. IQ4_XS to IQ4_NL ----------
rep("struct qjob { enum ggml_type t;",
    r"""// IP-549 step 11: IQ4_XS to IQ4_NL with the same values (see apply_npud_ip549.py).
static void * iq4xs_to_iq4nl(const weight_t * w, size_t * out_bytes) {
    const struct ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_IQ4_XS);
    const struct ggml_type_traits * tn = ggml_get_type_traits(GGML_TYPE_IQ4_NL);
    const int rows_all = w->rows * (w->depth > 1 ? w->depth : 1), nb = w->cols / 256;
    const size_t rs = ggml_row_size(GGML_TYPE_IQ4_XS, w->cols), ro = ggml_row_size(GGML_TYPE_IQ4_NL, w->cols);
    if (!tr || !tr->to_float || !tn || !tn->to_float || rs != (size_t) nb * 136 || ro != (size_t) nb * 144) return NULL;
    uint8_t * out = malloc((size_t) rows_all * ro);
    float * f = malloc((size_t) w->cols * sizeof(float) * 2);
    if (!out || !f) { free(out); free(f); return NULL; }
    double max_err = 0, max_abs = 0;
    for (int r = 0; r < rows_all; r++) {
        const uint8_t * src = (const uint8_t *) w->staged + (size_t) r * rs;
        for (int b = 0; b < nb; b++) {
            const uint8_t * ib = src + (size_t) b * 136;
            uint8_t * ob = out + (size_t) r * ro + (size_t) b * 144;
            ggml_fp16_t dh; uint16_t sh;
            memcpy(&dh, ib, 2); memcpy(&sh, ib + 2, 2);
            const float d = ggml_fp16_to_fp32(dh);
            const uint8_t * sl = ib + 4, * qs = ib + 8;
            for (int j = 0; j < 8; j++) {
                const int ls = ((sl[j / 2] >> (4 * (j % 2))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
                const ggml_fp16_t dn = ggml_fp32_to_fp16(d * (float) (ls - 32));
                memcpy(ob + (size_t) j * 18, &dn, 2);
                memcpy(ob + (size_t) j * 18 + 2, qs + 16 * j, 16);
            }
        }
        if (r % 97 == 0) { // a sample of rows is read back and compared with the source values
            tr->to_float(src, f, w->cols);
            tn->to_float(out + (size_t) r * ro, f + w->cols, w->cols);
            for (int i = 0; i < w->cols; i++) {
                const double e = fabs((double) f[i] - (double) f[w->cols + i]), a = fabs((double) f[i]);
                if (e > max_err) max_err = e;
                if (a > max_abs) max_abs = a;
            }
        }
    }
    free(f);
    if (max_err > 2e-3 * max_abs) { LOG("%s: iq4_xs to iq4_nl differs by %.3g (largest weight %.3g), no copy of this kind\n", w->name, max_err, max_abs); free(out); return NULL; }
    if (g_verbose) LOG("%s: iq4_xs to iq4_nl, largest difference %.3g (largest weight %.3g)\n", w->name, max_err, max_abs);
    *out_bytes = (size_t) rows_all * ro;
    return out;
}

struct qjob { enum ggml_type t;""")
rep("static void * convert(const weight_t * w, size_t * out_bytes) {\n",
    "static void * convert(const weight_t * w, size_t * out_bytes) {\n"
    "    if (w->up == GGML_TYPE_IQ4_NL && w->type == GGML_TYPE_IQ4_XS && w->cols % 256 == 0) {\n"
    "        void * q = iq4xs_to_iq4nl(w, out_bytes);\n"
    "        if (q) return q;\n"
    "    }\n")
rep("    if (cols % 32 == 0 && type_ok(GGML_TYPE_Q8_0)) return GGML_TYPE_Q8_0;\n",
    "    if (type == GGML_TYPE_IQ4_XS && cols % 256 == 0 && !getenv(\"NPUD_NO_IQ4NL\") && type_ok(GGML_TYPE_IQ4_NL)) return GGML_TYPE_IQ4_NL;\n"
    "    if (cols % 32 == 0 && type_ok(GGML_TYPE_Q8_0)) return GGML_TYPE_Q8_0;\n")
p.write_text(s)
print("npud: iq3_s to q4_K, sessions, the compute guard and iq4_xs to iq4_nl added")
