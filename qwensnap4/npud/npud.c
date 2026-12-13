// IP-540: NPU product coprocessor. Owns one Hexagon DSP session through llama.cpp's ggml and computes
// weight-times-input products for another process (ToRc's split: the engine keeps all model state).
// usage: npud <socket path> [device, default HTP0:0]
// Environment: NPUD_MAX_MB (weight budget, default 1900), NPUD_BUF_MB (weights per buffer, default 240), NPUD_VERBOSE.
// It serves one client and exits when the client closes. SIGTERM ends it after the request in flight.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ip540_proto.h"
#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
extern int npud_failed;
int npud_compute(ggml_backend_t be, struct ggml_cgraph * gr); // npud_guard.cpp
static void on_stop(int s) { (void) s; g_stop = 1; }
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static int g_verbose = 0;
#define LOG(...) do { fprintf(stderr, "npud: " __VA_ARGS__); fflush(stderr); } while (0)

typedef struct {
    char name[128];
    enum ggml_type type; // as received
    enum ggml_type up;   // as uploaded
    int rows, cols, depth; // depth > 1: a stack of matrices for MUL_MAT_ID
    enum ggml_type want;   // upload type asked for by the client (GGML_TYPE_COUNT: none)
    size_t nbytes;
    void * staged;       // host copy until COMMIT
    struct ggml_tensor * t;
    int ok;
    int sess;            // IP-549: the NPU session that holds it
    size_t nb_up;        // bytes as uploaded
} weight_t;

static weight_t * W = NULL;
static int nW = 0, capW = 0;
static ggml_backend_t be = NULL;
static ggml_backend_buffer_type_t buft = NULL;
static ggml_gallocr_t ga = NULL, ga_id[2] = { NULL, NULL };
static struct ggml_context * wctx[64];
static ggml_backend_buffer_t wbuf[64];
static int n_wbuf = 0;
static uint8_t * shm = NULL;
static size_t shm_size = 0;
static ggml_backend_buffer_t iobuf = NULL; // data buffer on the NPU that the client maps too
static uint8_t * iobase = NULL;
static size_t iosize = 0;
// IP-549: extra NPU sessions for stacks of routed experts; index 0 is the session above
#define MAX_SESS 4
static int nS = 1;
static ggml_backend_t be_s[MAX_SESS];
static ggml_backend_buffer_type_t buft_s[MAX_SESS];
static ggml_backend_buffer_t iobuf_s[MAX_SESS];
static uint8_t * iobase_s[MAX_SESS];
static size_t iosize_s[MAX_SESS], max_s[MAX_SESS];
static int split_at[MAX_SESS], n_split = 0;   // IP549_LAYER_SPLIT
static size_t hot_max = 0;
static int layer_sess(const char * name) {
    const char * b = strstr(name, "blk.");
    const int l = b ? atoi(b + 4) : 0;
    int ses = 0;
    while (ses < n_split && l >= split_at[ses]) ses++;
    return ses < nS ? ses : nS - 1;
}

// Whether the backend takes a product with a weight of this type (asked once per type, with a small weight on the device).
static int type_ok(enum ggml_type type) {
    static int cache[GGML_TYPE_COUNT];
    if ((int) type < 0 || type >= GGML_TYPE_COUNT) return 0;
    if (cache[type]) return cache[type] > 0;
    struct ggml_init_params p = { ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(8, false), NULL, true };
    struct ggml_context * c = ggml_init(p);
    struct ggml_init_params pw = { ggml_tensor_overhead() * 2, NULL, true };
    struct ggml_context * cw = ggml_init(pw);
    struct ggml_tensor * w = ggml_new_tensor_2d(cw, type, 256, 32);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(cw, buft);
    int ok = 0;
    if (b) {
        struct ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 64);
        struct ggml_tensor * y = ggml_mul_mat(c, w, x);
        ok = ggml_backend_supports_op(be, y);
        ggml_backend_buffer_free(b);
    }
    ggml_free(cw); ggml_free(c);
    cache[type] = ok ? 1 : -1;
    LOG("type %s: %s\n", ggml_type_name(type), ok ? "native" : "needs a copy");
    return ok;
}

// The type a weight goes up as: its own when the backend takes it; else F16 for float types and Q8_0 for the rest.
static enum ggml_type upload_type(enum ggml_type type, int cols) {
    if (type_ok(type)) return type;
    if (type == GGML_TYPE_F32 || type == GGML_TYPE_BF16 || type == GGML_TYPE_F16) return type_ok(GGML_TYPE_F16) ? GGML_TYPE_F16 : GGML_TYPE_COUNT;
    if (type == GGML_TYPE_IQ4_XS && cols % 256 == 0 && !getenv("NPUD_NO_IQ4NL") && type_ok(GGML_TYPE_IQ4_NL)) return GGML_TYPE_IQ4_NL;
    if (cols % 32 == 0 && type_ok(GGML_TYPE_Q8_0)) return GGML_TYPE_Q8_0;
    return GGML_TYPE_COUNT;
}

// IP-549 step 11: IQ4_XS to IQ4_NL with the same values (see apply_npud_ip549.py).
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

struct qjob { enum ggml_type t; const float * f; void * q; int64_t r0, n; int cols; };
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

// IP-549: IQ3_S to Q4_K without loss (see apply_npud_ip549.py). Returns NULL when a weight is not on the IQ3_S grid.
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

// Converts a staged weight to the upload type. Returns a new buffer (caller frees) or NULL.
static void * convert(const weight_t * w, size_t * out_bytes) {
    if (w->up == GGML_TYPE_IQ4_NL && w->type == GGML_TYPE_IQ4_XS && w->cols % 256 == 0) {
        void * q = iq4xs_to_iq4nl(w, out_bytes);
        if (q) return q;
    }
    if (w->up == GGML_TYPE_Q4_K && w->type == GGML_TYPE_IQ3_S && w->cols % 256 == 0) {
        void * q = iq3s_to_q4k(w, out_bytes);
        if (q) return q;
    }
    const struct ggml_type_traits * tr = ggml_get_type_traits(w->type);
    const int rows_all = w->rows * (w->depth > 1 ? w->depth : 1);
    size_t ne = (size_t) rows_all * w->cols;
    float * f = malloc(ne * sizeof(float));
    if (!f) return NULL;
    if (w->type == GGML_TYPE_F32) memcpy(f, w->staged, ne * sizeof(float));
    else if (w->type == GGML_TYPE_BF16) ggml_bf16_to_fp32_row((const ggml_bf16_t *) w->staged, f, (int64_t) ne);
    else if (w->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *) w->staged, f, (int64_t) ne);
    else if (tr && tr->to_float) {
        size_t rs = ggml_row_size(w->type, w->cols);
        for (int r = 0; r < rows_all; r++) tr->to_float((const uint8_t *) w->staged + r * rs, f + (size_t) r * w->cols, w->cols);
    } else { free(f); return NULL; }
    size_t nb = ggml_row_size(w->up, w->cols) * rows_all;
    void * q = malloc(nb);
    if (q) {
        if (w->up == GGML_TYPE_F16) ggml_fp32_to_fp16_row(f, (ggml_fp16_t *) q, (int64_t) ne);
        else quantize_mt(w->up, f, q, rows_all, w->cols);
    }
    free(f);
    *out_bytes = nb;
    return q;
}

static int commit(struct ip540_msg * m) {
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

static uint64_t n_runs = 0; static double sum_set = 0, sum_comp = 0, sum_get = 0;

static int run(struct ip540_msg * m) {
    int n = (int) m->a, cols = (int) m->b, np = (int) m->c;
    const int ses = (np >= 1 && m->ids[0] >= 0 && m->ids[0] < nW) ? W[m->ids[0]].sess : 0;
    if (np < 1 || np > IP540_MAX_GROUP || n < 1) return -2;
    struct ggml_init_params p = { ggml_tensor_overhead() * (size_t) (2 * np + 4) + ggml_graph_overhead_custom(64, false), NULL, true };
    struct ggml_context * c = ggml_init(p);
    struct ggml_cgraph * gr = ggml_new_graph_custom(c, 64, false);
    struct ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, cols, n);
    ggml_set_input(x);
    struct ggml_tensor * y[IP540_MAX_GROUP];
    int rc = 0;
    for (int i = 0; i < np; i++) {
        int id = m->ids[i];
        if (id < 0 || id >= nW || !W[id].ok || W[id].cols != cols || W[id].depth > 1 || W[id].sess != ses) { rc = -3; break; }
        if (m->off[1 + i] + (size_t) W[id].rows * n * 4 > (m->d == 1 && iobuf_s[ses] ? iosize_s[ses] : shm_size)) { rc = -4; break; }
        y[i] = ggml_mul_mat(c, W[id].t, x);
        ggml_set_output(y[i]);
        ggml_build_forward_expand(gr, y[i]);
    }
    const int io = m->d == 1 && iobuf_s[ses];
    const size_t lim = io ? iosize_s[ses] : shm_size;
    if (!rc && ses > 0 && !io) rc = -4;
    if (!rc && m->off[0] + (size_t) cols * n * 4 > lim) rc = -4;
    if (!rc && io) {
        // the client has written the input in the NPU buffer; the outputs go there too
        for (int i = 0; i < np && !rc; i++) if (m->off[1 + i] + ggml_nbytes(y[i]) > lim) rc = -4;
        if (!rc && ggml_backend_tensor_alloc(iobuf_s[ses], x, iobase_s[ses] + m->off[0]) != GGML_STATUS_SUCCESS) rc = -5;
        for (int i = 0; i < np && !rc; i++) if (ggml_backend_tensor_alloc(iobuf_s[ses], y[i], iobase_s[ses] + m->off[1 + i]) != GGML_STATUS_SUCCESS) rc = -5;
    } else if (!rc && !ggml_gallocr_alloc_graph(ga, gr)) rc = -5;
    if (!rc) {
        double a = now_ms();
        if (!io) ggml_backend_tensor_set(x, shm + m->off[0], 0, ggml_nbytes(x));
        double b = now_ms();
        if (npud_compute(be_s[ses], gr) != GGML_STATUS_SUCCESS) rc = -6;
        double d = now_ms();
        if (!rc && !io) for (int i = 0; i < np; i++) ggml_backend_tensor_get(y[i], shm + m->off[1 + i], 0, ggml_nbytes(y[i]));
        double e = now_ms();
        m->t[0] = b - a; m->t[1] = d - b; m->t[2] = e - d; m->t[3] = e - a;
        n_runs++; sum_set += b - a; sum_comp += d - b; sum_get += e - d;
        if (g_verbose) LOG("run n %d cols %d products %d first %s: set %.2f compute %.2f get %.2f ms\n", n, cols, np, W[m->ids[0]].name, b - a, d - b, e - d);
    }
    ggml_free(c);
    return rc;
}

// One product per input row, each row with its own matrix of a stack (hot routed experts): y[r] = W[idx[r]] x[r].
static uint64_t n_idruns = 0; static double sum_idset = 0, sum_idcomp = 0, sum_idget = 0;
static struct ggml_cgraph * id_graph(struct ggml_context * c, int id, int cols, int n, struct ggml_tensor ** x, struct ggml_tensor ** ix, struct ggml_tensor ** y) {
    struct ggml_cgraph * gr = ggml_new_graph_custom(c, 16, false);
    *x = ggml_new_tensor_3d(c, GGML_TYPE_F32, cols, 1, n);
    *ix = ggml_new_tensor_2d(c, GGML_TYPE_I32, 1, n);
    ggml_set_input(*x); ggml_set_input(*ix);
    *y = ggml_mul_mat_id(c, W[id].t, *x, *ix);
    ggml_set_output(*y);
    ggml_build_forward_expand(gr, *y);
    return gr;
}

static int run_id(struct ip540_msg * m) {
    int n = (int) m->a, cols = (int) m->b, id = m->ids[0];
    if (n < 1 || id < 0 || id >= nW || !W[id].ok || W[id].depth < 2 || W[id].cols != cols) return -3;
    size_t xb = (size_t) cols * n * 4, yb = (size_t) W[id].rows * n * 4;
    const int ses = W[id].sess;
    const int io = m->d == 1 && iobuf_s[ses];
    if (ses > 0 && !io) return -4;
    const size_t lim = io ? iosize_s[ses] : shm_size;
    if (m->off[0] + xb > lim || m->off[1] + yb > lim || m->v + (size_t) n * 4 > lim) return -4;
    if (io) {
        struct ggml_tensor * x, * ix, * y;
        struct ggml_init_params p = { ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(16, false), NULL, true };
        struct ggml_context * c = ggml_init(p);
        struct ggml_cgraph * gr = id_graph(c, id, cols, n, &x, &ix, &y);
        int rc = 0;
        if (ggml_backend_tensor_alloc(iobuf_s[ses], x, iobase_s[ses] + m->off[0]) != GGML_STATUS_SUCCESS || ggml_backend_tensor_alloc(iobuf_s[ses], ix, iobase_s[ses] + m->v) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(iobuf_s[ses], y, iobase_s[ses] + m->off[1]) != GGML_STATUS_SUCCESS) rc = -5;
        if (!rc) {
            double a = now_ms();
            if (npud_compute(be_s[ses], gr) != GGML_STATUS_SUCCESS) rc = -6;
            double e = now_ms();
            m->t[0] = 0; m->t[1] = e - a; m->t[2] = 0; m->t[3] = e - a;
            n_idruns++; sum_idcomp += e - a;
        }
        ggml_free(c);
        return rc;
    }
    // two shapes of product (wide input: up+gate; narrow input: down), each with its own compute buffer, sized once
    // for the largest call so that the buffer is not mapped again in mid session
    const int k = cols > W[id].rows ? 0 : 1;
    static int reserved[2] = { 0, 0 };
    struct ggml_tensor * x, * ix, * y;
    const int n_max = (int) m->c > n ? (int) m->c : n;
    if (n_max > reserved[k]) {
        struct ggml_init_params pm = { ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(16, false), NULL, true };
        struct ggml_context * cm = ggml_init(pm);
        struct ggml_cgraph * gm = id_graph(cm, id, cols, n_max, &x, &ix, &y);
        if (!ggml_backend_supports_op(be, y)) { ggml_free(cm); return -7; }
        const bool okr = ggml_gallocr_reserve(ga_id[k], gm);
        ggml_free(cm);
        if (!okr) return -5;
        reserved[k] = n_max;
    }
    struct ggml_init_params p = { ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(16, false), NULL, true };
    struct ggml_context * c = ggml_init(p);
    struct ggml_cgraph * gr = id_graph(c, id, cols, n, &x, &ix, &y);
    int rc = 0;
    if (!ggml_gallocr_alloc_graph(ga_id[k], gr)) rc = -5;
    if (!rc) {
        double a = now_ms();
        ggml_backend_tensor_set(x, shm + m->off[0], 0, xb);
        ggml_backend_tensor_set(ix, shm + m->v, 0, (size_t) n * 4);
        double b = now_ms();
        if (npud_compute(be_s[ses], gr) != GGML_STATUS_SUCCESS) rc = -6;
        double d = now_ms();
        if (!rc) ggml_backend_tensor_get(y, shm + m->off[1], 0, yb);
        double e = now_ms();
        m->t[0] = b - a; m->t[1] = d - b; m->t[2] = e - d; m->t[3] = e - a;
        n_idruns++; sum_idset += b - a; sum_idcomp += d - b; sum_idget += e - d;
    }
    ggml_free(c);
    return rc;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: npud <socket path> [device]\n"); return 2; }
    const char * path = argv[1];
    const char * devname = argc > 2 ? argv[2] : "HTP0:0";
    g_verbose = getenv("NPUD_VERBOSE") && atoi(getenv("NPUD_VERBOSE")) > 0;
    struct sigaction sa; memset(&sa, 0, sizeof(sa)); sa.sa_handler = on_stop; sigaction(SIGTERM, &sa, NULL); sigaction(SIGINT, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    int ls = socket(AF_UNIX, SOCK_SEQPACKET, 0);
    struct sockaddr_un ad; memset(&ad, 0, sizeof(ad)); ad.sun_family = AF_UNIX; strncpy(ad.sun_path, path, sizeof(ad.sun_path) - 1);
    unlink(path);
    if (ls < 0 || bind(ls, (struct sockaddr *) &ad, sizeof(ad)) < 0 || listen(ls, 1) < 0) { perror("npud: socket"); return 3; }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = NULL;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) if (!strcmp(ggml_backend_dev_name(ggml_backend_dev_get(i)), devname)) dev = ggml_backend_dev_get(i);
    if (!dev) { LOG("no device %s\n", devname); unlink(path); return 4; }
    be = ggml_backend_dev_init(dev, NULL);
    if (!be) { LOG("session failed\n"); unlink(path); return 5; }
    buft = ggml_backend_dev_buffer_type(dev);
    ga = ggml_gallocr_new(buft);
    ga_id[0] = ggml_gallocr_new(buft);
    ga_id[1] = ggml_gallocr_new(buft);
    be_s[0] = be; buft_s[0] = buft;
    max_s[0] = (size_t) (getenv("NPUD_MAX_MB") ? atol(getenv("NPUD_MAX_MB")) : 1900) << 20;
    if (getenv("NPUD_HOT_DEVICES")) {
        char list[256];
        strncpy(list, getenv("NPUD_HOT_DEVICES"), sizeof(list) - 1); list[sizeof(list) - 1] = 0;
        for (char * tok = strtok(list, ","); tok && nS < MAX_SESS; tok = strtok(NULL, ",")) {
            ggml_backend_dev_t d2 = NULL;
            for (size_t i = 0; i < ggml_backend_dev_count(); i++) if (!strcmp(ggml_backend_dev_name(ggml_backend_dev_get(i)), tok)) d2 = ggml_backend_dev_get(i);
            ggml_backend_t b2 = d2 ? ggml_backend_dev_init(d2, NULL) : NULL;
            if (!b2) { LOG("no session on %s\n", tok); continue; }
            be_s[nS] = b2; buft_s[nS] = ggml_backend_dev_buffer_type(d2);
            max_s[nS] = (size_t) (getenv("NPUD_HOT_MAX_MB") ? atol(getenv("NPUD_HOT_MAX_MB")) : 2600) << 20;
            LOG("session %d on %s, %.0f MB\n", nS, tok, max_s[nS] / 1048576.0);
            nS++;
        }
    }
    hot_max = (size_t) (getenv("NPUD_HOT_MAX_MB") ? atol(getenv("NPUD_HOT_MAX_MB")) : 1800) << 20;
    if (getenv("IP549_LAYER_SPLIT")) {
        for (const char * q = getenv("IP549_LAYER_SPLIT"); *q && n_split < MAX_SESS - 1; ) { split_at[n_split++] = atoi(q); q = strchr(q, ','); if (!q) break; q++; }
        for (int i = 1; i < nS; i++) max_s[i] = max_s[0];
        LOG("layers by session: %d sessions, %d cuts, first cut at layer %d; %.0f MB per session, %.0f MB of it for stacks\n", nS, n_split, split_at[0], max_s[0] / 1048576.0, hot_max / 1048576.0);
    }
    LOG("ready on %s, socket %s\n", devname, path);

    int fd = -1;
    while (fd < 0 && !g_stop) { fd = accept(ls, NULL, NULL); if (fd < 0 && errno != EINTR) break; }
    struct ip540_msg m;
    while (fd >= 0 && !g_stop) {
        ssize_t r = recv(fd, &m, sizeof(m), 0);
        if (r < 0 && errno == EINTR) continue;
        if (r != (ssize_t) sizeof(m)) break;
        switch (m.op) {
        case IP540_HELLO: {
            int sfd = shm_open(m.name, O_RDWR, 0);
            shm_size = (size_t) m.u;
            shm = sfd >= 0 ? mmap(NULL, shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0) : MAP_FAILED;
            if (sfd >= 0) close(sfd);
            m.status = shm == MAP_FAILED ? -1 : 0;
            if (shm == MAP_FAILED) shm = NULL;
            LOG("client: shm %s %.0f MB, largest block %u\n", m.name, shm_size / 1048576.0, m.a);
        } break;
        case IP540_WEIGHT: {
            m.status = -1;
            if (!shm || m.off[0] + m.u > shm_size || m.a >= GGML_TYPE_COUNT) break;
            if (m.u != ggml_row_size((enum ggml_type) m.a, (int64_t) m.c) * m.b * (m.d > 1 ? m.d : 1)) { LOG("weight %s: size does not match type %u %ux%u\n", m.name, m.a, m.b, m.c); break; }
            if (nW == capW) { capW = capW ? capW * 2 : 256; W = realloc(W, sizeof(weight_t) * (size_t) capW); }
            weight_t * w = &W[nW]; memset(w, 0, sizeof(*w));
            memcpy(w->name, m.name, sizeof(w->name)); w->name[sizeof(w->name) - 1] = 0;
            w->type = (enum ggml_type) m.a; w->rows = (int) m.b; w->cols = (int) m.c; w->depth = (int) m.d; w->nbytes = (size_t) m.u;
            w->want = (m.v > 0 && m.v < GGML_TYPE_COUNT) ? (enum ggml_type) m.v : GGML_TYPE_COUNT;
            w->staged = malloc(w->nbytes);
            if (!w->staged) break;
            memcpy(w->staged, shm + m.off[0], w->nbytes);
            m.status = nW++;
        } break;
        case IP540_COMMIT: m.status = shm ? commit(&m) : -1; break;
        case IP540_RUN:    m.status = shm && !npud_failed ? run(&m) : -1; break;
        case IP540_RUNID:  m.status = shm && !npud_failed ? run_id(&m) : -1; break;
        case IP540_IOBUF: {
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
            struct iovec iov = { &m, sizeof(m) };
            char cbuf[CMSG_SPACE(sizeof(int))];
            struct msghdr mh; memset(&mh, 0, sizeof(mh));
            mh.msg_iov = &iov; mh.msg_iovlen = 1;
            if (m.status == 0) {
                mh.msg_control = cbuf; mh.msg_controllen = sizeof(cbuf);
                struct cmsghdr * cm = CMSG_FIRSTHDR(&mh);
                cm->cmsg_level = SOL_SOCKET; cm->cmsg_type = SCM_RIGHTS; cm->cmsg_len = CMSG_LEN(sizeof(int));
                memcpy(CMSG_DATA(cm), &iofd, sizeof(int));
            }
            if (sendmsg(fd, &mh, 0) != (ssize_t) sizeof(m)) g_stop = 1;
            continue;
        }
        case IP540_BYE:    m.status = 0; g_stop = 1; break;
        default:           m.status = -9;
        }
        if (send(fd, &m, sizeof(m), 0) != (ssize_t) sizeof(m)) break;
    }
    LOG("closing: %llu runs, mean set %.2f compute %.2f get %.2f ms\n", (unsigned long long) n_runs, n_runs ? sum_set / n_runs : 0, n_runs ? sum_comp / n_runs : 0, n_runs ? sum_get / n_runs : 0);
    if (fd >= 0) close(fd);
    close(ls); unlink(path);
    if (n_idruns) LOG("closing: %llu id runs, mean set %.2f compute %.2f get %.2f ms\n", (unsigned long long) n_idruns, sum_idset / n_idruns, sum_idcomp / n_idruns, sum_idget / n_idruns);
    ggml_gallocr_free(ga);
    if (iobuf) ggml_backend_buffer_free(iobuf);
    ggml_gallocr_free(ga_id[0]);
    ggml_gallocr_free(ga_id[1]);
    for (int i = 0; i < n_wbuf; i++) { ggml_backend_buffer_free(wbuf[i]); ggml_free(wctx[i]); }
    for (int i = 1; i < nS; i++) { if (iobuf_s[i]) ggml_backend_buffer_free(iobuf_s[i]); ggml_backend_free(be_s[i]); }
    ggml_backend_free(be);
    LOG("closed\n");
    return 0;
}
