// IP-549: scripts/ip540/npu_mm_bench.c with a fixed time window (NPUBW_T0, NPUBW_T1 in unix seconds), so that the NPU
// can be measured in the same window as the CPU (bw2) and the iGPU (vkbw). Adds dispatches, window_s, weight_mb, gb_s
// (weight bytes read per second if each product reads its weight once).
// IP-540 step 1: times single weight-times-input products on the Hexagon NPU through llama.cpp's ggml.
// usage: npu_mm_bench <device> <n_tokens> <reps> <name:type:rows:cols>...   type = ggml type name (q8_0, q4_0, q4_K, q6_K, f16)
// "+" between specs puts them in one graph (one dispatch). Weights are random; only time is measured.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// SIGTERM ends the run between calls, so the DSP session closes cleanly (a killed process leaks its DSP mappings)
static volatile sig_atomic_t g_stop = 0;
static void on_stop(int s) { (void) s; g_stop = 1; }

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static enum ggml_type type_by_name(const char * s) {
    for (int i = 0; i < GGML_TYPE_COUNT; i++) { const char * n = ggml_type_name((enum ggml_type) i); if (n && !strcasecmp(n, s)) return (enum ggml_type) i; }
    fprintf(stderr, "unknown type %s\n", s); exit(2);
}

typedef struct { char name[64]; enum ggml_type type; int rows, cols; struct ggml_tensor * w; } spec_t;

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage\n"); return 2; }
    signal(SIGTERM, on_stop); signal(SIGINT, on_stop);
    const char * devname = argv[1]; int n = atoi(argv[2]); int reps = atoi(argv[3]);
    ggml_backend_load_all();
    ggml_backend_dev_t dev = NULL;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        fprintf(stderr, "device %zu: %s (%s)\n", i, ggml_backend_dev_name(d), ggml_backend_dev_description(d));
        if (!strcmp(ggml_backend_dev_name(d), devname)) dev = d;
    }
    if (!dev) { fprintf(stderr, "no device %s\n", devname); return 3; }
    double t0 = now_ms();
    ggml_backend_t be = ggml_backend_dev_init(dev, NULL);
    if (!be) { fprintf(stderr, "session failed\n"); return 4; }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    fprintf(stderr, "session open %.0f ms\n", now_ms() - t0);

    // groups split by "+": argv tokens that are "+" join the next spec to the current group
    spec_t specs[64]; int group_of[64]; int ns = 0, ng = 0; int join = 0;
    for (int a = 4; a < argc; a++) {
        if (!strcmp(argv[a], "+")) { join = 1; continue; }
        spec_t * s = &specs[ns]; char ty[32];
        if (sscanf(argv[a], "%63[^:]:%31[^:]:%d:%d", s->name, ty, &s->rows, &s->cols) != 4) { fprintf(stderr, "bad spec %s\n", argv[a]); return 2; }
        s->type = type_by_name(ty);
        if (!join) ng++;
        group_of[ns++] = ng - 1; join = 0;
    }

    struct ggml_init_params wp = { ggml_tensor_overhead() * (ns + 4), NULL, true };
    struct ggml_context * wctx = ggml_init(wp);
    for (int i = 0; i < ns; i++) { specs[i].w = ggml_new_tensor_2d(wctx, specs[i].type, specs[i].cols, specs[i].rows); ggml_set_name(specs[i].w, specs[i].name); }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
    if (!wbuf) { fprintf(stderr, "weight buffer failed\n"); return 5; }
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    srand(540);
    for (int i = 0; i < ns; i++) {
        spec_t * s = &specs[i]; size_t ne = (size_t) s->rows * s->cols;
        float * f = malloc(ne * sizeof(float));
        for (size_t k = 0; k < ne; k++) f[k] = ((float) rand() / RAND_MAX - 0.5f) * 0.1f;
        size_t nb = ggml_nbytes(s->w); void * q = malloc(nb);
        double tq = now_ms();
        if (s->type == GGML_TYPE_F32) memcpy(q, f, nb);
        else if (s->type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(f, q, ne);
        else ggml_quantize_chunk(s->type, f, q, 0, s->rows, s->cols, NULL);
        double tu = now_ms();
        ggml_backend_tensor_set(s->w, q, 0, nb);
        fprintf(stderr, "weight %s %s %dx%d %.1f MB quantize %.0f ms upload %.0f ms\n", s->name, ggml_type_name(s->type), s->rows, s->cols, nb / 1e6, tu - tq, now_ms() - tu);
        free(f); free(q);
    }
    fprintf(stderr, "weights buffer %.1f MB\n", ggml_backend_buffer_get_size(wbuf) / 1e6);

    ggml_gallocr_t ga = ggml_gallocr_new(buft);
    for (int g = 0; g < ng && !g_stop; g++) {
        struct ggml_init_params gp = { ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(256, false), NULL, true };
        struct ggml_context * gctx = ggml_init(gp);
        struct ggml_cgraph * gr = ggml_new_graph_custom(gctx, 256, false);
        struct ggml_tensor * xs[64]; struct ggml_tensor * ys[64]; int idx[64]; int m = 0; char label[512] = ""; double params = 0; int ok = 1;
        for (int i = 0; i < ns; i++) if (group_of[i] == g) {
            // products with the same input width share one input, as a model block would
            struct ggml_tensor * x = NULL;
            for (int j = 0; j < m; j++) if (specs[idx[j]].cols == specs[i].cols) x = xs[j];
            if (!x) { x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, specs[i].cols, n); ggml_set_input(x); }
            struct ggml_tensor * y = ggml_mul_mat(gctx, specs[i].w, x); ggml_set_output(y);
            if (!ggml_backend_supports_op(be, y)) { fprintf(stderr, "NOT SUPPORTED: %s %s\n", specs[i].name, ggml_type_name(specs[i].type)); ok = 0; }
            ggml_build_forward_expand(gr, y);
            xs[m] = x; ys[m] = y; idx[m] = i; m++;
            strcat(label, specs[i].name); strcat(label, "/"); strcat(label, ggml_type_name(specs[i].type)); strcat(label, " ");
            params += (double) specs[i].rows * specs[i].cols;
        }
        if (!ok || !ggml_gallocr_alloc_graph(ga, gr)) { printf("{\"group\": \"%s\", \"error\": \"unsupported or alloc failed\"}\n", label); ggml_free(gctx); continue; }
        size_t maxin = 0, maxout = 0;
        for (int j = 0; j < m; j++) { if (ggml_nbytes(xs[j]) > maxin) maxin = ggml_nbytes(xs[j]); if (ggml_nbytes(ys[j]) > maxout) maxout = ggml_nbytes(ys[j]); }
        double wbytes = 0; for (int j = 0; j < m; j++) wbytes += (double) ggml_nbytes(specs[idx[j]].w);
        float * xin = malloc(maxin); float * yout = malloc(maxout);
        for (size_t k = 0; k < maxin / 4; k++) xin[k] = (float) rand() / RAND_MAX - 0.5f;
        double best = 1e30, sum = 0, bset = 0, bcomp = 0, bget = 0; double chk = 0;
        double T0 = getenv("NPUBW_T0") ? atof(getenv("NPUBW_T0")) : 0, T1 = getenv("NPUBW_T1") ? atof(getenv("NPUBW_T1")) : 0, wa = 0, wb = 0; long cnt = 0;
        for (int r = 0; (T1 > 0 ? (r == 0 || now_s() < T1) : r < reps + 1) && !g_stop; r++) {
            double a = now_ms();
            for (int j = 0; j < m; j++) { int dup = 0; for (int k = 0; k < j; k++) if (xs[k] == xs[j]) dup = 1; if (!dup) ggml_backend_tensor_set(xs[j], xin, 0, ggml_nbytes(xs[j])); }
            double b = now_ms();
            if (ggml_backend_graph_compute(be, gr) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); return 6; }
            double c = now_ms();
            for (int j = 0; j < m; j++) { ggml_backend_tensor_get(ys[j], yout, 0, ggml_nbytes(ys[j])); chk += yout[0]; }
            double d = now_ms();
            if (r == 0) { if (T1 > 0) { while (now_s() < T0 && !g_stop) usleep(1000); } wa = wb = now_s(); continue; } // first call builds the DSP side of the graph
            cnt++; wb = now_s();
            sum += d - a; if (d - a < best) { best = d - a; bset = b - a; bcomp = c - b; bget = d - c; }
        }
        if (g_stop) { fprintf(stderr, "stopped by signal\n"); free(xin); free(yout); ggml_free(gctx); break; }
        printf("{\"group\": \"%s\", \"n\": %d, \"params_m\": %.2f, \"ms_best\": %.2f, \"ms_mean\": %.2f, \"set_ms\": %.2f, \"compute_ms\": %.2f, \"get_ms\": %.2f, \"gflops_best\": %.1f, \"finite\": %d, \"dispatches\": %ld, \"window_s\": %.2f, \"weight_mb\": %.1f, \"gb_s\": %.1f}\n",
               label, n, params / 1e6, best, sum / (cnt ? cnt : 1), bset, bcomp, bget, 2.0 * params * n / best / 1e6, isfinite(chk) ? 1 : 0, cnt, wb - wa, wbytes / 1e6, wb > wa ? cnt * wbytes / 1e9 / (wb - wa) : 0.0);
        fflush(stdout);
        free(xin); free(yout); ggml_free(gctx);
    }
    ggml_gallocr_free(ga);
    ggml_backend_buffer_free(wbuf); ggml_free(wctx);
    ggml_backend_free(be);
    fprintf(stderr, "closed\n");
    return 0;
}
