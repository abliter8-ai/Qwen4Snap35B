// IP-549: CPU memory read bandwidth in a fixed time window (the window is shared with vkbw.c).
// usage: bw2 <threads> <t_start> <t_end> [MiB per thread, default 512]     (times: unix seconds)
// BW_THP=1 asks for transparent huge pages (the lane's weights are on huge pages).
#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <sys/mman.h>
static double T0, T1; static size_t SZ; static volatile uint64_t sink;
static double now(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
typedef struct { uint64_t *a; uint64_t bytes; double t; } arg_t;
static void *w(void *p) {
    arg_t *x = p; uint64_t s = 0; const size_t blk = (8u << 20) / 8, n = SZ / 8; size_t o = 0;
    while (now() < T0) { struct timespec ts = { 0, 200000 }; nanosleep(&ts, 0); }
    double a = now(), b = a;
    while (b < T1) { for (size_t i = 0; i < blk; i++) s += x->a[o + i]; o += blk; if (o + blk > n) o = 0; x->bytes += blk * 8; b = now(); }
    x->t = b - a; sink += s; return 0;
}
int main(int c, char **v) {
    if (c < 4) return 2;
    int nt = atoi(v[1]); T0 = atof(v[2]); T1 = atof(v[3]); SZ = (size_t)(c > 4 ? atol(v[4]) : 512) << 20;
    pthread_t th[64]; arg_t a[64];
    for (int i = 0; i < nt; i++) { a[i].a = aligned_alloc(2u << 20, SZ); if (getenv("BW_THP")) madvise(a[i].a, SZ, MADV_HUGEPAGE); memset(a[i].a, 1, SZ); a[i].bytes = 0; a[i].t = 0; }
    for (int i = 0; i < nt; i++) pthread_create(&th[i], 0, w, &a[i]);
    double g = 0; for (int i = 0; i < nt; i++) { pthread_join(th[i], 0); g += a[i].bytes / 1e9 / a[i].t; }
    printf("cpu threads=%d  %.1f GB/s\n", nt, g); return 0;
}
