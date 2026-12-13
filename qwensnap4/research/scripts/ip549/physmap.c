// IP-549: memory read rate against PHYSICAL address on a Snap. Run as root (it reads /proc/self/pagemap).
// It allocates <GiB> of huge-page memory, finds the physical address of each 2 MiB part, sorts the parts by physical
// address, and measures the read rate of 8 threads for:
//   windows   each run of <window MiB> of parts that are neighbours in physical memory
//   pairs     half of one window and half of another one
//   spread    the same amount of memory, taken evenly from the whole physical range that was allocated
// usage: physmap <GiB> [window MiB, default 1024] [seconds per test, default 1] [threads, default 8]
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#define HP (2UL << 20)
typedef struct { uint64_t phys; uint64_t *va; } part_t;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int cmp(const void *a, const void *b) { uint64_t x = ((const part_t *)a)->phys, y = ((const part_t *)b)->phys; return x < y ? -1 : x > y; }
typedef struct { part_t **list; size_t n; double t_end; uint64_t bytes; double dt; } job_t;
static volatile uint64_t sink;
static void *work(void *p) {
    job_t *j = p; uint64_t s = 0; double a = now(), b = a; size_t k = 0;
    if (!j->n) return 0;
    while (b < j->t_end) { uint64_t *q = j->list[k]->va; for (size_t i = 0; i < HP / 8; i++) s += q[i]; j->bytes += HP; if (++k == j->n) k = 0; if ((k & 3) == 0) b = now(); }
    j->dt = now() - a; sink += s; return 0;
}
static double run(part_t **sel, size_t n, int nt, double secs) {   // the parts are dealt to the threads in turn
    pthread_t th[64]; job_t jobs[64]; part_t **lists[64]; double g = 0, te = now() + secs;
    for (int t = 0; t < nt; t++) { lists[t] = malloc(sizeof(part_t *) * (n / nt + 1)); jobs[t] = (job_t){ lists[t], 0, te, 0, 0 }; }
    for (size_t i = 0; i < n; i++) { job_t *j = &jobs[i % nt]; j->list[j->n++] = sel[i]; }
    for (int t = 0; t < nt; t++) pthread_create(&th[t], 0, work, &jobs[t]);
    for (int t = 0; t < nt; t++) { pthread_join(th[t], 0); if (jobs[t].dt > 0) g += jobs[t].bytes / 1e9 / jobs[t].dt; free(lists[t]); }
    return g;
}
int main(int c, char **v) {
    if (c < 2) return 2;
    size_t gib = atol(v[1]), win = (c > 2 ? atol(v[2]) : 1024) * (1UL << 20) / HP; double secs = c > 3 ? atof(v[3]) : 1; int nt = c > 4 ? atoi(v[4]) : 8;
    size_t sz = gib << 30, n = sz / HP;
    char *base = mmap(0, sz + HP, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (base == MAP_FAILED) { perror("mmap"); return 1; }
    char *al = (char *)(((uintptr_t)base + HP - 1) & ~(HP - 1)); madvise(al, sz, MADV_HUGEPAGE); memset(al, 1, sz);
    int fd = open("/proc/self/pagemap", O_RDONLY); if (fd < 0) { perror("pagemap"); return 1; }
    part_t *parts = malloc(sizeof(part_t) * n); size_t huge = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t e0, e1; uintptr_t va = (uintptr_t)al + i * HP;
        pread(fd, &e0, 8, (va / 4096) * 8); pread(fd, &e1, 8, ((va + HP - 4096) / 4096) * 8);
        uint64_t p0 = e0 & ((1ULL << 55) - 1), p1 = e1 & ((1ULL << 55) - 1);
        parts[i].phys = p0 * 4096; parts[i].va = (uint64_t *)va; if (p1 - p0 == HP / 4096 - 1 && (p0 & 511) == 0) huge++;
    }
    qsort(parts, n, sizeof(part_t), cmp);
    printf("allocated %zu GiB in %zu parts of 2 MiB; %zu are one physical huge page; physical range %.2f to %.2f GiB\n", gib, n, huge, parts[0].phys / 1073741824.0, (parts[n - 1].phys + HP) / 1073741824.0);
    part_t **sel = malloc(sizeof(part_t *) * n);
    for (size_t i = 0; i < n; i++) sel[i] = &parts[i];
    printf("all parts, %d threads: %.1f GB/s\n", nt, run(sel, n, nt, secs * 2));
    printf("%-28s %10s %8s\n", "physical window (GiB)", "span GiB", "GB/s");
    for (size_t w = 0; w + win <= n; w += win) {
        for (size_t i = 0; i < win; i++) sel[i] = &parts[w + i];
        double lo = parts[w].phys / 1073741824.0, hi = (parts[w + win - 1].phys + HP) / 1073741824.0;
        printf("%8.2f to %-8.2f           %10.2f %8.1f\n", lo, hi, hi - lo, run(sel, win, nt, secs)); fflush(stdout);
    }
    // pairs: half of one fixed window (the second one) and half of each other window, dealt in turn. A lower rate for
    // some partners shows that the two halves are in parts of the memory that do not share well (for example two ranks).
    printf("%-28s %8s\n", "pair: window 2 + window at", "GB/s");
    for (size_t w = 0; w + win <= n; w += win) {
        for (size_t i = 0; i < win / 2; i++) { sel[2 * i] = &parts[win + i * 2]; sel[2 * i + 1] = &parts[w + i * 2]; }
        printf("%8.2f GiB                 %8.1f\n", parts[w].phys / 1073741824.0, run(sel, win, nt, secs)); fflush(stdout);
    }
    size_t step = n / win; if (step < 1) step = 1;
    for (int rep = 0; rep < 3; rep++) { for (size_t i = 0; i < win; i++) sel[i] = &parts[(i * step + rep) % n]; printf("spread over the whole range, same size: %.1f GB/s\n", run(sel, win, nt, secs)); }
    return 0;
}
