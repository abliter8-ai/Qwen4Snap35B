// IP-549 step 13: the host time of one NPU product against the idle time since the product before it.
// usage: npud_gap_bench <socket> [runs for each delay, default 15] [products before the wait, default 1] [socket of a second, idle coprocessor]
// One coprocessor with one plain 4096 x 2048 Q8_0 matrix. For each delay d (0 to 40 ms): a burst of products, a busy
// wait of d, then the timed product of 1,024 rows. Prints the median and the largest host time for each delay.
// A prompt block sends 3 products in 9 ms, computes on the CPU, then sends the next: use a burst of 3.
#include "ip540_proto.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static int rpc(int fd, struct ip540_msg * m) {
    if (send(fd, m, sizeof(*m), MSG_NOSIGNAL) != (ssize_t) sizeof(*m)) return -1;
    if (recv(fd, m, sizeof(*m), 0) != (ssize_t) sizeof(*m)) return -1;
    return m->status < 0 ? m->status : 0;
}
struct cop { int fd; unsigned char * shm, * io; size_t io_size; int ids[3]; };
static const int n_embd = 2048, n_ff = 512, n_tok = 1024;
static const size_t shm_size = (size_t) 768 << 20;

static int setup(struct cop * c, const char * path, int K, int P, int tag) {
    struct sockaddr_un ad; memset(&ad, 0, sizeof(ad)); ad.sun_family = AF_UNIX; strncpy(ad.sun_path, path, sizeof(ad.sun_path) - 1);
    c->fd = socket(AF_UNIX, SOCK_SEQPACKET, 0);
    if (c->fd < 0 || connect(c->fd, (struct sockaddr *) &ad, sizeof(ad)) != 0) { perror("connect"); return -1; }
    char name[64]; snprintf(name, sizeof(name), "/ip549-pb-%d-%d", (int) getpid(), tag);
    int sfd = shm_open(name, O_CREAT | O_RDWR | O_EXCL, 0600);
    if (sfd < 0 || ftruncate(sfd, (off_t) shm_size) != 0) { perror("shm"); return -1; }
    c->shm = mmap(NULL, shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    struct ip540_msg m; memset(&m, 0, sizeof(m));
    m.op = IP540_HELLO; m.u = shm_size; strncpy(m.name, name, sizeof(m.name) - 1);
    int rc = rpc(c->fd, &m); close(sfd); shm_unlink(name);
    if (rc) return -1;
    const int rows[3] = { 2 * n_ff, n_embd, 4096 }, cols[3] = { n_embd, n_ff, n_embd };
    for (int w = 0; w < 3; w++) {
        // a stack goes up in parts of at most 200 experts (the shm region holds 768 MB); the bench uses the first part
        const int depth = w < 2 ? (K > 200 ? 200 : K) : 1;
        for (int part = 0; part < (w < 2 ? (K + 199) / 200 : 1); part++) {
            size_t nb = (size_t) cols[w] / 32 * 34 * rows[w] * depth;
            for (size_t k = 0; k < nb; k += 7) c->shm[k] = (unsigned char) (rand() & 0x3f);
            memset(&m, 0, sizeof(m)); m.op = IP540_WEIGHT; m.a = 8; m.b = (uint32_t) rows[w]; m.c = (uint32_t) cols[w]; m.d = (uint32_t) (w < 2 ? depth : 0); m.u = nb;
            snprintf(m.name, sizeof(m.name), "bench.%d.%s.%d.weight", tag, w == 0 ? "upgate" : w == 1 ? "down" : "plain", part);
            rc = rpc(c->fd, &m);
            if (rc) { fprintf(stderr, "weight failed %d\n", rc); return -1; }
            if (part == 0) c->ids[w] = m.status;
        }
    }
    memset(&m, 0, sizeof(m)); m.op = IP540_COMMIT;
    if (rpc(c->fd, &m)) { fprintf(stderr, "commit failed\n"); return -1; }
    fprintf(stderr, "coprocessor %d: %u weights, %.0f MB\n", tag, m.a, (double) m.u / 1048576.0);
    memset(&m, 0, sizeof(m)); m.op = IP540_IOBUF; m.a = 240;
    if (send(c->fd, &m, sizeof(m), MSG_NOSIGNAL) != (ssize_t) sizeof(m)) return -1;
    struct iovec iov = { &m, sizeof(m) };
    char cbuf[CMSG_SPACE(sizeof(int))];
    struct msghdr mh; memset(&mh, 0, sizeof(mh));
    mh.msg_iov = &iov; mh.msg_iovlen = 1; mh.msg_control = cbuf; mh.msg_controllen = sizeof(cbuf);
    if (recvmsg(c->fd, &mh, 0) != (ssize_t) sizeof(m) || m.status != 0) return -1;
    int f = -1;
    for (struct cmsghdr * cm = CMSG_FIRSTHDR(&mh); cm; cm = CMSG_NXTHDR(&mh, cm)) if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) memcpy(&f, CMSG_DATA(cm), sizeof(int));
    if (f < 0) return -1;
    c->io = mmap(NULL, (size_t) m.u, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0); close(f);
    c->io_size = (size_t) m.u;
    if (c->io == MAP_FAILED) return -1;
    const size_t off_x = 1 << 20, px = (size_t) 128 << 20;
    int32_t * ix = (int32_t *) c->io;
    const int Kp = K > 200 ? 200 : K;
    for (int p = 0; p < P; p++) ix[p] = (int) ((long) p * Kp / P);
    for (size_t k = 0; k < (size_t) P * n_embd; k++) ((float *) (c->io + off_x))[k] = 0.01f;
    for (size_t k = 0; k < (size_t) n_tok * n_embd; k++) ((float *) (c->io + px))[k] = 0.01f;
    return 0;
}

static double one(struct cop * c) {
    const size_t px = (size_t) 128 << 20, py = px + (size_t) n_tok * n_embd * 4;
    struct ip540_msg m; memset(&m, 0, sizeof(m));
    m.op = IP540_RUN; m.d = 1; m.a = (uint32_t) n_tok; m.b = (uint32_t) n_embd; m.c = 1; m.ids[0] = c->ids[2]; m.off[0] = px; m.off[1] = py;
    double a = now_ms();
    if (rpc(c->fd, &m)) return -1;
    return now_ms() - a;
}
// GAP_SPIN=<n>: n threads that compute all the time, as the engine's threads do between and during NPU products
#include <pthread.h>
static volatile int g_spin_stop = 0;
static void * spin(void * arg) { (void) arg; volatile double x = 1.0; while (!g_spin_stop) { for (int i = 0; i < 1000; i++) x = x * 1.0000001 + 1e-9; } return NULL; }
static int cmp(const void * a, const void * b) { double x = *(const double *) a, y = *(const double *) b; return x < y ? -1 : x > y; }

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: npud_gap_bench <socket> [runs]\n"); return 2; }
    const int runs = argc > 2 ? atoi(argv[2]) : 15;
    const int burst = argc > 3 ? atoi(argv[3]) : 1;
    struct cop c;
    srand(549);
    if (setup(&c, argv[1], 2, 64, 0)) { fprintf(stderr, "setup failed\n"); return 4; }
    struct cop c2;
    if (argc > 4) { if (setup(&c2, argv[4], 2, 64, 1)) { fprintf(stderr, "setup of the second coprocessor failed\n"); return 4; } one(&c2); }
    for (int k = 0; k < 20; k++) one(&c);
    const int n_spin = getenv("GAP_SPIN") ? atoi(getenv("GAP_SPIN")) : 0;
    pthread_t th[16];
    for (int k = 0; k < n_spin && k < 16; k++) pthread_create(&th[k], NULL, spin, NULL);
    static const double delays[] = { 0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 25, 30, 35, 40 };
    double v[64];
    for (size_t i = 0; i < sizeof(delays) / sizeof(delays[0]); i++) {
        for (int r = 0; r < runs && r < 64; r++) {
            for (int b = 0; b < burst; b++) one(&c);
            const double until = now_ms() + delays[i];
            while (now_ms() < until) { }
            v[r] = one(&c);
        }
        qsort(v, (size_t) runs, sizeof(double), cmp);
        printf("idle %5.1f ms before the product: host time median %6.2f ms, smallest %6.2f, largest %6.2f\n", delays[i], v[runs / 2], v[0], v[runs - 1]);
        fflush(stdout);
    }
    g_spin_stop = 1;
    for (int k = 0; k < n_spin && k < 16; k++) pthread_join(th[k], NULL);
    struct ip540_msg m; memset(&m, 0, sizeof(m)); m.op = IP540_BYE; rpc(c.fd, &m); close(c.fd);
    if (argc > 4) { memset(&m, 0, sizeof(m)); m.op = IP540_BYE; rpc(c2.fd, &m); close(c2.fd); }
    return 0;
}
