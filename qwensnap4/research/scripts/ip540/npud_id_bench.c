// IP-540 step 5 sizing: what one block of hot-expert work costs on the NPU through npud.
// usage: npud_id_bench <socket> <K experts> <P pairs> <runs> [random]
// It uploads two stacks of K random Q8_0 matrices with the shapes of the model's routed experts (up+gate 1024 x 2048,
// down 2048 x 512), then per run does both products for P (token, expert) pairs, as one layer of one prompt block does.
// With "random" the pairs are in random expert order; else they are grouped by expert.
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

static int fd;
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static int rpc(struct ip540_msg * m) {
    if (send(fd, m, sizeof(*m), MSG_NOSIGNAL) != (ssize_t) sizeof(*m)) return -1;
    if (recv(fd, m, sizeof(*m), 0) != (ssize_t) sizeof(*m)) return -1;
    return m->status < 0 ? m->status : 0;
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage\n"); return 2; }
    int K = atoi(argv[2]), P = atoi(argv[3]), runs = atoi(argv[4]), rnd = argc > 5;
    const int n_embd = 2048, n_ff = 512;
    size_t shm_size = (size_t) 768 << 20;
    struct sockaddr_un ad; memset(&ad, 0, sizeof(ad)); ad.sun_family = AF_UNIX; strncpy(ad.sun_path, argv[1], sizeof(ad.sun_path) - 1);
    fd = socket(AF_UNIX, SOCK_SEQPACKET, 0);
    if (fd < 0 || connect(fd, (struct sockaddr *) &ad, sizeof(ad)) != 0) { perror("connect"); return 3; }
    char name[64]; snprintf(name, sizeof(name), "/ip540-idb-%d", (int) getpid());
    int sfd = shm_open(name, O_CREAT | O_RDWR | O_EXCL, 0600);
    if (sfd < 0 || ftruncate(sfd, (off_t) shm_size) != 0) { perror("shm"); return 3; }
    unsigned char * shm = mmap(NULL, shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    struct ip540_msg m; memset(&m, 0, sizeof(m));
    m.op = IP540_HELLO; m.u = shm_size; strncpy(m.name, name, sizeof(m.name) - 1);
    int rc = rpc(&m); close(sfd); shm_unlink(name);
    if (rc) { fprintf(stderr, "hello failed\n"); return 4; }
    srand(540);
    // Q8_0: 34 bytes per 32 weights
    int ids[2];
    const int rows[2] = { 2 * n_ff, n_embd }, cols[2] = { n_embd, n_ff };
    for (int w = 0; w < 2; w++) {
        size_t nb = (size_t) cols[w] / 32 * 34 * rows[w] * K;
        for (size_t k = 0; k < nb; k++) shm[k] = (unsigned char) (rand() & 0x3f);
        memset(&m, 0, sizeof(m)); m.op = IP540_WEIGHT; m.a = 8; m.b = (uint32_t) rows[w]; m.c = (uint32_t) cols[w]; m.d = (uint32_t) K; m.u = nb;
        snprintf(m.name, sizeof(m.name), "bench.%s.weight", w ? "down" : "upgate");
        rc = rpc(&m); ids[w] = m.status;
        if (rc) { fprintf(stderr, "weight %d failed %d\n", w, rc); return 4; }
    }
    memset(&m, 0, sizeof(m)); m.op = IP540_COMMIT;
    rc = rpc(&m);
    int on_npu = rc ? -1 : (int) m.a; double mb = rc ? 0 : (double) m.u / 1048576.0;
    // layout: indices, input (P x 2048), output (P x 2048); sized for the larger of the two products
    size_t off_ix = 0, off_x = 1 << 20, off_y = off_x + (((size_t) P * n_embd * 4 + 4095) & ~(size_t) 4095);
    int32_t * ix = (int32_t *) (shm + off_ix);
    for (int p = 0; p < P; p++) ix[p] = rnd ? rand() % K : (int) ((long) p * K / P);
    for (size_t k = 0; k < (size_t) P * n_embd; k++) ((float *) (shm + off_x))[k] = 0.01f;
    double t[2][4] = {{0}}, wall[2] = {0}; int ok = 0, err = 0;
    for (int r = 0; r < runs && on_npu == 2; r++) {
        for (int w = 0; w < 2; w++) {
            memset(&m, 0, sizeof(m)); m.op = IP540_RUNID; m.a = (uint32_t) P; m.b = (uint32_t) cols[w]; m.ids[0] = ids[w]; m.off[0] = off_x; m.off[1] = off_y; m.v = off_ix;
            double a = now_ms();
            rc = rpc(&m);
            if (rc) { err = rc; break; }
            if (r > 0) { wall[w] += now_ms() - a; for (int k = 0; k < 4; k++) t[w][k] += m.t[k]; }
        }
        if (err) break;
        ok++;
    }
    memset(&m, 0, sizeof(m)); m.op = IP540_BYE; rpc(&m);
    close(fd);
    int n = ok > 1 ? ok - 1 : 1; // the first run is not counted (buffers are created in it)
    printf("{\"id_bench\": {\"K\": %d, \"P\": %d, \"random\": %d, \"on_npu\": %d, \"npu_mb\": %.0f, \"runs_ok\": %d, \"error\": %d, "
           "\"upgate_ms\": {\"set\": %.2f, \"compute\": %.2f, \"get\": %.2f, \"wall\": %.2f}, \"down_ms\": {\"set\": %.2f, \"compute\": %.2f, \"get\": %.2f, \"wall\": %.2f}}}\n",
           K, P, rnd, on_npu, mb, ok, err, t[0][0] / n, t[0][1] / n, t[0][2] / n, wall[0] / n, t[1][0] / n, t[1][1] / n, t[1][2] / n, wall[1] / n);
    return 0;
}
