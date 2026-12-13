// IP-540: a synthetic client for npud, for the leak isolation test. It uploads random weights and runs a few products.
// usage: npud_test_client <socket> <n_weights> <type id> <rows> <cols> <runs>   (type id: 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K)
// The weight bytes are random: results are not checked, only that every call returns.
// Environment, to copy what a real engine session does:
//   TC_SMALL_RUNS=k  the first k runs use 64 tokens, the rest 512 (the compute buffer grows: unmap and map in mid session)
//   TC_SECOND=m      after half of the runs, m more weights go up in a second commit and the later runs use them
//   TC_GAP_MS=t      pause before the second half of the runs
#include "ip540_proto.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

static int fd;
static int rpc(struct ip540_msg * m) {
    if (send(fd, m, sizeof(*m), MSG_NOSIGNAL) != (ssize_t) sizeof(*m)) return -1;
    if (recv(fd, m, sizeof(*m), 0) != (ssize_t) sizeof(*m)) return -1;
    return m->status < 0 ? -1 : 0;
}

int main(int argc, char ** argv) {
    if (argc < 7) { fprintf(stderr, "usage\n"); return 2; }
    int nw = atoi(argv[2]), type = atoi(argv[3]), rows = atoi(argv[4]), cols = atoi(argv[5]), runs = atoi(argv[6]);
    // bytes per row: Q8_0 34 per 32 weights; Q4_K 144, Q5_K 176, Q6_K 210 per 256 weights
    size_t row = type == 8 ? (size_t) cols / 32 * 34 : (size_t) cols / 256 * (type == 12 ? 144 : type == 13 ? 176 : 210);
    size_t nb = row * (size_t) rows;
    size_t shm_size = (size_t) 768 << 20;
    struct sockaddr_un ad; memset(&ad, 0, sizeof(ad)); ad.sun_family = AF_UNIX; strncpy(ad.sun_path, argv[1], sizeof(ad.sun_path) - 1);
    fd = socket(AF_UNIX, SOCK_SEQPACKET, 0);
    if (fd < 0 || connect(fd, (struct sockaddr *) &ad, sizeof(ad)) != 0) { perror("connect"); return 3; }
    char name[64]; snprintf(name, sizeof(name), "/ip540-test-%d", (int) getpid());
    int sfd = shm_open(name, O_CREAT | O_RDWR | O_EXCL, 0600);
    if (sfd < 0 || ftruncate(sfd, (off_t) shm_size) != 0) { perror("shm"); return 3; }
    unsigned char * shm = mmap(NULL, shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    struct ip540_msg m; memset(&m, 0, sizeof(m));
    m.op = IP540_HELLO; m.u = shm_size; strncpy(m.name, name, sizeof(m.name) - 1);
    int rc = rpc(&m); close(sfd); shm_unlink(name);
    if (rc) { fprintf(stderr, "hello failed\n"); return 4; }
    srand(540);
    int sent = 0;
    for (int i = 0; i < nw; i++) {
        // small values: Q8_0 blocks get a small f16 scale, K-quant blocks whatever the bytes give
        for (size_t k = 0; k < nb; k++) shm[k] = (unsigned char) (rand() & 0x3f);
        memset(&m, 0, sizeof(m)); m.op = IP540_WEIGHT; m.a = (uint32_t) type; m.b = (uint32_t) rows; m.c = (uint32_t) cols; m.u = nb;
        snprintf(m.name, sizeof(m.name), "test.%d.weight", i);
        if (rpc(&m) == 0) sent++;
    }
    memset(&m, 0, sizeof(m)); m.op = IP540_COMMIT;
    rc = rpc(&m);
    int on_npu = rc ? -1 : (int) m.a; double mb = rc ? 0 : (double) m.u / 1048576.0;
    int ok_runs = 0;
    int small_runs = getenv("TC_SMALL_RUNS") ? atoi(getenv("TC_SMALL_RUNS")) : 0;
    int second = getenv("TC_SECOND") ? atoi(getenv("TC_SECOND")) : 0;
    int gap_ms = getenv("TC_GAP_MS") ? atoi(getenv("TC_GAP_MS")) : 0;
    int n_ids = nw, second_ok = -1;
    size_t xb = (size_t) cols * 512 * 4, yb = (size_t) rows * 512 * 4;
    for (size_t k = 0; k < xb / 4; k++) ((float *) shm)[k] = 0.01f;
    for (int r = 0; r < runs && on_npu > 0; r++) {
        if (r == runs / 2) {
            if (gap_ms > 0) usleep((useconds_t) gap_ms * 1000);
            if (second > 0) {
                for (int i = 0; i < second; i++) {
                    for (size_t k = 0; k < nb; k++) shm[k] = (unsigned char) (rand() & 0x3f);
                    memset(&m, 0, sizeof(m)); m.op = IP540_WEIGHT; m.a = (uint32_t) type; m.b = (uint32_t) rows; m.c = (uint32_t) cols; m.u = nb;
                    snprintf(m.name, sizeof(m.name), "test2.%d.weight", i);
                    if (rpc(&m) == 0) n_ids++;
                }
                memset(&m, 0, sizeof(m)); m.op = IP540_COMMIT;
                second_ok = rpc(&m) ? -1 : (int) m.a;
                for (size_t k = 0; k < xb / 4; k++) ((float *) shm)[k] = 0.01f;
            }
        }
        const int n = r < small_runs ? 64 : 512;
        memset(&m, 0, sizeof(m)); m.op = IP540_RUN; m.a = (uint32_t) n; m.b = (uint32_t) cols; m.c = 1; m.ids[0] = r >= runs / 2 ? (n_ids - 1 - r % n_ids) : r % nw; m.off[0] = 0; m.off[1] = (xb + 4095) & ~(size_t) 4095;
        if (m.off[1] + yb > shm_size) break;
        if (rpc(&m) == 0) ok_runs++;
    }
    memset(&m, 0, sizeof(m)); m.op = IP540_BYE; rpc(&m);
    close(fd);
    printf("{\"client\": {\"weights_sent\": %d, \"on_npu\": %d, \"npu_mb\": %.0f, \"runs_ok\": %d, \"runs\": %d, \"small_runs\": %d, \"on_npu_after_second_commit\": %d}}\n", sent, on_npu, mb, ok_runs, runs, small_runs, second_ok);
    return 0;
}
