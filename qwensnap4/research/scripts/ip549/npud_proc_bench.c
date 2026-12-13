// IP-549 step 11: what a product costs when it alternates between two coprocessor PROCESSES (each with its own DSP
// process and its own 3.5 GB of mapping room), against the same products in one process.
// usage: npud_proc_bench <socket A> <socket B> <K experts in each> <P pairs> <runs>
// Each coprocessor gets two stacks of K random Q8_0 matrices (up+gate 1024 x 2048, down 2048 x 512; K = 600 is 2 GB)
// and one plain 4096 x 2048 matrix. Three passes: products in A only; A and B in turns; then A only again.
// A turn is one plain product of 1,024 rows and one stack product of P pairs.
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

// one turn in a coprocessor: a plain product and the up+gate stack product. Adds wall times to w[0], w[1].
static int turn(struct cop * c, int P, double * w) {
    const size_t off_x = 1 << 20, off_y = off_x + (((size_t) P * n_embd * 4 + 4095) & ~(size_t) 4095);
    const size_t px = (size_t) 128 << 20, py = px + (size_t) n_tok * n_embd * 4;
    struct ip540_msg m; memset(&m, 0, sizeof(m));
    m.op = IP540_RUN; m.d = 1; m.a = (uint32_t) n_tok; m.b = (uint32_t) n_embd; m.c = 1; m.ids[0] = c->ids[2]; m.off[0] = px; m.off[1] = py;
    double a = now_ms();
    if (rpc(c->fd, &m)) return -1;
    w[0] += now_ms() - a;
    memset(&m, 0, sizeof(m));
    m.op = IP540_RUNID; m.d = 1; m.a = (uint32_t) P; m.b = (uint32_t) n_embd; m.c = (uint32_t) P; m.ids[0] = c->ids[0]; m.off[0] = off_x; m.off[1] = off_y; m.v = 0;
    a = now_ms();
    if (rpc(c->fd, &m)) return -1;
    w[1] += now_ms() - a;
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: npud_proc_bench <socket A> <socket B> <K> <P> <runs>\n"); return 2; }
    const int K = atoi(argv[3]), P = atoi(argv[4]), runs = atoi(argv[5]);
    struct cop c[2];
    srand(549);
    if (setup(&c[0], argv[1], K, P, 0) || setup(&c[1], argv[2], K, P, 1)) { fprintf(stderr, "setup failed\n"); return 4; }
    double w[3][2] = { { 0, 0 }, { 0, 0 }, { 0, 0 } }; int err = 0;
    for (int pass = 0; pass < 3 && !err; pass++) {
        double dummy[2] = { 0, 0 };
        for (int k = 0; k < 2; k++) if (turn(&c[0], P, dummy) || (pass == 1 && turn(&c[1], P, dummy))) err = 1;   // not counted
        for (int r = 0; r < 2 * runs && !err; r++) if (turn(&c[pass == 1 ? r % 2 : 0], P, w[pass])) err = 1;
    }
    struct ip540_msg m;
    for (int k = 0; k < 2; k++) { memset(&m, 0, sizeof(m)); m.op = IP540_BYE; rpc(c[k].fd, &m); close(c[k].fd); }
    const double n = 2.0 * runs;
    printf("{\"proc_bench\": {\"K\": %d, \"P\": %d, \"error\": %d, \"one_process_ms\": {\"plain\": %.2f, \"stack\": %.2f}, \"two_in_turns_ms\": {\"plain\": %.2f, \"stack\": %.2f}, "
           "\"one_process_again_ms\": {\"plain\": %.2f, \"stack\": %.2f}}}\n", K, P, err, w[0][0] / n, w[0][1] / n, w[1][0] / n, w[1][1] / n, w[2][0] / n, w[2][1] / n);
    return err;
}
