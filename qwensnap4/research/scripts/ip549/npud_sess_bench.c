// IP-549 step 8c: what a hot-expert product costs in an extra NPU session of the coprocessor, alone and when it alternates
// with products of whole blocks in session 0 (as one layer of a prompt block does).
// usage: npud_sess_bench <socket> <K experts> <P pairs> <runs> [alt]
// Start npud with NPUD_HOT_DEVICES (and GGML_HEXAGON_DEVICES) for an extra session; without them the stacks are in session 0.
// It uploads two stacks of K random Q8_0 matrices (up+gate 1024 x 2048, down 2048 x 512) and one plain 4096 x 2048 matrix,
// then per run does both stack products for P pairs. With "alt" each stack product follows one plain product of 1,024 rows.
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
static unsigned char * iobuf(int sess, size_t * size) {
    struct ip540_msg m; memset(&m, 0, sizeof(m));
    m.op = IP540_IOBUF; m.a = 240; m.b = (uint32_t) sess;
    if (send(fd, &m, sizeof(m), MSG_NOSIGNAL) != (ssize_t) sizeof(m)) return NULL;
    struct iovec iov = { &m, sizeof(m) };
    char cbuf[CMSG_SPACE(sizeof(int))];
    struct msghdr mh; memset(&mh, 0, sizeof(mh));
    mh.msg_iov = &iov; mh.msg_iovlen = 1; mh.msg_control = cbuf; mh.msg_controllen = sizeof(cbuf);
    if (recvmsg(fd, &mh, 0) != (ssize_t) sizeof(m) || m.status != 0) return NULL;
    int f = -1;
    for (struct cmsghdr * cm = CMSG_FIRSTHDR(&mh); cm; cm = CMSG_NXTHDR(&mh, cm)) if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) memcpy(&f, CMSG_DATA(cm), sizeof(int));
    if (f < 0) return NULL;
    void * p = mmap(NULL, (size_t) m.u, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
    close(f);
    *size = (size_t) m.u;
    return p == MAP_FAILED ? NULL : p;
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: npud_sess_bench <socket> <K> <P> <runs> [alt]\n"); return 2; }
    int K = atoi(argv[2]), P = atoi(argv[3]), runs = atoi(argv[4]), alt = argc > 5;
    const int n_embd = 2048, n_ff = 512, n_tok = 1024;
    size_t shm_size = (size_t) 768 << 20;
    struct sockaddr_un ad; memset(&ad, 0, sizeof(ad)); ad.sun_family = AF_UNIX; strncpy(ad.sun_path, argv[1], sizeof(ad.sun_path) - 1);
    fd = socket(AF_UNIX, SOCK_SEQPACKET, 0);
    if (fd < 0 || connect(fd, (struct sockaddr *) &ad, sizeof(ad)) != 0) { perror("connect"); return 3; }
    char name[64]; snprintf(name, sizeof(name), "/ip549-sb-%d", (int) getpid());
    int sfd = shm_open(name, O_CREAT | O_RDWR | O_EXCL, 0600);
    if (sfd < 0 || ftruncate(sfd, (off_t) shm_size) != 0) { perror("shm"); return 3; }
    unsigned char * shm = mmap(NULL, shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
    struct ip540_msg m; memset(&m, 0, sizeof(m));
    m.op = IP540_HELLO; m.u = shm_size; strncpy(m.name, name, sizeof(m.name) - 1);
    int rc = rpc(&m); close(sfd); shm_unlink(name);
    if (rc) { fprintf(stderr, "hello failed\n"); return 4; }
    srand(549);
    int ids[3];
    const int rows[3] = { 2 * n_ff, n_embd, 4096 }, cols[3] = { n_embd, n_ff, n_embd };
    for (int w = 0; w < 3; w++) {
        const int depth = w < 2 ? K : 1;
        size_t nb = (size_t) cols[w] / 32 * 34 * rows[w] * depth; // Q8_0: 34 bytes per 32 weights
        for (size_t k = 0; k < nb; k++) shm[k] = (unsigned char) (rand() & 0x3f);
        memset(&m, 0, sizeof(m)); m.op = IP540_WEIGHT; m.a = 8; m.b = (uint32_t) rows[w]; m.c = (uint32_t) cols[w]; m.d = (uint32_t) (w < 2 ? K : 0); m.u = nb;
        snprintf(m.name, sizeof(m.name), "bench.%s.weight", w == 0 ? "upgate" : w == 1 ? "down" : "plain");
        rc = rpc(&m); ids[w] = m.status;
        if (rc) { fprintf(stderr, "weight %d failed %d\n", w, rc); return 4; }
    }
    memset(&m, 0, sizeof(m)); m.op = IP540_COMMIT;
    rc = rpc(&m);
    if (rc) { fprintf(stderr, "commit failed\n"); return 4; }
    const int32_t * ok = (const int32_t *) shm;
    const int sess = ok[ids[0]] - 1, sess_plain = ok[ids[2]] - 1;
    if (sess < 0 || ok[ids[1]] - 1 != sess || sess_plain != 0) { fprintf(stderr, "weights not on the NPU as expected: %d %d %d\n", ok[ids[0]], ok[ids[1]], ok[ids[2]]); return 4; }
    size_t io_size[2] = { 0, 0 };
    unsigned char * io0 = iobuf(0, &io_size[0]);
    unsigned char * ios = sess == 0 ? io0 : iobuf(sess, &io_size[1]);
    if (!io0 || !ios) { fprintf(stderr, "no data buffer\n"); return 4; }
    size_t off_ix = 0, off_x = 1 << 20, off_y = off_x + (((size_t) P * n_embd * 4 + 4095) & ~(size_t) 4095);
    int32_t * ix = (int32_t *) (ios + off_ix);
    for (int p = 0; p < P; p++) ix[p] = (int) ((long) p * K / P);
    for (size_t k = 0; k < (size_t) P * n_embd; k++) ((float *) (ios + off_x))[k] = 0.01f;
    // the plain product uses the upper part of session 0's buffer so that the two do not overlap when the stacks are in session 0
    const size_t px = (size_t) 128 << 20, py = px + (size_t) n_tok * n_embd * 4;
    for (size_t k = 0; k < (size_t) n_tok * n_embd; k++) ((float *) (io0 + px))[k] = 0.01f;
    double t[2] = { 0, 0 }, wall[2] = { 0, 0 }, tp = 0, wp = 0; int done = 0, err = 0;
    for (int r = 0; r < runs; r++) {
        for (int w = 0; w < 2; w++) {
            if (alt) {
                memset(&m, 0, sizeof(m)); m.op = IP540_RUN; m.d = 1; m.a = (uint32_t) n_tok; m.b = (uint32_t) n_embd; m.c = 1; m.ids[0] = ids[2]; m.off[0] = px; m.off[1] = py;
                double a = now_ms(); rc = rpc(&m);
                if (rc) { err = rc; break; }
                if (r > 0) { wp += now_ms() - a; tp += m.t[3]; }
            }
            memset(&m, 0, sizeof(m)); m.op = IP540_RUNID; m.d = 1; m.a = (uint32_t) P; m.b = (uint32_t) cols[w]; m.c = (uint32_t) P; m.ids[0] = ids[w]; m.off[0] = off_x; m.off[1] = off_y; m.v = off_ix;
            double a = now_ms(); rc = rpc(&m);
            if (rc) { err = rc; break; }
            if (r > 0) { wall[w] += now_ms() - a; t[w] += m.t[3]; }
        }
        if (err) break;
        done++;
    }
    memset(&m, 0, sizeof(m)); m.op = IP540_BYE; rpc(&m);
    close(fd);
    int n = done > 1 ? done - 1 : 1; // the first run is not counted
    printf("{\"sess_bench\": {\"K\": %d, \"P\": %d, \"alt\": %d, \"stack_session\": %d, \"runs_ok\": %d, \"error\": %d, \"upgate_ms\": {\"npu\": %.2f, \"wall\": %.2f}, "
           "\"down_ms\": {\"npu\": %.2f, \"wall\": %.2f}, \"plain_ms\": {\"npu\": %.2f, \"wall\": %.2f}}}\n",
           K, P, alt, sess, done, err, t[0] / n, wall[0] / n, t[1] / n, wall[1] / n, alt ? tp / (2 * n) : 0, alt ? wp / (2 * n) : 0);
    return 0;
}
