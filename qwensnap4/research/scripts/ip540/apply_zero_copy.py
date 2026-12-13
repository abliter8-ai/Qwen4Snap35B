#!/usr/bin/env python3
"""IP-540: the ik client writes inputs and reads outputs in a data buffer on the NPU (shared with npud through a
dma-buf fd), in place of the shared-memory region. One copy less in each direction per dispatch.
For ik_llama.cpp c1ff7dc1 with apply_npu_client.py, apply_expert_stats.py and apply_hot_experts.py applied.
usage: apply_zero_copy.py <ik source root>     Env: IP540_NPU_IO_MB=240 (0 turns it off)."""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "ggml/src/ggml.c"
s = p.read_text()
assert "ip540_io_setup" not in s and "ip540_hot_begin" in s


def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:70], s.count(a))
    s = s.replace(a, b)


rep("    IP540_BYE    = 5,\n", "    IP540_BYE    = 5,\n    IP540_IOBUF  = 7, // see scripts/ip540/ip540_proto.h\n")
rep("static size_t   g_npu_shm_size = 0;\n", '''static size_t   g_npu_shm_size = 0;
static uint8_t * g_npu_io = NULL;      // data buffer on the NPU, mapped here too (NULL: data goes through the shm region)
static size_t   g_npu_io_size = 0;
#define IP540_DATA      (g_npu_io ? g_npu_io : g_npu_shm)
#define IP540_DATA_SIZE (g_npu_io ? g_npu_io_size : g_npu_shm_size)
''')
rep("static void ip540_off(const char * why) {\n", r'''// Asks the coprocessor for a data buffer on the NPU and maps it. Without it the shm region carries the data.
static void ip540_io_setup(void) {
    const char * e = getenv("IP540_NPU_IO_MB");
    const long mb = e ? atol(e) : 240;
    if (mb <= 0) return;
    struct ip540_msg m;
    memset(&m, 0, sizeof(m));
    m.op = IP540_IOBUF;
    m.a = (uint32_t) mb;
    ssize_t r;
    do { r = send(g_npu_fd, &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);
    if (r != (ssize_t) sizeof(m)) return;
    struct iovec iov = { &m, sizeof(m) };
    char cbuf[CMSG_SPACE(sizeof(int))];
    struct msghdr mh;
    memset(&mh, 0, sizeof(mh));
    mh.msg_iov = &iov; mh.msg_iovlen = 1; mh.msg_control = cbuf; mh.msg_controllen = sizeof(cbuf);
    do { r = recvmsg(g_npu_fd, &mh, 0); } while (r < 0 && errno == EINTR);
    if (r != (ssize_t) sizeof(m) || m.status != 0) { fprintf(stderr, "ip540: no data buffer on the NPU; the shm region carries the data\n"); return; }
    int fd = -1;
    for (struct cmsghdr * cm = CMSG_FIRSTHDR(&mh); cm; cm = CMSG_NXTHDR(&mh, cm)) {
        if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) memcpy(&fd, CMSG_DATA(cm), sizeof(int));
    }
    if (fd < 0) return;
    void * io = mmap(NULL, (size_t) m.u, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (io == MAP_FAILED) { fprintf(stderr, "ip540: cannot map the NPU data buffer (%s)\n", strerror(errno)); return; }
    g_npu_io = (uint8_t *) io;
    g_npu_io_size = (size_t) m.u;
    fprintf(stderr, "ip540: data buffer on the NPU mapped, %.0f MB\n", (double) g_npu_io_size / 1048576.0);
}

static void ip540_off(const char * why) {
''')
rep("                        g_npu_state = 1;\n                        atexit(ip540_report);\n", "                        g_npu_state = 1;\n                        atexit(ip540_report);\n                        ip540_io_setup();\n")
# dense plan and dispatch
rep("g->off[1 + g->n] + yb > g_npu_shm_size) {", "g->off[1 + g->n] + yb > IP540_DATA_SIZE) {")
rep("            if (xb + yb > g_npu_shm_size) continue;\n", "            if (xb + yb > IP540_DATA_SIZE) continue;\n")
rep("            memcpy(g_npu_shm + g->off[0], node->src[1]->data,", "            memcpy(IP540_DATA + g->off[0], node->src[1]->data,")
rep("            m.op = IP540_RUN;\n", "            m.op = IP540_RUN;\n            m.d = g_npu_io ? 1 : 0;\n")
rep("    memcpy(node->data, g_npu_shm + g->off[1 + slot],", "    memcpy(node->data, IP540_DATA + g->off[1 + slot],")
# hot experts
rep("    if (off_y + (size_t) P * rows * 4 > g_npu_shm_size) return;\n", "    if (off_y + (size_t) P * rows * 4 > IP540_DATA_SIZE) return;\n")
rep("    int32_t * ix = (int32_t *) (g_npu_shm + g_hot_job.off_ix);\n", "    int32_t * ix = (int32_t *) (IP540_DATA + g_hot_job.off_ix);\n")
rep("    float * x = (float *) (g_npu_shm + g_hot_job.off_x);\n", "    float * x = (float *) (IP540_DATA + g_hot_job.off_x);\n")
rep("    m.op = IP540_RUNID;\n", "    m.op = IP540_RUNID;\n    m.d = g_npu_io ? 1 : 0;\n")
rep("        const float * y = (const float *) (g_npu_shm + g_hot_job.off_y);\n", "        const float * y = (const float *) (IP540_DATA + g_hot_job.off_y);\n")
p.write_text(s)
print("patched", p)
