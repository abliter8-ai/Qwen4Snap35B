#!/usr/bin/env python3
"""IP-549 step 11: more than one NPU coprocessor PROCESS (patch 0010), on top of 0004 to 0009.
usage: apply_0010.py <source tree>

One DSP process maps 3,570 MiB, and that room is for each process of the host (measured with iova-hold.c: a second
process maps its full room while the first holds 3 GB). A product that follows a product of another coprocessor
process costs 11 ms more, with small and with large sessions (npud_proc_bench.c). So the engine now takes a list of
coprocessors (IP540_NPU=socket0,socket1) and keeps every weight of a layer in one of them: layers below the first
value of IP549_LAYER_SPLIT in coprocessor 0, the rest in coprocessor 1 (two changes of coprocessor for each prompt
block). Each coprocessor is a plain single-session npud with its own data buffer. The hot expert budget IP540_HOT_MB
is divided equally between the coprocessors (the loader did that for sessions already).
The sessions inside one coprocessor (NPUD_HOT_DEVICES, patch 0008) are not used by the engine any more: they share one
DSP process, and a change between them unmaps and maps their memory (300 ms with 2 GB in each)."""
import sys
from pathlib import Path

root = Path(sys.argv[1])
p = root / "ggml/src/ggml.c"
s = p.read_text()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:90], s.count(old))
    s = s.replace(old, new)


rep('''static uint8_t * g_npu_io_s[IP549_MAX_SESS];      // IP-549: data buffers of the extra NPU sessions (stacks of routed experts)
static size_t   g_npu_io_s_size[IP549_MAX_SESS];
''', '''static uint8_t * g_npu_io_s[IP549_MAX_SESS];      // IP-549: data buffers of the other NPU coprocessors
static size_t   g_npu_io_s_size[IP549_MAX_SESS];
// IP-549 step 11: a list of coprocessor processes; g_npu_fd is the first. A weight's "sess" is its coprocessor.
static int      g_npu_fds[IP549_MAX_SESS] = { -1, -1, -1, -1 };
static int      g_npu_n = 0;
static int      g_npu_split[IP549_MAX_SESS];      // IP549_LAYER_SPLIT: first layer of coprocessor 1, 2, ...
static int      g_npu_nsplit = 0;
static int ip549_cop_of(const char * name) {
    if (g_npu_n < 2) return 0;
    const char * b = strstr(name, "blk.");
    const int l = b ? atoi(b + 4) : 0;
    int c = 0;
    while (c < g_npu_nsplit && l >= g_npu_split[c]) c++;
    return c < g_npu_n ? c : g_npu_n - 1;
}
''')
rep('''static int ip540_rpc(struct ip540_msg * m) {
    ssize_t r;
    do { r = send(g_npu_fd, m, sizeof(*m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);
    if (r != (ssize_t) sizeof(*m)) return -1;
    do { r = recv(g_npu_fd, m, sizeof(*m), 0); } while (r < 0 && errno == EINTR);
    if (r != (ssize_t) sizeof(*m)) return -1;
    return m->status < 0 ? -1 : 0;
}

static void ip540_hot_commit(const int32_t * ok);
''', '''static int ip540_rpc_s(int c, struct ip540_msg * m) {
    const int fd = g_npu_fds[c];
    ssize_t r;
    do { r = send(fd, m, sizeof(*m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);
    if (r != (ssize_t) sizeof(*m)) return -1;
    do { r = recv(fd, m, sizeof(*m), 0); } while (r < 0 && errno == EINTR);
    if (r != (ssize_t) sizeof(*m)) return -1;
    return m->status < 0 ? -1 : 0;
}

static void ip540_hot_commit(const int32_t * ok, int c);
''')
# the data buffer of a coprocessor: each coprocessor has one session, so the session in the request is 0
rep("    m.a = (uint32_t) mb;\n    m.b = (uint32_t) sess;\n", "    m.a = (uint32_t) mb;\n    m.b = 0;\n")
rep("    do { r = send(g_npu_fd, &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);\n    if (r != (ssize_t) sizeof(m)) return;\n",
    "    do { r = send(g_npu_fds[sess], &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);\n    if (r != (ssize_t) sizeof(m)) return;\n")
rep("    do { r = recvmsg(g_npu_fd, &mh, 0); } while (r < 0 && errno == EINTR);\n", "    do { r = recvmsg(g_npu_fds[sess], &mh, 0); } while (r < 0 && errno == EINTR);\n")
rep('''    if (g_npu_fd >= 0) close(g_npu_fd);
    g_npu_fd = -1;
    g_npu_state = -1;
}
''', '''    for (int c = 0; c < IP549_MAX_SESS; c++) { if (g_npu_fds[c] >= 0) close(g_npu_fds[c]); g_npu_fds[c] = -1; }
    g_npu_fd = -1;
    g_npu_state = -1;
}
''')
a = s.index("        if (path && *path) {\n            struct sockaddr_un ad;")
b = s.index("    int on = g_npu_state > 0;\n    pthread_mutex_unlock(&g_npu_mutex);\n    return on;\n}", a)
s = s[:a] + '''        if (path && *path) {
            const char * e = getenv("IP540_NPU_SHM_MB");
            g_npu_shm_size = (size_t) (e ? atol(e) : 768) << 20;
            e = getenv("IP540_NPU_MIN_N");
            if (e && atoi(e) > 0) g_npu_min_n = atoi(e);
            char name[64];
            snprintf(name, sizeof(name), "/ip540-%d", (int) getpid());
            int ok = 0;
            const int sfd = shm_open(name, O_CREAT | O_RDWR | O_EXCL, 0600);
            if (sfd >= 0 && ftruncate(sfd, (off_t) g_npu_shm_size) == 0) {
                void * m = mmap(NULL, g_npu_shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
                if (m != MAP_FAILED) { g_npu_shm = (uint8_t *) m; ok = 1; }
            }
            // IP-549 step 11: IP540_NPU is a list of sockets, one for each coprocessor process; all use the same shm region
            char list[1024];
            strncpy(list, path, sizeof(list) - 1);
            list[sizeof(list) - 1] = 0;
            g_npu_n = 0;
            for (char * q = list; ok && q && *q && g_npu_n < IP549_MAX_SESS; ) {
                char * c = strchr(q, ',');
                if (c) *c = 0;
                struct sockaddr_un ad;
                memset(&ad, 0, sizeof(ad));
                ad.sun_family = AF_UNIX;
                strncpy(ad.sun_path, q, sizeof(ad.sun_path) - 1);
                const int fd = socket(AF_UNIX, SOCK_SEQPACKET, 0);
                g_npu_fds[g_npu_n] = fd;
                if (fd < 0 || connect(fd, (struct sockaddr *) &ad, sizeof(ad)) != 0) { ok = 0; break; }
                struct ip540_msg msg;
                memset(&msg, 0, sizeof(msg));
                msg.op = IP540_HELLO;
                msg.u = g_npu_shm_size;
                strncpy(msg.name, name, sizeof(msg.name) - 1);
                g_npu_n++;
                if (ip540_rpc_s(g_npu_n - 1, &msg) != 0) ok = 0;
                q = c ? c + 1 : NULL;
            }
            if (sfd >= 0) { close(sfd); shm_unlink(name); }
            if (ok && g_npu_n > 0) {
                g_npu_fd = g_npu_fds[0];
                e = getenv("IP549_LAYER_SPLIT");
                for (const char * q = e; q && *q && g_npu_nsplit < IP549_MAX_SESS - 1; ) {
                    g_npu_split[g_npu_nsplit++] = atoi(q);
                    q = strchr(q, ',');
                    if (q) q++;
                }
                g_npu_state = 1;
                atexit(ip540_report);
                ip540_io_setup();
                if (g_npu_n > 1) fprintf(stderr, "ip549: %d NPU coprocessors, %d layer cuts, first at layer %d\\n", g_npu_n, g_npu_nsplit, g_npu_nsplit ? g_npu_split[0] : -1);
            } else {
                fprintf(stderr, "ip540: cannot use the NPU coprocessor at %s (%s)\\n", path, strerror(errno));
                for (int c = 0; c < IP549_MAX_SESS; c++) { if (g_npu_fds[c] >= 0) close(g_npu_fds[c]); g_npu_fds[c] = -1; }
                g_npu_fd = -1;
                g_npu_n = 0;
            }
        }
    }
''' + s[b:]

# a weight goes to the coprocessor of its layer
rep('''        strncpy(m.name, t->name, sizeof(m.name) - 1);
        if (ip540_rpc(&m) == 0) {
            unsigned k = ip540_hash(t);
            while (g_npu_w[k].t) k = (k + 1) % IP540_HASH;
            g_npu_w[k].t = t;
            g_npu_w[k].id = m.status;
''', '''        strncpy(m.name, t->name, sizeof(m.name) - 1);
        const int cs = ip549_cop_of(t->name);
        if (ip540_rpc_s(cs, &m) == 0) {
            unsigned k = ip540_hash(t);
            while (g_npu_w[k].t) k = (k + 1) % IP540_HASH;
            g_npu_w[k].t = t;
            g_npu_w[k].sess = cs;
            g_npu_w[k].id = m.status;
''')
a = s.index("    int n = 0;\n    pthread_mutex_lock(&g_npu_mutex);\n    struct ip540_msg m;\n    memset(&m, 0, sizeof(m));\n    m.op = IP540_COMMIT;\n    if (g_npu_sent > 0 && ip540_rpc(&m) == 0) {")
b = s.index("    pthread_mutex_unlock(&g_npu_mutex);\n    return n;\n}", a)
s = s[:a] + '''    int n = 0;
    pthread_mutex_lock(&g_npu_mutex);
    int failed = g_npu_sent > 0 ? 0 : 1;
    double mb = 0;
    for (int c = 0; c < g_npu_n && !failed; c++) {
        struct ip540_msg m;
        memset(&m, 0, sizeof(m));
        m.op = IP540_COMMIT;
        if (ip540_rpc_s(c, &m) != 0) { failed = 1; break; }
        const int32_t * ok = (const int32_t *) g_npu_shm;   // the ids are those of this coprocessor
        for (int k = 0; k < IP540_HASH; k++) {
            if (g_npu_w[k].t && g_npu_w[k].sess == c) g_npu_w[k].ok = ok[g_npu_w[k].id] > 0;
        }
        ip540_hot_commit(ok, c);
        mb += (double) m.u / 1048576.0;
    }
    if (!failed) {
        // a weight in another coprocessor needs the data buffer of that coprocessor
        for (int k = 0; k < IP540_HASH; k++) {
            if (g_npu_w[k].t && g_npu_w[k].ok) {
                if (g_npu_w[k].sess > 0 && !ip549_sess_io(g_npu_w[k].sess)) g_npu_w[k].ok = 0;
                n += g_npu_w[k].ok;
            }
        }
        g_npu_ready = 1;
        fprintf(stderr, "ip540: %d of %d weights on the NPU, %.0f MB\\n", n, g_npu_sent, mb);
    } else {
        ip540_off("commit failed");
    }
''' + s[b:]

# dispatch of a group: the coprocessor of its weights
rep("            if (ip540_rpc(&m) == 0) {\n                g->done = 1;\n", "            if (ip540_rpc_s(g->sess, &m) == 0) {\n                g->done = 1;\n")
rep('''                do { r = send(g_npu_fd, &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);
                if (r == (ssize_t) sizeof(m)) g->sent = 1; else ip540_off("dispatch failed");''',
    '''                do { r = send(g_npu_fds[g->sess], &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);
                if (r == (ssize_t) sizeof(m)) g->sent = 1; else ip540_off("dispatch failed");''')
rep('''                do { r = recv(g_npu_fd, &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);
                if (r == (ssize_t) sizeof(m) && m.status >= 0) {
                    g->done = 1;''', '''                do { r = recv(g_npu_fds[g->sess], &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);
                if (r == (ssize_t) sizeof(m) && m.status >= 0) {
                    g->done = 1;''')

# hot experts: the stacks of a layer in the coprocessor of the layer
rep('''            struct ip540_hot_layer * L = &g_hot[g_hot_n];
            memset(L, 0, sizeof(*L));
''', '''            struct ip540_hot_layer * L = &g_hot[g_hot_n];
            memset(L, 0, sizeof(*L));
            const int cs = ip549_cop_of(up->name);
''')
rep("                if (ip540_rpc(&m) == 0) L->wid[0] = m.status; else bad = 1;\n", "                if (ip540_rpc_s(cs, &m) == 0) L->wid[0] = m.status; else bad = 1;\n")
rep("                if (ip540_rpc(&m) == 0) L->wid[1] = m.status; else bad = 1;\n", "                if (ip540_rpc_s(cs, &m) == 0) L->wid[1] = m.status; else bad = 1;\n")
rep("                L->up = up; L->down = down; L->n_hot = n;\n", "                L->up = up; L->down = down; L->n_hot = n;\n                L->sess[0] = L->sess[1] = cs;\n")
a = s.index("static void ip540_hot_commit(const int32_t * ok) {")
b = s.index("// Thread 0, when the rows of a block are grouped by expert and before the threads start on them", a)
s = s[:a] + '''static void ip540_hot_commit(const int32_t * ok, int c) {
    int n = 0, e = 0, n_ext = 0;
    for (int l = 0; l < g_hot_n; l++) {
        if (g_hot[l].sess[0] != c) continue;
        g_hot[l].ok = ok[g_hot[l].wid[0]] > 0 && ok[g_hot[l].wid[1]] > 0;
        if (g_hot[l].ok && c > 0 && !ip549_sess_io(c)) g_hot[l].ok = 0;
    }
    if (c != g_npu_n - 1) return;
    for (int l = 0; l < g_hot_n; l++) {
        if (g_hot[l].ok) { n++; e += g_hot[l].n_hot; n_ext += g_hot[l].sess[0] > 0; }
    }
    if (g_hot_n) fprintf(stderr, "ip540: hot experts on the NPU: %d in %d layers (%d layers sent, %d in extra sessions)\\n", e, n, g_hot_n, n_ext);
}

''' + s[b:]
rep("    int io;\n    int ok;                            // IP-549: the reply was read and is good\n",
    "    int io;\n    int fd;                            // IP-549 step 11: the coprocessor of the stack\n    int ok;                            // IP-549: the reply was read and is good\n")
rep("    g_hot_job.io = sess > 0 || g_npu_io ? 1 : 0;\n", "    g_hot_job.io = sess > 0 || g_npu_io ? 1 : 0;\n    g_hot_job.fd = g_npu_fds[sess];\n")
rep("    do { r = send(g_npu_fd, &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);\n    g_hot_gather_ms +=",
    "    do { r = send(g_hot_job.fd, &m, sizeof(m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);\n    g_hot_gather_ms +=")
rep("        do { r = recv(g_npu_fd, &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);\n        g_hot_wait_ms +=",
    "        do { r = recv(g_hot_job.fd, &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);\n        g_hot_wait_ms +=")
rep("            do { r = recv(g_npu_fd, &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);\n            g_hot_wait_ms +=",
    "            do { r = recv(g_hot_job.fd, &m, sizeof(m), 0); } while (r < 0 && errno == EINTR);\n            g_hot_wait_ms +=")
# An expert with few tokens in a block stays on the CPU: on the NPU each expert of a block costs a fixed 0.14 ms (its
# weights are unpacked for each call), which is the CPU's time for about 36 pairs. IP540_HOT_MIN_TOK sets the limit.
rep("static int g_hot_n = 0, g_hot_min_pairs = 64;\n", "static int g_hot_n = 0, g_hot_min_pairs = 64, g_hot_min_tok = 0;\n")
rep("""            if (e && atoi(e) > 0) g_hot_min_pairs = atoi(e);
            atexit(ip540_hot_report);
""", """            if (e && atoi(e) > 0) g_hot_min_pairs = atoi(e);
            e = getenv("IP540_HOT_MIN_TOK");
            if (e && atoi(e) > 0) g_hot_min_tok = atoi(e);
            atexit(ip540_hot_report);
""")
rep("    for (int e = 0; e < a->n_as; e++) if (L->map[e] >= 0) P += (int) a->counts[e];\n",
    "    for (int e = 0; e < a->n_as; e++) if (L->map[e] >= 0 && a->counts[e] >= g_hot_min_tok) P += (int) a->counts[e];\n")
rep("        if (L->map[e] >= 0) { g_hot_saved[e] = a->counts[e]; a->counts[e] = 0; }\n",
    "        if (L->map[e] >= 0 && a->counts[e] >= g_hot_min_tok) { g_hot_saved[e] = a->counts[e]; a->counts[e] = 0; }\n")
# IP549_PLAN_DUMP=1: for the first planned block, one line for each group of NPU products: where its input was computed
# and which CPU operations lie between that point and the product (work that the NPU could overlap).
rep("    int sent;\n    int64_t t_send;\n};\n", "    int sent;\n    int64_t t_send;\n    int i0;                             // node index of the first product\n};\n")
rep("            g->sess = ws; g->base = wbase; g->base_size = wsize;\n", "            g->sess = ws; g->base = wbase; g->base_size = wsize;\n            g->i0 = i;\n")
rep("""    if (plan && g_split_mt > 0) {
        plan->mt = 1;
""", """    static int plan_dumped = 0;
    if (plan && !plan_dumped && getenv("IP549_PLAN_DUMP")) {
        plan_dumped = 1;
        for (int gi = 0; gi < plan->n_groups; gi++) {
            const struct ip540_group * g = &plan->groups[gi];
            const struct ggml_tensor * t = g->x;
            while (ggml_is_noop((struct ggml_tensor *) t) && t->src[0]) t = t->src[0];
            int ix = -1;
            for (int j = g->i0 - 1; j >= 0; j--) if (cgraph->nodes[j] == t) { ix = j; break; }
            char ops[400]; size_t o = 0; int gap = 0;
            ops[0] = 0;
            for (int j = ix + 1; j < g->i0; j++) {
                if (ggml_is_noop(cgraph->nodes[j])) continue;
                gap++;
                if (o + 40 < sizeof(ops)) o += (size_t) snprintf(ops + o, sizeof(ops) - o, " %s%s", ggml_op_desc(cgraph->nodes[j]), plan->kind[j] ? "*" : "");
            }
            fprintf(stderr, "ip549-plan: group %d products %d tokens %d first %s input from node %d (%s), product at node %d, %d operations between:%s\\n",
                    gi, g->n, g->n_tokens, g->node[0]->src[0]->name, ix, ix >= 0 ? ggml_op_desc(cgraph->nodes[ix]) : "leaf", g->i0, gap, ops);
        }
    }
    if (plan && g_split_mt > 0) {
        plan->mt = 1;
""")
assert "g_npu_fd, " not in s, [l for l in s.split("\n") if "g_npu_fd, " in l][:5]
p.write_text(s)
print("0010: a list of NPU coprocessor processes, weights by layer")
