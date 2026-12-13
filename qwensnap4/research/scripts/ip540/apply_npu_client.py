#!/usr/bin/env python3
"""Adds the IP-540 NPU coprocessor client to ik_llama.cpp c1ff7dc1. usage: apply_npu_client.py <ik source root>

Env at run time:
  IP540_NPU=<socket of npud>      turns the client on
  IP540_NPU_WEIGHTS=a,b,...       name parts of weights to send (default: the dense Qwen4 products)
  IP540_NPU_SKIP=a,b,...          name parts never sent (default: blk.40., the MTP layer)
  IP540_NPU_MIN_N=32              fewest input rows for a product to go to the NPU
  IP540_NPU_SHM_MB=768            size of the shared-memory region
A graph gets a plan: MUL_MAT nodes with a registered weight and an input of MIN_N rows or more go to the coprocessor.
Products with the same input and no other planned product between them share one dispatch. Thread 0 sends; the other
threads sleep. If the coprocessor fails, the node runs on the CPU and the client turns itself off."""
import sys
from pathlib import Path

root = Path(sys.argv[1])
proto = (Path(__file__).parent / "ip540_proto.h").read_text()
proto = proto.replace("#pragma once\n", "").replace("#include <stdint.h>\n", "")

# ---------------- ggml.h ----------------
p = root / "ggml/include/ggml.h"
s = p.read_text()
assert "ggml_ip540_enabled" not in s
a = "    GGML_API enum ggml_status  ggml_graph_compute(      struct ggml_cgraph * cgraph, struct ggml_cplan * cplan);\n"
assert s.count(a) == 1
s = s.replace(a, a + """
    // IP-540: NPU product coprocessor client (scripts/ip540 in the fleet repository)
    GGML_API int ggml_ip540_enabled(void);
    GGML_API int ggml_ip540_want(const char * name);
    GGML_API int ggml_ip540_add_weight(const struct ggml_tensor * t);
    GGML_API int ggml_ip540_commit(void);
""")
p.write_text(s)

# ---------------- ggml.c ----------------
p = root / "ggml/src/ggml.c"
s = p.read_text()
assert "ip540_make_plan" not in s

a = "    atomic_int current_chunk; // currently processing chunk during mul_mat, shared between all the threads\n\n    enum ggml_status ec;\n};\n"
assert s.count(a) == 1
s = s.replace(a, a.replace("    enum ggml_status ec;\n", "    enum ggml_status ec;\n\n    // IP-540: this graph's NPU plan (NULL for none), the result of the last planned node, and the count of planned nodes done\n    struct ip540_plan * npu_plan;\n    atomic_int npu_ok;\n    atomic_int npu_done;\n"))
a = "struct ggml_compute_state_shared {\n"
assert s.count(a) == 1
s = s.replace(a, "struct ip540_plan;\n\n" + a)

client = r'''
// ===================== IP-540: NPU product coprocessor client =====================
#if defined(__gnu_linux__)
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <fcntl.h>
#define IP540_CLIENT 1
#endif

''' + proto + r'''
struct ip540_group {
    int n;                              // products
    int wid[IP540_MAX_GROUP];
    uint64_t off[IP540_MAX_GROUP + 1];  // input, then one output per product
    const struct ggml_tensor * x;
    int n_tokens, cols;
    int done;
};

struct ip540_plan {
    int8_t  * kind;   // per node: 0 CPU, 1 planned
    int8_t  * slot;   // position in its group; 0 sends the group
    int32_t * grp;
    struct ip540_group * groups;
    int n_groups;
};

#ifdef IP540_CLIENT
#define IP540_HASH 8192
static struct { const struct ggml_tensor * t; int id; int rows; int cols; int ok; } g_npu_w[IP540_HASH];
static int      g_npu_state = 0;  // 0 not tried, 1 connected, -1 off
static int      g_npu_ready = 0;  // weights committed
static int      g_npu_fd = -1;
static uint8_t * g_npu_shm = NULL;
static size_t   g_npu_shm_size = 0;
static int      g_npu_min_n = 32;
static int      g_npu_sent = 0;
static int      g_npu_late = 0;   // the first-use pass for view weights is done
static atomic_flag g_npu_plan_busy = ATOMIC_FLAG_INIT;
static pthread_mutex_t g_npu_mutex = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_npu_runs = 0, g_npu_products = 0;
static double   g_npu_ms = 0, g_npu_dsp_ms = 0;

static unsigned ip540_hash(const struct ggml_tensor * t) {
    return (unsigned) ((((uintptr_t) t >> 4) * 0x9E3779B97F4A7C15ull) >> 51) % IP540_HASH;
}

static int ip540_find(const struct ggml_tensor * t) {
    unsigned h = ip540_hash(t);
    for (int i = 0; i < IP540_HASH; i++) {
        unsigned k = (h + i) % IP540_HASH;
        if (g_npu_w[k].t == t) return (int) k;
        if (g_npu_w[k].t == NULL) return -1;
    }
    return -1;
}

static int ip540_rpc(struct ip540_msg * m) {
    ssize_t r;
    do { r = send(g_npu_fd, m, sizeof(*m), MSG_NOSIGNAL); } while (r < 0 && errno == EINTR);
    if (r != (ssize_t) sizeof(*m)) return -1;
    do { r = recv(g_npu_fd, m, sizeof(*m), 0); } while (r < 0 && errno == EINTR);
    if (r != (ssize_t) sizeof(*m)) return -1;
    return m->status < 0 ? -1 : 0;
}

static void ip540_off(const char * why) {
    fprintf(stderr, "ip540: NPU coprocessor off (%s) after %llu dispatches\n", why, (unsigned long long) g_npu_runs);
    if (g_npu_fd >= 0) close(g_npu_fd);
    g_npu_fd = -1;
    g_npu_state = -1;
}

static void ip540_report(void) {
    if (g_npu_runs) {
        fprintf(stderr, "ip540: %llu dispatches, %llu products, mean %.2f ms per dispatch (coprocessor %.2f ms)\n",
                (unsigned long long) g_npu_runs, (unsigned long long) g_npu_products, g_npu_ms / g_npu_runs, g_npu_dsp_ms / g_npu_runs);
    }
}

int ggml_ip540_enabled(void) {
    pthread_mutex_lock(&g_npu_mutex);
    if (g_npu_state == 0) {
        const char * path = getenv("IP540_NPU");
        g_npu_state = -1;
        if (path && *path) {
            struct sockaddr_un ad;
            memset(&ad, 0, sizeof(ad));
            ad.sun_family = AF_UNIX;
            strncpy(ad.sun_path, path, sizeof(ad.sun_path) - 1);
            g_npu_fd = socket(AF_UNIX, SOCK_SEQPACKET, 0);
            const char * e = getenv("IP540_NPU_SHM_MB");
            g_npu_shm_size = (size_t) (e ? atol(e) : 768) << 20;
            e = getenv("IP540_NPU_MIN_N");
            if (e && atoi(e) > 0) g_npu_min_n = atoi(e);
            char name[64];
            snprintf(name, sizeof(name), "/ip540-%d", (int) getpid());
            int sfd = -1;
            if (g_npu_fd >= 0 && connect(g_npu_fd, (struct sockaddr *) &ad, sizeof(ad)) == 0 &&
                (sfd = shm_open(name, O_CREAT | O_RDWR | O_EXCL, 0600)) >= 0 && ftruncate(sfd, (off_t) g_npu_shm_size) == 0) {
                void * m = mmap(NULL, g_npu_shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
                if (m != MAP_FAILED) {
                    g_npu_shm = (uint8_t *) m;
                    struct ip540_msg msg;
                    memset(&msg, 0, sizeof(msg));
                    msg.op = IP540_HELLO;
                    msg.u = g_npu_shm_size;
                    strncpy(msg.name, name, sizeof(msg.name) - 1);
                    if (ip540_rpc(&msg) == 0) {
                        g_npu_state = 1;
                        atexit(ip540_report);
                    }
                }
            }
            if (sfd >= 0) { close(sfd); shm_unlink(name); }
            if (g_npu_state != 1) {
                fprintf(stderr, "ip540: cannot use the NPU coprocessor at %s (%s)\n", path, strerror(errno));
                if (g_npu_fd >= 0) close(g_npu_fd);
                g_npu_fd = -1;
            }
        }
    }
    int on = g_npu_state > 0;
    pthread_mutex_unlock(&g_npu_mutex);
    return on;
}

static int ip540_in_list(const char * name, const char * list) {
    char part[128];
    while (*list) {
        const char * c = strchr(list, ',');
        size_t n = c ? (size_t) (c - list) : strlen(list);
        if (n > 0 && n < sizeof(part)) {
            memcpy(part, list, n);
            part[n] = 0;
            if (strstr(name, part)) return 1;
        }
        list += n + (c ? 1 : 0);
    }
    return 0;
}

int ggml_ip540_want(const char * name) {
    const char * want = getenv("IP540_NPU_WEIGHTS");
    const char * skip = getenv("IP540_NPU_SKIP");
    if (!want) want = ".attn_qkv.weight,.attn_gate.weight,.ssm_out.weight,.hc_attn_up.weight,.hc_attn_down.weight,.hc_ffn_up.weight,.hc_ffn_down.weight,.attn_q.weight,.attn_k.weight,.attn_v.weight,.attn_output.weight";
    if (!skip) skip = "blk.40.";
    return ip540_in_list(name, want) && !ip540_in_list(name, skip);
}

// Sends one weight (its bytes as they are now) to the coprocessor. Call before -rtr repacks it. Returns 1 when sent.
int ggml_ip540_add_weight(const struct ggml_tensor * t) {
    if (!ggml_ip540_enabled() || !t || !t->data) return 0;
    if (t->ne[2] != 1 || t->ne[3] != 1 || (int) t->type >= 44) return 0; // 44: the types llama.cpp also has
    const size_t nb = ggml_nbytes(t);
    if (nb == 0 || nb > g_npu_shm_size || ip540_find(t) >= 0) return 0;
    pthread_mutex_lock(&g_npu_mutex);
    int sent = 0;
    if (g_npu_state > 0) {
        memcpy(g_npu_shm, t->data, nb);
        struct ip540_msg m;
        memset(&m, 0, sizeof(m));
        m.op = IP540_WEIGHT;
        m.a = (uint32_t) t->type;
        m.b = (uint32_t) t->ne[1];
        m.c = (uint32_t) t->ne[0];
        m.u = nb;
        strncpy(m.name, t->name, sizeof(m.name) - 1);
        if (ip540_rpc(&m) == 0) {
            unsigned k = ip540_hash(t);
            while (g_npu_w[k].t) k = (k + 1) % IP540_HASH;
            g_npu_w[k].t = t;
            g_npu_w[k].id = m.status;
            g_npu_w[k].rows = (int) t->ne[1];
            g_npu_w[k].cols = (int) t->ne[0];
            g_npu_w[k].ok = 0;
            g_npu_sent++;
            sent = 1;
        } else if (getenv("IP540_NPU_VERBOSE")) {
            fprintf(stderr, "ip540: %s (%s) not taken\n", t->name, ggml_type_name(t->type));
        }
    }
    pthread_mutex_unlock(&g_npu_mutex);
    return sent;
}

// Uploads the weights sent since the last commit. Returns how many are on the NPU in all.
int ggml_ip540_commit(void) {
    if (!ggml_ip540_enabled()) return 0;
    int n = 0;
    pthread_mutex_lock(&g_npu_mutex);
    struct ip540_msg m;
    memset(&m, 0, sizeof(m));
    m.op = IP540_COMMIT;
    if (g_npu_sent > 0 && ip540_rpc(&m) == 0) {
        const int32_t * ok = (const int32_t *) g_npu_shm;
        for (int k = 0; k < IP540_HASH; k++) {
            if (g_npu_w[k].t) {
                g_npu_w[k].ok = ok[g_npu_w[k].id] != 0;
                n += g_npu_w[k].ok;
            }
        }
        g_npu_ready = 1;
        fprintf(stderr, "ip540: %d of %d weights on the NPU, %.0f MB\n", n, g_npu_sent, (double) m.u / 1048576.0);
    } else {
        ip540_off("commit failed");
    }
    pthread_mutex_unlock(&g_npu_mutex);
    return n;
}

// Weights that the loader builds as views of a file tensor (split qkv/gate, hyper-connection down) are not in its
// name table. They keep the file layout, so the first block that uses them sends them. Done once.
static void ip540_late_weights(const struct ggml_cgraph * cgraph) {
    int n_new = 0, any = 0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const struct ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1] || node->src[1]->ne[1] < g_npu_min_n) continue;
        const struct ggml_tensor * w = node->src[0];
        any = 1;
        if (ip540_find(w) < 0 && w->name[0] && ggml_ip540_want(w->name)) n_new += ggml_ip540_add_weight(w);
    }
    if (any) {
        g_npu_late = 1;
        if (n_new > 0) ggml_ip540_commit();
    }
}

static struct ip540_plan * ip540_make_plan(const struct ggml_cgraph * cgraph) {
    if (g_npu_state <= 0) return NULL;
    if (!g_npu_late) ip540_late_weights(cgraph);
    if (!g_npu_ready || g_npu_state <= 0) return NULL;
    struct ip540_plan * plan = NULL;
    int cur = -1;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const struct ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT) continue;
        const struct ggml_tensor * w = node->src[0];
        const struct ggml_tensor * x = node->src[1];
        if (!w || !x || x->ne[1] < g_npu_min_n || x->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32) continue;
        const int k = ip540_find(w);
        if (k < 0 || !g_npu_w[k].ok) continue;
        if (x->ne[2] != 1 || x->ne[3] != 1 || !ggml_is_contiguous(x) || !x->data || !node->data ||
            x->ne[0] != g_npu_w[k].cols || node->ne[0] != g_npu_w[k].rows || node->ne[1] != x->ne[1]) continue;
        const size_t xb = ((size_t) x->ne[0] * x->ne[1] * sizeof(float) + 4095) & ~(size_t) 4095;
        const size_t yb = ((size_t) node->ne[0] * node->ne[1] * sizeof(float) + 4095) & ~(size_t) 4095;
        if (!plan) {
            if (atomic_flag_test_and_set(&g_npu_plan_busy)) return NULL; // another graph holds the shared region
            plan = calloc(1, sizeof(*plan));
            plan->kind = calloc((size_t) cgraph->n_nodes, 1);
            plan->slot = calloc((size_t) cgraph->n_nodes, 1);
            plan->grp = calloc((size_t) cgraph->n_nodes, sizeof(int32_t));
            plan->groups = calloc((size_t) cgraph->n_nodes, sizeof(struct ip540_group)); // an upper bound
        }
        struct ip540_group * g = cur >= 0 ? &plan->groups[cur] : NULL;
        if (!g || g->x != x || g->n >= IP540_MAX_GROUP || g->off[1 + g->n] + yb > g_npu_shm_size) {
            if (xb + yb > g_npu_shm_size) continue;
            cur = plan->n_groups++;
            g = &plan->groups[cur];
            g->x = x;
            g->n_tokens = (int) x->ne[1];
            g->cols = (int) x->ne[0];
            g->off[0] = 0;
            g->off[1] = xb; // the first output starts after the input
        }
        // off[1 + n] is where this product's output starts; off[2 + n] where the next one would
        g->wid[g->n] = g_npu_w[k].id;
        if (g->n + 2 <= IP540_MAX_GROUP) g->off[g->n + 2] = g->off[g->n + 1] + yb;
        plan->kind[i] = 1;
        plan->slot[i] = (int8_t) g->n;
        plan->grp[i] = cur;
        g->n++;
    }
    return plan;
}

static void ip540_free_plan(struct ip540_plan * plan) {
    if (!plan) return;
    free(plan->kind); free(plan->slot); free(plan->grp); free(plan->groups); free(plan);
    atomic_flag_clear(&g_npu_plan_busy);
}

// Thread 0, at a planned node: slot 0 sends the group; every slot then copies its own output. Returns 0 for "use the CPU".
static int ip540_exec(struct ip540_plan * plan, const struct ggml_cgraph * cgraph, int node_n) {
    struct ip540_group * g = &plan->groups[plan->grp[node_n]];
    const int slot = plan->slot[node_n];
    struct ggml_tensor * node = cgraph->nodes[node_n];
    if (slot == 0) {
        pthread_mutex_lock(&g_npu_mutex);
        if (g_npu_state > 0) {
            const int64_t t0 = ggml_time_us();
            memcpy(g_npu_shm + g->off[0], node->src[1]->data, (size_t) g->cols * g->n_tokens * sizeof(float));
            struct ip540_msg m;
            memset(&m, 0, sizeof(m));
            m.op = IP540_RUN;
            m.a = (uint32_t) g->n_tokens;
            m.b = (uint32_t) g->cols;
            m.c = (uint32_t) g->n;
            for (int i = 0; i < g->n; i++) { m.ids[i] = g->wid[i]; m.off[1 + i] = g->off[1 + i]; }
            m.off[0] = g->off[0];
            if (ip540_rpc(&m) == 0) {
                g->done = 1;
                g_npu_runs++;
                g_npu_products += (uint64_t) g->n;
                g_npu_dsp_ms += m.t[3];
                g_npu_ms += (ggml_time_us() - t0) / 1e3;
            } else {
                ip540_off("dispatch failed");
            }
        }
        pthread_mutex_unlock(&g_npu_mutex);
    }
    if (!g->done) return 0;
    memcpy(node->data, g_npu_shm + g->off[1 + slot], (size_t) node->ne[0] * node->ne[1] * sizeof(float));
    return 1;
}
#else
int ggml_ip540_enabled(void) { return 0; }
int ggml_ip540_want(const char * name) { (void) name; return 0; }
int ggml_ip540_add_weight(const struct ggml_tensor * t) { (void) t; return 0; }
int ggml_ip540_commit(void) { return 0; }
#endif
// ===================== end IP-540 client =====================

'''
head = "static thread_ret_t ggml_graph_compute_thread(void * data) {\n"
assert s.count(head) == 1
s = s.replace(head, client + head)

call = "        node_n = ggml_compute_forward(&params, node, cgraph, node_n);\n"
assert s.count(call) == 1
hook = r'''        int ip540_skip = 0;
#ifdef IP540_CLIENT
        if (state->shared->npu_plan && state->shared->npu_plan->kind[node_n]) {
            if (state->ith == 0) {
                atomic_store(&state->shared->npu_ok, ip540_exec(state->shared->npu_plan, cgraph, node_n));
                atomic_fetch_add(&state->shared->npu_done, 1);
                syscall(SYS_futex, &state->shared->npu_done, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
            }
            // every thread passes each planned node once, so thread 0 is done with this one when the count is above ours
            const int ip540_seen = state->ip540_seen++;
            if (state->ith != 0) {
                int v;
                while ((v = atomic_load(&state->shared->npu_done)) <= ip540_seen) {
                    struct timespec ts = { 0, 2000000 };
                    syscall(SYS_futex, &state->shared->npu_done, FUTEX_WAIT_PRIVATE, v, &ts, NULL, 0);
                }
            }
            ggml_barrier(state->shared);
            ip540_skip = atomic_load(&state->shared->npu_ok);
        }
#endif
        if (!ip540_skip) {
            node_n = ggml_compute_forward(&params, node, cgraph, node_n);
        }
'''
s = s.replace(call, hook)

a = "struct ggml_compute_state {\n    ggml_thread_t thrd;\n    int ith;\n    struct ggml_compute_state_shared * shared;\n"
assert s.count(a) == 1
s = s.replace(a, a + "    int ip540_seen; // planned NPU nodes this thread has passed in the current graph\n")

a = "#ifdef GGML_USE_OPENMP\n    if (n_threads > 1) {\n        g_hc_n_aff = 0;\n"
assert s.count(a) == 1
s = s.replace(a, "#ifdef IP540_CLIENT\n    state_shared.npu_plan = ip540_make_plan(cgraph);\n#endif\n\n" + a)

a = "    // don't leave affinity set on the main thread\n    clear_numa_thread_affinity();\n\n#if defined(__gnu_linux__)\n    if (restore_affinity) {\n        pthread_setaffinity_np(pthread_self(), sizeof(saved_affinity), &saved_affinity);\n    }\n#endif\n\n    return state_shared.ec;\n}\n"
assert s.count(a) == 1
s = s.replace(a, "#ifdef IP540_CLIENT\n    ip540_free_plan(state_shared.npu_plan);\n#endif\n\n" + a)
p.write_text(s)

# ---------------- llama.cpp ----------------
p = root / "src/llama.cpp"
s = p.read_text()
assert "ggml_ip540_enabled" not in s
a = "    // Skipped aliases inside; result always prints with -rtr to expose lost flags.\n    if (ml.repack_tensors) {\n"
assert s.count(a) == 1
s = s.replace(a, r'''    // IP-540: the NPU coprocessor gets its weights before -rtr changes their layout
    if (!dry_run && ggml_ip540_enabled()) {
        int n_sent = 0;
        for (auto & it : model.tensors_by_name) {
            if (ggml_ip540_want(it.first.c_str()) && it.second->data && ggml_backend_buffer_is_host(it.second->buffer)) {
                n_sent += ggml_ip540_add_weight(it.second);
            }
        }
        const int n_npu = ggml_ip540_commit();
        LLAMA_LOG_INFO("%s: IP-540 NPU coprocessor: %d weights sent, %d on the NPU\n", __func__, n_sent, n_npu);
    }

''' + a)
p.write_text(s)
print("patched", root)
