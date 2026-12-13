#!/usr/bin/env python3
"""Adds an asynchronous queue_monitor pump to the IP-465 libcdsprpc (qualcomm/fastrpc 1bd8835 + queue-monitor patch).
usage: apply_qm_async.py <fastrpc source root>
DSPQUEUE_QUEUE_MONITOR=async[:N] : N helper threads (default 2) make the queue_monitor call; a write returns at once
and dspqueue_read polls for the response. Any other value keeps the synchronous call (the IP-465 behaviour).

No other FastRPC call of the queue's thread may overlap a queue_monitor call in flight: a DSP mapping is then left
behind and stays until the DSP restarts (measured 7 December: one 255 MiB chunk per session). With the synchronous
call that overlap cannot occur. So fastrpc_munmap, remote_handle64_close and dspqueue_close wait for the helper threads
first, and so do fastrpc_mmap and every remote_handle64_invoke on another handle (the backend's htp_iface_munmap) when
the calling thread has written to a queue. DSPQUEUE_QM_STATS=1 prints, at queue close, how many calls of each kind
there were and how many had to wait.

Process exit (found 7 December with kernel probes, kernel 7.2.2): a thread that is killed inside a FastRPC call returns
-ERESTARTSYS in the driver, the call context is never released, and with it the whole session of that process stays
allocated (5 MB init memory, the DSP heap, every mapping that is still open) until the DSP restarts. The library's
signal-wait thread is inside such a call for the whole life of a queue, and the Hexagon backend never closes its queue.
So this library cancels that call and joins the thread in a destructor (qm_quiesce), after the helper threads are idle."""
import sys

root = sys.argv[1].rstrip("/")
p = root + "/src/dspqueue/dspqueue_cpu.c"
s = open(p).read()
assert "qm_pump_thread" not in s

a = "#include <unistd.h>\n"
assert s.count(a) == 1
s = s.replace(a, a + "#include <sched.h>\n#include <stdio.h>\n#include <string.h>\n#include <time.h>\n")
if "#define _GNU_SOURCE" not in s:
    s = "#define _GNU_SOURCE\n" + s  # pthread_timedjoin_np

anchor = "static int dspqueue_notif_callback(void *context, int domain, int session,\n                                   remote_rpc_status_flags_t status);\n"
assert s.count(anchor) == 1
helper = r'''
// IP-540: asynchronous queue_monitor pump (see apply_qm_async.py).
#define QM_MAX_THREADS 8
#define QM_RING 256
static pthread_mutex_t qm_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t qm_cond = PTHREAD_COND_INITIALIZER;
static pthread_cond_t qm_idle_cond = PTHREAD_COND_INITIALIZER;
static struct { remote_handle64 h; uint64_t qid; } qm_ring[QM_RING];
static unsigned qm_head = 0, qm_tail = 0;
static int qm_inflight = 0;
static int qm_threads = -1; // -1 not read yet, 0 synchronous, >0 helper threads
static __thread int qm_is_pump = 0; // this thread makes the queue_monitor calls
static __thread int qm_is_user = 0; // this thread has written to a queue
static remote_handle64 qm_handles[8]; // the dspqueue handles: calls on them are part of the queue protocol
static int qm_n_handles = 0;
enum { QM_SITE_QUEUE_CLOSE, QM_SITE_MUNMAP, QM_SITE_HANDLE_CLOSE, QM_SITE_MMAP, QM_SITE_INVOKE, QM_SITES };
static unsigned long qm_calls[QM_SITES], qm_waits[QM_SITES];

static void *qm_pump_thread(void *arg) {
  (void)arg;
  qm_is_pump = 1;
  pthread_mutex_lock(&qm_mutex);
  for (;;) {
    while (qm_head == qm_tail) {
      pthread_cond_wait(&qm_cond, &qm_mutex);
    }
    remote_handle64 h = qm_ring[qm_tail % QM_RING].h;
    uint64_t qid = qm_ring[qm_tail % QM_RING].qid;
    qm_tail++;
    qm_inflight++;
    pthread_mutex_unlock(&qm_mutex);
    int32_t num_read = 0;
    (void)dspqueue_rpc_queue_monitor(h, qid, &num_read);
    pthread_mutex_lock(&qm_mutex);
    qm_inflight--;
    if (qm_inflight == 0 && qm_head == qm_tail) {
      pthread_cond_broadcast(&qm_idle_cond);
    }
  }
  return NULL;
}

static int qm_async(void) {
  int n;
  pthread_mutex_lock(&qm_mutex);
  if (qm_threads < 0) {
    const char *e = getenv("DSPQUEUE_QUEUE_MONITOR");
    qm_threads = 0;
    if (e && strncmp(e, "async", 5) == 0) {
      int want = (e[5] == ':') ? atoi(e + 6) : 2;
      if (want < 1) want = 1;
      if (want > QM_MAX_THREADS) want = QM_MAX_THREADS;
      for (int i = 0; i < want; i++) {
        pthread_t t;
        if (pthread_create(&t, NULL, qm_pump_thread, NULL) == 0) {
          pthread_detach(t);
          qm_threads++;
        }
      }
    }
  }
  n = qm_threads;
  pthread_mutex_unlock(&qm_mutex);
  return n > 0;
}

static void qm_submit(remote_handle64 h, uint64_t qid) {
  int known = 0;
  qm_is_user = 1;
  pthread_mutex_lock(&qm_mutex);
  for (int i = 0; i < qm_n_handles; i++) {
    known |= qm_handles[i] == h;
  }
  if (!known && qm_n_handles < 8) {
    qm_handles[qm_n_handles++] = h;
  }
  if (qm_head - qm_tail < QM_RING) {
    qm_ring[qm_head % QM_RING].h = h;
    qm_ring[qm_head % QM_RING].qid = qid;
    qm_head++;
  }
  pthread_cond_signal(&qm_cond);
  pthread_mutex_unlock(&qm_mutex);
}

// Waits until no queue_monitor call is queued or in flight.
static int qm_trace = -1; // DSPQUEUE_QM_STATS: 1 counters at exit, 2 also one line per call (first 400)
static void qm_drain_info(int site, long a, long b, int wait) {
  static const char *const names[QM_SITES] = {"queue close", "munmap", "handle close", "mmap", "other invoke"};
  if (qm_is_pump) {
    return;
  }
  pthread_mutex_lock(&qm_mutex);
  if (qm_trace < 0) {
    const char *e = getenv("DSPQUEUE_QM_STATS");
    qm_trace = e ? atoi(e) : 0;
  }
  if (qm_threads > 0) {
    qm_calls[site]++;
    if (qm_inflight > 0 || qm_head != qm_tail) {
      qm_waits[site]++;
    }
    if (qm_trace >= 2 && qm_calls[site] <= 400) {
      struct timespec ts;
      clock_gettime(CLOCK_MONOTONIC, &ts);
      fprintf(stderr, "qm-async: %ld.%03ld %s a=%ld b=%ld in flight %d queued %u user %d\n", (long)ts.tv_sec, ts.tv_nsec / 1000000,
              names[site], a, b, qm_inflight, qm_head - qm_tail, qm_is_user);
    }
    while (wait && (qm_inflight > 0 || qm_head != qm_tail)) {
      pthread_cond_wait(&qm_idle_cond, &qm_mutex);
    }
  }
  pthread_mutex_unlock(&qm_mutex);
}

static void qm_drain(int site) { qm_drain_info(site, 0, 0, 1); }

// The same wait for the other files of the library.
void dspqueue_qm_drain_munmap(int fd, size_t length) { qm_drain_info(QM_SITE_MUNMAP, fd, (long)length, 1); }
void dspqueue_qm_drain_handle_close(void) { qm_drain(QM_SITE_HANDLE_CLOSE); }
void dspqueue_qm_drain_mmap(int fd, size_t length) { qm_drain_info(QM_SITE_MMAP, fd, (long)length, qm_is_user); }
// A call on a handle that is not a dspqueue handle, from a thread that has written to a queue.
void dspqueue_qm_drain_invoke(remote_handle64 h, uint32_t sc) {
  if (qm_is_pump || !qm_is_user) {
    return;
  }
  pthread_mutex_lock(&qm_mutex);
  for (int i = 0; i < qm_n_handles; i++) {
    if (qm_handles[i] == h) {
      pthread_mutex_unlock(&qm_mutex);
      return;
    }
  }
  pthread_mutex_unlock(&qm_mutex);
  qm_drain_info(QM_SITE_INVOKE, (long)sc, 0, 1);
}

static int qm_exiting = 0;
static void qm_stats(void);

// At process exit no thread may be inside an interruptible FastRPC call (see apply_qm_async.py).
__attribute__((destructor)) static void qm_quiesce(void) {
  int joined = 0, failed = 0;
  qm_drain(QM_SITE_QUEUE_CLOSE);
  qm_exiting = 1;
  for (int d = 0; d < NUM_DOMAINS_EXTEND; d++) {
    struct dspqueue_domain_queues *dq = queues->domain_queues[d];
    if (dq && !dq->have_dspsignal) {
      struct timespec ts;
      void *ret;
      clock_gettime(CLOCK_REALTIME, &ts);
      ts.tv_sec += 3;
      const int rc = dspqueue_rpc_cancel_wait_signal(dq->dsp_handle);
      const int rj = rc == 0 ? pthread_timedjoin_np(dq->receive_signal_thread, &ret, &ts) : -1;
      if (rc == 0 && rj == 0) {
        joined++;
      } else {
        failed++;
        fprintf(stderr, "libcdsprpc: exit: domain %d: cancel 0x%x, join %d\n", d, (unsigned)rc, rj);
      }
    }
  }
  if (joined || failed) {
    fprintf(stderr, "libcdsprpc: exit: signal-wait threads joined %d, not joined %d\n", joined, failed);
  }
  qm_stats();
}

static void qm_stats(void) {
  if (qm_threads > 0 && getenv("DSPQUEUE_QM_STATS")) {
    fprintf(stderr, "qm-async: calls/waited: queue close %lu/%lu, munmap %lu/%lu, handle close %lu/%lu, mmap %lu/%lu, other invoke %lu/%lu\n",
            qm_calls[0], qm_waits[0], qm_calls[1], qm_waits[1], qm_calls[2], qm_waits[2], qm_calls[3], qm_waits[3], qm_calls[4], qm_waits[4]);
  }
}
'''
s = s.replace(anchor, anchor + helper)

w = '''  if (getenv("DSPQUEUE_QUEUE_MONITOR")) {
    int32_t num_read = 0;
    AEEResult mErr = dspqueue_rpc_queue_monitor(dq->dsp_handle, q->dsp_id, &num_read);'''
assert s.count(w) == 1
s = s.replace(w, '''  if (getenv("DSPQUEUE_QUEUE_MONITOR") && qm_async()) {
    qm_submit(dq->dsp_handle, q->dsp_id);
  } else if (getenv("DSPQUEUE_QUEUE_MONITOR")) {
    int32_t num_read = 0;
    AEEResult mErr = dspqueue_rpc_queue_monitor(dq->dsp_handle, q->dsp_id, &num_read);''')

r = '''  while (1) {
    FARF(LOW, "Queue %u wait packet", (unsigned)q->id);
    VERIFY((nErr = wait_signal_locked(q, DSPQUEUE_SIGNAL_RESP_PACKET,
                                      timeout_ts)) == 0);
    FARF(LOW, "Queue %u got packet", (unsigned)q->id);
    nErr =
        dspqueue_read_noblock(queue, flags, max_buffers, num_buffers, buffers,
                              max_message_length, message_length, message);
    if (nErr != AEE_EWOULDBLOCK) {
      // Have a packet or got an error
      goto bail;
    }
  }

bail:
  if (waiting) {
    atomic_fetch_sub(wait_count, 1);
    cache_flush_word(wait_count);
  }
  pthread_mutex_unlock(&q->packet_mutex);
  return nErr;
}
'''
assert s.count(r) == 1
poll = '''  if (qm_async()) {
    // IP-540: in Queue Monitor mode no signal reaches the host; the DSP writes the response while a helper's
    // queue_monitor call is in flight, so poll for it.
    unsigned spins = 0;
    for (;;) {
      nErr =
          dspqueue_read_noblock(queue, flags, max_buffers, num_buffers, buffers,
                                max_message_length, message_length, message);
      if (nErr != AEE_EWOULDBLOCK) {
        goto bail;
      }
      if (q->packet_mask & 2) {
        nErr = AEE_EINTERRUPTED;
        goto bail;
      }
      if (timeout_ts) {
        struct timespec now;
        clock_gettime(CLOCK_REALTIME, &now);
        if (now.tv_sec > timeout_ts->tv_sec ||
            (now.tv_sec == timeout_ts->tv_sec && now.tv_nsec >= timeout_ts->tv_nsec)) {
          nErr = AEE_EEXPIRED;
          goto bail;
        }
      }
      pthread_mutex_unlock(&q->packet_mutex);
      if (++spins < 50000) {
        sched_yield();
      } else {
        usleep(200);
      }
      pthread_mutex_lock(&q->packet_mutex);
    }
  }

'''
s = s.replace(r, poll + r)

x = "    if (signal == -1) {\n      // Exit\n      assert(dq->num_queues == 0);\n      return NULL;\n    }\n"
assert s.count(x) == 1
s = s.replace(x, "    if (signal == -1) {\n      // Exit\n      assert(dq->num_queues == 0 || qm_exiting);\n      return NULL;\n    }\n")

c = '''  errno = 0;
  VERIFYC(q, AEE_EBADPARM);

  if (q->mdq.is_mdq) {
    // Recursively call 'dspqueue_close' on each individual queue
    return dspqueue_multidomain_close(q, true);
  }
'''
assert s.count(c) == 1
s = s.replace(c, c + "  qm_drain(QM_SITE_QUEUE_CLOSE);\n  qm_stats();\n")
open(p, "w").write(s)
print("patched", p)

# unmap and handle close wait for the helper threads
p = root + "/src/fastrpc_mem.c"
s = open(p).read()
assert "dspqueue_qm_drain" not in s
a = "int fastrpc_munmap(int domain, int fd, void *vaddr, size_t length) {\n  int nErr = 0, dev = -1, iocErr = 0, locked = 0, ref = 0;\n  struct static_map *mNode = NULL;\n  QNode *pn, *pnn;\n"
assert s.count(a) == 1
s = s.replace(a, "void dspqueue_qm_drain_munmap(int fd, size_t length);\n\n" + a + "\n  dspqueue_qm_drain_munmap(fd, length); // IP-540: no unmap while a queue_monitor call is in flight\n")
a = "int fastrpc_mmap(int domain, int fd, void *vaddr, int offset, size_t length,\n                 enum fastrpc_map_flags flags) {\n  int nErr = 0, attrs = 0;\n  uint64_t vaddrout = 0;\n"
assert s.count(a) == 1
s = s.replace(a, "void dspqueue_qm_drain_mmap(int fd, size_t length);\n\n" + a + "\n  dspqueue_qm_drain_mmap(fd, length); // IP-540: no map while a queue_monitor call is in flight\n")
open(p, "w").write(s)
print("patched", p)

p = root + "/src/fastrpc_apps_user.c"
s = open(p).read()
assert "dspqueue_qm_drain" not in s
import re
m = re.search(r"\nint remote_handle64_close\(remote_handle64 h(?:andle)?\) \{\n", s)
assert m, "remote_handle64_close not found"
s = s[:m.start()] + "\nvoid dspqueue_qm_drain_handle_close(void);\n" + m.group(0) + "  dspqueue_qm_drain_handle_close(); // IP-540: no handle close while a queue_monitor call is in flight\n" + s[m.end():]
a = "int remote_handle64_invoke(remote_handle64 local, uint32_t sc,\n                           remote_arg *pra) {\n"
assert s.count(a) == 1
s = s.replace(a, "void dspqueue_qm_drain_invoke(remote_handle64 h, uint32_t sc);\n\n" + a + "  dspqueue_qm_drain_invoke(local, sc); // IP-540: no call on another handle while a queue_monitor call is in flight\n")
open(p, "w").write(s)
print("patched", p)
