#!/usr/bin/env python3
"""IP-549 step 13: a time trace of the DSP queue in the IP-540 libcdsprpc (on top of apply_qm_async.py and apply_qm_poll.py, with or without apply_qm_skip.py).
usage: apply_qm_trace.py <fastrpc source root>

DSPQUEUE_QM_TRACE=<n>: the first n events go to stderr, one line each, with the monotonic time in milliseconds:
  write   a request packet is in the queue and its queue_monitor call is submitted
  kick>   a helper thread starts the queue_monitor call
  kick<   the call returns (the number of packets the DSP read)
  reply   dspqueue_read has the response (the number of polls)
Test library only: it is not served."""
import sys

root = sys.argv[1].rstrip("/")
p = root + "/src/dspqueue/dspqueue_cpu.c"
s = open(p).read()
assert "qm_tr_log" not in s

def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:60], s.count(old))
    s = s.replace(old, new)

rep("static unsigned qm_head = 0, qm_tail = 0;\n",
    "static unsigned qm_head = 0, qm_tail = 0;\n"
    "// IP-549: time trace (see apply_qm_trace.py)\n"
    "static long qm_tr_left = -1;\n"
    "static void qm_tr_log(const char *what, long v) {\n"
    "  if (qm_tr_left < 0) { const char *e = getenv(\"DSPQUEUE_QM_TRACE\"); qm_tr_left = e ? atol(e) : 0; }\n"
    "  if (qm_tr_left <= 0) return;\n"
    "  qm_tr_left--;\n"
    "  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);\n"
    "  fprintf(stderr, \"qm-tr: %ld.%03ld %s %ld\\n\", (long)(ts.tv_sec % 100000) * 1000 + ts.tv_nsec / 1000000, (ts.tv_nsec / 1000) % 1000, what, v);\n"
    "}\n")
rep("    int32_t num_read = 0;\n    (void)dspqueue_rpc_queue_monitor(h, qid, &num_read);\n    pthread_mutex_lock(&qm_mutex);\n",
    "    int32_t num_read = 0;\n    qm_tr_log(\"kick>\", 0);\n    (void)dspqueue_rpc_queue_monitor(h, qid, &num_read);\n    qm_tr_log(\"kick<\", num_read);\n    pthread_mutex_lock(&qm_mutex);\n")
rep("  if (getenv(\"DSPQUEUE_QUEUE_MONITOR\") && qm_async()) {\n    qm_submit(dq->dsp_handle, q->dsp_id);\n",
    "  if (getenv(\"DSPQUEUE_QUEUE_MONITOR\") && qm_async()) {\n    qm_submit(dq->dsp_handle, q->dsp_id);\n    qm_tr_log(\"write\", 0);\n")
rep("      if (nErr != AEE_EWOULDBLOCK) {\n        goto bail;\n      }\n      if (q->packet_mask & 2) {",
    "      if (nErr != AEE_EWOULDBLOCK) {\n        qm_tr_log(\"reply\", (long)spins);\n        goto bail;\n      }\n      if (q->packet_mask & 2) {")
open(p, "w").write(s)
print("queue trace added")
