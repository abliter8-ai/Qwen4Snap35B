#!/usr/bin/env python3
"""IP-549 step 13: the IP-540 libcdsprpc makes no queue_monitor call for an empty request queue
(on top of apply_qm_async.py and apply_qm_poll.py; apply_qm_trace.py goes on top of this one).
usage: apply_qm_skip.py <fastrpc source root>

Each dspqueue_write submits one queue_monitor call. A call in flight serves every packet that arrives until the queue
is idle for 10.6 ms, so the calls of those packets stay in the ring. When the call returns, the helper thread starts
the next one at once, with an empty queue. The DSP then waits 10.6 ms and returns 0, and it does not see a packet
that arrives in that time (measured 11 December with apply_qm_trace.py: write at 3.5 ms into such a call, response
7.0 ms late). A product that follows 11 to 21 ms after the last one is 7 to 8 ms late: in the Qwen4 lane that is each
ssm_out product (360 in a 13K prompt) and a part of the expert dispatches.

Now the helper thread reads the request queue before each call and drops the call when the DSP has read every packet.
A packet that is written after that test has its own call in the ring.
DSPQUEUE_QM_SKIP_EMPTY=0 keeps the old behaviour. DSPQUEUE_QM_STATS prints the number of dropped calls."""
import sys

root = sys.argv[1].rstrip("/")
p = root + "/src/dspqueue/dspqueue_cpu.c"
s = open(p).read()
assert "qm_req_pending" not in s and "qm_tr_log" not in s

def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:60], s.count(old))
    s = s.replace(old, new)

rep("static struct { remote_handle64 h; uint64_t qid; } qm_ring[QM_RING];\n",
    "static struct { remote_handle64 h; uint64_t qid; void *q; } qm_ring[QM_RING];\n"
    "// IP-549: no call for an empty request queue (see apply_qm_skip.py)\n"
    "static int qm_req_pending(void *qv);\n"
    "static int qm_skip_empty = -1;\n"
    "static unsigned long qm_made = 0, qm_dropped = 0;\n")
rep("    remote_handle64 h = qm_ring[qm_tail % QM_RING].h;\n    uint64_t qid = qm_ring[qm_tail % QM_RING].qid;\n    qm_tail++;\n    qm_inflight++;\n",
    "    remote_handle64 h = qm_ring[qm_tail % QM_RING].h;\n    uint64_t qid = qm_ring[qm_tail % QM_RING].qid;\n    void *qp = qm_ring[qm_tail % QM_RING].q;\n    qm_tail++;\n"
    "    if (qm_skip_empty < 0) {\n      const char *e = getenv(\"DSPQUEUE_QM_SKIP_EMPTY\");\n      qm_skip_empty = e ? atoi(e) != 0 : 1;\n    }\n"
    "    if (qm_skip_empty && qp && !qm_req_pending(qp)) {\n"
    "      // the call in flight before this one served the packet\n"
    "      qm_dropped++;\n"
    "      if (qm_inflight == 0 && qm_head == qm_tail) {\n        pthread_cond_broadcast(&qm_idle_cond);\n      }\n"
    "      continue;\n    }\n"
    "    qm_made++;\n    qm_inflight++;\n")
rep("static void qm_submit(remote_handle64 h, uint64_t qid) {\n", "static void qm_submit(remote_handle64 h, uint64_t qid, void *q) {\n")
rep("    qm_ring[qm_head % QM_RING].qid = qid;\n    qm_head++;\n", "    qm_ring[qm_head % QM_RING].qid = qid;\n    qm_ring[qm_head % QM_RING].q = q;\n    qm_head++;\n")
rep("    qm_submit(dq->dsp_handle, q->dsp_id);\n", "    qm_submit(dq->dsp_handle, q->dsp_id, q);\n")
rep("            qm_calls[0], qm_waits[0], qm_calls[1], qm_waits[1], qm_calls[2], qm_waits[2], qm_calls[3], qm_waits[3], qm_calls[4], qm_waits[4]);\n",
    "            qm_calls[0], qm_waits[0], qm_calls[1], qm_waits[1], qm_calls[2], qm_waits[2], qm_calls[3], qm_waits[3], qm_calls[4], qm_waits[4]);\n"
    "    fprintf(stderr, \"qm-async: queue_monitor calls made %lu, dropped for an empty queue %lu\\n\", qm_made, qm_dropped);\n")
# the test, after the helper that reads the queue positions
a = "static void get_queue_state_read(void *memory,\n"
assert s.count(a) == 1
s = s.replace(a,
    "// IP-549: 1 when the request queue holds a packet that the DSP has not read\n"
    "static int qm_req_pending(void *qv) {\n"
    "  struct dspqueue *q = (struct dspqueue *)qv;\n"
    "  uint32_t r = 0, w = 0;\n"
    "  get_queue_state_write(q->header, &q->header->req_queue, NULL, &r, &w);\n"
    "  return r != w;\n"
    "}\n\n" + a)
open(p, "w").write(s)
print("queue_monitor: no call for an empty queue")
