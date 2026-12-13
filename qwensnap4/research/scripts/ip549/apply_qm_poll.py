#!/usr/bin/env python3
"""IP-549 step 12: how the IP-540 libcdsprpc waits for a response of the DSP queue (on top of apply_qm_async.py).
usage: apply_qm_poll.py <fastrpc source root>

In Queue Monitor mode no signal reaches the host, so dspqueue_read polls. The IP-540 loop calls sched_yield() between
polls. That is the right wait when the host's cores are idle (dense products: the reply is seen 0.09 ms after the DSP
ends). During a hot expert dispatch the engine's 8 threads are at work: a yield then gives the core away for a
scheduler slice, the reply is seen 2 to 3 ms late, and the polling thread takes half of one core from the engine.

DSPQUEUE_QM_POLL_US=<n> (n > 0): poll, then sleep n microseconds (timer slack 1 us), from the first poll.
The exported variable dspqueue_qm_poll_us holds the value: a program can set it for each call (0: yield, as before)."""
import sys

root = sys.argv[1].rstrip("/")
p = root + "/src/dspqueue/dspqueue_cpu.c"
s = open(p).read()
assert "dspqueue_qm_poll_us" not in s

old = '''      pthread_mutex_unlock(&q->packet_mutex);
      if (++spins < 50000) {
        sched_yield();
      } else {
        usleep(200);
      }
      pthread_mutex_lock(&q->packet_mutex);
'''
new = '''      pthread_mutex_unlock(&q->packet_mutex);
      if (dspqueue_qm_poll_us < 0) {
        const char *e = getenv("DSPQUEUE_QM_POLL_US");
        dspqueue_qm_poll_us = e ? atoi(e) : 0;
        if (dspqueue_qm_poll_us < 0) dspqueue_qm_poll_us = 0;
      }
      if (dspqueue_qm_poll_us > 0) {
        // IP-549: sleep between polls; the cores are busy, and a thread that wakes is scheduled at once
        static __thread int slack_set = 0;
        if (!slack_set) { slack_set = 1; prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0); }
        struct timespec ts = { 0, (long) dspqueue_qm_poll_us * 1000L };
        nanosleep(&ts, NULL);
      } else if (++spins < 50000) {
        sched_yield();
      } else {
        usleep(200);
      }
      pthread_mutex_lock(&q->packet_mutex);
'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
a = "// IP-540: asynchronous queue_monitor pump (see apply_qm_async.py).\n"
assert s.count(a) == 1
s = s.replace(a, a + "// IP-549: microseconds of sleep between two polls for a response (0: sched_yield; -1: read DSPQUEUE_QM_POLL_US)\n"
                     "__attribute__((visibility(\"default\"))) int dspqueue_qm_poll_us = -1;\n")
inc = "#include <sched.h>\n"
assert s.count(inc) == 1
s = s.replace(inc, inc + "#include <sys/prctl.h>\n")
open(p, "w").write(s)
print("dspqueue_read: DSPQUEUE_QM_POLL_US added")
