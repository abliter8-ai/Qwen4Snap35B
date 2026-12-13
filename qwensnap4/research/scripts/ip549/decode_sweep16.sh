#!/usr/bin/env bash
# IP-549 decode step 16: thread settings of the served build on a Snap whose lane is stopped. Run ON the Snap, detached.
# Arms (decode_prof.sh each: greedy panel twice, node profile): control, OpenMP active wait, OpenMP threads bound to
# cores, 6 and 7 decode threads (-tb 8 keeps prompt blocks on 8), control again.
# Output ~/inference/ip549/decode/s16-*.out and s16.sum; marker S16-DONE.
set -uo pipefail
cd ~/inference/ip549; rm -f decode/S16-DONE decode/s16.sum
run() { local a=$1; shift; bash decode_prof.sh "s16-$a" "$@"; sleep 30; echo "$a $(grep median_tps decode/s16-$a.out)" >> decode/s16.sum; }
run c1
run active OMP_WAIT_POLICY=ACTIVE
run bind OMP_PROC_BIND=close OMP_PLACES=cores
run t6 QWEN4_EXTRA_ARGS="-t 6"
run t7 QWEN4_EXTRA_ARGS="-t 7"
run c2
touch decode/S16-DONE
