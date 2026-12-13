#!/usr/bin/env bash
# IP-549 step 11: runs npud_proc_bench on a Snap whose lane and test server are stopped: two coprocessor processes,
# products in one of them and in turns.   usage: npud_proc_bench.sh [K experts, default 100] [P pairs, default 1600] [runs, default 30]
# NPUD=<coprocessor binary> (default ~/inference/ip549/engine/bin-0009/npud). Output: one JSON line; log ab/npud-bench.log
set -uo pipefail
H=~/inference/ip549; D=~/inference/qwen4-lane; L=~/inference/q9b-handoff
K=${1:-100}; P=${2:-1600}; R=${3:-30}; NPUD=${NPUD:-$H/engine/bin-0009/npud}
pgrep -x npud >/dev/null && { echo "npud runs already"; exit 1; }
[ -x "$H/npud/npud_proc_bench" ] || gcc -O2 -Wall -o "$H/npud/npud_proc_bench" "$H/npud_proc_bench.c" -I"$H"
for s in A B; do
  ( export LD_LIBRARY_PATH="$D/fastrpc:$L/fastrpc/lib:$L/npu/lib" ADSP_LIBRARY_PATH="$L/npu/lib;/usr/lib/dsp/cdsp"
    export DSPQUEUE_QUEUE_MONITOR=async:1 GGML_HEXAGON_POWER_MODE=sustained_high_performance GGML_HEXAGON_MBUF=256,256
    export GGML_HEXAGON_DEVICES=HTP0:0 NPUD_MAX_MB=3000 ${EXTRA_ENV:-}
    exec "$NPUD" "$D/run/npud-bench-$s.sock" HTP0:0 ) >> "$H/ab/npud-bench.log" 2>&1 &
done
for _ in $(seq 100); do [ -S "$D/run/npud-bench-A.sock" ] && [ -S "$D/run/npud-bench-B.sock" ] && break; sleep 0.1; done
"$H/npud/npud_proc_bench" "$D/run/npud-bench-A.sock" "$D/run/npud-bench-B.sock" "$K" "$P" "$R"
for _ in $(seq 300); do pgrep -x npud >/dev/null || break; sleep 0.2; done
grep -a "mapping failed\|what()\|refused" "$H/ab/npud-bench.log" | tail -3
