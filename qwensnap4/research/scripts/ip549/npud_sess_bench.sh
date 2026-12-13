#!/usr/bin/env bash
# IP-549 step 8c: runs npud_sess_bench on a Snap whose lane and test server are stopped.
# Four cases: the stacks in session 0 or in an extra session, alone or in turns with a plain product in session 0.
# usage: npud_sess_bench.sh [K experts, default 100] [P pairs, default 1600] [runs, default 40]
set -uo pipefail
H=~/inference/ip549; D=~/inference/qwen4-lane; L=~/inference/q9b-handoff
K=${1:-100}; P=${2:-1600}; R=${3:-40}; S=$D/run/npud-bench.sock
pgrep -x npud >/dev/null && { echo "npud runs already"; exit 1; }
one() { # <devices> <hot devices or ""> <alt or "">
  ( export LD_LIBRARY_PATH="$D/fastrpc:$L/fastrpc/lib:$L/npu/lib" ADSP_LIBRARY_PATH="$L/npu/lib;/usr/lib/dsp/cdsp"
    export DSPQUEUE_QUEUE_MONITOR=async:1 GGML_HEXAGON_POWER_MODE=sustained_high_performance GGML_HEXAGON_MBUF=256,256
    export GGML_HEXAGON_DEVICES="$1" NPUD_MAX_MB=3000 ${EXTRA_ENV:-}
    [ -n "$2" ] && export NPUD_HOT_DEVICES="$2"
    exec "$H/npud/npud" "$S" HTP0:0 ) >> "$H/ab/npud-bench.log" 2>&1 &
  for _ in $(seq 100); do [ -S "$S" ] && break; sleep 0.1; done
  "$H/npud/npud_sess_bench" "$S" "$K" "$P" "$R" $3
  for _ in $(seq 150); do pgrep -x npud >/dev/null || break; sleep 0.2; done
  sleep 30   # a new DSP session directly after the last one closed can fail to open
}
one HTP0:0 "" ""
one HTP0:0 "" alt
one HTP0:0,HTP0:1 HTP0:1 ""
one HTP0:0,HTP0:1 HTP0:1 alt
grep -a "mapping failed\|what()" "$H/ab/npud-bench.log" | tail -3
