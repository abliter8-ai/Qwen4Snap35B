#!/usr/bin/env bash
# IP-549 step 8c: how much DSP mapping room does one NPU session leave behind? Run on a Snap after a restart, with the
# lane and the test server stopped. The IP-465 probe maps 255 MiB chunks in one DSP session until a chunk fails
# (3,570 MiB on a clean host). Between probes this script runs one session of each kind (start, one 13K prefill, stop).
# usage: dsp_leak.sh     Output: ab/dsp-leak.txt
set -uo pipefail
H=~/inference/ip549; cd "$H"; L=~/inference/q9b-handoff; O=ab/dsp-leak.txt
probe() {
  for _ in $(seq 150); do pgrep -x npud >/dev/null || break; sleep 0.2; done; sleep 30
  local r; r=$(LD_LIBRARY_PATH="$L/fastrpc/lib:$L/npu/lib" ADSP_LIBRARY_PATH="$L/npu/lib;/usr/lib/dsp/cdsp" timeout -s TERM 90 ~/ip465-hexagon/probe/iova-probe 255 0 64 2>&1 | sed -n 's/^RESULT.* = \([0-9]*\) MiB$/\1/p')
  echo "$(date -u +%T) probe after ${1}: ${r:-none} MiB" | tee -a "$O"
  sleep 30
}
HOT="QWEN4_HOT_FILE=$H/hot-usage.tsv QWEN4_HOT_TYPE=auto QWEN4_HOT_MB=1200 NPUD_MAX_MB=3000 IP540_HOT_MAX_K=128"
: > "$O"
probe "the restart"; probe "a second probe"
QWEN4_BIN=$H/engine/bin-0006 bash prefill_arm.sh leak-served 1 | grep -a prefill; probe "one session of the served coprocessor (1.8 GB)"
bash prefill_arm.sh leak-new 1 | grep -a prefill; probe "one session of the new coprocessor, no hot experts (1.8 GB)"
env $HOT bash prefill_arm.sh leak-hot1 1 | grep -a prefill; probe "one session with hot experts (3.0 GB)"
env $HOT bash prefill_arm.sh leak-hot2 1 | grep -a prefill; probe "a second session with hot experts"
env $HOT bash ppl.sh leak-ppl | cut -c1-100; probe "one perplexity session with hot experts"
date -u +%T; touch ab/LEAK-DONE
