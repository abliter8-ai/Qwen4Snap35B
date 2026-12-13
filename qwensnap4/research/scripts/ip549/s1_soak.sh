#!/usr/bin/env bash
# IP-549 step 8e: restart soak of the prefill candidate on a Snap whose lane is stopped (test port 18091).
# Each cycle: start the candidate, one prefill of the real 13K text, stop. A cycle fails when the NPU coprocessor is not
# in use or goes off. After every 5th cycle the DSP mapping probe runs (3,570 MiB on a sound host). Then load rounds on
# one start: two 13K prefills and the greedy and thinking decode panels per round (lane_ab.sh).
# usage: s1_soak.sh [cycles, default 20] [load rounds, default 5]     Output: ab/soak8/soak.txt, end marker ab/SOAK8-DONE
# SOAK_ENV gives the environment of the candidate (default: the step 8 candidate) and SOAK_DIR the output directory.
set -uo pipefail
H=~/inference/ip549; cd "$H"; O=${SOAK_DIR:-ab/soak8}; mkdir -p "$O"; L=~/inference/q9b-handoff; rm -f ab/SOAK8-DONE
S1=${SOAK_ENV:-"QWEN4_HOT_FILE=$H/hot-usage.tsv QWEN4_HOT_TYPE=auto QWEN4_HOT_MB=900 NPUD_MAX_MB=2800 IP540_HOT_MAX_K=128"}
probe() {
  for _ in $(seq 150); do pgrep -x npud >/dev/null || break; sleep 0.2; done; sleep 30
  local r; r=$(LD_LIBRARY_PATH="$L/fastrpc/lib:$L/npu/lib" ADSP_LIBRARY_PATH="$L/npu/lib;/usr/lib/dsp/cdsp" timeout -s TERM 90 ~/ip465-hexagon/probe/iova-probe 255 0 64 2>&1 | sed -n 's/^RESULT.* = \([0-9]*\) MiB$/\1/p')
  echo "$(date -u +%T) probe after $1: ${r:-none} MiB" | tee -a "$O/soak.txt"
}
: > "$O/soak.txt"; bad=0
for c in $(seq 1 "${1:-20}"); do
  env $S1 bash prefill_arm.sh "soak8-$c" 1 > "$O/cycle-$c.out" 2>&1; rc=$?
  echo "$(date -u +%T) cycle $c rc=$rc $(grep -ao '"prompt_tps": [0-9.]*' "$O/cycle-$c.out" | tr '\n' ' ') $(grep -ao 'hot experts: [0-9]* dispatches, [0-9]* pairs per dispatch' "$O/cycle-$c.out" | head -1)" | tee -a "$O/soak.txt"
  [ "$rc" != 0 ] && { echo "STOP: cycle $c failed" | tee -a "$O/soak.txt"; bad=1; break; }
  [ $((c % 5)) = 0 ] && probe "cycle $c"
done
if [ "$bad" = 0 ]; then
  env $S1 ARM_KEEP=1 bash prefill_arm.sh soak8-load 1 > "$O/load-start.out" 2>&1 || bad=1
  for r in $(seq 1 "${2:-5}"); do
    [ "$bad" = 0 ] || break
    bash lane_ab.sh "soak8-load-$r" greedy,think > "$O/load-$r.out" 2>&1
    echo "$(date -u +%T) load round $r $(grep -ao '"prompt_tps": [0-9.]*' "$O/load-$r.out" | tr '\n' ' ') $(grep -ao '"greedy": [0-9.]*' "$O/load-$r.out") $(grep -ao '"think": [0-9.]*' "$O/load-$r.out") off=$(grep -ac 'NPU coprocessor off' ~/inference/qwen4-lane/logs/ip549-test.log) avail=$(free -m | awk 'NR==2{print $7}')MiB" | tee -a "$O/soak.txt"
  done
  bash test_server.sh stop > "$O/load-stop.out" 2>&1 < /dev/null
  grep -ah "hot experts: \|dispatches, " ~/inference/qwen4-lane/logs/ip549-test.log | tail -2 | cut -c1-230 | tee -a "$O/soak.txt"
  probe "the load rounds"
fi
date -u +%T | tee -a "$O/soak.txt"; touch ab/SOAK8-DONE
