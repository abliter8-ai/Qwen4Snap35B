#!/usr/bin/env bash
# IP-549 step 8: one prefill arm of a test build on a Snap whose lane is stopped (test port 18091).
# Starts the build with the caller's environment, checks that the NPU coprocessor is in use, runs the real 13K prefill,
# stops the server. A start less than 30 s after the last DSP session closed can fail to open its session, so it waits.
# usage: [QWEN4_BIN=<bin dir>] [QWEN4_EXTRA_ARGS=...] [VAR=value ...] prefill_arm.sh <arm> [repeats, default 2]
#   ARM_KEEP=1 leaves the server up.   ARM_NONPU=1 accepts a start without the coprocessor.
set -uo pipefail
H=~/inference/ip549; cd "$H"; arm=$1; reps=${2:-2}; O=$H/ab/$arm; mkdir -p "$O"
L=~/inference/qwen4-lane/logs
export QWEN4_SERVE=${QWEN4_SERVE:-$HOME/inference/qwen4-lane/serve.sh} QWEN4_BIN=${QWEN4_BIN:-$H/engine/bin}
for _ in $(seq 300); do pgrep -x npud >/dev/null || break; sleep 0.2; done
age=$(( $(date +%s) - $(stat -c %Y "$L/npud.log" 2>/dev/null || echo 0) )); [ "$age" -lt 30 ] && sleep $((30 - age))
bash test_server.sh start > "$O/start.out" 2>&1 < /dev/null
if ! grep -q "ip540: .* weights on the NPU" "$L/ip549-test.log" && [ -z "${ARM_NONPU:-}" ]; then
  echo "arm $arm: the NPU coprocessor is not in use, stop"; bash test_server.sh stop > "$O/stop.out" 2>&1 < /dev/null; exit 1
fi
grep -h "weights on the NPU" "$L/ip549-test.log" | tail -1
python3 prefill_probe.py 18091 "$reps" | tee "$O/prefill.jsonl"
# A coprocessor that failed in mid session (a buffer that does not map) leaves the DSP in a state where later sessions
# fail too (10 December: every start after it ran on the CPU until the host was restarted). Exit 3 stops a sweep.
off=0; grep -q "NPU coprocessor off" "$L/ip549-test.log" && { off=3; echo "arm $arm: THE NPU COPROCESSOR WENT OFF IN THIS RUN - restart the host before the next NPU test"; }
grep -ah "hot experts: \|dispatches, " "$L/ip549-test.log" | tail -2 | cut -c1-260 > "$O/npu-stats.txt"
[ -n "${ARM_KEEP:-}" ] || { bash test_server.sh stop > "$O/stop.out" 2>&1 < /dev/null; tail -1 "$O/stop.out"; grep -ah "hot experts: \|dispatches, " "$L/ip549-test.log" | tail -2 | cut -c1-260 | tee "$O/npu-stats.txt"; }
exit $off
