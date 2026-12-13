#!/usr/bin/env bash
# IP-549 step 12: one arm with the serving profile where the coprocessor threads get a scheduling class before the
# first prefill. usage: rt_arm.sh start <arm>   (then set the class as root)   |   rt_arm.sh run <arm> [reps]
set -uo pipefail
H=~/inference/ip549; cd "$H"; arm=$2; O=$H/ab/$arm; mkdir -p "$O"; L=~/inference/qwen4-lane/logs
export QWEN4_BIN=$HOME/inference/qwen4-lane/bin QWEN4_SERVE=$H/serve_poll.sh QWEN4_FASTRPC=$H/fastrpc-poll
case "$1" in
  start)
    for _ in $(seq 300); do pgrep -x npud >/dev/null || break; sleep 0.2; done
    age=$(( $(date +%s) - $(stat -c %Y "$L/npud.log" 2>/dev/null || echo 0) )); [ "$age" -lt 30 ] && sleep $((30 - age))
    bash test_server.sh start > "$O/start.out" 2>&1 < /dev/null; tail -1 "$O/start.out"; pgrep -x npud | tr '\n' ' ' ;;
  run)
    for p in $(pgrep -x npud); do chrt -p "$p" | tail -1; done | tee "$O/class.txt"
    python3 prefill_probe.py 18091 "${3:-3}" | tee "$O/prefill.jsonl"
    bash test_server.sh stop > "$O/stop.out" 2>&1 < /dev/null
    grep -ah "hot experts: \|dispatches, " "$L/ip549-test.log" | tail -2 | cut -c1-260 | tee "$O/npu-stats.txt"
    grep -ac "NPU coprocessor off" "$L/ip549-test.log" ;;
esac
