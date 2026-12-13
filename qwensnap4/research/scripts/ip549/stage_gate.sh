#!/usr/bin/env bash
# IP-549: gate of a pinned build (~/inference/qwen4-lane/$STAGE, default stage-ip549c) on the test port 18091, before it serves.
# Run ON a Snap whose lane is stopped. It starts the stage's own serve.sh with its defaults (two coprocessor processes,
# 3,500 MB of experts), so the start script is tested too.
# 1. tiny prompts first (fresh start): the same bytes as the tested candidate (ab/tiny-first-cand.json)
# 2. two 13K prefills with the greedy and thinking decode panels   3. the lane qualification   4. memory, NPU state
# usage: stage_gate.sh     Output: ab/stage-gate/, end marker ab/STAGE-GATE-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/stage-gate; mkdir -p "$G"; S=~/inference/qwen4-lane/${STAGE:-stage-ip549c}
LOG=~/inference/qwen4-lane/logs/ip549-test.log
age=$(( $(date +%s) - $(stat -c %Y ~/inference/qwen4-lane/logs/npud.log 2>/dev/null || echo 0) )); [ "$age" -lt 30 ] && sleep $((30 - age))
QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc bash test_server.sh start > "$G/start.out" 2>&1 < /dev/null
grep -ah "weights on the NPU\|hot experts" "$LOG" | cut -c1-240 | tee "$G/npu-start.txt"
grep -q "ip540: .* weights on the NPU" "$LOG" || { echo "the NPU coprocessor is not in use: stop"; bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null; touch ab/STAGE-GATE-DONE; exit 3; }
tr '\0' '\n' < /proc/$(pgrep -f "/llama-s[e]rver .*--port 18091" | head -1)/environ | grep "^IP540_HOT\|^IP543" | tr '\n' ' ' | tee "$G/env.txt"; echo
python3 tiny_prompt.py 18091 "$G/tiny.json"
python3 tiny_prompt.py --diff ab/tiny-first-cand.json "$G/tiny.json" | tee "$G/tiny-diff.out"
bash lane_ab.sh stage-gate-ab greedy,think
cp ab/stage-gate-ab/run.out ab/stage-gate-ab/prefill.jsonl "$G/" 2>/dev/null
( cd ~/inference/qwen4-lane/qual && python3 qualify_test_port.py "$G/qual.json" > "$G/qual.out" 2>&1; tail -8 "$G/qual.out" )
free -m | sed -n 2p | tee "$G/memory.txt"
echo "NPU coprocessor off: $(grep -ac 'NPU coprocessor off' "$LOG")" | tee "$G/off.txt"
bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null; tail -1 "$G/stop.out"
grep -ah "hot experts: \|dispatches, " "$LOG" | tail -2 | cut -c1-260 | tee "$G/npu-stats.txt"
date -u +%T; touch ab/STAGE-GATE-DONE
