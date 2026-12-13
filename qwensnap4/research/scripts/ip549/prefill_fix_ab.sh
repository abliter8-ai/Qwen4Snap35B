#!/usr/bin/env bash
# IP-549 step 8a: A/B of the prompt output-head fix on a Snap whose lane is stopped. The two arms use the same test
# binary (engine_test_build.sh): arm "old" sets IP549_PROMPT_HEAD=1 (the served behaviour), arm "new" does not.
# Each arm: fixed greedy replies (prefill_exact.py), then two 13K prefills and the greedy and thinking panels (lane_ab.sh).
# usage: prefill_fix_ab.sh [arms, default "old new"]    Output: ~/inference/ip549/ab/fix-<arm>/, end marker ab/FIX-AB-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; export QWEN4_SERVE=$H/serve_test.sh QWEN4_BIN=$H/engine/bin
for arm in ${1:-old new}; do
  O=$H/ab/fix-$arm; mkdir -p "$O"
  if [ "$arm" = old ]; then export IP549_PROMPT_HEAD=1; else unset IP549_PROMPT_HEAD; fi
  echo "== arm $arm $(date -u +%T)"
  bash test_server.sh start > "$O/start.out" 2>&1 < /dev/null; tail -2 "$O/start.out"
  grep -q "ip540: .* weights on the NPU" ~/inference/qwen4-lane/logs/ip549-test.log || { echo "arm $arm: the NPU coprocessor is not in use, stop"; bash test_server.sh stop > "$O/stop.out" 2>&1 < /dev/null; exit 1; }
  grep -h "ip549_hidden_rows_without_logits" ~/inference/qwen4-lane/logs/ip549-test.log | tail -1
  python3 prefill_exact.py 18091 "$O/exact.json" | tee "$O/exact.out"
  grep -h "ip549_hidden_rows_without_logits" ~/inference/qwen4-lane/logs/ip549-test.log | tail -1
  bash lane_ab.sh "fix-$arm" greedy,think
  bash test_server.sh stop > "$O/stop.out" 2>&1 < /dev/null; tail -2 "$O/stop.out"
  sleep 30   # a new DSP session directly after the last one closed can fail to open
done
[ -f ab/fix-old/exact.json ] && [ -f ab/fix-new/exact.json ] && python3 prefill_exact.py --diff ab/fix-old/exact.json ab/fix-new/exact.json
date -u +%T; touch ab/FIX-AB-DONE
