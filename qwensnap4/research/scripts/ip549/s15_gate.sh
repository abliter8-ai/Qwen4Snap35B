#!/usr/bin/env bash
# IP-549 decode pass, step 15: gate of the pinned stage with patch 0015 (~/inference/qwen4-lane/stage-ip549g) on a
# Snap whose lane is stopped (test port 18091). Run ON the Snap, detached. Patch 0015 changes only the draft head's
# output table, and only with IP549_DRAFT_VOCAB set; every draft is verified by the main model with the full table.
# 1. The 12 fixed greedy replies (draft controller and sampled drafts off): the new build without the variable gives
#    the same bytes as the served build (ab/s14gate/exact-new.json), and with the variable the same text.
# 2. Output distribution of sampled drafts (exact2 panel, 500 samples of eight random digits, temperature 1.0): the
#    served build and the cut table, for exact2_check.py on a workstation (needs scipy).
# 3. stage_gate.sh with the variable set: tiny prompts, two 13K prefills, greedy and thinking decode panels, lane
#    qualification, memory, NPU state.
# The stage's serve.sh reads draft-vocab.txt from the lane folder, so each arm names the table itself.
# usage: s15_gate.sh     Output: ab/s15gate/, end marker ab/S15-GATE-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s15gate; mkdir -p "$G"; rm -f ab/S15-GATE-DONE
S=~/inference/qwen4-lane/${STAGE:-stage-ip549g}; V=$S/draft-vocab.txt; LANE=~/inference/qwen4-lane
echo "== 1. exact replies $(date -u +%T)"
export QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc IP543_CTL=0 IP543_SAMPLE=0
for arm in off on; do
  if [ "$arm" = on ]; then export IP549_DRAFT_VOCAB=$V QWEN4_DRAFT_VOCAB=$V; else unset IP549_DRAFT_VOCAB; export QWEN4_DRAFT_VOCAB=; fi
  ARM_KEEP=1 bash prefill_arm.sh "s15-exact-$arm" 1 | grep -a prefill || { echo "arm $arm did not start"; touch ab/S15-GATE-DONE; exit 3; }
  grep -ah "draft head output" "$LANE/logs/ip549-test.log" | sed 's/.*IP-549/IP-549/'
  python3 prefill_exact.py 18091 "$G/exact-$arm.json" > "$G/exact-$arm.out" 2>&1
  bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null
done
unset IP543_CTL IP543_SAMPLE IP549_DRAFT_VOCAB QWEN4_DRAFT_VOCAB
echo "new build, variable unset, against the served build:"; python3 prefill_exact.py --diff ab/s14gate/exact-new.json "$G/exact-off.json" | tee "$G/exact-diff-served.out" | tail -1
echo "cut table against full table:"; python3 prefill_exact.py --diff "$G/exact-off.json" "$G/exact-on.json" | tee "$G/exact-diff.out" | tail -1
echo "== 2. distribution of sampled drafts $(date -u +%T)"
for arm in served cut; do
  if [ "$arm" = cut ]; then export IP549_DRAFT_VOCAB=$V; Q=(QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc)
  else unset IP549_DRAFT_VOCAB; Q=(QWEN4_SERVE=$LANE/serve.sh QWEN4_BIN=$LANE/bin QWEN4_HOT_FILE=$LANE/hot-usage.tsv QWEN4_FASTRPC=$LANE/fastrpc); fi
  env "${Q[@]}" ARM_KEEP=1 bash prefill_arm.sh "s15-dist-$arm" 1 | grep -a prefill || { echo "arm $arm did not start"; touch ab/S15-GATE-DONE; exit 3; }
  echo "{\"sessions\": [{\"name\": \"exact2-$arm\", \"endpoint_port\": 18091, \"panels\": [\"exact2\"]}]}" > "$G/exact2-$arm.cfg.json"
  python3 draft_bench.py "$G/exact2-$arm.cfg.json" "$G/exact2" > "$G/exact2-$arm.out" 2>&1; tail -1 "$G/exact2-$arm.out"
  bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null
done
echo "== 3. stage gate $(date -u +%T)"
unset QWEN4_SERVE QWEN4_BIN QWEN4_HOT_FILE QWEN4_FASTRPC
export IP549_DRAFT_VOCAB=$V
STAGE=${STAGE:-stage-ip549g} bash stage_gate.sh 2>&1 | tee "$G/stage-gate.out" | grep -a "prefill\|session\|same bytes\|PASS\|FAIL\|pass\|Mem:\|off:" | cut -c1-300
date -u +%T; touch ab/S15-GATE-DONE
