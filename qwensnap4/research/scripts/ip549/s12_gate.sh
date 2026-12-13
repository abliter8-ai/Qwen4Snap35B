#!/usr/bin/env bash
# IP-549 step 12: gates of the pinned build with patch 0011 (~/inference/qwen4-lane/stage-ip549c) on
# a Snap whose lane is stopped (test port 18091). Run ON the Snap, detached.
# Patch 0011 changes where tensors live, not what is computed: with it off (IP549_ZC=0) and on, the same binary and
# profile must give the same bytes.
# 1. The 12 fixed greedy replies of prefill_exact.py with the copies (IP549_ZC=0) and without: the same text and the same
#    draft counts. The draft controller and sampled drafts are off for this step (IP543_CTL=0, IP543_SAMPLE=0): with
#    them on, two starts of the SAME build and profile gave different replies (3 of 12 the same, 11 December), so
#    replies with the controller on are not a test of a change.
# 2. Perplexity of the same text with the copies and without: the same value to the last digit.
# 3. stage_gate.sh: tiny prompts, two 13K prefills, greedy and thinking decode panels, lane qualification, memory.
# 4. Restart soak of the serving profile: 4 starts with one 13K prefill each, one load round, the mapping probe.
# usage: s12_gate.sh     Output: ab/s12gate/, ab/s12gate.out, end marker ab/S12-GATE-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s12gate; mkdir -p "$G"; S=~/inference/qwen4-lane/stage-ip549c; rm -f ab/S12-GATE-DONE
export QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv
echo "== 1. exact replies, with the copies and without $(date -u +%T)"
export IP543_CTL=0 IP543_SAMPLE=0
for arm in old new; do
  if [ "$arm" = old ]; then export IP549_ZC=0; else unset IP549_ZC; fi
  ARM_KEEP=1 bash prefill_arm.sh "s12-exact-$arm" 1 | grep -a prefill || { echo "arm $arm did not start"; touch ab/S12-GATE-DONE; exit 3; }
  python3 prefill_exact.py 18091 "$G/exact-$arm.json" > "$G/exact-$arm.out" 2>&1
  bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null
done
unset IP543_CTL IP543_SAMPLE
python3 prefill_exact.py --diff "$G/exact-old.json" "$G/exact-new.json" | tee "$G/exact-diff.out" | tail -3
echo "== 2. perplexity $(date -u +%T)"
IP549_ZC=0 bash ppl.sh s12-copies | tee "$G/ppl.jsonl"
bash ppl.sh s12-serving | tee -a "$G/ppl.jsonl"
grep -q '"off": [1-9]' "$G/ppl.jsonl" && { echo "the NPU coprocessor went off: stop"; touch ab/S12-GATE-DONE; exit 3; }
echo "== 3. stage gate $(date -u +%T)"
unset QWEN4_SERVE QWEN4_BIN QWEN4_HOT_FILE
bash stage_gate.sh 2>&1 | tee "$G/stage-gate.out" | grep -a "prefill\|session\|same bytes\|PASS\|FAIL\|pass\|Mem:\|off:" | cut -c1-300
echo "== 4. restart soak $(date -u +%T)"
SOAK_ENV="QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv" SOAK_DIR=ab/soak12 bash s1_soak.sh 4 1 | cut -c1-200
date -u +%T; touch ab/S12-GATE-DONE
