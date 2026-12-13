#!/usr/bin/env bash
# IP-549 steps 9 to 11: gates of the pinned build with patches 0009 and 0010 (~/inference/qwen4-lane/stage-ip549b) on
# a Snap whose lane is stopped (test port 18091). Run ON the Snap, detached.
# 1. Threaded copies give the same bytes: the 12 fixed greedy replies of prefill_exact.py with the old dispatch path
#    (IP549_DISPATCH_1T=1) and with the new one, same binary, one coprocessor, same hot set. They must be the same text.
# 2. Perplexity of the same text: one coprocessor with the old dispatch path, and the serving profile (two coprocessor
#    processes, 3,500 MB of experts). Equal within the noise between equivalent paths (0.3 %).
# 3. stage_gate.sh: tiny prompts, two 13K prefills, greedy and thinking decode panels, lane qualification, memory.
# 4. Restart soak of the serving profile: 6 starts with one 13K prefill each, the mapping probe, one load round.
# usage: s11_gate.sh     Output: ab/s11gate/, ab/s11gate.out, end marker ab/S11-GATE-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s11gate; mkdir -p "$G"; S=~/inference/qwen4-lane/stage-ip549b; rm -f ab/S11-GATE-DONE
export QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv
echo "== 1. exact replies, old and new dispatch path $(date -u +%T)"
for arm in old new; do
  if [ "$arm" = old ]; then export IP549_DISPATCH_1T=1; else unset IP549_DISPATCH_1T; fi
  QWEN4_NPU_PROCS=1 ARM_KEEP=1 bash prefill_arm.sh "s11-exact-$arm" 1 | grep -a prefill || { echo "arm $arm did not start"; touch ab/S11-GATE-DONE; exit 3; }
  python3 prefill_exact.py 18091 "$G/exact-$arm.json" > "$G/exact-$arm.out" 2>&1
  bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null
done
python3 prefill_exact.py --diff "$G/exact-old.json" "$G/exact-new.json" | tee "$G/exact-diff.out" | tail -3
echo "== 2. perplexity $(date -u +%T)"
QWEN4_NPU_PROCS=1 IP549_DISPATCH_1T=1 bash ppl.sh s11-one-old | tee "$G/ppl.jsonl"
bash ppl.sh s11-serving | tee -a "$G/ppl.jsonl"
grep -q '"off": [1-9]' "$G/ppl.jsonl" && { echo "the NPU coprocessor went off: stop"; touch ab/S11-GATE-DONE; exit 3; }
echo "== 3. stage gate $(date -u +%T)"
unset QWEN4_SERVE QWEN4_BIN QWEN4_HOT_FILE
bash stage_gate.sh 2>&1 | tee "$G/stage-gate.out" | grep -a "prefill\|session\|same bytes\|PASS\|FAIL\|pass\|Mem:\|off:" | cut -c1-300
echo "== 4. restart soak $(date -u +%T)"
SOAK_ENV="QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv" SOAK_DIR=ab/soak11 bash s1_soak.sh 6 1 | cut -c1-200
date -u +%T; touch ab/S11-GATE-DONE
