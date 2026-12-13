#!/usr/bin/env bash
# IP-549 step 13: gates of the pinned build with patch 0012 and the step 13 FastRPC library
# (~/inference/qwen4-lane/stage-ip549d) on a Snap whose lane is stopped (test port 18091). Run ON the Snap, detached.
# Patch 0012 changes two kernels (SSM convolution: the same bytes; delta-net: the same values to float rounding) and
# moves the sparse attention of prompt blocks to the gather path from 3,120 cells. IP549_REC_OLD=3 with
# IP549_QSA_GATHER_X=3 selects the old kernels and the old threshold in the same binary.
# 1. The 12 fixed greedy replies of prefill_exact.py (draft controller and sampled drafts off): the old mode must give
#    the replies of the step 12 build (ab/s12gate/exact-new.json). The new mode is compared and reported.
# 2. Perplexity: old mode, 2K chunks: 5.4066 (the step 12 value). New mode, 2K and 8K chunks: reported (the test build
#    gave 5.3982 and 5.0755; the old mode 5.4066 and 5.0616).
# 3. stage_gate.sh: tiny prompts, two 13K prefills, greedy and thinking decode panels, lane qualification, memory.
# 4. Restart soak of the serving profile: 5 starts with one 13K prefill each, the mapping probe, one load round.
# usage: s13_gate.sh     Output: ab/s13gate/, ab/s13gate.out, end marker ab/S13-GATE-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s13gate; mkdir -p "$G"; S=~/inference/qwen4-lane/stage-ip549d; rm -f ab/S13-GATE-DONE
export QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc
# S13_FROM=3 starts at step 3 (the first run of 11 December had the stage library without its links: steps 3 and 4
# ran on the stock FastRPC library; steps 1 and 2 do not depend on the library).
if [ "${S13_FROM:-1}" -le 1 ]; then
echo "== 1. exact replies, old mode and new mode $(date -u +%T)"
export IP543_CTL=0 IP543_SAMPLE=0
for arm in old new; do
  if [ "$arm" = old ]; then export IP549_REC_OLD=3 IP549_QSA_GATHER_X=3; else unset IP549_REC_OLD IP549_QSA_GATHER_X; fi
  ARM_KEEP=1 bash prefill_arm.sh "s13-exact-$arm" 1 | grep -a prefill || { echo "arm $arm did not start"; touch ab/S13-GATE-DONE; exit 3; }
  python3 prefill_exact.py 18091 "$G/exact-$arm.json" > "$G/exact-$arm.out" 2>&1
  bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null
done
unset IP543_CTL IP543_SAMPLE
echo "old mode against the step 12 build:"; python3 prefill_exact.py --diff ab/s12gate/exact-new.json "$G/exact-old.json" | tee "$G/exact-diff-s12.out" | tail -3
echo "new mode against old mode:"; python3 prefill_exact.py --diff "$G/exact-old.json" "$G/exact-new.json" | tee "$G/exact-diff.out" | tail -3
echo "== 2. perplexity $(date -u +%T)"
IP549_REC_OLD=3 IP549_QSA_GATHER_X=3 bash ppl.sh s13-gate-old | tee "$G/ppl.jsonl"
bash ppl.sh s13-gate-new | tee -a "$G/ppl.jsonl"
PPL_CTX=8192 bash ppl.sh s13-gate-new-8k | tee -a "$G/ppl.jsonl"
grep -q '"off": [1-9]' "$G/ppl.jsonl" && { echo "the NPU coprocessor went off: stop"; touch ab/S13-GATE-DONE; exit 3; }
fi
echo "== 3. stage gate $(date -u +%T)"
unset QWEN4_SERVE QWEN4_BIN QWEN4_HOT_FILE QWEN4_FASTRPC
STAGE=stage-ip549d bash stage_gate.sh 2>&1 | tee "$G/stage-gate.out" | grep -a "prefill\|session\|same bytes\|PASS\|FAIL\|pass\|Mem:\|off:" | cut -c1-300
echo "== 4. restart soak $(date -u +%T)"
SOAK_ENV="QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc" SOAK_DIR=ab/soak13 bash s1_soak.sh 5 1 | cut -c1-200
date -u +%T; touch ab/S13-GATE-DONE
