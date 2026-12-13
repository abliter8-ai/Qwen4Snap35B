#!/usr/bin/env bash
# IP-549 step 14: gate of the pinned build with patch 0014 (~/inference/qwen4-lane/stage-ip549f) on a Snap whose lane is
# stopped (test port 18091). Run ON the Snap, detached. Patch 0014 changes only where the sparse attention reads its
# rows (IP549_QSA_INPLACE=0 gives the copy path in the same binary), so the result must be the same bytes.
# 1. The 12 fixed greedy replies (draft controller and sampled drafts off) with the copy path and in place: the same
#    text and draft counts, and the copy path the same as the 0013 build (ab/s13bgate/exact-new.json).
# 2. Perplexity: 2K chunks 5.3982, 8K chunks (sparse attention in use) 5.0755 (the 0013 values).
# 3. stage_gate.sh: tiny prompts, two 13K prefills, decode panels, lane qualification, memory.
# 4. Restart soak: 3 starts with one 13K prefill each, the mapping probe, one load round.
# usage: s14_gate.sh     Output: ab/s14gate/, ab/s14gate.out, end marker ab/S14-GATE-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s14gate; mkdir -p "$G"; S=~/inference/qwen4-lane/stage-ip549f; rm -f ab/S14-GATE-DONE
export QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc
echo "== 1. exact replies, copy path and in place $(date -u +%T)"
export IP543_CTL=0 IP543_SAMPLE=0
for arm in old new; do
  if [ "$arm" = old ]; then export IP549_QSA_INPLACE=0; else unset IP549_QSA_INPLACE; fi
  ARM_KEEP=1 bash prefill_arm.sh "s14-exact-$arm" 1 | grep -a prefill || { echo "arm $arm did not start"; touch ab/S14-GATE-DONE; exit 3; }
  python3 prefill_exact.py 18091 "$G/exact-$arm.json" > "$G/exact-$arm.out" 2>&1
  bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null
done
unset IP543_CTL IP543_SAMPLE IP549_QSA_INPLACE
echo "copy path against the 0013 build:"; python3 prefill_exact.py --diff ab/s13bgate/exact-new.json "$G/exact-old.json" | tee "$G/exact-diff-0013.out" | tail -1
echo "in place against copy path:"; python3 prefill_exact.py --diff "$G/exact-old.json" "$G/exact-new.json" | tee "$G/exact-diff.out" | tail -1
echo "== 2. perplexity $(date -u +%T)"
bash ppl.sh s14-gate-2k | tee "$G/ppl.jsonl"
PPL_CTX=8192 bash ppl.sh s14-gate-8k | tee -a "$G/ppl.jsonl"
grep -q '"off": [1-9]' "$G/ppl.jsonl" && { echo "the NPU coprocessor went off: stop"; touch ab/S14-GATE-DONE; exit 3; }
echo "== 3. stage gate $(date -u +%T)"
unset QWEN4_SERVE QWEN4_BIN QWEN4_HOT_FILE QWEN4_FASTRPC
STAGE=stage-ip549f bash stage_gate.sh 2>&1 | tee "$G/stage-gate.out" | grep -a "prefill\|session\|same bytes\|PASS\|FAIL\|pass\|Mem:\|off:" | cut -c1-300
echo "== 4. restart soak $(date -u +%T)"
SOAK_ENV="QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc" SOAK_DIR=ab/soak14 bash s1_soak.sh 3 1 | cut -c1-200
date -u +%T; touch ab/S14-GATE-DONE
