#!/usr/bin/env bash
# IP-549 step 13, second part: gate of the pinned build with patch 0013 (~/inference/qwen4-lane/stage-ip549e) on a Snap
# whose lane is stopped (test port 18091). Run ON the Snap, detached. s13_gate.sh gated patch 0012 in full; patch 0013
# changes only how the per-layer-embedding convolution is laid out (IP549_PLE_OLD=1 builds the old graph in the same
# binary), so the result must be the same bytes.
# 1. The 12 fixed greedy replies (draft controller and sampled drafts off) with the old graph and the new: the same text
#    and draft counts, and the old graph the same as the 0012 build (ab/s13gate/exact-new.json).
# 2. Perplexity, 2K chunks: 5.3982 (the 0012 value).
# 3. stage_gate.sh: tiny prompts, two 13K prefills, decode panels, lane qualification, memory.
# 4. Restart soak: 3 starts with one 13K prefill each, the mapping probe, one load round.
# usage: s13b_gate.sh     Output: ab/s13bgate/, ab/s13bgate.out, end marker ab/S13B-GATE-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s13bgate; mkdir -p "$G"; S=~/inference/qwen4-lane/stage-ip549e; rm -f ab/S13B-GATE-DONE
export QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc
echo "== 1. exact replies, old graph and new graph $(date -u +%T)"
export IP543_CTL=0 IP543_SAMPLE=0
for arm in old new; do
  if [ "$arm" = old ]; then export IP549_PLE_OLD=1; else unset IP549_PLE_OLD; fi
  ARM_KEEP=1 bash prefill_arm.sh "s13b-exact-$arm" 1 | grep -a prefill || { echo "arm $arm did not start"; touch ab/S13B-GATE-DONE; exit 3; }
  python3 prefill_exact.py 18091 "$G/exact-$arm.json" > "$G/exact-$arm.out" 2>&1
  bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null
done
unset IP543_CTL IP543_SAMPLE IP549_PLE_OLD
echo "old graph against the 0012 build:"; python3 prefill_exact.py --diff ab/s13gate/exact-new.json "$G/exact-old.json" | tee "$G/exact-diff-0012.out" | tail -1
echo "new graph against old graph:"; python3 prefill_exact.py --diff "$G/exact-old.json" "$G/exact-new.json" | tee "$G/exact-diff.out" | tail -1
echo "== 2. perplexity $(date -u +%T)"
bash ppl.sh s13b-gate-new | tee "$G/ppl.jsonl"
grep -q '"off": [1-9]' "$G/ppl.jsonl" && { echo "the NPU coprocessor went off: stop"; touch ab/S13B-GATE-DONE; exit 3; }
echo "== 3. stage gate $(date -u +%T)"
unset QWEN4_SERVE QWEN4_BIN QWEN4_HOT_FILE QWEN4_FASTRPC
STAGE=stage-ip549e bash stage_gate.sh 2>&1 | tee "$G/stage-gate.out" | grep -a "prefill\|session\|same bytes\|PASS\|FAIL\|pass\|Mem:\|off:" | cut -c1-300
echo "== 4. restart soak $(date -u +%T)"
SOAK_ENV="QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc" SOAK_DIR=ab/soak13b bash s1_soak.sh 3 1 | cut -c1-200
date -u +%T; touch ab/S13B-GATE-DONE
