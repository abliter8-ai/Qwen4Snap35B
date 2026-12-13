#!/usr/bin/env bash
# IP-549 step 21: gate of the pinned stage-ip549i (patches 0017 and 0018, two prompt halves in flight; serve.sh default
# QWEN4_PIPE2=1024) on a Snap whose lane is stopped (test port 18091). Run ON the Snap.
# 1. The fixed greedy replies (draft controller and sampled drafts off, the same draft depth) of stage-ip549h (served)
#    and stage-ip549i. Prompts of up to 1,024 tokens take the same path and must be the same bytes; the long documents
#    take the two-halves path, whose logits differ from the served ones by rounding (KLD 0.0072, kld21.sh), so a reply
#    there may turn at a near tie.
# 2. stage_gate.sh on stage-ip549i.   3. Restart soak: 3 starts with the DSP mapping probe, one load round.
# usage: s21_gate.sh [exact]  (exact: part 1 only)     Output: ab/s21gate/, end marker ab/S21-GATE-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s21gate; mkdir -p "$G"; rm -f ab/S21-GATE-DONE
[ -f ~/inference/qwen4-lane/stage-ip549i/BUILD.txt ] || { echo "stage-ip549i not built"; touch ab/S21-GATE-DONE; exit 3; }
echo "== 1. exact replies $(date -u +%T)"
for st in ip549h ip549i; do
  S=~/inference/qwen4-lane/stage-$st
  env QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc IP543_CTL=0 IP543_SAMPLE=0 QWEN4_SPEC=mtp:n_max=6,p_min=0.0 \
    ARM_KEEP=1 bash prefill_arm.sh "s21-exact-$st" 1 | grep -a prefill || { echo "$st did not start"; touch ab/S21-GATE-DONE; exit 3; }
  python3 prefill_exact.py 18091 "$G/exact-$st.json" > "$G/exact-$st.out" 2>&1
  bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null
done
python3 prefill_exact.py --diff "$G/exact-ip549h.json" "$G/exact-ip549i.json" | tee "$G/exact-diff.out" | tail -1
[ "${1:-}" = exact ] && { touch ab/S21-GATE-DONE; exit 0; }
echo "== 2. stage gate $(date -u +%T)"
STAGE=stage-ip549i bash stage_gate.sh 2>&1 | tee "$G/stage-gate.out" | grep -a "prefill\|session\|same bytes\|PASS\|FAIL\|pass\|Mem:\|off:" | cut -c1-300
echo "== 3. restart soak $(date -u +%T)"
S=~/inference/qwen4-lane/stage-ip549i
SOAK_ENV="QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc" SOAK_DIR=ab/soak21 bash s1_soak.sh 3 1 | cut -c1-200
date -u +%T; touch ab/S21-GATE-DONE
