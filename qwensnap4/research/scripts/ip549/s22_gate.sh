#!/usr/bin/env bash
# IP-549 step 22: gate of the pinned stage-ip549j (patch 0019 + the IQ runtime npu-iq) on a Snap whose lane is stopped.
# 1. fixed greedy replies (draft controller off): stage-ip549i (served) against stage-ip549j with QWEN4_HOT_NATIVE=0
#    (must be the same bytes) and against stage-ip549j as served (IQ experts native: rounding of other experts)
# 2. stage gate (lane qualification, NPU never off, memory)   3. restart soak, 3 starts and a load round
# Run ON the Snap, detached. Output ab/s22gate/; marker ab/S22-GATE-DONE. "$1" = exact: step 1 only.
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s22gate; mkdir -p "$G"; rm -f ab/S22-GATE-DONE
[ -f ~/inference/qwen4-lane/stage-ip549j/BUILD.txt ] || { echo "stage-ip549j not built"; touch ab/S22-GATE-DONE; exit 3; }
echo "== 1. exact replies $(date -u +%T)"
for arm in i j0 j; do
  case $arm in
    i)  S=~/inference/qwen4-lane/stage-ip549i; X="" ;;
    j0) S=~/inference/qwen4-lane/stage-ip549j; X="QWEN4_HOT_NATIVE=0" ;;
    j)  S=~/inference/qwen4-lane/stage-ip549j; X="" ;;
  esac
  env $X QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc IP543_CTL=0 IP543_SAMPLE=0 QWEN4_SPEC=mtp:n_max=6,p_min=0.0 \
    ARM_KEEP=1 bash prefill_arm.sh "s22-exact-$arm" 1 | grep -a prefill || { echo "$arm did not start"; bash test_server.sh stop > /dev/null 2>&1 < /dev/null; touch ab/S22-GATE-DONE; exit 3; }
  python3 prefill_exact.py 18091 "$G/exact-$arm.json" > "$G/exact-$arm.out" 2>&1
  bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null
done
python3 prefill_exact.py --diff "$G/exact-i.json" "$G/exact-j0.json" | tee "$G/exact-diff-i-j0.out" | tail -1
python3 prefill_exact.py --diff "$G/exact-i.json" "$G/exact-j.json" | tee "$G/exact-diff-i-j.out" | tail -1
[ "${1:-}" = exact ] && { touch ab/S22-GATE-DONE; exit 0; }
echo "== 2. stage gate $(date -u +%T)"
STAGE=stage-ip549j bash stage_gate.sh 2>&1 | tee "$G/stage-gate.out" | grep -a "prefill\|session\|same bytes\|PASS\|FAIL\|pass\|Mem:\|off:" | cut -c1-300
echo "== 3. restart soak $(date -u +%T)"
S=~/inference/qwen4-lane/stage-ip549j
SOAK_ENV="QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc" SOAK_DIR=ab/soak22 bash s1_soak.sh 3 1 | cut -c1-200
date -u +%T; touch ab/S22-GATE-DONE
