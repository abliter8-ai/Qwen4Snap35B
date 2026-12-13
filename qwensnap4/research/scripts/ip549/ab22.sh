#!/usr/bin/env bash
# IP-549 step 22: prefill arms on a Snap whose lane is stopped. Run ON the Snap, detached.
# Arms: ctl (served stage-ip549i, served runtime npu-cc063c9s), rt (stage-test22 with the IQ runtime npu-iq, native off:
# the served selection), nat (stage-test22 + npu-iq + IP549_HOT_NATIVE=1: IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS experts
# in their own type, every upload counted at its own size; natNNNN: QWEN4_HOT_MB=NNNN), natp (IP549_HOT_NATIVE=2: IQ
# types counted at their VTCM tile size, the selection of the first native arms). An arm name with
# 'prof' writes the node profile (IP540_PROF) to ab/ab22/prof-<arm>.tsv. Each arm: two 13K prefills (prefill_arm.sh).
# Output ab/ab22/<arm>.txt and ab/ab22.sum; marker ab/AB22-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; O=$H/ab/ab22; mkdir -p "$O"; rm -f ab/AB22-DONE
Q=~/inference/qwen4-lane; IQ=~/inference/q9b-handoff/npu-iq/lib
[ $# -gt 0 ] || set -- ctl1 nat1 rt1 nat2 ctl2
for arm in "$@"; do
  (
    case $arm in *prof*) export IP540_PROF=$O/prof-$arm.tsv ;; esac
    case $arm in
      ctl*)   S=$Q/stage-ip549i ;;
      rt*)    S=$Q/stage-test22; export QWEN4_NPU_LIB=$IQ ;;
      natp*)  S=$Q/stage-test22; export QWEN4_NPU_LIB=$IQ IP549_HOT_NATIVE=2 ;;
      nat[0-9][0-9][0-9][0-9]*) S=$Q/stage-test22; export QWEN4_NPU_LIB=$IQ IP549_HOT_NATIVE=1 QWEN4_HOT_MB=${arm:3:4} ;;
      nat*)   S=$Q/stage-test22; export QWEN4_NPU_LIB=$IQ IP549_HOT_NATIVE=1 ;;
      *) echo "unknown arm $arm"; exit 0 ;;
    esac
    export QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc
    bash prefill_arm.sh "ab22-$arm" 2
  ) > "$O/$arm.txt" 2>&1
  rc=$?
  L=$Q/logs/ip549-test.log
  grep -a "IP-540 hot experts: \|hot experts on the NPU\|dispatches, \|tensors in the NPU buffer\|type .*: native\|type .*: needs\|GGML_ASSERT\|error" "$L" | tail -8 | cut -c1-260 >> "$O/$arm.txt"
  echo "$arm $(grep -ao '"prompt_tps": [0-9.]*' "$O/$arm.txt" | tr '\n' ' ') $(grep -ao 'hot experts on the NPU: [0-9]*' "$O/$arm.txt" | tail -1) $(grep -ao 'dispatches, [0-9]* pairs per dispatch, mean ms: gather [0-9.]*, coprocessor [0-9.]*' "$O/$arm.txt" | tail -1)" >> ab/ab22.sum
  [ "$rc" = 3 ] && { echo "NPU off in $arm: stop" >> ab/ab22.sum; break; }
done
touch ab/AB22-DONE
