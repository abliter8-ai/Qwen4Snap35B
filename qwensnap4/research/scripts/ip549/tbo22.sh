#!/usr/bin/env bash
# IP-549 step 22: NPU kernels for IQ2_XS / IQ2_S / IQ3_XXS (and IQ2_XXS) against the CPU, test-backend-ops.
# Run ON a Snap whose lane is stopped. SIGTERM only.
set -uo pipefail
L=~/inference/q9b-handoff; F=~/inference/qwen4-lane/fastrpc; V=${V:-npu-iq}
export LD_LIBRARY_PATH="$F:$L/fastrpc/lib:$L/$V/lib" ADSP_LIBRARY_PATH="$L/$V/lib;/usr/lib/dsp/cdsp" DSPQUEUE_QUEUE_MONITOR=async:1 \
  GGML_HEXAGON_POWER_MODE=sustained_high_performance GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_MM_SELECT=${MM:-2}
T=$L/$V/bin/test-backend-ops
mode=${1:-test}; shift || true
for op in MUL_MAT MUL_MAT_ID; do
  for ty in "$@"; do
    echo "== $mode $op type_a=$ty"
    timeout -s TERM 600 "$T" "$mode" -b HTP0:0 -o "$op" -p "type_a=$ty," 2>&1 | grep -E "OK|FAIL|NMSE|not supported|passed|tests|us/run|GFLOPS" | grep -v "^ggml_hex" | tail -${TAILN:-12}
    sleep 3
  done
done
echo TBO_DONE
