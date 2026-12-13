#!/usr/bin/env bash
# IP-549: memory read rate of the CPU, the iGPU and the NPU in the same window. Run ON a Snap with its Qwen4 lane
# STOPPED (the lane's coprocessor owns the DSP session). The NPU client uses the lane's libraries (clean exit at SIGTERM;
# it is never killed). usage: run_bw3.sh <spec> [n_tokens]     spec = name:type:rows:cols, for example w:q8_0:32768:4096
set -uo pipefail
cd "$(dirname "$0")"
D=~/inference/qwen4-lane; L=~/inference/q9b-handoff
pgrep -x npud >/dev/null && { echo "npud is running: stop the lane first"; exit 1; }
gcc -O2 -Wall -o npubw npubw.c -I"$L/npu/include" -L"$L/npu/lib" -lggml -lggml-base -lm -ldl -Wl,-rpath,"$L/npu/lib" || exit 1
SPEC=${1:-w:q8_0:32768:4096}; N=${2:-1}; W=${W:-5}; LEAD=${LEAD:-14}
npu() { ( export LD_LIBRARY_PATH="$D/fastrpc:$L/fastrpc/lib:$L/npu/lib" ADSP_LIBRARY_PATH="$L/npu/lib;/usr/lib/dsp/cdsp" DSPQUEUE_QUEUE_MONITOR=async:1
          export GGML_HEXAGON_POWER_MODE=sustained_high_performance GGML_HEXAGON_MBUF=256,256 GGML_HEXAGON_DEVICES=HTP0:0 NPUBW_T0=$1 NPUBW_T1=$2
          timeout -s TERM 120 ./npubw HTP0:0 "$N" 1 "$SPEC" 2>>npubw.err | grep -oE '"n": [0-9]+|"ms_best": [0-9.]+|"ms_mean": [0-9.]+|"compute_ms": [0-9.]+|"dispatches": [0-9]+|"weight_mb": [0-9.]+|"gb_s": [0-9.]+|"error".*' | tr '\n' ' ' | sed 's/^/npu /'; echo ); }
win() { s=$(( $(date +%s) + LEAD )); echo "$s $(( s + W ))"; }
wait_npu() { for _ in $(seq 150); do pgrep -x npubw >/dev/null || return 0; sleep 0.2; done; echo "npubw still running"; }
IFS=";" read -r -a COMBOS <<<"${COMBOS:-n;n c;n g;n c g;c g;c;g;n}"   # n = NPU, c = CPU 8 threads, g = iGPU
for combo in "${COMBOS[@]}"; do
  read -r s e <<<"$(win)"; echo "-- $combo"
  for d in $combo; do case $d in n) npu "$s" "$e" & ;; c) ./bw2 8 "$s" "$e" & ;; g) ./vkbw 0 128 "$s" "$e" vkbw4.spv 16 & ;; esac; done
  wait; wait_npu
done
