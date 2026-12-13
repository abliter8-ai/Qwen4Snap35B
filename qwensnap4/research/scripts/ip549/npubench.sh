#!/usr/bin/env bash
# IP-549 step 19: NPU product times, old runtime (npu) against new (npu-cc063c9), lane environment. Run ON a Snap whose
# lane is stopped. Each bench run is bounded and ends with SIGTERM.
set -uo pipefail
cd ~/inference/ip549; L=~/inference/q9b-handoff; F=~/inference/qwen4-lane/fastrpc
for v in npu npu-cc063c9; do
  gcc -O2 -o npu_mm_bench.$v npu_mm_bench.c -I$L/$v/include -L$L/$v/lib -lggml -lggml-base -lm -Wl,-rpath,$L/$v/lib || { echo "compile $v failed"; continue; }
done
run() { local v=$1; shift
  ( export LD_LIBRARY_PATH="$F:$L/fastrpc/lib:$L/$v/lib" ADSP_LIBRARY_PATH="$L/$v/lib;/usr/lib/dsp/cdsp" DSPQUEUE_QUEUE_MONITOR=async:1 \
      GGML_HEXAGON_POWER_MODE=sustained_high_performance GGML_HEXAGON_MBUF=256,256 GGML_HEXAGON_DEVICES=HTP0:0
    timeout -s TERM -k 60 240 ./npu_mm_bench.$v HTP0:0 "$@" 2>&1 | grep -v "^ggml_hexagon\|^llama\|^load" | tail -8 ); sleep 5; }
for v in npu npu-cc063c9; do
  echo "== $v 1024 tokens"; run $v 1024 20 hcdown:q8_0:256:8192 hcup:q8_0:8192:256 d8:q8_0:8192:2048 d4k:q4_K:8192:2048 d4nl:iq4_nl:8192:2048
  echo "== $v 32 tokens (one expert)"; run $v 32 50 e4nl:iq4_nl:512:2048 e4k:q4_K:512:2048 e8:q8_0:512:2048
done
echo NPUBENCH_DONE
