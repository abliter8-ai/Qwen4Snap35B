#!/usr/bin/env bash
# IP-549 step 20 feasibility: does an NPU product keep its time while the 8 cores work? Run ON a Snap whose lane is
# stopped. NPU products (npu_mm_bench, new runtime, fp16 HMX, 1,024 tokens) are timed:
#   idle   nothing else runs
#   prefill  during a CPU-only 13K prefill of the lane's engine (test server with no NPU coprocessor)
#   membw  during bw2 (8 threads reading memory, the worst case)
# Output decode/contend.out; marker decode/CONTEND-DONE
set -uo pipefail
cd ~/inference/ip549; rm -f decode/CONTEND-DONE; O=decode/contend.out; : > $O
L=~/inference/q9b-handoff; F=~/inference/qwen4-lane/fastrpc; v=npu-cc063c9s
bench() { ( export LD_LIBRARY_PATH="$F:$L/fastrpc/lib:$L/$v/lib" ADSP_LIBRARY_PATH="$L/$v/lib;/usr/lib/dsp/cdsp" DSPQUEUE_QUEUE_MONITOR=async:1 \
      GGML_HEXAGON_POWER_MODE=sustained_high_performance GGML_HEXAGON_MBUF=256,256 GGML_HEXAGON_DEVICES=HTP0:0 GGML_HEXAGON_MM_SELECT=2
    timeout -s TERM -k 60 300 ./npu_mm_bench.npu-cc063c9 HTP0:0 1024 300 d4nl:iq4_nl:8192:2048 hcdown:q8_0:256:8192 hcup:q8_0:8192:256 2>&1 | grep '^{' ) | python3 -c "
import sys,json
for l in sys.stdin:
    j=json.loads(l); print('  ', j['group'], 'compute_ms', j['compute_ms'], 'ms_mean', j['ms_mean'])"; }
echo "== idle" >> $O; bench >> $O; sleep 10
echo "== during a CPU-only 13K prefill" >> $O
S=~/inference/qwen4-lane/stage-ip549h
QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE= QWEN4_FASTRPC=$S/fastrpc QWEN4_NPU_LIB=/nonexistent bash test_server.sh start > decode/contend-start.out 2>&1 < /dev/null
grep -a "did not start\|weights on the NPU" ~/inference/qwen4-lane/logs/ip549-test.log | tail -1 >> $O
python3 prefill_probe.py 18091 1 >> $O &
sleep 20; bench >> $O; wait
bash test_server.sh stop > decode/contend-stop.out 2>&1 < /dev/null; sleep 30
echo "== during bw2 (8 threads)" >> $O
now=$(date +%s); ./bw2 8 $((now + 2)) $((now + 120)) > decode/contend-bw2.out 2>&1 &
sleep 5; bench >> $O; wait; tail -2 decode/contend-bw2.out >> $O
echo "== idle again" >> $O; bench >> $O
touch decode/CONTEND-DONE
