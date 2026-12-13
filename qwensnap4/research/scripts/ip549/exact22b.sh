#!/usr/bin/env bash
# IP-549 step 22: fixed greedy replies (draft controller off) of the served stage-ip549i against itself, two starts, in
# its served profile (two prompt halves): is that profile the same bytes from start to start? Run ON the Snap, lane
# stopped, detached. Output ab/s22gate/exact-ia.json, exact-ib.json, exact-diff-i-i.out; marker ab/EXACT22B-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s22gate; mkdir -p "$G"; rm -f ab/EXACT22B-DONE
S=~/inference/qwen4-lane/stage-ip549i
for arm in ia ib; do
  env QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc IP543_CTL=0 IP543_SAMPLE=0 QWEN4_SPEC=mtp:n_max=6,p_min=0.0 \
    ARM_KEEP=1 bash prefill_arm.sh "s22-exact-$arm" 1 | grep -a prefill || { echo "$arm did not start"; bash test_server.sh stop > /dev/null 2>&1 < /dev/null; touch ab/EXACT22B-DONE; exit 3; }
  python3 prefill_exact.py 18091 "$G/exact-$arm.json" > "$G/exact-$arm.out" 2>&1
  bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null
done
python3 prefill_exact.py --diff "$G/exact-ia.json" "$G/exact-ib.json" | tee "$G/exact-diff-i-i.out" | tail -1
python3 prefill_exact.py --diff "$G/exact-i.json" "$G/exact-ia.json" | tee "$G/exact-diff-i-ia.out" | tail -1
touch ab/EXACT22B-DONE
