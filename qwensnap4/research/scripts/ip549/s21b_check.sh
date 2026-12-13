#!/usr/bin/env bash
# IP-549 step 21: checks after s21_gate.sh part 1 (2 of 12 replies the same: short prompts too, which never take the
# two-halves path). Run ON the Snap with the lane stopped, after s21_gate.sh.
# 1. stage-ip549i with QWEN4_PIPE2=0 (the step 19 profile in the new build): the fixed greedy replies must be the same
#    bytes as stage-ip549h (the new code is off and nothing else changes).
# 2. stage-ip549i with QWEN4_PIPE2=0 and QWEN4_HOT_MB=3290: the smaller hot expert set alone.
# 3. KL divergence of stage-ip549i with its own defaults (the candidate profile) against kld21-base.bin.
# Output ab/s21b/; marker ab/S21B-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s21b; mkdir -p "$G"; rm -f ab/S21B-DONE
S=~/inference/qwen4-lane/stage-ip549i
base="QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc"
for arm in off hot3290; do
  extra="QWEN4_PIPE2=0"; [ $arm = hot3290 ] && extra="QWEN4_PIPE2=0 QWEN4_HOT_MB=3290"
  env $base $extra IP543_CTL=0 IP543_SAMPLE=0 QWEN4_SPEC=mtp:n_max=6,p_min=0.0 ARM_KEEP=1 bash prefill_arm.sh "s21b-$arm" 1 | grep -a prefill || { echo "$arm did not start"; touch ab/S21B-DONE; exit 3; }
  python3 prefill_exact.py 18091 "$G/exact-$arm.json" > "$G/exact-$arm.out" 2>&1
  bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null
  echo "== ip549h against ip549i $arm"
  python3 prefill_exact.py --diff ab/s21gate/exact-ip549h.json "$G/exact-$arm.json" | tee "$G/diff-$arm.out" | tail -1
done
export PPL_CTX=8192 PPL_CHUNKS=8
env $base PPL_EXTRA="--kl-divergence-base $H/ab/kld21-base.bin --kl-divergence -b 2048 -ub 2048" bash ppl.sh kld21-cand kld-text.txt > "$G/kld-cand.txt"
grep -aE "Mean +PPL|Mean +KLD|Maximum KLD|99.9% +KLD|Median +KLD|Same top|ip549: [0-9]+ asynchronous|hot experts: [0-9]" ab/ppl-kld21-cand.log >> "$G/kld-cand.txt"
tail -8 "$G/kld-cand.txt"
touch ab/S21B-DONE
