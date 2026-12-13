#!/usr/bin/env bash
# IP-549 step 22: KL divergence of the native IQ hot experts against the served build, on 8 x 8,192 tokens of kld-text.
# Base and control: stage-ip549i in its served profile (2,048-token blocks in two halves). Arm nat: stage-test22 with
# the IQ runtime (npu-iq) and IP549_HOT_NATIVE=2 (KLD_NATIVE), same profile.
# Run ON the Snap with the lane stopped, detached. Output ab/kld22/; marker ab/KLD22-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/kld22; mkdir -p "$G"; rm -f ab/KLD22-DONE
OLD=~/inference/qwen4-lane/stage-ip549i; NEW=~/inference/qwen4-lane/stage-test22
oldenv="QWEN4_SERVE=$OLD/serve.sh QWEN4_BIN=$OLD/bin QWEN4_HOT_FILE=$OLD/hot-usage.tsv QWEN4_FASTRPC=$OLD/fastrpc"
newenv="QWEN4_SERVE=$NEW/serve.sh QWEN4_BIN=$NEW/bin QWEN4_HOT_FILE=$NEW/hot-usage.tsv QWEN4_FASTRPC=$NEW/fastrpc QWEN4_NPU_LIB=$HOME/inference/q9b-handoff/npu-iq/lib IP549_HOT_NATIVE=${KLD_NATIVE:-2}"
export PPL_CTX=8192 PPL_CHUNKS=8
BASE=$H/ab/kld22-base.bin
[ -s "$BASE" ] || { env $oldenv PPL_EXTRA="--kl-divergence-base $BASE -b 2048 -ub 2048" bash ppl.sh kld22-base kld-text.txt > "$G/base.txt"; ls -la "$BASE" >> "$G/base.txt"; }
for arm in ${KLD_ARMS:-nat control}; do
  case $arm in
    control) env $oldenv PPL_EXTRA="--kl-divergence-base $BASE --kl-divergence -b 2048 -ub 2048" bash ppl.sh "kld22-$arm" kld-text.txt > "$G/kld-$arm.txt" ;;
    nat)     env $newenv PPL_EXTRA="--kl-divergence-base $BASE --kl-divergence -b 2048 -ub 2048" bash ppl.sh "kld22-$arm" kld-text.txt > "$G/kld-$arm.txt" ;;
  esac
  grep -aE "Mean +PPL|Mean +KLD|Maximum KLD|99.9% +KLD|99.0% +KLD|Median +KLD|Same top|RMS Δp|Cor\(|hot experts: [0-9]|hot experts on the NPU|NPU coprocessor off" "ab/ppl-kld22-$arm.log" >> "$G/kld-$arm.txt"
done
touch ab/KLD22-DONE
