#!/usr/bin/env bash
# IP-549 step 19: KL divergence part of s19_gate.sh again, with the current ppl.sh (PPL_EXTRA).
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s19gate; rm -f ab/S19-KLD-DONE
OLD=~/inference/qwen4-lane/stage-ip549g; NEW=~/inference/qwen4-lane/stage-test19; NL=$HOME/inference/q9b-handoff/npu-cc063c9w/lib
oldenv="QWEN4_SERVE=$OLD/serve.sh QWEN4_BIN=$OLD/bin QWEN4_HOT_FILE=$OLD/hot-usage.tsv QWEN4_FASTRPC=$OLD/fastrpc"
newenv="QWEN4_SERVE=$NEW/serve.sh QWEN4_BIN=$NEW/bin QWEN4_HOT_FILE=$NEW/hot-usage.tsv QWEN4_FASTRPC=$NEW/fastrpc QWEN4_NPU_LIB=$NL"
export PPL_CTX=8192 PPL_CHUNKS=8
BASE=$H/ab/kld19-base.bin
env $oldenv PPL_EXTRA="--kl-divergence-base $BASE" bash ppl.sh kld19-base kld-text.txt > "$G/base.txt"
ls -la "$BASE" >> "$G/base.txt"
for arm in control new; do
  e=$oldenv; [ $arm = new ] && e=$newenv
  env $e PPL_EXTRA="--kl-divergence-base $BASE --kl-divergence" bash ppl.sh "kld19-$arm" kld-text.txt > "$G/kld-$arm.txt"
  grep -aE "Mean +PPL|Mean +KLD|Maximum KLD|99.9% +KLD|99.0% +KLD|Median +KLD|Same top|RMS Δp|Cor\(" "ab/ppl-kld19-$arm.log" >> "$G/kld-$arm.txt"
done
touch ab/S19-KLD-DONE
