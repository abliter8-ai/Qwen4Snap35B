#!/usr/bin/env bash
# IP-549 step 13: KL divergence of patch 0012's modes against the old mode, on one Snap whose lane is stopped.
# The old mode (IP549_REC_OLD=3 IP549_QSA_GATHER_X=3: the kernels and the attention threshold of step 12) writes the
# reference logits; each arm then runs with --kl-divergence against them. Text: kld-text.txt (the mixed corpus),
# 8 chunks of 8,192 tokens, so the sparse attention (top-k 2,048 cells) is in the result.
# usage: kld_arms.sh <arm> ...   arms: control (old mode again), new (served default), kernels (new kernels, old
# threshold), attention (old kernels, threshold 1.5)     Output: ab/kld/<arm>.txt, end marker ab/kld/DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; O=$H/ab/kld; mkdir -p "$O"; rm -f "$O/DONE"; S=~/inference/qwen4-lane/stage-ip549d
export QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc
export PPL_CTX=8192 PPL_CHUNKS=8
BASE=$H/ab/kld-base.bin
if [ ! -s "$BASE" ]; then
  IP549_REC_OLD=3 IP549_QSA_GATHER_X=3 PPL_EXTRA="--kl-divergence-base $BASE" bash ppl.sh kld-base kld-text.txt > "$O/base.txt"
  grep -a "Final estimate" ab/ppl-kld-base.log | tail -1 >> "$O/base.txt"
fi
for arm in "$@"; do
  case $arm in
    control)   env="IP549_REC_OLD=3 IP549_QSA_GATHER_X=3" ;;
    new)       env="" ;;
    kernels)   env="IP549_QSA_GATHER_X=3" ;;
    attention) env="IP549_REC_OLD=3" ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  env $env PPL_EXTRA="--kl-divergence-base $BASE --kl-divergence" bash ppl.sh "kld-$arm" kld-text.txt > "$O/$arm.txt"
  grep -aE "Mean +PPL|Mean +KLD|Maximum KLD|99.9% +KLD|99.0% +KLD|Median +KLD|Same top|RMS Δp|Mean +Δp|Cor\(" "ab/ppl-kld-$arm.log" >> "$O/$arm.txt"
done
touch "$O/DONE"
