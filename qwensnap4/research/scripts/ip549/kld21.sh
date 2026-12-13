#!/usr/bin/env bash
# IP-549 step 21: KL divergence of the two-halves prefill against the served build, on 8 x 8,192 tokens of kld-text.
# Base: stage-ip549h (served, 1,024-token blocks). Arms: control (stage-test21, switches off: same blocks), pipe
# (stage-test21, 2,048-token blocks in two halves of 1,024, scheduled merge, asynchronous groups, hot jobs without the
# drain, five buffer regions).
# Run ON the Snap with the lane stopped, detached. Output ab/kld21/; marker ab/KLD21-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/kld21; mkdir -p "$G"; rm -f ab/KLD21-DONE
OLD=~/inference/qwen4-lane/stage-ip549h; NEW=~/inference/qwen4-lane/stage-test21
oldenv="QWEN4_SERVE=$OLD/serve.sh QWEN4_BIN=$OLD/bin QWEN4_HOT_FILE=$OLD/hot-usage.tsv QWEN4_FASTRPC=$OLD/fastrpc"
newenv="QWEN4_SERVE=$NEW/serve.sh QWEN4_BIN=$NEW/bin QWEN4_HOT_FILE=$NEW/hot-usage.tsv QWEN4_FASTRPC=$NEW/fastrpc"
pipeenv="IP549_PIPE2=1024 IP549_ASYNC=1 IP549_ASYNC_WINSTOP=1 IP549_ASYNC_EARLY=1 IP549_HOT_NODRAIN=1 IP549_PIPE2_COSTS=$H/pipe2-costs.tsv IP549_PIPE2_GROUPS=3 IP549_ZC_REGIONS=5 IP540_NPU_IO_MB=360 NPUD_MAX_MB=2496"
export PPL_CTX=8192 PPL_CHUNKS=8
BASE=$H/ab/kld21-base.bin
[ -s "$BASE" ] || { env $oldenv PPL_EXTRA="--kl-divergence-base $BASE" bash ppl.sh kld21-base kld-text.txt > "$G/base.txt"; ls -la "$BASE" >> "$G/base.txt"; }
for arm in ${KLD_ARMS:-pipe control}; do
  case $arm in
    control) env $newenv PPL_EXTRA="--kl-divergence-base $BASE --kl-divergence" bash ppl.sh "kld21-$arm" kld-text.txt > "$G/kld-$arm.txt" ;;
    pipe)    env $newenv $pipeenv PPL_EXTRA="--kl-divergence-base $BASE --kl-divergence -b 2048 -ub 2048" bash ppl.sh "kld21-$arm" kld-text.txt > "$G/kld-$arm.txt" ;;
  esac
  grep -aE "Mean +PPL|Mean +KLD|Maximum KLD|99.9% +KLD|99.0% +KLD|Median +KLD|Same top|RMS Δp|Cor\(|ip549: [0-9]+ asynchronous|hot experts: [0-9]" "ab/ppl-kld21-$arm.log" >> "$G/kld-$arm.txt"
done
touch ab/KLD21-DONE
