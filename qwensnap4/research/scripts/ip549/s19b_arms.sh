#!/usr/bin/env bash
# IP-549 step 19b: which W8A8 products cost the precision. New runtime with the selection switches
# (~/inference/q9b-handoff/npu-cc063c9s), coprocessor of stage-test19, on a Snap whose lane is stopped. Run ON the Snap.
# Arms: dense (W8A8 for dense products only), experts (W8A8 for expert products only), none (fp16 HMX for all).
# Each arm: two 13K prefills (prefill_arm.sh), then KL divergence against ab/kld19-base.bin (the served build).
# Output ab/s19b/<arm>.txt, end marker ab/S19B-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; O=$H/ab/s19b; mkdir -p "$O"; rm -f ab/S19B-DONE
NEW=~/inference/qwen4-lane/stage-test19; NL=$HOME/inference/q9b-handoff/npu-cc063c9s/lib; BASE=$H/ab/kld19-base.bin
newenv="QWEN4_SERVE=$NEW/serve.sh QWEN4_BIN=$NEW/bin QWEN4_HOT_FILE=$NEW/hot-usage.tsv QWEN4_FASTRPC=$NEW/fastrpc QWEN4_NPU_LIB=$NL"
[ $# -gt 0 ] || set -- dense experts none
for arm in "$@"; do
  case $arm in
    dense)   sel="GGML_HEXAGON_W8A8_ID=0" ;;
    experts) sel="GGML_HEXAGON_W8A8_MIN=1000000" ;;
    none)    sel="GGML_HEXAGON_MM_SELECT=2" ;;
    all)     sel="" ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  env $newenv $sel bash prefill_arm.sh "s19b-$arm" 2 > "$O/$arm.txt" 2>&1
  grep -ah "dispatches" "ab/s19b-$arm/npu-stats.txt" | cut -c1-220 >> "$O/$arm.txt"
  env $newenv $sel PPL_CTX=8192 PPL_CHUNKS=8 PPL_EXTRA="--kl-divergence-base $BASE --kl-divergence" bash ppl.sh "kld19b-$arm" kld-text.txt >> "$O/$arm.txt"
  grep -aE "Mean +PPL\(Q\)/|Mean +KLD|99.9% +KLD|Same top" "ab/ppl-kld19b-$arm.log" >> "$O/$arm.txt"
done
touch ab/S19B-DONE
