#!/usr/bin/env bash
# IP-549 step 19: gate of the new Hexagon runtime (llama.cpp cc063c92 + apply_hex_w8a8_min.py, npu-cc063c9w) with a
# coprocessor built against it (stage-test19), on a Snap whose lane is stopped (test port 18091). Run ON the Snap,
# detached. The runtime takes W8A8 integer-HMX products for large dense and expert products: a rounding change.
# 1. KL divergence against the served build (stage-ip549g, old runtime) on the mixed corpus (8 chunks of 8,192 tokens),
#    and a control (the served build again).
# 2. stage_gate.sh on stage-test19 with the new runtime (tiny prompts, 13K prefills, decode panels, qualification).
# 3. Restart soak: 3 starts with one 13K prefill each and the DSP mapping probe, then one load round.
# usage: s19_gate.sh     Output: ab/s19gate/, ab/s19gate.out, end marker ab/S19-GATE-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s19gate; mkdir -p "$G"; rm -f ab/S19-GATE-DONE
OLD=~/inference/qwen4-lane/stage-ip549g; NEW=~/inference/qwen4-lane/stage-test19; NL=$HOME/inference/q9b-handoff/npu-cc063c9w/lib
oldenv="QWEN4_SERVE=$OLD/serve.sh QWEN4_BIN=$OLD/bin QWEN4_HOT_FILE=$OLD/hot-usage.tsv QWEN4_FASTRPC=$OLD/fastrpc"
newenv="QWEN4_SERVE=$NEW/serve.sh QWEN4_BIN=$NEW/bin QWEN4_HOT_FILE=$NEW/hot-usage.tsv QWEN4_FASTRPC=$NEW/fastrpc QWEN4_NPU_LIB=$NL"
export PPL_CTX=8192 PPL_CHUNKS=8
BASE=$H/ab/kld19-base.bin
echo "== 1. KL divergence $(date -u +%T)"
[ -s "$BASE" ] || env $oldenv PPL_EXTRA="--kl-divergence-base $BASE" bash ppl.sh kld19-base kld-text.txt > "$G/base.txt"
for arm in control new; do
  e=$oldenv; [ $arm = new ] && e=$newenv
  env $e PPL_EXTRA="--kl-divergence-base $BASE --kl-divergence" bash ppl.sh "kld19-$arm" kld-text.txt > "$G/kld-$arm.txt"
  grep -aE "Mean +PPL|Mean +KLD|Maximum KLD|99.9% +KLD|99.0% +KLD|Median +KLD|Same top|RMS Δp|Cor\(" "ab/ppl-kld19-$arm.log" >> "$G/kld-$arm.txt"
  echo "-- $arm"; cat "$G/kld-$arm.txt"
done
unset PPL_CTX PPL_CHUNKS
echo "== 2. stage gate $(date -u +%T)"
export QWEN4_NPU_LIB=$NL
STAGE=stage-test19 bash stage_gate.sh 2>&1 | tee "$G/stage-gate.out" | grep -a "prefill\|session\|same bytes\|PASS\|FAIL\|pass\|Mem:\|off:" | cut -c1-300
unset QWEN4_NPU_LIB
echo "== 3. restart soak $(date -u +%T)"
SOAK_ENV="$newenv" SOAK_DIR=ab/soak19 bash s1_soak.sh 3 1 | cut -c1-200
date -u +%T; touch ab/S19-GATE-DONE
