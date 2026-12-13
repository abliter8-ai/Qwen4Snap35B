#!/usr/bin/env bash
# IP-549 step 19: gate of the pinned stage-ip549h (coprocessor on the Hexagon runtime cc063c92, fp16 HMX for every
# product: GGML_HEXAGON_MM_SELECT=2 in serve.sh) on a Snap whose lane is stopped (test port 18091). Run ON the Snap.
# 1. The 12 fixed greedy replies (draft controller and sampled drafts off) of stage-ip549g (served) and stage-ip549h:
#    the KL run gave the served logits exactly (KLD 0.000000), so the replies must be the same bytes.
# 2. stage_gate.sh on stage-ip549h.   3. Restart soak: 3 starts with the DSP mapping probe, one load round.
# usage: s19c_gate.sh [exact]  (exact: part 1 only)     Output: ab/s19cgate/, end marker ab/S19C-GATE-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s19cgate; mkdir -p "$G"; rm -f ab/S19C-GATE-DONE
grep -q BUILD_OK ab/build-h.out || { echo "stage-ip549h not built"; touch ab/S19C-GATE-DONE; exit 3; }
echo "== 1. exact replies $(date -u +%T)"
for st in ip549g ip549h; do
  S=~/inference/qwen4-lane/stage-$st
  # the same draft depth in both arms (stage-ip549h's serve.sh has the step 18 default of 6)
  env QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc IP543_CTL=0 IP543_SAMPLE=0 QWEN4_SPEC=mtp:n_max=6,p_min=0.0 \
    ARM_KEEP=1 bash prefill_arm.sh "s19c-exact-$st" 1 | grep -a prefill || { echo "$st did not start"; touch ab/S19C-GATE-DONE; exit 3; }
  python3 prefill_exact.py 18091 "$G/exact-$st.json" > "$G/exact-$st.out" 2>&1
  bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null
done
python3 prefill_exact.py --diff "$G/exact-ip549g.json" "$G/exact-ip549h.json" | tee "$G/exact-diff.out" | tail -1
[ "${1:-}" = exact ] && { touch ab/S19C-GATE-DONE; exit 0; }
echo "== 2. stage gate $(date -u +%T)"
STAGE=stage-ip549h bash stage_gate.sh 2>&1 | tee "$G/stage-gate.out" | grep -a "prefill\|session\|same bytes\|PASS\|FAIL\|pass\|Mem:\|off:" | cut -c1-300
echo "== 3. restart soak $(date -u +%T)"
S=~/inference/qwen4-lane/stage-ip549h
SOAK_ENV="QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc" SOAK_DIR=ab/soak19c bash s1_soak.sh 3 1 | cut -c1-200
date -u +%T; touch ab/S19C-GATE-DONE
