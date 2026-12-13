#!/usr/bin/env bash
# IP-549 step 18: alternating A/B of the draft settings on a Snap whose lane is stopped. Run ON the Snap, detached.
# old = IP-543 settings (depth 4, 0.45 / 0.60 / 0.50), new = step 18 (depth 6, 0.35 / 0.50 / 0.40).
# Each arm: decode_prof.sh (6 greedy prompts, 256 tokens, twice) and dsweep panels greedy, think, nothink.
# Output decode/ab18-*.out, decode/ab18.sum (dsweep lines); marker decode/AB18-DONE.
set -uo pipefail
cd ~/inference/ip549; rm -f decode/AB18-DONE decode/ab18.sum
OLD="QWEN4_SPEC=mtp:n_max=4,p_min=0.0 IP543_TH1=0.45 IP543_THD=0.60 IP543_THV=0.50"
NEW="QWEN4_SPEC=mtp:n_max=6,p_min=0.0 IP543_TH1=0.35 IP543_THD=0.50 IP543_THV=0.40"
: > decode/arms-ab18.txt
for a in old1 new1 old2 new2; do
  case $a in old*) S=$OLD ;; *) S=$NEW ;; esac
  # shellcheck disable=SC2086
  bash decode_prof.sh "ab18-$a" $S; sleep 30
  echo "$a $S" > decode/arms-ab18-one.txt
  DSWEEP_PANELS=greedy,think,nothink bash dsweep.sh ab18 decode/arms-ab18-one.txt
  cat decode/arms-ab18-one.txt >> decode/arms-ab18.txt
done
touch decode/AB18-DONE
