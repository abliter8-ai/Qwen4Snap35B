#!/usr/bin/env bash
# IP-549 decode pass step 15: A/B of the cut draft-head output table on a Snap whose lane is stopped. Run ON the Snap,
# detached. Arms in order: control (served build), cut table, control, cut table; each is decode_prof.sh (the greedy
# panel twice, node profile, step trace). Output ~/inference/ip549/decode/ab15-*.out and ab15.sum; marker AB15-DONE.
set -uo pipefail
cd ~/inference/ip549
S=~/inference/qwen4-lane/stage-test15-0015
NEW=(QWEN4_BIN=$S/bin QWEN4_FASTRPC=$S/fastrpc IP549_DRAFT_VOCAB=$HOME/inference/qwen4-lane/draft-vocab.txt)
rm -f decode/AB15-DONE decode/ab15.sum
for arm in c1 n1 c2 n2; do
  case $arm in c*) bash decode_prof.sh "ab15-$arm" ;; n*) bash decode_prof.sh "ab15-$arm" "${NEW[@]}" ;; esac
  sleep 30
  echo "$arm $(grep median_tps decode/ab15-$arm.out) $(grep -h 'draft head output' ~/inference/qwen4-lane/logs/ip549-test.log | tail -1 | sed 's/.*IP-549/IP-549/')" >> decode/ab15.sum
done
touch decode/AB15-DONE
