#!/usr/bin/env bash
# IP-549 decode step 16: A/B in one binary (stage-test16) on a Snap whose lane is stopped. Run ON the Snap, detached.
# Arms: c = old graph (IP549_HC_MERGE=0), m = merged down+inject, s = old graph + decode spin barrier, ms = both; then
# c, m and ms again. Each arm is decode_prof.sh (greedy panel twice, node profile, step trace).
# Output ~/inference/ip549/decode/ab16-*.out and ab16.sum; marker AB16-DONE.
set -uo pipefail
cd ~/inference/ip549; rm -f decode/AB16-DONE decode/ab16.sum
S=~/inference/qwen4-lane/stage-test16
B=(QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc IP549_DRAFT_VOCAB=$S/draft-vocab.txt)
run() { local a=$1; shift; bash decode_prof.sh "ab16-$a" "${B[@]}" "$@"; sleep 30
  echo "$a $(grep median_tps decode/ab16-$a.out) $(grep -h 'down+inject\|merge skipped' ~/inference/qwen4-lane/logs/ip549-test.log | tail -1 | sed 's/.*IP-549/IP-549/')" >> decode/ab16.sum; }
run c1 IP549_HC_MERGE=0
run m1
run s1 IP549_HC_MERGE=0 IP549_DEC_SPIN=1
run ms1 IP549_DEC_SPIN=1
run c2 IP549_HC_MERGE=0
run m2
run ms2 IP549_DEC_SPIN=1
touch decode/AB16-DONE
