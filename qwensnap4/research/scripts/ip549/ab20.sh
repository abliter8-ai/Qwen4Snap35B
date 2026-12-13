#!/usr/bin/env bash
# IP-549 step 20: prefill arms of stage-test20 on a Snap whose lane is stopped. Run ON the Snap, detached.
# Arms: off (patch present, switched off), async (IP549_ASYNC=1), split (IP549_ASYNC=1 IP549_REC_SPLIT=256), then off
# and split again. Each arm: two 13K prefills (prefill_arm.sh) and the coprocessor statistics.
# Output ab/ab20/<arm>.txt and ab/ab20.sum; marker ab/AB20-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; O=$H/ab/ab20; mkdir -p "$O"; rm -f ab/AB20-DONE ab/ab20.sum
S=~/inference/qwen4-lane/stage-test20
base="QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc"
[ $# -gt 0 ] || set -- off1 async1 split1 off2 split2
for arm in "$@"; do
  case $arm in
    off*)   sel="" ;;
    async*) sel="IP549_ASYNC=1" ;;
    split*) sel="IP549_ASYNC=1 IP549_REC_SPLIT=256" ;;
    nosync*) sel="IP549_REC_SPLIT=256" ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  env $base $sel bash prefill_arm.sh "ab20-$arm" 2 > "$O/$arm.txt" 2>&1
  grep -a "asynchronous groups\|dispatches, \|hot experts: " ~/inference/qwen4-lane/logs/ip549-test.log | tail -3 | cut -c1-220 >> "$O/$arm.txt"
  echo "$arm $(grep -ao '"prompt_tps": [0-9.]*' "$O/$arm.txt" | tr '\n' ' ') $(grep -ao 'asynchronous groups, [0-9.]* ms waited[^,]*, [0-9]* failed' "$O/$arm.txt" | tail -1) $(grep -ao 'mean [0-9.]* ms per dispatch' "$O/$arm.txt" | tail -1)" >> ab/ab20.sum
done
touch ab/AB20-DONE
