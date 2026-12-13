#!/usr/bin/env bash
# IP-549 step 21: prefill arms of stage-test21 on a Snap whose lane is stopped. Run ON the Snap, detached.
# Arms: off (patches present, switched off: the served profile), ub2k (-ub 2048, no split), split (-ub 2048 in two
# halves, no asynchronous groups), pipe (two halves + asynchronous groups + the window stop), pipe10 (pipe with the
# step 20 wait window of 9 nodes), nd (pipe with hot expert jobs sent behind pending products). An arm name with
# sched (nd with the scheduled merge from the cost table pipe2-costs.tsv; schedl0/schedl2: half A at most 0/2 layers ahead).
# r4 (sched with four buffer regions per coprocessor, IP549_PIPE2_GROUPS=2; buffer 300 MB, weights 2,556 MB), offr4
# (the served profile with the same buffer and weights), r5/offr5 (five regions: buffer 360 MB, weights 2,496 MB), r5m (r5 with
# NPUD_MAX_MB=2,378: no effect, the engine's hot budget sets the weights), r5h (r5 with QWEN4_HOT_MB=3290: the
# served session size);
# 'pdump' in a name adds the plan dump (IP549_PLAN_DUMP=1). An arm name with 'prof' also writes the node profile (IP540_PROF) to ab/ab21/prof-<arm>.tsv. Each arm: two 13K prefills (prefill_arm.sh) and the coprocessor statistics.
# Output ab/ab21/<arm>.txt and ab/ab21.sum; marker ab/AB21-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; O=$H/ab/ab21; mkdir -p "$O"; rm -f ab/AB21-DONE
S=~/inference/qwen4-lane/stage-test21
export QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc
[ $# -gt 0 ] || set -- off1 pipe1 ub2k1 split1 pipe2 off2
for arm in "$@"; do
  (
    case $arm in
      *prof*)  export IP540_PROF=$O/prof-$arm.tsv ;;
    esac
    R4="IP549_ZC_REGIONS=4 IP540_NPU_IO_MB=300 NPUD_MAX_MB=2556"
    R5="IP549_ZC_REGIONS=5 IP540_NPU_IO_MB=360 NPUD_MAX_MB=2496"
    case $arm in *pdump*) export IP549_PLAN_DUMP=1 ;; esac
    PIPE="IP549_PIPE2=1024 IP549_ASYNC=1 IP549_ASYNC_WINSTOP=1 IP549_ASYNC_EARLY=1 IP549_PIPE2_DEBUG=1 IP549_ASYNC_DEBUG=1"
    case $arm in
      r4*)     export QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" $PIPE IP549_HOT_NODRAIN=1 IP549_PIPE2_COSTS=$H/pipe2-costs.tsv $R4 IP549_PIPE2_GROUPS=2 ;;
      offr4*)  export $R4 ;;
      r5h*)    export QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" $PIPE IP549_HOT_NODRAIN=1 IP549_PIPE2_COSTS=$H/pipe2-costs.tsv $R5 QWEN4_HOT_MB=3290 IP549_PIPE2_GROUPS=3 ;;
      r5m*)    export QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" $PIPE IP549_HOT_NODRAIN=1 IP549_PIPE2_COSTS=$H/pipe2-costs.tsv $R5 NPUD_MAX_MB=2378 IP549_PIPE2_GROUPS=3 ;;
      r5*)     export QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" $PIPE IP549_HOT_NODRAIN=1 IP549_PIPE2_COSTS=$H/pipe2-costs.tsv $R5 IP549_PIPE2_GROUPS=3 ;;
      offr5*)  export $R5 ;;
      off*)    ;;
      nd*)     export QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" $PIPE IP549_HOT_NODRAIN=1 ;;
      dump*)   export QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" $PIPE IP549_HOT_NODRAIN=1 IP549_PIPE2_COSTS=$H/pipe2-costs.tsv IP549_PIPE2_DUMP=$O/merge-dump.tsv IP549_PLAN_DUMP=1 ;;
      schedl2*) export QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" $PIPE IP549_HOT_NODRAIN=1 IP549_PIPE2_COSTS=$H/pipe2-costs.tsv IP549_PIPE2_LEAD=2 ;;
      schedl0*) export QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" $PIPE IP549_HOT_NODRAIN=1 IP549_PIPE2_COSTS=$H/pipe2-costs.tsv IP549_PIPE2_LEAD=0 ;;
      sched*)  export QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" $PIPE IP549_HOT_NODRAIN=1 IP549_PIPE2_COSTS=$H/pipe2-costs.tsv ;;
      ub2k*)   export QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" ;;
      split*)  export QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" IP549_PIPE2=1024 IP549_PIPE2_DEBUG=1 ;;
      pipe10*) export QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" IP549_PIPE2=1024 IP549_ASYNC=1 IP549_PIPE2_DEBUG=1 IP549_ASYNC_DEBUG=1 ;;
      pipe*)   export QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" $PIPE ;;
      *) echo "unknown arm $arm"; exit 0 ;;
    esac
    bash prefill_arm.sh "ab21-$arm" 2
  ) > "$O/$arm.txt" 2>&1
  L=~/inference/qwen4-lane/logs/ip549-test.log
  case $arm in *pdump*) grep -a "ip549-zc: \|ip549-plan: " "$L" > "$O/$arm-plan.txt" ;; esac
  grep -a "ip549-pipe2: merged\|ip549-pipe2: scheduled\|ip549-async" "$L" | sort | uniq -c | sort -rn | head -4 | cut -c1-240 >> "$O/$arm.txt"
  grep -a "asynchronous groups\|dispatches, \|hot experts: \|tensors in the NPU buffer\|GGML_ASSERT\|error" "$L" | tail -5 | cut -c1-240 >> "$O/$arm.txt"
  echo "$arm $(grep -ao '"prompt_tps": [0-9.]*' "$O/$arm.txt" | tr '\n' ' ') $(grep -ao 'asynchronous groups, [0-9.]* ms waited[^,]*, [0-9]* failed' "$O/$arm.txt" | tail -1) $(grep -ao 'dispatches, [0-9]* pairs' "$O/$arm.txt" | tail -1)" >> ab/ab21.sum
done
touch ab/AB21-DONE
