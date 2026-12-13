#!/usr/bin/env bash
# IP-549 step 8: a list of prefill arms, one after the other (prefill_arm.sh). Each line of the list file is
#   <arm name> | <environment assignments, may be empty>
# usage: prefill_sweep.sh <list file> [repeats per arm, default 2]     Output: ab/sweep.out, end marker ab/SWEEP-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; rm -f ab/SWEEP-DONE
while IFS='|' read -r arm envs; do
  arm=$(echo "$arm" | xargs); [ -z "$arm" ] && continue
  echo "== $arm $(date -u +%T) :$envs"
  ( [ -n "$(echo "$envs" | xargs -0)" ] && eval "export $envs"; bash prefill_arm.sh "$arm" "${2:-2}" ) > "ab/$arm.out" 2>&1; rc=$?
  tail -6 "ab/$arm.out"
  [ "$rc" = 3 ] && { echo "sweep stopped: the NPU coprocessor went off"; break; }
done < "$1"
date -u +%T; touch ab/SWEEP-DONE
