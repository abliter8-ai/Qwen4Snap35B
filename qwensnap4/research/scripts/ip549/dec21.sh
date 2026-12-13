#!/usr/bin/env bash
# IP-549 step 21: decode of stage-ip549i (two-halves profile, its serve.sh defaults) against stage-ip549h (served), the
# greedy and thinking panels of IP-543 on the test port, arms in turn h, i, h, i (or the arms given, e.g. h3 i3).
# A start where the NPU goes off stops the run. Run ON the Snap with the lane stopped.
# Output ab/dec21-<arm>/ and ab/dec21.sum; marker ab/DEC21-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; rm -f ab/DEC21-DONE
[ $# -gt 0 ] || { rm -f ab/dec21.sum; set -- h1 i1 h2 i2; }
for arm in "$@"; do
  S=~/inference/qwen4-lane/stage-ip549${arm:0:1}
  env QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc ARM_KEEP=1 \
    bash prefill_arm.sh "dec21-start-$arm" 1 > "ab/dec21-start-$arm.out" 2>&1 || {
      # a failed start can leave the server up (ARM_KEEP): stop it before anything else uses the NPU
      bash test_server.sh stop > /dev/null 2>&1 < /dev/null; echo "$arm did not start" >> ab/dec21.sum; break; }
  bash lane_ab.sh "dec21-$arm" greedy,think > "ab/dec21-$arm.out" 2>&1
  bash test_server.sh stop > /dev/null 2>&1 < /dev/null
  echo "$arm $(grep -ao '"prompt_tps": [0-9.]*' ab/dec21-$arm/prefill.jsonl | tr '\n' ' ') $(grep -a '"greedy"' ab/dec21-$arm.out | tail -1 | cut -c1-220)" >> ab/dec21.sum
done
touch ab/DEC21-DONE
