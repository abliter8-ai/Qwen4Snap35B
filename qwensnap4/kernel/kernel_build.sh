#!/usr/bin/env bash
# IP-549 step 0: full build of the Snap kernel with the memlat driver as modules. Run ON the Snap after kernel_prep.sh,
# with the lane stopped. It writes only below ~/inference/ip549/kernel.
# Detached start:  setsid nohup bash ~/inference/ip549/kernel_build.sh > /dev/null 2>&1 &
# State: build.log (make output), BUILD-DONE (exit code, seconds, kernel release) when it ends. A second start continues
# the same build tree (make is incremental).
set -uo pipefail
K=~/inference/ip549/kernel; cd "$K"; rm -f BUILD-DONE
s=$(date +%s)
nice -n 10 make -C src O="$K/build" LOCALVERSION=-jg1-memlat -j8 > build.log 2>&1; rc=$?
rel=$(make -s -C src O="$K/build" LOCALVERSION=-jg1-memlat kernelrelease 2>/dev/null | tail -1)
echo "rc=$rc seconds=$(( $(date +%s) - s )) release=$rel" > BUILD-DONE
