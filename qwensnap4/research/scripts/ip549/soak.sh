#!/usr/bin/env bash
# IP-549 step 0d: soak of the test kernel with the memory governor on a Snap that is OUT of service. Run as root,
# detached, with the governor loaded and the test server up on port 18091:
#   setsid nohup bash soak.sh [hours, default 24] > /dev/null 2>&1 < /dev/null &
# Each round: 2 prefills of the real 13K text, the greedy and the thinking decode panels, one 8-thread read test.
# One line per round goes to ab/soak.log: round, time, prefill, decode, read rate, governor levels, highest temperature,
# count of new kernel fault lines, uptime. It stops when the server does not answer, and writes ab/SOAK-DONE at the end.
# A reset of the host starts the stock kernel; the log then ends without SOAK-DONE and `uname -r` is not the test kernel.
set -uo pipefail
U=${LANE_USER:?set LANE_USER to the device user}; I=$(getent passwd "$U" | cut -d: -f6)/inference/ip549; O=$I/ab; H=${1:-24}; end=$(( $(date +%s) + H * 3600 ))
faults() { dmesg | grep -ciE "scmi.*(timeout|fail)|memlat|gmu.*(timeout|fail|fault)|a6xx.*(fault|hang|timeout)|soft lockup|Oops|BUG:|Call trace|rcu_sched.*stall|fastrpc.*(fail|error)"; }
base=$(faults); rm -f $O/SOAK-DONE
echo "# start $(date -u +%FT%TZ) kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id) hours $H fault-lines-at-start $base devfreq: $(ls /sys/class/devfreq | tr '\n' ' ')" >> $O/soak.log
i=0
while [ "$(date +%s)" -lt "$end" ]; do
  i=$((i + 1)); a=$(printf 'soak-%04d' $i)
  curl -s -m 5 http://127.0.0.1:18091/health | grep -q '"ok"' || { echo "$i $(date -u +%T) SERVER DOWN" >> $O/soak.log; break; }
  sudo -u $U bash $I/lane_ab.sh $a greedy,think > /dev/null 2>&1 < /dev/null
  pf=$(grep -o '"prompt_tps": [0-9.]*' $O/$a/prefill.jsonl | awk '{print $2}' | tr '\n' '/' | sed 's#/$##')
  de=$(grep -o '"greedy": [0-9.]*\|"think": [0-9.]*' $O/$a/run.out | tr -d '"' | tr '\n' ' ')
  s=$(( $(date +%s) + 2 )); bw=$(sudo -u $U env BW_THP=1 $I/bw/bw2 8 $s $((s+4)) | awk '{print $3}')
  lv=$(for d in ddr llcc ddr-qos; do echo -n "$(cat /sys/class/devfreq/$d/cur_freq 2>/dev/null)/"; done)
  t=$(for z in /sys/class/thermal/thermal_zone*; do cat $z/temp; done | sort -n | tail -1)
  echo "$i $(date -u +%FT%TZ) prefill=$pf $de read8T=$bw levels=$lv tmax=$((t / 1000)) newfaults=$(( $(faults) - base )) up=$(cut -d' ' -f1 /proc/uptime)" >> $O/soak.log
  [ $i -gt 3 ] && rm -r "$O/$(printf 'soak-%04d' $((i - 3)))" 2>/dev/null   # keep the last three rounds of raw output
done
echo "end $(date -u +%FT%TZ) rounds $i newfaults $(( $(faults) - base ))" > $O/SOAK-DONE
