#!/usr/bin/env bash
# IP-549 step 17: guard for a test boot with 1 GiB huge pages reserved. Run as root (systemd-run). Every 2 s: when
# MemAvailable falls under 1.5 GB while 1 GiB pages are reserved, it returns all free pages to the system, so the
# kernel never reaches an out-of-memory kill near an NPU process (a killed NPU process leaves its DSP session held).
# It stops when /run/ip549-huge-guard.stop exists. Log: /var/log/ip549-huge-guard.log
P=/sys/kernel/mm/hugepages/hugepages-1048576kB
while [ ! -e /run/ip549-huge-guard.stop ]; do
  a=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  n=$(cat $P/nr_hugepages)
  if [ "$a" -lt 1500000 ] && [ "$n" -gt 0 ]; then
    echo "$(date -Is) MemAvailable $a kB with $n pages reserved ($(cat $P/free_hugepages) free): releasing free pages" >> /var/log/ip549-huge-guard.log
    echo 0 > $P/nr_hugepages
  fi
  sleep 2
done
