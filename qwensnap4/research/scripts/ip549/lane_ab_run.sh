#!/usr/bin/env bash
# IP-549: the governed comparison on the test kernel, as root on the Snap: arm on1 (memlat loaded), arm off (module
# removed, which sends the stop to the firmware), arm on2 (loaded again). The test server stays up across the arms.
# Before and after each switch it records the CPU read rate (8 threads) so that the state of each arm is proven.
# Detached start: setsid nohup bash lane_ab_run.sh > ~/inference/ip549/ab/run.log 2>&1 &
set -uo pipefail
U=${LANE_USER:?set LANE_USER to the device user}; I=$(getent passwd "$U" | cut -d: -f6)/inference/ip549
bw() { s=$(( $(date +%s) + 2 )); echo "read rate ($1): $(sudo -u $U env BW_THP=1 $I/bw/bw2 8 $s $((s+4)))  $(for d in ddr llcc ddr-qos; do [ -e /sys/class/devfreq/$d/cur_freq ] && echo -n "$d=$(cat /sys/class/devfreq/$d/cur_freq) "; done)"; }
arm() { sudo -u $U bash $I/lane_ab.sh "$1"; }
lsmod | grep -q scmi_qcom_memlat_devfreq || { modprobe qcom_generic_ext; modprobe scmi_qcom_memlat_devfreq; sleep 2; }
bw "before on1"; arm on1; bw "after on1"
echo "IP-549: removing scmi_qcom_memlat_devfreq (stop)" > /dev/kmsg; modprobe -r scmi_qcom_memlat_devfreq; echo "unload rc=$?"; sleep 5
ls /sys/class/devfreq | tr '\n' ' '; echo; dmesg | tail -3 | cut -c1-160
bw "before off"; arm off; bw "after off"
echo "IP-549: loading scmi_qcom_memlat_devfreq again" > /dev/kmsg; modprobe scmi_qcom_memlat_devfreq; echo "load rc=$?"; sleep 2
bw "before on2"; arm on2; bw "after on2"
echo ALL-DONE
