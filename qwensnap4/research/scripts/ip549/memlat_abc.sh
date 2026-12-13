#!/usr/bin/env bash
# IP-549: clean comparison of the memory governor for the lane on the test kernel. Run ON the Snap as root on a fresh
# boot of the test kernel entry (lane masked, governor modules not loaded). The engine is started ONCE and stays loaded,
# so the three arms have the same memory layout:
#   A-nogov    governor never loaded (the state of the stock kernel)
#   B-gov      governor loaded, it sets the levels by itself
#   C-pinned   governor loaded, ddr / llcc / ddr-qos held at their maximum (min_freq = max_freq)
# During B and C the three levels are sampled every 5 s (levels-<arm>.txt). The module is NOT removed at the end.
# Detached start: setsid nohup bash memlat_abc.sh > ~/inference/ip549/ab/abc.log 2>&1 < /dev/null &
set -uo pipefail
U=${LANE_USER:?set LANE_USER to the device user}; I=$(getent passwd "$U" | cut -d: -f6)/inference/ip549; O=$I/ab
lv() { for d in ddr llcc ddr-qos; do [ -e /sys/class/devfreq/$d/cur_freq ] && echo -n "$d=$(cat /sys/class/devfreq/$d/cur_freq) "; done; }
bw() { r=""; for nt in 6 8; do s=$(( $(date +%s) + 2 )); r="$r $(sudo -u $U env BW_THP=1 $I/bw/bw2 $nt $s $((s+4)) | awk '{print $2 "=" $3}' | sed 's/threads=//;s/^/T/')"; done; echo "read rate ($1):$r  $(lv)"; }
arm() { ( while :; do echo "$(date -u +%T) $(lv)"; sleep 5; done ) > $O/levels-$1.txt 2>/dev/null & sp=$!; sudo -u $U bash $I/lane_ab.sh "$1" < /dev/null; kill $sp 2>/dev/null; }
echo "kernel $(uname -r), up $(cut -d' ' -f1 /proc/uptime) s, modules $(lsmod | grep -cE 'memlat|generic_ext')"
bw "fresh boot, nothing loaded"
sudo -u $U bash $I/test_server.sh start > /tmp/ip549-start.txt 2>&1 < /dev/null; cat /tmp/ip549-start.txt | tr '\n' ' '; echo
bw "engine loaded, governor never loaded"; arm A-nogov; bw "after A"
modprobe qcom_generic_ext; modprobe scmi_qcom_memlat_devfreq; sleep 2; echo "devfreq: $(ls /sys/class/devfreq | tr '\n' ' ')"; dmesg | grep -iE "memlat|scmi_module" | tail -2 | cut -c1-160
bw "governor loaded"; arm B-gov; bw "after B"
for d in ddr llcc ddr-qos; do cat /sys/class/devfreq/$d/max_freq > /sys/class/devfreq/$d/min_freq 2>&1; echo "pin $d: min=$(cat /sys/class/devfreq/$d/min_freq) cur=$(cat /sys/class/devfreq/$d/cur_freq)"; done; sleep 3; echo "idle levels with the pin: $(lv)"
bw "governor pinned at maximum"; arm C-pinned; bw "after C"
echo "idle levels at the end: $(lv)"; dmesg | grep -ciE "scmi.*(fail|error|timeout)|memlat.*(fail|error)"
echo ALL-DONE
