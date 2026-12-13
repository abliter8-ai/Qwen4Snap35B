#!/usr/bin/env bash
# IP-549: finds which action makes the CPU memory read rate fall from about 108 to about 88 GB/s on a Snap.
# Run ON the Snap as the normal user on a FRESH boot with the lane not started (boot entry with systemd.mask).
# After each action it measures the read rate with 6 and 8 threads. Actions, in this order:
#   a  allocate, touch and free 17 GB of huge-page memory (what the engine's exit does to memory)
#   n  one NPU session of 5 s (npubw), opened and closed
#   c  the lane's engine WITHOUT the NPU coprocessor: start, then stop
#   f  the lane's engine with the coprocessor (the full test server): start, then stop
# usage: drop_probe.sh [actions, default "a n c f"]
set -uo pipefail
I=~/inference/ip549; D=~/inference/qwen4-lane; cd "$I/bw"
m() { r=""; for nt in 6 8 8; do s=$(( $(date +%s) + 2 )); r="$r $(BW_THP=1 ./bw2 $nt $s $((s+4)) | awk '{print $2 "T=" $3}' | sed 's/threads=//')"; done; echo "$(date -u +%T) $r   [$1]"; }
echo "kernel $(uname -r), up $(cut -d' ' -f1 /proc/uptime) s, lane $(systemctl is-active snap-qwen4), npud $(pgrep -x npud | wc -l)"
m "fresh boot"
for a in ${1:-a n c f}; do case $a in
  a) python3 -c "
import mmap
n = 17 << 30; b = mmap.mmap(-1, n); b.madvise(mmap.MADV_HUGEPAGE)
for i in range(0, n, 4096): b[i] = 1
b.close()"; m "after 17 GB allocated, touched and freed" ;;
  n) COMBOS="n" LEAD=8 ./run_bw3.sh w:q8_0:32768:4096 1 > /tmp/ip549-n.txt 2>&1 < /dev/null; m "after one NPU session (opened and closed)" ;;
  c) sed 's#exec "$D/bin/npud" "$sock" HTP0:0#exec /bin/false#' "$D/serve.sh" > "$I/serve_cpu.sh"
     ( cd "$D" && QWEN4_PORT=18091 setsid nohup bash "$I/serve_cpu.sh" > logs/ip549-test.log 2>&1 < /dev/null & )
     for _ in $(seq 240); do curl -s -m 2 http://127.0.0.1:18091/health | grep -q '"ok"' && break; sleep 2; done
     m "engine without the NPU loaded (npud $(pgrep -x npud | wc -l))"
     bash "$I/test_server.sh" stop > /tmp/ip549-stop.txt 2>&1 < /dev/null; m "after the engine without the NPU stopped" ;;
  f) bash "$I/test_server.sh" start > /tmp/ip549-start.txt 2>&1 < /dev/null; m "engine with the NPU loaded (npud $(pgrep -x npud | wc -l))"
     bash "$I/test_server.sh" stop > /tmp/ip549-stop.txt 2>&1 < /dev/null; m "after the engine with the NPU stopped" ;;
esac; done
