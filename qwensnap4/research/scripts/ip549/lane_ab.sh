#!/usr/bin/env bash
# IP-549: one arm of the lane comparison on a Snap: prefill of a real 13K text (twice), then the decode panels of IP-543
# against the test server on port 18091 (test_server.sh start), or against the lane itself with LANE_PORT=8091.
# usage: lane_ab.sh <arm name> [panels, default all four]
set -uo pipefail
P=${LANE_PORT:-18091}; arm=$1; panels=${2:-greedy,gthink,think,nothink}; O=~/inference/ip549/ab/$arm; mkdir -p "$O"
{ for d in ddr llcc ddr-qos; do [ -e /sys/class/devfreq/$d/cur_freq ] && echo -n "$d=$(cat /sys/class/devfreq/$d/cur_freq) "; done; echo "memlat=$(lsmod | grep -c scmi_qcom_memlat_devfreq) kernel=$(uname -r)"; } | tee "$O/state.txt"
python3 ~/inference/ip549/prefill_probe.py $P 2 | tee "$O/prefill.jsonl"
printf '{"sessions": [{"name": "%s", "endpoint_port": %s, "panels": [%s]}]}\n' "$arm" "$P" "$(echo "$panels" | sed 's/[^,]*/"&"/g')" > "$O/cfg.json"
python3 ~/inference/ip543/draft_bench.py "$O/cfg.json" "$O" 2>&1 | tee "$O/run.out" | grep -E '^\{' | cut -c1-400
touch "$O/DONE"
