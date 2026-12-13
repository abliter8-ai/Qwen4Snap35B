#!/usr/bin/env bash
# IP-549 decode pass: node profile (IP540_PROF) and per-step trace (IP543_TRACE) of the greedy decode panel on a Snap
# whose lane is stopped. Run ON the Snap as the device user. usage: decode_prof.sh <arm name> [extra env assignments ...]
# Example: decode_prof.sh served      |   decode_prof.sh t6 QWEN4_EXTRA_ARGS="-t 6"
# Output: ~/inference/ip549/decode/<arm>.{prof.tsv,trace,out}. The server stops with SIGTERM (test_server.sh stop).
set -uo pipefail
A=$1; shift
O=~/inference/ip549/decode; mkdir -p "$O"
rm -f "$O/$A.prof.tsv" "$O/$A.trace"
for kv in "$@"; do export "$kv"; done
export IP540_PROF="$O/$A.prof.tsv" IP543_TRACE="$O/$A.trace"
bash ~/inference/ip549/test_server.sh start > "$O/$A.out" 2>&1
python3 ~/inference/ip549/decode_prof.py 18091 256 2 >> "$O/$A.out" 2>&1
bash ~/inference/ip549/test_server.sh stop >> "$O/$A.out" 2>&1
echo "DONE $A" >> "$O/$A.out"
