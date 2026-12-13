#!/usr/bin/env bash
# IP-549 decode hill climb: runs arms of decode settings on a Snap whose lane is stopped (test port 18091). Run ON the
# Snap, detached. usage: dsweep.sh <sweep name> <arms file>
# Each line of the arms file: <arm name> [VAR=value ...]   (# starts a comment). Each arm starts the test server with
# its settings (QWEN4_SPEC, IP543_*, QWEN4_BIN, ...), runs the IP-543 panels greedy and think (draft_bench.py against
# the running server), stops the server. One JSON line per arm in decode/<sweep>.sum; marker decode/<sweep>.DONE.
set -uo pipefail
H=~/inference/ip549; cd "$H"; N=$1; A=$2; O=$H/decode/$N; mkdir -p "$O"; rm -f "decode/$N.DONE"
PANELS=${DSWEEP_PANELS:-greedy,think}
while read -r arm rest; do
  case "$arm" in ''|\#*) continue ;; esac
  (
    for kv in $rest; do export "$kv"; done
    for _ in $(seq 300); do pgrep -x npud >/dev/null || break; sleep 0.2; done
    age=$(( $(date +%s) - $(stat -c %Y ~/inference/qwen4-lane/logs/npud.log 2>/dev/null || echo 0) )); [ "$age" -lt 30 ] && sleep $((30 - age))
    bash test_server.sh start > "$O/$arm.start" 2>&1 < /dev/null
    grep -a "ip543: draft controller\|draft head output\|down+inject" ~/inference/qwen4-lane/logs/ip549-test.log | sed 's/.*\(ip543\|IP-549\)/\1/' > "$O/$arm.cfg.txt"
    printf '{"sessions": [{"name": "%s", "endpoint_port": 18091, "panels": [%s]}]}\n' "$arm" "$(echo "$PANELS" | sed 's/[^,]*/"&"/g')" > "$O/$arm.cfg.json"
    python3 "$H/draft_bench.py" "$O/$arm.cfg.json" "$O" > "$O/$arm.run" 2>&1
    bash test_server.sh stop > "$O/$arm.stop" 2>&1 < /dev/null
    line=$(grep -E '^\{"session"' "$O/$arm.run" | tail -1)
    echo "{\"arm\": \"$arm\", \"set\": \"$rest\", \"r\": ${line:-null}}" >> "decode/$N.sum"
  )
done < "$A"
touch "decode/$N.DONE"
