#!/usr/bin/env bash
# IP-549: the Qwen4 lane's engine on a test port (18091) on a Snap whose lane unit is stopped. The gateway probes 8091
# only, so this server takes no user requests. usage: test_server.sh start|stop|status
# QWEN4_SERVE=<start script> starts another build (engine_test_serve.sh: QWEN4_BIN names its bin directory).
# stop sends SIGTERM and waits for the NPU coprocessor to close its DSP session. It never kills.
set -uo pipefail
D=~/inference/qwen4-lane; P=18091
case "${1:-status}" in
  start)
    pgrep -x npud >/dev/null && { echo "npud runs already"; exit 1; }
    ( cd "$D" && QWEN4_PORT=$P setsid nohup bash "${QWEN4_SERVE:-serve.sh}" > logs/ip549-test.log 2>&1 & )
    for _ in $(seq 240); do curl -s -m 2 http://127.0.0.1:$P/health | grep -q '"ok"' && break; sleep 2; done
    curl -s -m 3 http://127.0.0.1:$P/health; echo; pgrep -x npud | wc -l ;;
  stop)
    pid=$(pgrep -f "/llama-s[e]rver .*--port $P" | head -1); [ -n "$pid" ] && kill -TERM "$pid"
    for _ in $(seq 300); do pgrep -x npud >/dev/null || pgrep -f "/llama-s[e]rver" >/dev/null || break; sleep 0.2; done
    echo "server: $(pgrep -f '/llama-s[e]rver' | wc -l)  npud: $(pgrep -x npud | wc -l)"; tail -2 "$D/logs/npud.log" ;;
  status) curl -s -m 3 http://127.0.0.1:$P/health; echo; pgrep -x npud | wc -l ;;
esac
