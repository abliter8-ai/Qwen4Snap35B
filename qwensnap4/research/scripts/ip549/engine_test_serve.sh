#!/usr/bin/env bash
# IP-549 step 8: writes ~/inference/ip549/serve_test.sh = the lane's serve.sh with the bin directory taken from
# QWEN4_BIN (default: the lane's own bin) the hot expert type from QWEN4_HOT_TYPE (default q8_0) and the NPU sessions from QWEN4_HEX_DEVICES (default HTP0:0). Use: QWEN4_SERVE=~/inference/ip549/serve_test.sh QWEN4_BIN=<dir> test_server.sh start
set -euo pipefail
S=$HOME/inference/qwen4-lane/serve.sh; O=$HOME/inference/ip549/serve_test.sh
sed -e 's#IP540_HOT_TYPE=q8_0#IP540_HOT_TYPE="${QWEN4_HOT_TYPE:-q8_0}"#' -e 's#GGML_HEXAGON_DEVICES=HTP0:0#GGML_HEXAGON_DEVICES="${QWEN4_HEX_DEVICES:-HTP0:0}"#' -e 's#DSPQUEUE_QUEUE_MONITOR=async:1#DSPQUEUE_QUEUE_MONITOR="${QWEN4_QM:-async:1}"#' -e 's#\$D/bin#$B#g' -e 's#^D=~/inference/qwen4-lane$#D=~/inference/qwen4-lane; B=${QWEN4_BIN:-$D/bin}#' "$S" > "$O"
grep -c '\$B' "$O"; grep -n 'B=\|\$B' "$O" | cut -c1-120; bash -n "$O"
