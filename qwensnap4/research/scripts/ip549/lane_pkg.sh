#!/usr/bin/env bash
# IP-549 step 7: puts the build package of the Qwen4 lane on a Snap (~/inference/qwen4-lane/pkg/). Run on the workstation.
#   lane_pkg.sh <snap>
# The coprocessor source is scripts/ip540/npud.c with apply_npud_ip549.py applied; its hash is pinned here.
# hot-usage.tsv is scripts/ip549/hot-usage.tsv (IP-549 step 10). libcdsprpc.so.1.0.0 is not in the repository: it is
# taken from the host and checked by hash. Since step 13 it is the IP-540 library + apply_qm_skip.py (no queue_monitor
# call for an empty queue), built on snap3: cp -a ~/ip540-fastrpc ~/ip549-fastrpc-lane, apply_qm_skip.py, make; the
# result is in ~/inference/ip549/fastrpc-lane/. Its source change is scripts/ip549/libcdsprpc-ip549-qm-skip-empty.patch.
set -euo pipefail
h=$1; R=$(cd "$(dirname "$0")/../.." && pwd); W=$(mktemp -d)
NPUD_C=bdb19da0e1f15e77; RPC=df9936dc156eefae
cp "$R/scripts/ip540/npud.c" "$W/npud.c"; python3 "$R/scripts/ip549/apply_npud_ip549.py" "$W/npud.c"
[ "$(shasum -a 256 "$W/npud.c" | cut -c1-16)" = "$NPUD_C" ] || { echo "npud.c differs from the tested source"; exit 1; }
cp "$R/scripts/ip540/0004-ik-ip540-engine.patch" "$R/scripts/ip543/0005-ik-ip543-draft-controller.patch" "$R"/scripts/ip549/00[01][0-9]-ik-ip549-*.patch "$R"/scripts/ip555/0020-ik-ip555-prompt-disk.patch "$R/scripts/ip549/hot-usage.tsv" "$R/scripts/ip549/draft-vocab.txt" "$R/scripts/ip549/pipe2-costs.tsv" \
   "$R/scripts/ip549/npud_guard.cpp" "$R/scripts/ip540/ip540_proto.h" "$R/scripts/ip542/serve.sh" "$R/scripts/ip542/chat_template.jinja" \
   "$R/scripts/ip542/build_lane.sh" "$W/"
( cd "$W" && shasum -a 256 0*.patch npud.c npud_guard.cpp ip540_proto.h serve.sh chat_template.jinja hot-usage.tsv draft-vocab.txt pipe2-costs.tsv > PINS.sha256 )
ssh -o ConnectTimeout=8 "$h" 'mkdir -p ~/inference/qwen4-lane/pkg'
scp -q "$W"/* "$h:inference/qwen4-lane/pkg/"
ssh -o ConnectTimeout=8 "$h" "set -e; cd ~/inference/qwen4-lane/pkg
  [ \"\$(sha256sum libcdsprpc.so.1.0.0 2>/dev/null | cut -c1-16)\" = $RPC ] || cp -p ~/inference/ip549/fastrpc-lane/libcdsprpc.so.1.0.0 .
  [ \"\$(sha256sum libcdsprpc.so.1.0.0 | cut -c1-16)\" = $RPC ]
  sha256sum libcdsprpc.so.1.0.0 >> PINS.sha256; sha256sum -c --quiet PINS.sha256 && wc -l PINS.sha256"
