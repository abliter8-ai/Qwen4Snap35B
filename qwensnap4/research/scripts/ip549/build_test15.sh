#!/usr/bin/env bash
# IP-549 decode pass step 15: a test stage with patch 0015 (cut draft-head output table) on a Snap whose lane is stopped. Run ON the Snap as the device user, after
# scripts/ip549/lane_pkg.sh <snap> and with apply_0015.py in ~/inference/qwen4-lane/pkg/.
# 1. build_lane.sh into stage-test15 (patches 0004 to 0014, pinned)   2. apply_0015.py on the same tree, incremental
# build, the binaries into stage-test15-0015 (a copy of stage-test15 with the new bin files).
set -euo pipefail
D=~/inference/qwen4-lane; cd "$D"
QWEN4_STAGE=stage-test15 bash pkg/build_lane.sh 2>&1 | tail -2
python3 pkg/apply_0015.py src
cmake --build build --target llama-server llama-perplexity --parallel 8 2>&1 | grep -E "error|warning: unused" | head || true
cmake --build build --target llama-server llama-perplexity --parallel 8 | tail -1
S=stage-test15-0015
rm -rf "$S.tmp"; cp -a stage-test15 "$S.tmp"
for f in build/bin/llama-server build/bin/llama-perplexity; do install -m 755 "$f" "$S.tmp/bin/"; done
find build -name 'lib*.so' -exec install -m 755 {} "$S.tmp/bin/" \;
[ ! -d "$S" ] || mv "$S" "$S.old.$$"
mv "$S.tmp" "$S"
git -C src diff --stat | tail -1
sha256sum "$S/bin/libggml.so" stage-test15/bin/libggml.so | cut -c1-16
echo TEST15_OK
