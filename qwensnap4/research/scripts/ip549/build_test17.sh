#!/usr/bin/env bash
# IP-549 decode step 17: a test stage with the CPU weights on 1 GiB huge pages (apply_huge1g.py) on a Snap whose lane is
# stopped. Run ON the Snap as the device user, after scripts/ip549/lane_pkg.sh <snap> and with apply_huge1g.py in pkg/.
# 1. build_lane.sh into stage-test17 (patches 0004 to 0015, pinned)   2. apply_huge1g.py, incremental build, the
# binaries into stage-test17h (a copy of stage-test17 with the new bin files). IP549_HUGE1G=1 turns the change on.
set -euo pipefail
D=~/inference/qwen4-lane; cd "$D"
QWEN4_STAGE=stage-test17 bash pkg/build_lane.sh 2>&1 | tail -2
python3 pkg/apply_huge1g.py src
T=llama-server
cmake --build build --target $T llama-perplexity --parallel 8 2>&1 | grep -E " error" -A3 | head -30 || true
cmake --build build --target $T llama-perplexity --parallel 8 | tail -1
S=stage-test17h
[ ! -d "$S.tmp" ] || mv "$S.tmp" "$S.tmp.old.$$"
cp -a stage-test17 "$S.tmp"
for f in build/bin/$T build/bin/llama-perplexity; do install -m 755 "$f" "$S.tmp/bin/"; done
find build -name 'lib*.so' -exec install -m 755 {} "$S.tmp/bin/" \;
[ ! -d "$S" ] || mv "$S" "$S.old.$$"
mv "$S.tmp" "$S"
sha256sum "$S"/bin/libggml*.so stage-test17/bin/libggml*.so | cut -c1-16
echo TEST17_OK
