#!/usr/bin/env bash
# IP-549 decode step 16: a test stage with patch 0016 (hyper-connection down+inject merge) and the test-only decode
# spin-barrier switch, built incrementally on the lane tree of the pinned 0015 build (stage-ip549g). Run ON the Snap as
# abliter8 with the lane stopped. Result: stage-test16 (a copy of stage-ip549g with the new bin files).
set -euo pipefail
D=~/inference/qwen4-lane; cd "$D"
grep -q "ip549_draft_out" src/src/llama-model.h
python3 pkg/apply_0016.py src
python3 pkg/apply_dec_spin.py src
T=llama-server
cmake --build build --target $T llama-perplexity --parallel 8 2>&1 | grep -E "error" -A3 | head -30 || true
cmake --build build --target $T llama-perplexity --parallel 8 | tail -1
S=stage-test16
[ ! -d "$S.tmp" ] || mv "$S.tmp" "$S.tmp.old.$$"
cp -a stage-ip549g "$S.tmp"
for f in build/bin/$T build/bin/llama-perplexity; do install -m 755 "$f" "$S.tmp/bin/"; done
find build -name 'lib*.so' -exec install -m 755 {} "$S.tmp/bin/" \;
[ ! -d "$S" ] || mv "$S" "$S.old.$$"
mv "$S.tmp" "$S"
sha256sum "$S/bin/libggml.so" "$S/bin/libllama.so" stage-ip549g/bin/libllama.so | cut -c1-16
echo TEST16_OK
