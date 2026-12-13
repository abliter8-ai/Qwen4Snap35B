#!/usr/bin/env bash
# IP-549 step 22: a test stage with patch 0019 (hot experts in their own IQ type), built incrementally on the lane tree
# of the served stage-ip549i build (patches 0004 to 0015, 0017, 0018). Run ON the Snap as the device user with the lane stopped.
# Result: stage-test22 (a copy of stage-ip549i with the new bin files). The NPU runtime with the IQ kernels is
# ~/inference/q9b-handoff/npu-iq (QWEN4_NPU_LIB=<it>/lib for a test start).
set -euo pipefail
D=~/inference/qwen4-lane; cd "$D"
grep -q "ip549_merge_halves" src/src/graphs/build_qwen4exp.cpp
python3 pkg/apply_0019.py src
T=llama-s; T=${T}erver
cmake --build build --target $T llama-perplexity --parallel 8 2>&1 | grep -E " error|error:" -A3 | head -40 || true
cmake --build build --target $T llama-perplexity --parallel 8 | tail -1
S=stage-test22
[ ! -d "$S.tmp" ] || mv "$S.tmp" "$S.tmp.old.$$"
cp -a stage-ip549i "$S.tmp"
for f in build/bin/$T build/bin/llama-perplexity; do install -m 755 "$f" "$S.tmp/bin/"; done
find build -name 'lib*.so' -exec install -m 755 {} "$S.tmp/bin/" \;
[ ! -d "$S" ] || mv "$S" "$S.old.$$"
mv "$S.tmp" "$S"
sha256sum "$S/bin/libggml.so" "$S/bin/libllama.so" stage-ip549i/bin/libggml.so stage-ip549i/bin/libllama.so | cut -c1-16
echo TEST22_OK
