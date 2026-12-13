#!/usr/bin/env bash
# IP-549 step 21: a test stage with patches 0017 and 0018 (two prompt halves in flight), built incrementally on the lane
# tree of the pinned stage-ip549h build. Run ON the Snap as the device user with the lane stopped.
# Result: stage-test21 (a copy of stage-ip549h with the new bin files).
# On: QWEN4_EXTRA_ARGS="-b 2048 -ub 2048" IP549_PIPE2=1024 IP549_ASYNC=1 IP549_ASYNC_WINSTOP=1
set -euo pipefail
D=~/inference/qwen4-lane; cd "$D"
grep -q "ip549_draft_out" src/src/llama-model.h
grep -q "ip549_async_plan" src/ggml/src/ggml.c || python3 pkg/apply_0017.py src
grep -q "ip549_merge_halves" src/src/graphs/build_qwen4exp.cpp || python3 pkg/apply_0018.py src
T=llama-server
cmake --build build --target $T llama-perplexity --parallel 8 2>&1 | grep -E " error|error:" -A3 | head -40 || true
cmake --build build --target $T llama-perplexity --parallel 8 | tail -1
S=stage-test21
[ ! -d "$S.tmp" ] || mv "$S.tmp" "$S.tmp.old.$$"
cp -a stage-ip549h "$S.tmp"
for f in build/bin/$T build/bin/llama-perplexity; do install -m 755 "$f" "$S.tmp/bin/"; done
find build -name 'lib*.so' -exec install -m 755 {} "$S.tmp/bin/" \;
[ ! -d "$S" ] || mv "$S" "$S.old.$$"
mv "$S.tmp" "$S"
sha256sum "$S/bin/libggml.so" "$S/bin/libllama.so" stage-ip549h/bin/libggml.so stage-ip549h/bin/libllama.so | cut -c1-16
echo TEST21_OK
