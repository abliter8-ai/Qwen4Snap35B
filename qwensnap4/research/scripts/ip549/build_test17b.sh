#!/usr/bin/env bash
# IP-549 step 17b: rebuild stage-test17h with the arena version of apply_huge1g.py on the tree of stage-test17.
set -euo pipefail
D=~/inference/qwen4-lane; cd "$D"; P=$PWD/pkg; W=/tmp/wt17
[ ! -d $W ] || git -C src worktree remove --force $W
git -C src worktree add -f --detach $W c1ff7dc >/dev/null 2>&1
( cd $W; for p in 0004-ik-ip540-engine.patch 0005-ik-ip543-draft-controller.patch 0006-ik-ip549-prompt-no-head.patch 0007-ik-ip549-prefill-cpu.patch 0008-ik-ip549-npu-experts.patch 0009-ik-ip549-dense-split.patch 0010-ik-ip549-npu-processes.patch 0011-ik-ip549-npu-buffer-tensors.patch 0012-ik-ip549-recurrent-attention.patch 0013-ik-ip549-ple-conv-channel-major.patch 0014-ik-ip549-qsa-rows-in-place.patch 0015-ik-ip549-draft-vocab.patch; do git apply $P/$p; done )
cp $W/ggml/src/ggml-backend.cpp src/ggml/src/ggml-backend.cpp
git -C src worktree remove --force $W
python3 pkg/apply_huge1g.py src
T=llama-server
cmake --build build --target $T llama-perplexity --parallel 8 2>&1 | grep -E " error" -A3 | head -30 || true
cmake --build build --target $T llama-perplexity --parallel 8 | tail -1
find build -name 'libggml.so' -exec install -m 755 {} stage-test17h/bin/ \;
sha256sum stage-test17h/bin/libggml.so | cut -c1-16
echo TEST17B_OK
