#!/usr/bin/env bash
# IP-549 step 22: put src/llama.cpp (the file patch 0019 changes) back to the 0018 state, then build_test22.sh (applies
# the current apply_0019.py). Run ON the Snap as the device user with the lane stopped.
set -euo pipefail
cd ~/inference/qwen4-lane; P=$PWD/pkg; W=/tmp/wt22
[ ! -d $W ] || git -C src worktree remove --force $W
git -C src worktree add -f --detach $W c1ff7dc >/dev/null 2>&1
( cd $W; for p in 0004-ik-ip540-engine.patch 0005-ik-ip543-draft-controller.patch 0006-ik-ip549-prompt-no-head.patch 0007-ik-ip549-prefill-cpu.patch 0008-ik-ip549-npu-experts.patch 0009-ik-ip549-dense-split.patch 0010-ik-ip549-npu-processes.patch 0011-ik-ip549-npu-buffer-tensors.patch 0012-ik-ip549-recurrent-attention.patch 0013-ik-ip549-ple-conv-channel-major.patch 0014-ik-ip549-qsa-rows-in-place.patch 0015-ik-ip549-draft-vocab.patch 0017-ik-ip549-npu-async.patch 0018-ik-ip549-two-halves.patch; do git apply $P/$p; done )
cmp -s $W/src/llama.cpp src/src/llama.cpp || cp $W/src/llama.cpp src/src/llama.cpp
git -C src worktree remove --force $W
cd ~/inference/ip549 && bash build_test22.sh
