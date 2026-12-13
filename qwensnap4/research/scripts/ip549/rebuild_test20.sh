#!/usr/bin/env bash
# IP-549 step 20: put ggml.c and llama-delta-net.cpp of the lane tree back to the 0015 state, then build_test20.sh
set -euo pipefail
cd ~/inference/qwen4-lane; P=$PWD/pkg; W=/tmp/wt20
[ ! -d $W ] || git -C src worktree remove --force $W
git -C src worktree add -f --detach $W c1ff7dc >/dev/null 2>&1
( cd $W; for p in 0004-ik-ip540-engine.patch 0005-ik-ip543-draft-controller.patch 0006-ik-ip549-prompt-no-head.patch 0007-ik-ip549-prefill-cpu.patch 0008-ik-ip549-npu-experts.patch 0009-ik-ip549-dense-split.patch 0010-ik-ip549-npu-processes.patch 0011-ik-ip549-npu-buffer-tensors.patch 0012-ik-ip549-recurrent-attention.patch 0013-ik-ip549-ple-conv-channel-major.patch 0014-ik-ip549-qsa-rows-in-place.patch 0015-ik-ip549-draft-vocab.patch; do git apply $P/$p; done )
for f in ggml/src/ggml.c src/llama-delta-net.cpp; do cp $W/$f src/$f; done
git -C src worktree remove --force $W
cd ~/inference/ip549 && bash build_test20.sh
