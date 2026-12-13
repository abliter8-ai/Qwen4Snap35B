#!/usr/bin/env bash
# IP-549 step 21: write the patch files 0017 (asynchronous NPU groups) and 0018 (two prompt halves in flight) from
# apply_0017.py and apply_0018.py, on a clean worktree of the pinned engine commit with 0004 to 0015 applied.
# Run ON a Snap as the device user. Result: pkg/0017-ik-ip549-npu-async.patch, pkg/0018-ik-ip549-two-halves.patch
set -euo pipefail
cd ~/inference/qwen4-lane; P=$PWD/pkg; W=/tmp/wtp21
[ ! -d $W ] || git -C src worktree remove --force $W
git -C src worktree add -f --detach $W c1ff7dc >/dev/null 2>&1
cd $W
for p in 0004-ik-ip540-engine.patch 0005-ik-ip543-draft-controller.patch 0006-ik-ip549-prompt-no-head.patch 0007-ik-ip549-prefill-cpu.patch 0008-ik-ip549-npu-experts.patch 0009-ik-ip549-dense-split.patch 0010-ik-ip549-npu-processes.patch 0011-ik-ip549-npu-buffer-tensors.patch 0012-ik-ip549-recurrent-attention.patch 0013-ik-ip549-ple-conv-channel-major.patch 0014-ik-ip549-qsa-rows-in-place.patch 0015-ik-ip549-draft-vocab.patch; do
  git apply --index "$P/$p"
done
python3 "$P/apply_0017.py" . >/dev/null
git diff > "$P/0017-ik-ip549-npu-async.patch"
git add -u
python3 "$P/apply_0018.py" . >/dev/null
git diff > "$P/0018-ik-ip549-two-halves.patch"
cd ~/inference/qwen4-lane
git -C src worktree remove --force $W
wc -l "$P/0017-ik-ip549-npu-async.patch" "$P/0018-ik-ip549-two-halves.patch"
sha256sum "$P/0017-ik-ip549-npu-async.patch" "$P/0018-ik-ip549-two-halves.patch" | cut -c1-16
echo PATCH21_OK
