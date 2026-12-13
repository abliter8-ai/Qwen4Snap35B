#!/usr/bin/env bash
# IP-549 step 22: writes 0019-ik-ip549-hot-native.patch (apply_0019.py) on a clean worktree of c1ff7dc with patches 0004
# to 0015, 0017 and 0018. Run ON a Snap with the lane package in ~/inference/qwen4-lane/pkg.
set -euo pipefail
cd ~/inference/qwen4-lane; P=$PWD/pkg; W=/tmp/wtp22
[ ! -d $W ] || git -C src worktree remove --force $W
git -C src worktree add -f --detach $W c1ff7dc >/dev/null 2>&1
cd $W
for p in 0004-ik-ip540-engine.patch 0005-ik-ip543-draft-controller.patch 0006-ik-ip549-prompt-no-head.patch 0007-ik-ip549-prefill-cpu.patch 0008-ik-ip549-npu-experts.patch 0009-ik-ip549-dense-split.patch 0010-ik-ip549-npu-processes.patch 0011-ik-ip549-npu-buffer-tensors.patch 0012-ik-ip549-recurrent-attention.patch 0013-ik-ip549-ple-conv-channel-major.patch 0014-ik-ip549-qsa-rows-in-place.patch 0015-ik-ip549-draft-vocab.patch 0017-ik-ip549-npu-async.patch 0018-ik-ip549-two-halves.patch; do
  git apply --index "$P/$p"
done
python3 "$P/apply_0019.py" . >/dev/null
git diff > "$P/0019-ik-ip549-hot-native.patch"
cd ~/inference/qwen4-lane
git -C src worktree remove --force $W
wc -l "$P/0019-ik-ip549-hot-native.patch"
sha256sum "$P/0019-ik-ip549-hot-native.patch" | cut -c1-16
echo PATCH22_OK
