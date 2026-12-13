#!/usr/bin/env bash
# IP-549 step 22: cross-build of the Hexagon runtime with the native IQ kernels (hex-iq-native.patch) on ultra.
# Tree: ~/ip549-hexbuild/llama.cpp-iq, a worktree of llama.cpp cc063c92 with the W8A8 switches of step 19
# (apply_hex_w8a8_min.py, committed in the worktree) and hex-iq-native.patch applied. Toolchain: arm64-linux:v0.8.
# Output: pkg-linux-iq (lib/ goes to ~/inference/q9b-handoff/npu-iq/lib on each Snap).
#   git -C ~/ip549-hexbuild/llama.cpp worktree add ../llama.cpp-iq cc063c92c
#   (cd ../llama.cpp-iq && python3 <repo>/scripts/ip549/apply_hex_w8a8_min.py . && git commit -am w8a8 && git apply <repo>/scripts/ip549/hex-iq-native.patch)
#   cp ~/ip549-hexbuild/llama.cpp/CMakeUserPresets.json ~/ip549-hexbuild/llama.cpp-iq/
set -euo pipefail
cd ~/ip549-hexbuild/llama.cpp-iq
docker run --rm -u $(id -u):$(id -g) --volume $(pwd):/workspace --platform linux/amd64 ghcr.io/snapdragon-toolchain/arm64-linux:v0.8 \
  bash -lc "cd /workspace && cmake --preset arm64-linux-snapdragon-release -B build-snapdragon && cmake --build build-snapdragon -j \$(nproc) && cmake --install build-snapdragon --prefix pkg-linux-iq"
echo BUILD_DONE
