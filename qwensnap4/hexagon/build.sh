#!/usr/bin/env bash
# Builds the Hexagon NPU runtime that the coprocessor (npud) links: llama.cpp cc063c92 + the W8A8 switches
# (apply_hex_w8a8_min.py; the lane runs GGML_HEXAGON_MM_SELECT=2, fp16 HMX) + the native IQ2_XS, IQ2_S and IQ3_XXS
# kernels (hex-iq-native.patch, ported from Kyoufi/llama.cpp-sm8750-hexagon PR #4, MIT).
# Runs on an x86_64 host with Docker: the snapdragon-toolchain image cross-builds the arm64 Linux libraries and the
# Hexagon DSP skeletons (llama.cpp docs/backend/snapdragon/linux.md).
#   qwensnap4/hexagon/build.sh [work dir, default ./hexagon-build]
# Result: <work dir>/npu-iq/{lib,include,COMMIT.txt}. Copy that folder to ~/inference/q9b-handoff/npu-iq on the device:
# qwensnap4/build.sh and the lane's serve.sh take the runtime from there.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${1:-hexagon-build}"; W=$(cd "${1:-hexagon-build}" && pwd)
LC=cc063c92ce1f190ae0613dc6128f3bfe85f20e5f
IMG=ghcr.io/snapdragon-toolchain/arm64-linux:v0.8
cd "$W"
if [ ! -d llama.cpp/.git ]; then git init -q llama.cpp; git -C llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git; fi
git -C llama.cpp fetch -q --depth 1 origin "$LC"
git -C llama.cpp checkout -q -f FETCH_HEAD
git -C llama.cpp clean -fdxq
[ "$(git -C llama.cpp rev-parse HEAD)" = "$LC" ]
python3 "$H/apply_hex_w8a8_min.py" llama.cpp
git -C llama.cpp apply "$H/hex-iq-native.patch"
cp llama.cpp/docs/backend/snapdragon/CMakeUserPresets.json llama.cpp/
docker run --rm -u "$(id -u):$(id -g)" --volume "$W/llama.cpp:/workspace" --platform linux/amd64 "$IMG" \
  bash -lc 'cd /workspace && cmake --preset arm64-linux-snapdragon-release -B build-snapdragon && cmake --build build-snapdragon -j "$(nproc)" && cmake --install build-snapdragon --prefix pkg'
rm -rf npu-iq; mkdir -p npu-iq
cp -a llama.cpp/pkg/lib llama.cpp/pkg/include npu-iq/
{
  echo "$LC + apply_hex_w8a8_min.py + hex-iq-native.patch (sha256 $(sha256sum "$H/hex-iq-native.patch" | cut -c1-16))"
  echo "libggml-htp-v73.so $(sha256sum npu-iq/lib/libggml-htp-v73.so | cut -c1-16), libggml-hexagon.so.1.2.0 $(sha256sum npu-iq/lib/libggml-hexagon.so.1.2.0 | cut -c1-16); built by qwensnap4/hexagon/build.sh"
} > npu-iq/COMMIT.txt
cat npu-iq/COMMIT.txt
echo HEXAGON_BUILD_OK
