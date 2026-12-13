#!/usr/bin/env bash
# IP-542: builds the Qwen4 lane's engine on a Snap from pins, in a clean checkout.
#   ~/inference/qwen4-lane/pkg/ must hold the files that scripts/ip549/lane_pkg.sh puts there: the patches 0004 (IP-540),
#   0005 (IP-543), 0006 to 0015, 0017 to 0019 (IP-549), 0020 (IP-555), npud.c (the IP-549 coprocessor), npud_guard.cpp, ip540_proto.h,
#   libcdsprpc.so.1.0.0 (the IP-540 private library + the IP-549 step 13 change), serve.sh, chat_template.jinja, hot-usage.tsv, draft-vocab.txt, pipe2-costs.tsv and PINS.sha256.
#   Run as the device user with the lane stopped (the build uses the 8 cores):  bash ~/inference/qwen4-lane/pkg/build_lane.sh
# Result: ~/inference/qwen4-lane/stage-ip555a/{bin,fastrpc,serve.sh,chat_template.jinja,hot-usage.tsv,draft-vocab.txt,pipe2-costs.tsv,BUILD.txt}.
# The lane's own bin/ and serve.sh do not change: scripts/ip549/rollout.sh installs the stage and restarts the lane.
set -euo pipefail
D=$HOME/inference/qwen4-lane
P=$D/pkg
S=$D/${QWEN4_STAGE:-stage-ip555a}
# Hexagon runtime of the coprocessor (IP-549 step 19): llama.cpp cc063c92 + apply_hex_w8a8_min.py, cross-built on ultra;
# serve.sh runs it with GGML_HEXAGON_MM_SELECT=2 (fp16 HMX, the served logits exactly)
# IP-549 step 22: the same runtime + hex-iq-native.patch (native IQ2_XS, IQ2_S and IQ3_XXS kernels), in npu-iq
L=$HOME/inference/q9b-handoff/${QWEN4_NPU_RT:-npu-iq}
grep -q '^cc063c92ce1f190ae0613dc6128f3bfe85f20e5f' "$L/COMMIT.txt" || { echo "runtime $L is not the pinned cc063c92 build"; exit 1; }
IK=c1ff7dc1a9967d4d3750ed4b7225dc21054e715d
PATCHES="0004-ik-ip540-engine.patch 0005-ik-ip543-draft-controller.patch 0006-ik-ip549-prompt-no-head.patch 0007-ik-ip549-prefill-cpu.patch 0008-ik-ip549-npu-experts.patch 0009-ik-ip549-dense-split.patch 0010-ik-ip549-npu-processes.patch 0011-ik-ip549-npu-buffer-tensors.patch 0012-ik-ip549-recurrent-attention.patch 0013-ik-ip549-ple-conv-channel-major.patch 0014-ik-ip549-qsa-rows-in-place.patch 0015-ik-ip549-draft-vocab.patch 0017-ik-ip549-npu-async.patch 0018-ik-ip549-two-halves.patch 0019-ik-ip549-hot-native.patch 0020-ik-ip555-prompt-disk.patch"
cd "$D"
exec > >(tee -a "$D/logs/build.log") 2>&1
date -u +%FT%TZ
( cd "$P" && sha256sum -c --quiet PINS.sha256 )
if [ ! -d src/.git ]; then
  git init -q src
  git -C src remote add origin https://github.com/ikawrakow/ik_llama.cpp.git
fi
git -C src fetch -q --depth 1 origin "$IK"
git -C src checkout -q -f FETCH_HEAD
git -C src clean -fdq
[ "$(git -C src rev-parse HEAD)" = "$IK" ]
for p in $PATCHES; do git -C src apply --check "$P/$p"; git -C src apply "$P/$p"; done
rm -rf build "$S"
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_IQK_MUL_MAT=ON -DGGML_OPENMP=ON -DGGML_BLAS=OFF \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF > logs/cmake.log
cmake --build build --target llama-server llama-perplexity --parallel 8 | tail -2
mkdir -p "$S/bin" "$S/fastrpc" run
for f in build/bin/llama-server build/bin/llama-perplexity; do install -m 755 "$f" "$S/bin/"; done
find build -name 'lib*.so' -exec install -m 755 {} "$S/bin/" \;
# the coprocessor: C source + the C++ guard that turns a refused NPU call into an error reply (IP-549 step 8c)
W=$(mktemp -d)
gcc -O2 -Wall -c -o "$W/npud.o" "$P/npud.c" -I"$P" -I"$L/include"
g++ -O2 -Wall -c -o "$W/npud_guard.o" "$P/npud_guard.cpp" -I"$L/include"
g++ -o "$S/bin/npud" "$W/npud.o" "$W/npud_guard.o" -L"$L/lib" -lggml -lggml-base -ldl -lm -lpthread -Wl,-rpath,"$L/lib"
install -m 755 "$P/libcdsprpc.so.1.0.0" "$S/fastrpc/libcdsprpc.so.1.0.0"
# the loader asks for libcdsprpc.so.1: without the links a stage started with QWEN4_FASTRPC=$S/fastrpc gets the stock library
ln -sf libcdsprpc.so.1.0.0 "$S/fastrpc/libcdsprpc.so.1"; ln -sf libcdsprpc.so.1.0.0 "$S/fastrpc/libcdsprpc.so"
install -m 755 "$P/serve.sh" "$S/serve.sh"
install -m 644 "$P/chat_template.jinja" "$S/chat_template.jinja"
install -m 644 "$P/hot-usage.tsv" "$S/hot-usage.tsv"
install -m 644 "$P/draft-vocab.txt" "$S/draft-vocab.txt"
install -m 644 "$P/pipe2-costs.tsv" "$S/pipe2-costs.tsv"
{
  echo "built $(date -u +%FT%TZ) on $(hostname)"
  echo "ik_llama.cpp $IK + patches:"
  for p in $PATCHES; do echo "  $p $(sha256sum "$P/$p" | cut -c1-16)"; done
  echo "coprocessor: npud.c $(sha256sum "$P/npud.c" | cut -c1-16) + npud_guard.cpp $(sha256sum "$P/npud_guard.cpp" | cut -c1-16)"
  echo "Hexagon ggml runtime: $L ($(head -1 "$L/COMMIT.txt" | cut -c1-12), $(sha256sum "$L/lib/libggml-htp-v73.so" | cut -c1-16) htp-v73)"
  ( cd "$S" && sha256sum bin/* fastrpc/libcdsprpc.so.1.0.0 serve.sh chat_template.jinja hot-usage.tsv draft-vocab.txt pipe2-costs.tsv )
} > "$S/BUILD.txt"
LD_LIBRARY_PATH="$S/bin" "$S/bin/llama-server" --version 2>&1 | head -3
date -u +%FT%TZ
echo BUILD_OK
