#!/usr/bin/env bash
# Builds the Qwen4Snap35B lane on the device from this repository: the engine (this tree: ik_llama.cpp c1ff7dc1 and the
# Qwen4Snap35B commits on it), the NPU coprocessor (qwensnap4/npud) and a stage folder with every file of the lane.
# Needs: the Hexagon runtime in ~/inference/q9b-handoff/npu-iq (qwensnap4/hexagon/build.sh), the private FastRPC library
# in ~/inference/ip549/fastrpc-lane (qwensnap4/fastrpc/build.sh), cmake, ninja, gcc/g++.
# The build uses the 8 cores and some GB of memory: on a 32 GB device stop the lane first (sudo systemctl stop snap-qwen4).
#   qwensnap4/build.sh [stage dir, default ~/inference/qwen4-lane/stage-qwensnap4]
# Then qwensnap4/install.sh <stage dir> puts the stage into the lane and restarts it.
set -euo pipefail
Q=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$Q/.." && pwd)
D=$HOME/inference/qwen4-lane
S=${1:-$D/stage-qwensnap4}
L=${QWEN4_NPU_RT:-$HOME/inference/q9b-handoff/npu-iq}
RPC=${QWEN4_FASTRPC_LIB:-$HOME/inference/ip549/fastrpc-lane/libcdsprpc.so.1.0.0}
B=${QWEN4_BUILD_DIR:-$ROOT/build-qwensnap4}
grep -q '^cc063c92ce1f190ae0613dc6128f3bfe85f20e5f' "$L/COMMIT.txt" || { echo "$L is not the pinned Hexagon runtime (qwensnap4/hexagon/build.sh)"; exit 1; }
[ -f "$RPC" ] || { echo "no FastRPC library at $RPC (qwensnap4/fastrpc/build.sh)"; exit 1; }
date -u +%FT%TZ
REV=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)
DIRTY=$(git -C "$ROOT" status --porcelain --untracked-files=no 2>/dev/null | grep -c . || true)
mkdir -p "$B"
cmake -S "$ROOT" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_IQK_MUL_MAT=ON -DGGML_OPENMP=ON \
  -DGGML_BLAS=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF > "$B/cmake.log"
cmake --build "$B" --target llama-server llama-perplexity --parallel "$(nproc)" | tail -2
rm -rf "$S"; mkdir -p "$S/bin" "$S/fastrpc"
for f in "$B/bin/llama-server" "$B/bin/llama-perplexity"; do install -m 755 "$f" "$S/bin/"; done
find "$B" -name 'lib*.so' -exec install -m 755 {} "$S/bin/" \;
# the coprocessor: C source + the C++ guard that turns a refused NPU call into an error reply
W=$(mktemp -d)
gcc -O2 -Wall -c -o "$W/npud.o" "$Q/npud/npud.c" -I"$Q/npud" -I"$L/include"
g++ -O2 -Wall -c -o "$W/npud_guard.o" "$Q/npud/npud_guard.cpp" -I"$L/include"
g++ -o "$S/bin/npud" "$W/npud.o" "$W/npud_guard.o" -L"$L/lib" -lggml -lggml-base -ldl -lm -lpthread -Wl,-rpath,"$L/lib"
rm -rf "$W"
install -m 755 "$RPC" "$S/fastrpc/libcdsprpc.so.1.0.0"
# the loader asks for libcdsprpc.so.1: without the links a start with QWEN4_FASTRPC=$S/fastrpc gets the system library
ln -sf libcdsprpc.so.1.0.0 "$S/fastrpc/libcdsprpc.so.1"; ln -sf libcdsprpc.so.1.0.0 "$S/fastrpc/libcdsprpc.so"
install -m 755 "$Q/lane/serve.sh" "$S/serve.sh"
for f in chat_template.jinja hot-usage.tsv draft-vocab.txt pipe2-costs.tsv; do install -m 644 "$Q/lane/$f" "$S/$f"; done
{
  echo "built $(date -u +%FT%TZ) on $(hostname) by qwensnap4/build.sh"
  echo "Qwen4Snap35B $REV ($([ "$DIRTY" = 0 ] && echo clean || echo "$DIRTY files changed"))"
  echo "coprocessor: npud.c $(sha256sum "$Q/npud/npud.c" | cut -c1-16) + npud_guard.cpp $(sha256sum "$Q/npud/npud_guard.cpp" | cut -c1-16)"
  echo "Hexagon ggml runtime: $L ($(head -1 "$L/COMMIT.txt" | cut -c1-12), $(sha256sum "$L/lib/libggml-htp-v73.so" | cut -c1-16) htp-v73)"
  ( cd "$S" && sha256sum bin/* fastrpc/libcdsprpc.so.1.0.0 serve.sh chat_template.jinja hot-usage.tsv draft-vocab.txt pipe2-costs.tsv )
} > "$S/BUILD.txt"
LD_LIBRARY_PATH="$S/bin" "$S/bin/llama-server" --version 2>&1 | head -2
date -u +%FT%TZ
echo "stage: $S"
echo BUILD_OK
