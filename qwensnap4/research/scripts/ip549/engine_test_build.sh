#!/usr/bin/env bash
# IP-549 step 8: test build of the Qwen4 lane's engine with patches on top of the served build, in a tree of its own
# (~/inference/ip549/engine). The lane's tree (~/inference/qwen4-lane) is not changed. Run ON a Snap as the device user
# with the lane stopped (the build uses the 8 cores).
#   engine_test_build.sh base               pinned source + the two served patches, committed as the base of new patches
#   engine_test_build.sh build [patch ...]  applies the patches to the base and builds bin/ (same flags as build_lane.sh)
set -euo pipefail
E=$HOME/inference/ip549/engine; D=$HOME/inference/qwen4-lane; P=$D/pkg
IK=c1ff7dc1a9967d4d3750ed4b7225dc21054e715d
mkdir -p "$E"; cd "$E"
case "${1:-}" in
  base)
    [ -d src/.git ] || { git init -q src; git -C src remote add origin https://github.com/ikawrakow/ik_llama.cpp.git; }
    git -C src fetch -q --depth 1 origin "$IK"; git -C src checkout -q -f FETCH_HEAD; git -C src clean -fdq
    [ "$(git -C src rev-parse HEAD)" = "$IK" ]
    git -C src apply "$P/0004-ik-ip540-engine.patch"; git -C src apply "$P/0005-ik-ip543-draft-controller.patch"
    git -C src add -A; git -C src -c user.name=ip549 -c user.email=ip549@localhost commit -q -m "served build: pin + 0004 + 0005"
    git -C src tag -f served; git -C src log --oneline -1 ;;
  build)
    shift; git -C src checkout -q -f served; git -C src clean -fdq
    for p in "$@"; do git -C src apply --check "$p"; git -C src apply "$p"; echo "applied $(basename "$p") $(sha256sum "$p" | cut -c1-16)"; done
    cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_IQK_MUL_MAT=ON -DGGML_OPENMP=ON -DGGML_BLAS=OFF \
      -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF > cmake.log
    cmake --build build --target llama-server llama-perplexity --parallel 8 | tail -2
    mkdir -p bin; for f in build/bin/llama-server build/bin/llama-perplexity; do install -m 755 "$f" bin/; done
    find build -name 'lib*.so' -exec install -m 755 {} bin/ \;
    install -m 755 "$D/bin/npud" bin/npud
    LD_LIBRARY_PATH="$E/bin" bin/llama-server --version 2>&1 | head -2; sha256sum bin/llama-server | cut -c1-16; echo BUILD_OK ;;
  *) echo "usage: $0 base | build [patch ...]"; exit 2 ;;
esac
