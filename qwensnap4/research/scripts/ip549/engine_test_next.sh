#!/usr/bin/env bash
# IP-549 steps 9 to 11: the next patch of the test tree on a Snap (lane stopped). Run ON the Snap as the device user.
#   engine_test_next.sh <base tag> <apply script> <patch file name> <bin dir name> [new tag]
# Checks out the base tag of ~/inference/ip549/engine/src, runs the apply script on the tree, writes the diff as the
# patch file, builds the server and the perplexity tool into engine/<bin dir>, and builds the coprocessor from
# ~/inference/ip549/npud.c (scripts/ip540/npud.c with apply_npud_ip549.py applied) and npud_guard.cpp into the same
# directory. With a new tag the patched tree is committed and tagged.
set -euo pipefail
H=$HOME/inference/ip549; E=$H/engine; L=$HOME/inference/q9b-handoff/npu
base=$1; apply=$2; patch=$3; bin=$4; tag=${5:-}
cd "$E"
git -C src checkout -q -f "$base"; git -C src clean -fdq
python3 "$apply" src
git -C src diff > "$E/$patch"; echo "patch $patch $(sha256sum "$E/$patch" | cut -c1-16) $(wc -l < "$E/$patch") lines"
cmake --build build --target llama-server llama-perplexity --parallel 8 2>&1 | grep -E "warning: unused|error|Error" | head -20 || true
cmake --build build --target llama-server llama-perplexity --parallel 8 | tail -1
mkdir -p "$bin"; for f in build/bin/llama-server build/bin/llama-perplexity; do install -m 755 "$f" "$bin/"; done
find build -name 'lib*.so' -exec install -m 755 {} "$bin/" \;
W=$(mktemp -d); cd "$W"
gcc -O2 -Wall -c "$H/npud.c" -I"$H" -I"$L/include"
g++ -O2 -Wall -c "$H/npud_guard.cpp" -I"$L/include"
g++ -o npud npud.o npud_guard.o -L"$L/lib" -lggml -lggml-base -ldl -lm -lpthread -Wl,-rpath,"$L/lib"
install -m 755 npud "$E/$bin/npud"; cd "$E"
if [ -n "$tag" ]; then
  git -C src add -A; git -C src -c user.name=ip549 -c user.email=ip549@localhost commit -q -m "$patch"; git -C src tag -f "$tag"
fi
sha256sum "$bin/llama-server" "$bin/libggml.so" "$bin/npud" | cut -c1-16,65-; echo BUILD_OK
