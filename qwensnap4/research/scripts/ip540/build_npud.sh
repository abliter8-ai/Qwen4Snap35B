#!/usr/bin/env bash
# IP-540: builds the coprocessor and its test clients on a snap, against the lane's Hexagon ggml build.
set -euo pipefail
cd "$(dirname "$0")"
L=~/inference/q9b-handoff/npu
gcc -O2 -Wall -o npud.new npud.c -I"$L/include" -L"$L/lib" -lggml -lggml-base -ldl -Wl,-rpath,"$L/lib"
mv npud.new npud
gcc -O2 -Wall -o npud_test_client npud_test_client.c
gcc -O2 -Wall -o npud_id_bench npud_id_bench.c
sha256sum npud npud_test_client npud_id_bench
