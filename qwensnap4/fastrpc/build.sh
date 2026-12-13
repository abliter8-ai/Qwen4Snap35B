#!/usr/bin/env bash
# Builds the lane's private FastRPC library (libcdsprpc): qualcomm/fastrpc 1bd8835
#   + libcdsprpc-queue-monitor.patch (the queue monitor of qualcomm/fastrpc#377)
#   + apply_qm_async.py (the monitor call runs in a helper thread; munmap, handle close and queue close wait for it)
#   + apply_qm_skip.py (no queue_monitor call for an empty queue; the same change as a diff: libcdsprpc-ip549-qm-skip-empty.patch).
# The library before the last change held an NPU product up to 8 ms after an idle gap. The system library is not
# changed: the lane loads this one from its own fastrpc/ folder.
# Run on the device (needs git, autoconf, automake, libtool, a C compiler, python3):
#   qwensnap4/fastrpc/build.sh [work dir, default ~/inference/ip549/fastrpc-build]
# Result: ~/inference/ip549/fastrpc-lane/libcdsprpc.so.1.0.0 with its libcdsprpc.so.1 and libcdsprpc.so links, where
# qwensnap4/build.sh takes it. The configure options are the ones of the served library.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
W=${1:-$HOME/inference/ip549/fastrpc-build}
OUT=${FASTRPC_OUT:-$HOME/inference/ip549/fastrpc-lane}
P=${FASTRPC_PREFIX:-$HOME/ip465-hexagon/prefix}
FC=1bd8835b65620a898e0d17dda2834071040824bd
if [ ! -d "$W/.git" ]; then mkdir -p "$W"; git init -q "$W"; git -C "$W" remote add origin https://github.com/qualcomm/fastrpc.git; fi
git -C "$W" fetch -q --depth 1 origin "$FC"
git -C "$W" checkout -q -f FETCH_HEAD
git -C "$W" clean -fdxq
[ "$(git -C "$W" rev-parse HEAD)" = "$FC" ]
git -C "$W" apply "$H/libcdsprpc-queue-monitor.patch"
python3 "$H/apply_qm_async.py" "$W"
python3 "$H/apply_qm_skip.py" "$W"
cd "$W"
sh autogen.sh > autogen.log 2>&1  # not executable in the fastrpc tree
./configure --prefix="$P" --with-systemdsystemunitdir="$P/share/systemd" --with-udevrulesdir="$P/share/udev" \
  --with-sysusersdir="$P/share/sysusers" --with-config-base-dir="$P/etc" CFLAGS='-O2 -Wall -pipe -g' > configure.log
make -j"$(nproc)" > make.log 2>&1
mkdir -p "$OUT"
install -m 755 src/.libs/libcdsprpc.so.1.0.0 "$OUT/libcdsprpc.so.1.0.0"
ln -sf libcdsprpc.so.1.0.0 "$OUT/libcdsprpc.so.1"; ln -sf libcdsprpc.so.1.0.0 "$OUT/libcdsprpc.so"
sha256sum "$OUT/libcdsprpc.so.1.0.0"
echo FASTRPC_BUILD_OK
