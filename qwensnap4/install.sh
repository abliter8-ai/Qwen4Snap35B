#!/usr/bin/env bash
# Puts a stage made by qwensnap4/build.sh into the lane (~/inference/qwen4-lane) and restarts the lane when its slot is
# idle. The files it replaces stay as bin.prev/, fastrpc.prev/ and <file>.prev, so --back returns to them.
#   qwensnap4/install.sh <stage dir>    check the stage against its BUILD.txt, install, restart
#   qwensnap4/install.sh --back         the files before the last install, restart
#   qwensnap4/install.sh --unit         write /etc/systemd/system/snap-qwen4.service for this user and enable it (sudo)
# Run as the device user. The restart and --unit use sudo; QWEN4_NO_RESTART=1 installs without the restart. The unit
# stops the lane with SIGTERM only: never kill the server or npud with SIGKILL (docs/TRAPS.md).
set -euo pipefail
Q=$(cd "$(dirname "$0")" && pwd)
D=$HOME/inference/qwen4-lane
FILES="serve.sh BUILD.txt hot-usage.tsv draft-vocab.txt pipe2-costs.tsv chat_template.jinja"
restart() {
  if [ -n "${QWEN4_NO_RESTART:-}" ]; then echo "installed; the lane runs the new files after: sudo systemctl restart snap-qwen4"; return; fi
  for _ in $(seq 360); do
    curl -s -m 3 http://127.0.0.1:8091/metrics | grep -q '^llamacpp:requests_processing 0' && break
    pgrep -x 'llama-s[e]rver' >/dev/null || break
    sleep 5
  done
  sudo systemctl reset-failed snap-qwen4 2>/dev/null || true
  sudo systemctl restart snap-qwen4
  for _ in $(seq 240); do curl -s -m 2 http://127.0.0.1:8091/health | grep -q '"ok"' && break; sleep 2; done
  curl -s -m 3 http://127.0.0.1:8091/health; echo
  echo "coprocessor processes: $(pgrep -x npud | wc -l)"
  journalctl -u snap-qwen4 --no-pager --since -6min 2>/dev/null | grep -a 'NPU coprocessor\|hot experts' | tail -4 | cut -c1-200 || true
}
case "${1:?usage: install.sh <stage dir> | --back | --unit}" in
  --unit)
    sed -e "s#@USER@#$(id -un)#g" -e "s#@HOME@#$HOME#g" "$Q/lane/snap-qwen4.service.in" | sudo tee /etc/systemd/system/snap-qwen4.service > /dev/null
    sudo systemctl daemon-reload
    sudo systemctl enable snap-qwen4
    echo "unit written and enabled; start: sudo systemctl start snap-qwen4"
    exit ;;
  --back)
    cd "$D"
    [ -d bin.prev ] || { echo "no bin.prev in $D"; exit 1; }
    for f in bin.prev/*; do install -m 755 "$f" bin/; done
    [ ! -d fastrpc.prev ] || install -m 755 fastrpc.prev/libcdsprpc.so.1.0.0 fastrpc/libcdsprpc.so.1.0.0
    for f in $FILES; do [ ! -f "$f.prev" ] || install -m 644 "$f.prev" "$f"; done
    chmod 755 serve.sh
    restart; exit ;;
esac
S=$(cd "$1" && pwd)
( cd "$S" && grep -E '^[0-9a-f]{64}  ' BUILD.txt | sha256sum -c --quiet )
mkdir -p "$D"/{bin,fastrpc,model,model-mtp1207,logs,run,stats,qual}
cd "$D"
if [ -n "$(ls -A bin)" ]; then
  rm -rf bin.prev fastrpc.prev; cp -a bin bin.prev; cp -a fastrpc fastrpc.prev
  for f in $FILES; do [ ! -f "$f" ] || cp -p "$f" "$f.prev"; done
fi
for f in "$S"/bin/*; do install -m 755 "$f" bin/; done
install -m 755 "$S/fastrpc/libcdsprpc.so.1.0.0" fastrpc/libcdsprpc.so.1.0.0
ln -sf libcdsprpc.so.1.0.0 fastrpc/libcdsprpc.so.1; ln -sf libcdsprpc.so.1.0.0 fastrpc/libcdsprpc.so
install -m 755 "$S/serve.sh" serve.sh
for f in BUILD.txt hot-usage.tsv draft-vocab.txt pipe2-costs.tsv chat_template.jinja; do install -m 644 "$S/$f" "$f"; done
sha256sum bin/llama-server bin/libggml.so bin/libllama.so bin/npud fastrpc/libcdsprpc.so.1.0.0 serve.sh | cut -c1-16 | tr '\n' ' '; echo
if [ ! -f /etc/systemd/system/snap-qwen4.service ]; then
  echo "installed. No unit yet: run qwensnap4/install.sh --unit, put the model files in place (docs/BUILD.md), then sudo systemctl start snap-qwen4"
  exit
fi
restart
