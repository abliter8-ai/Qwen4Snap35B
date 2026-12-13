#!/usr/bin/env bash
# IP-549: puts a pinned build of the Qwen4 lane (a stage directory made by scripts/ip542/build_lane.sh) into the lane of
# one Snap and restarts the lane when it is idle. Run on the workstation:
#   scripts/ip549/rollout.sh <snap1|snap2|snap3> [first 13K prefill check: yes|no, default yes]
#   scripts/ip549/rollout.sh copy <host>     copies the stage from snap3 to another host through the workstation
#   scripts/ip549/rollout.sh back <host>     puts the build before this roll-out back and restarts the lane
# STAGE names the stage directory (default stage-ip549j: step 22, hot IQ experts in their own type, patch 0019; the
# coprocessor on the Hexagon runtime cc063c92 + hex-iq-native.patch in ~/inference/q9b-handoff/npu-iq, which must be on
# the host) and PREV the suffix of the copies of the build that served before it (default ip549s21: stage-ip549i, step 21). Since step 13 the roll-out also installs the stage's private FastRPC library.
# IP-555 (patch 0020, 300K context, prompt cache and checkpoints on the NVMe): STAGE=stage-ip555a PREV=ip549s22.
# Earlier roll-outs: step 22 STAGE=stage-ip549j PREV=ip549s21; step 21 STAGE=stage-ip549i PREV=ip549s19; step 19 STAGE=stage-ip549h PREV=ip549s15; step 15 STAGE=stage-ip549g PREV=ip549s14; step 14 STAGE=stage-ip549f PREV=ip549s13b; step 13 STAGE=stage-ip549e PREV=ip549s13a (snap2: PREV=ip549s12); step 13 first part STAGE=stage-ip549d PREV=ip549s12; step 12 STAGE=stage-ip549c PREV=ip549s11; steps 9 to 11 STAGE=stage-ip549b PREV=ip549s7; step 7
# STAGE=stage-ip549 PREV=ip546. Those copies stay on the hosts.
set -euo pipefail
STAGE=${STAGE:-stage-ip555a}; PREV=${PREV:-ip549s22}
idle='for i in $(seq 360); do curl -s -m 3 http://127.0.0.1:8091/metrics | grep -q "^llamacpp:requests_processing 0" && break; pgrep -x "llama-s[e]rver" >/dev/null || break; sleep 5; done'
restart() { # <host>: waits for an idle slot, restarts the unit, waits for health
  ssh -o ConnectTimeout=8 "$1" "$idle"
  ssh -o ConnectTimeout=8 -o User=root "$1" 'systemctl reset-failed snap-qwen4 2>/dev/null; systemctl restart snap-qwen4; systemctl is-active snap-qwen4'
  ssh -o ConnectTimeout=8 "$1" 'for i in $(seq 240); do curl -s -m 2 http://127.0.0.1:8091/health | grep -q "\"ok\"" && break; sleep 2; done; curl -s -m 3 http://127.0.0.1:8091/health; echo'
}
case "$1" in
  copy) # stage of snap3 to another host, through the workstation; checked against BUILD.txt
    h=$2
    ssh -o ConnectTimeout=8 snap3 "tar -C ~/inference/qwen4-lane -cf - $STAGE" | ssh -o ConnectTimeout=8 "$h" "cd ~/inference/qwen4-lane && { [ ! -d $STAGE ] || mv $STAGE $STAGE.old.\$\$; } && tar -xf -"
    ssh -o ConnectTimeout=8 "$h" "cd ~/inference/qwen4-lane/$STAGE && grep -E '^[0-9a-f]{64}  ' BUILD.txt | sha256sum -c --quiet && echo STAGE_OK"
    exit ;;
  back)
    h=$2
    ssh -o ConnectTimeout=8 "$h" "set -e; cd ~/inference/qwen4-lane; [ -d bin.$PREV ] && [ -f serve.sh.$PREV ]
      for f in bin.$PREV/*; do install -m 755 \"\$f\" bin/; done; install -m 755 serve.sh.$PREV serve.sh; install -m 644 BUILD.txt.$PREV BUILD.txt
      [ ! -f hot-usage.tsv.$PREV ] || install -m 644 hot-usage.tsv.$PREV hot-usage.tsv
      [ -f draft-vocab.txt.$PREV ] || mv -f draft-vocab.txt draft-vocab.txt.off 2>/dev/null || true
      [ ! -d fastrpc.$PREV ] || install -m 755 fastrpc.$PREV/libcdsprpc.so.1.0.0 fastrpc/libcdsprpc.so.1.0.0
      sha256sum bin/npud fastrpc/libcdsprpc.so.1.0.0 serve.sh hot-usage.tsv | cut -c1-16 | tr '\n' ' '; echo"
    restart "$h"; exit ;;
esac
h=$1
ssh -o ConnectTimeout=8 "$h" "set -e; cd ~/inference/qwen4-lane; S=$STAGE
  ( cd \$S && grep -E '^[0-9a-f]{64}  ' BUILD.txt | sha256sum -c --quiet )
  cmp -s \$S/chat_template.jinja chat_template.jinja
  [ -d fastrpc.$PREV ] || cp -a fastrpc fastrpc.$PREV
  [ -d bin.$PREV ] || cp -a bin bin.$PREV
  [ -f serve.sh.$PREV ] || cp -p serve.sh serve.sh.$PREV
  [ -f BUILD.txt.$PREV ] || cp -p BUILD.txt BUILD.txt.$PREV
  [ -f hot-usage.tsv.$PREV ] || cp -p hot-usage.tsv hot-usage.tsv.$PREV
  for f in \$S/bin/*; do install -m 755 \"\$f\" bin/; done
  install -m 644 \$S/hot-usage.tsv hot-usage.tsv
  install -m 644 \$S/draft-vocab.txt draft-vocab.txt
  install -m 644 \$S/pipe2-costs.tsv pipe2-costs.tsv
  install -m 755 \$S/fastrpc/libcdsprpc.so.1.0.0 fastrpc/libcdsprpc.so.1.0.0
  install -m 755 \$S/serve.sh serve.sh
  install -m 644 \$S/BUILD.txt BUILD.txt
  sha256sum bin/llama-s*r bin/libggml.so bin/npud fastrpc/libcdsprpc.so.1.0.0 serve.sh hot-usage.tsv | cut -c1-16 | tr '\n' ' '; echo"
restart "$h"
ssh -o ConnectTimeout=8 "$h" 'pid=$(pgrep -x "llama-s[e]rver")
  tr "\0" "\n" < /proc/$pid/environ | grep "^IP543_\|^IP540_HOT\|^IP540_NPU=\|^IP549_\|^IP540_EXPERT" | tr "\n" " "; echo
  tr "\0" "\n" < /proc/$(pgrep -x npud | head -1)/environ | grep "^NPUD_MAX_MB"; echo "coprocessor processes: $(pgrep -x npud | wc -l)"
  curl -s -m 3 http://127.0.0.1:8091/props | grep -o "\"n_ctx\":[0-9]*" | head -1
  journalctl -u snap-qwen4 --no-pager --since "-6 min" 2>/dev/null | grep -a "weights on the NPU\|hot experts\|coprocessor" | tail -6 | cut -c1-240
  free -m | sed -n 2p'
[ "${2:-yes}" = yes ] && ssh -o ConnectTimeout=8 "$h" 'cd ~/inference/ip549 && python3 prefill_probe.py 8091 2; journalctl -u snap-qwen4 --no-pager --since "-6 min" | grep -ac "NPU coprocessor off"'
