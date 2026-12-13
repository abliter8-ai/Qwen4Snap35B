#!/usr/bin/env bash
# IP-549 decode step 18: gate of the draft settings mtp:n_max=6 with IP543_TH1=0.35 IP543_THD=0.50 IP543_THV=0.40 on
# the served build (stage-ip549g) on a Snap whose lane is stopped (test port 18091). Run ON the Snap, detached.
# 1. Output distribution of sampled drafts (exact2, 500 samples) with the new settings, for exact2_check.py against
#    ab/s15gate/exact2/exact2-served.json (the served settings, same build).
# 2. stage_gate.sh with the new settings: tiny prompts, two 13K prefills, decode panels, lane qualification, memory.
# usage: s18_gate.sh     Output: ab/s18gate/, ab/s18gate.out, end marker ab/S18-GATE-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/s18gate; mkdir -p "$G/exact2"; rm -f ab/S18-GATE-DONE
S=~/inference/qwen4-lane/stage-ip549g
export QWEN4_SPEC=mtp:n_max=6,p_min=0.0 IP543_TH1=0.35 IP543_THD=0.50 IP543_THV=0.40
echo "== 1. distribution of sampled drafts $(date -u +%T)"
QWEN4_SERVE=$S/serve.sh QWEN4_BIN=$S/bin QWEN4_HOT_FILE=$S/hot-usage.tsv QWEN4_FASTRPC=$S/fastrpc ARM_KEEP=1 bash prefill_arm.sh s18-dist 1 | grep -a prefill || { echo "did not start"; touch ab/S18-GATE-DONE; exit 3; }
grep -a "ip543: draft controller" ~/inference/qwen4-lane/logs/ip549-test.log | tail -1 | sed 's/.*ip543/ip543/'
echo '{"sessions": [{"name": "exact2-n6lo1", "endpoint_port": 18091, "panels": ["exact2"]}]}' > "$G/exact2.cfg.json"
python3 draft_bench.py "$G/exact2.cfg.json" "$G/exact2" > "$G/exact2.out" 2>&1; tail -1 "$G/exact2.out"
bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null
echo "== 2. stage gate $(date -u +%T)"
STAGE=stage-ip549g bash stage_gate.sh 2>&1 | tee "$G/stage-gate.out" | grep -a "prefill\|session\|same bytes\|PASS\|FAIL\|pass\|Mem:\|off:" | cut -c1-300
date -u +%T; touch ab/S18-GATE-DONE
