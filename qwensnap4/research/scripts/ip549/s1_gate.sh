#!/usr/bin/env bash
# IP-549 step 8: gates of the prefill candidate on a Snap whose lane is stopped (test port 18091).
# Candidate "S1": patches 0006 to 0008, one NPU session, hot routed experts in a type that holds their weights
# (IP540_HOT_TYPE=auto, IP540_HOT_MB=900: the session stays under the backend's 2,992 MiB mapping window).
# S1_TYPE=q4_k gives the variant with every stack as Q4_K, S1_MB another budget.
# 1. Perplexity of the same text with three profiles of the same binary: the served paths (IP549_OLD=3, no hot experts),
#    the new CPU paths, and S1.
# 2. S1 on the test port: fixed greedy replies (prefill_exact.py), two 13K prefills with the greedy and thinking decode
#    panels (lane_ab.sh), the lane qualification (qualify_test_port.py), and the same prefill of the text that the hot set
#    was learned on (real-a).
#    tiny_prompt.py: a 3-token prompt has no prompt block, so its greedy reply must be the same bytes as with the served
#    paths (the control is the 0006 build: QWEN4_BIN=engine/bin-0006).
# usage: s1_gate.sh     Output: ab/gate/, ab/gate.out, end marker ab/GATE-DONE
set -uo pipefail
H=~/inference/ip549; cd "$H"; G=$H/ab/gate; mkdir -p "$G"
S1="QWEN4_HOT_FILE=$H/hot-usage.tsv QWEN4_HOT_TYPE=${S1_TYPE:-auto} QWEN4_HOT_MB=${S1_MB:-900} NPUD_MAX_MB=2800 IP540_HOT_MAX_K=128"
echo "== perplexity $(date -u +%T)"
IP549_OLD=3 bash ppl.sh served | tee "$G/ppl.jsonl"
bash ppl.sh cpu-paths | tee -a "$G/ppl.jsonl"
env $S1 bash ppl.sh S1 | tee -a "$G/ppl.jsonl"
grep -q '"off": [1-9]' "$G/ppl.jsonl" && { echo "the NPU coprocessor went off: stop"; exit 3; }
echo "== S1 on the test port $(date -u +%T)"
env $S1 ARM_KEEP=1 bash prefill_arm.sh gate-S1 1 || exit 3
python3 tiny_prompt.py 18091 "$G/S1-tiny.json"
python3 prefill_exact.py 18091 "$G/S1-exact.json" | tee "$G/S1-exact.out"
bash lane_ab.sh gate-S1-ab greedy,think
cp ab/gate-S1-ab/run.out ab/gate-S1-ab/prefill.jsonl "$G/" 2>/dev/null
( cd ~/inference/qwen4-lane/qual && python3 qualify_test_port.py "$G/qual-S1.json" > "$G/qual-S1.out" 2>&1; tail -8 "$G/qual-S1.out" )
python3 - <<'EOF' | tee "$G/real-a.jsonl"
import json, time, urllib.request
from pathlib import Path
text = (Path.home() / "inference/ip549/real-a.txt").read_text()
for i in range(2):
    body = {"model": "x", "max_tokens": 8, "temperature": 0, "reasoning_effort": "off", "cache_prompt": False,
            "messages": [{"role": "user", "content": f"Run {i} at {time.time():.0f}.\n\n{text}\n\nReply with the single word OK."}]}
    req = urllib.request.Request("http://127.0.0.1:18091/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r: t = json.load(r)["timings"]
    print(json.dumps({"text": "real-a (the hot set was learned on it)", "prompt_n": t["prompt_n"], "prompt_tps": round(t["prompt_per_second"], 1)}), flush=True)
EOF
free -m | sed -n 2p | tee "$G/memory.txt"
grep -c "NPU coprocessor off" ~/inference/qwen4-lane/logs/ip549-test.log
bash test_server.sh stop > "$G/stop.out" 2>&1 < /dev/null; tail -1 "$G/stop.out"
grep -ah "hot experts: \|dispatches, " ~/inference/qwen4-lane/logs/ip549-test.log | tail -2 | cut -c1-260 | tee "$G/npu-stats.txt"
[ -f ab/fix-new/exact.json ] && python3 prefill_exact.py --diff ab/fix-new/exact.json "$G/S1-exact.json" | tee "$G/exact-diff.out"
[ -f ab/tiny-control.json ] && python3 tiny_prompt.py --diff ab/tiny-control.json "$G/S1-tiny.json" | tee "$G/tiny-diff.out"
date -u +%T; touch ab/GATE-DONE
