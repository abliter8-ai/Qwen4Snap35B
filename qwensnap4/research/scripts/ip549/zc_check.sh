#!/usr/bin/env bash
# IP-549 step 12: one quick arm of the zero-copy test: start, one greedy reply after a 4.3K prompt, stop.
# usage: [VAR=value ...] zc_check.sh <arm>     Prints the reply's hash, the prefill speed and the hot pairs per dispatch.
set -uo pipefail
H=~/inference/ip549; cd "$H"; arm=$1; O=$H/ab/$arm; mkdir -p "$O"; L=~/inference/qwen4-lane/logs
export QWEN4_BIN=${QWEN4_BIN:-$H/engine/bin-0011}
for _ in $(seq 300); do pgrep -x npud >/dev/null || break; sleep 0.2; done
age=$(( $(date +%s) - $(stat -c %Y "$L/npud.log" 2>/dev/null || echo 0) )); [ "$age" -lt 30 ] && sleep $((30 - age))
bash test_server.sh start > "$O/start.out" 2>&1 < /dev/null
python3 - "$O/reply.json" <<'PY'
import json, sys, urllib.request, hashlib
from pathlib import Path
t = (Path.home() / "inference/qwen4-lane/qual/real-b.txt").read_text(); t = t[:len(t) // 3]
body = {"model": "x", "max_tokens": 120, "temperature": 0, "reasoning_effort": "off", "cache_prompt": False,
        "messages": [{"role": "user", "content": t + "\n\nSummarise the purpose of this code in three sentences."}]}
req = urllib.request.Request("http://127.0.0.1:18091/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=900) as r: d = json.load(r)
txt = d["choices"][0]["message"]["content"]; tm = d["timings"]
json.dump({"text": txt}, open(sys.argv[1], "w"))
print(json.dumps({"reply_sha": hashlib.sha256(txt.encode()).hexdigest()[:12], "prompt_n": tm["prompt_n"], "prompt_tps": round(tm["prompt_per_second"], 1), "start": txt[:70]}))
PY
bash test_server.sh stop > "$O/stop.out" 2>&1 < /dev/null
grep -ah "hot experts: \|tensors in the NPU buffer: [0-9]* blocks" "$L/ip549-test.log" | tail -2 | cut -c1-150
