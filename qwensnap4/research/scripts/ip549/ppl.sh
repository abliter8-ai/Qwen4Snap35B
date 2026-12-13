#!/usr/bin/env bash
# IP-549 step 8: perplexity of one real text with a test build's own perplexity tool and the NPU coprocessor, on a Snap
# whose lane and test server are stopped. Every position is computed in 1,024-token blocks, so every product that the
# NPU takes and every prompt-block kernel is in the result. The arm's environment selects the profile (same variables as
# prefill_arm.sh). PPL_CTX=8192 makes chunks of 8,192 tokens, so the sparse-attention top-k (2,048 cells) is in the result.
# PPL_EXTRA adds arguments, e.g. PPL_EXTRA="--kl-divergence-base f" (writes the logits) or "--kl-divergence-base f
# --kl-divergence" (compares with them; see kld_arms.sh).
# usage: [VAR=value ...] ppl.sh <arm> [text file]     Output: ab/ppl-<arm>.log, one JSON line on stdout
set -uo pipefail
H=~/inference/ip549; cd "$H"; arm=$1; text=${2:-$H/ppl-text.txt}; L=~/inference/qwen4-lane/logs
[ -f "$text" ] || cat ~/inference/qwen4-lane/qual/real-a.txt ~/inference/qwen4-lane/qual/real-b.txt > "$text"
export QWEN4_BIN=${QWEN4_BIN:-$H/engine/bin}
sed '/^exec "\$B\/llama-server"/,$d' "${QWEN4_SERVE:-$HOME/inference/qwen4-lane/serve.sh}" > ppl_run.sh
cat >> ppl_run.sh <<'EOF'
exec "$B/llama-perplexity" -m "$MODEL" --ngram-file "$D/model/Qwen4-35B-A3B-ngram-BF16.gguf" --defer-ple -rtr --device none -ngl 0 \
  -t 8 -tb 8 -c "${PPL_CTX:-2048}" -b 1024 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on --chunks "${PPL_CHUNKS:-12}" -f "$PPL_TEXT" ${PPL_EXTRA:-}
EOF
for _ in $(seq 300); do pgrep -x npud >/dev/null || break; sleep 0.2; done
age=$(( $(date +%s) - $(stat -c %Y "$L/npud.log" 2>/dev/null || echo 0) )); [ "$age" -lt 30 ] && sleep $((30 - age))
PPL_TEXT=$text bash ppl_run.sh > "ab/ppl-$arm.log" 2>&1 < /dev/null
for _ in $(seq 300); do pgrep -x npud >/dev/null || break; sleep 0.2; done
printf '{"arm": "%s", "final": "%s", "npu": "%s", "off": %s}\n' "$arm" "$(grep -a 'Final estimate' "ab/ppl-$arm.log" | tail -1 | tr -d '"')" \
  "$(grep -aE '^ip540: (hot experts:|[0-9]+ dispatches)' "ab/ppl-$arm.log" | cut -c1-120 | tr '\n' ';' | tr -d '"')" "$(grep -ac 'NPU coprocessor off' "ab/ppl-$arm.log")"
