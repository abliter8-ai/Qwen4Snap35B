#!/usr/bin/env bash
# IP-542: Qwen4-35B-A3B lane on a Snap. Starts the NPU coprocessor, then the ik server that uses it for prompt blocks.
# Tree: ~/inference/qwen4-lane/{bin,fastrpc,model,logs,run}. The Hexagon ggml runtime and the DSP libraries come from
# the Q9B lane tree (~/inference/q9b-handoff/npu), which stays on disk.
# If the coprocessor does not come up, the server starts without it (CPU prefill).
set -uo pipefail
D=~/inference/qwen4-lane
B=${QWEN4_BIN:-$D/bin}   # a test start on another port can name another build
L=~/inference/q9b-handoff
PORT=${QWEN4_PORT:-8091}
# Draft profile (IP-543): the weights file with the 7 December draft head, up to 4 drafts, the acceptance-driven
# controller and sampled drafts. Without that file the lane serves the first file with one draft (the IP-542 profile).
# lane.env can set QWEN4_MODEL, QWEN4_SPEC and the IP543_* variables.
# Context (IP-555): 307,200 tokens at 8-bit K/V. The K/V is resident from the start (16.6 MiB per 1,000 tokens: 5.0 GiB).
# Checkpoints (63 MiB each, 16) beyond QWEN4_CKPT_LIVE (default 2) and paused conversations live on the NVMe in
# $D/cache/<port> (patch 0020): the RAM part of the prompt cache is 512 MiB, the disk part QWEN4_CACHE_DISK_MIB (default
# 100 GiB); a paused deep conversation comes back from disk in seconds. The folder is cleared at each start.
# QWEN4_CACHE_DISK_MIB=0 keeps everything in RAM; with QWEN4_CTX=131072 QWEN4_CACHE_RAM_MIB=3072 that is the IP-546 profile.
# lane.env can set QWEN4_CTX, QWEN4_CKPT, QWEN4_CKPT_LIVE, QWEN4_CACHE_RAM_MIB, QWEN4_CACHE_DISK_MIB and QWEN4_CACHE_DIR.
# Routed experts on the NPU (IP-549 steps 8 and 11): hot-usage.tsv ranks the expert stacks by use; the most used go to
# the NPU as copies (IQ3_S and Q4_K stacks as Q4_K with the same values, the others as Q8_0).
# One DSP process maps 3,570 MiB, and that room is for each process of the host. So the lane starts QWEN4_NPU_PROCS
# coprocessor processes (default 2): the weights of the layers below QWEN4_LAYER_SPLIT (default 20) go to the first, the
# rest to the second. Each holds its dense weights (about 700 MB), half of QWEN4_HOT_MB of experts and a 256 MB data
# buffer. Keep each process under 2.8 GB: a closed session can hold 255 MiB for some seconds, and a 3.0 GB session
# failed once in 17 starts. NPUD_MAX_MB is the weight budget of one process.
# With QWEN4_NPU_PROCS=1 the lane is the profile of step 8 (one process, QWEN4_HOT_MB=1090, NPUD_MAX_MB=2800).
# lane.env can set QWEN4_HOT_FILE (empty: no experts on the NPU), QWEN4_HOT_MB, QWEN4_HOT_TYPE, QWEN4_NPU_PROCS.
# Use count (IP-549 step 10): the lane port keeps a running count of expert use in stats/expert-use.tsv
# (scripts/ip549/hot_table.py makes a new hot-usage.tsv from the three lanes' files). QWEN4_STATS_FILE names another
# file; a test start on another port counts only when it names one.
# Two prompt halves in flight (IP-549 step 21, patches 0017 and 0018): with QWEN4_PIPE2=1024 (default) the lane takes
# prompt blocks of 2,048 tokens and builds each as two halves of 1,024 through all layers; the NPU computes one half's
# products while the cores run the other half (asynchronous product groups, a merge of the two node lists scheduled
# from pipe2-costs.tsv). Each coprocessor's data buffer then holds five regions (360 MB), and the hot experts give up
# 210 MB (QWEN4_HOT_MB 3290) so that each NPU session keeps its size. QWEN4_PIPE2=0 in lane.env gives the step 19
# profile (1,024-token blocks, products waited for at their node).
NEWHEAD=$D/model-mtp1207/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
if [ -z "${QWEN4_MODEL:-}" ] && [ -f "$NEWHEAD" ]; then
  MODEL=$NEWHEAD
  # IP-549 step 18: depth 6 and lower controller thresholds after the cut draft table (+2 % greedy, +2.5 % thinking)
  SPEC=${QWEN4_SPEC:-mtp:n_max=6,p_min=0.0}
  export IP543_CTL=${IP543_CTL:-1} IP543_SAMPLE=${IP543_SAMPLE:-1}
  export IP543_TH1=${IP543_TH1:-0.35} IP543_THD=${IP543_THD:-0.50} IP543_THV=${IP543_THV:-0.40}
else
  MODEL=${QWEN4_MODEL:-$D/model/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
  SPEC=${QWEN4_SPEC:-mtp:n_max=1,p_min=0.0}
fi
mkdir -p "$D/run" "$D/logs" "$D/stats"
NPROC=${QWEN4_NPU_PROCS:-2}
if [ "$NPROC" -gt 1 ]; then HOT_MB=${QWEN4_HOT_MB:-3500}; MAX_MB=${NPUD_MAX_MB:-2600}; else HOT_MB=${QWEN4_HOT_MB:-1090}; MAX_MB=${NPUD_MAX_MB:-2800}; fi
PIPE2=${QWEN4_PIPE2-1024}; UB=1024
[ "$NPROC" -gt 1 ] && [ "${PIPE2:-0}" -gt 0 ] && HOT_MB=${QWEN4_HOT_MB:-3290}
# a coprocessor of the last start may still be closing its DSP session: wait for it, and use socket names of our own
for _ in $(seq 150); do pgrep -x npud >/dev/null || break; sleep 0.2; done
rm -f "$D"/run/npud.*.sock
socks=""; up=1
for i in $(seq 0 $((NPROC - 1))); do
  sock="$D/run/npud.$$.$i.sock"
  (
    # QWEN4_FASTRPC: the private FastRPC library of a stage, for a gate before the roll-out
    # QWEN4_NPU_LIB: another Hexagon runtime (lib folder of a llama.cpp Snapdragon package), for a test start
    # IP-549 step 22: the runtime with native IQ2_XS, IQ2_S and IQ3_XXS kernels (npu-iq); the step 19 runtime when absent
    NL=${QWEN4_NPU_LIB:-$L/npu-iq/lib}
    [ -d "$NL" ] || NL=$L/npu-cc063c9s/lib
    export LD_LIBRARY_PATH="${QWEN4_FASTRPC:-$D/fastrpc}:$L/fastrpc/lib:$NL"
    export ADSP_LIBRARY_PATH="$NL;/usr/lib/dsp/cdsp"
    export DSPQUEUE_QUEUE_MONITOR=async:1
    export GGML_HEXAGON_POWER_MODE=sustained_high_performance GGML_HEXAGON_MBUF=256,256 GGML_HEXAGON_DEVICES=HTP0:0
    # IP-549 step 19: fp16 HMX for every product; W8A8 (3, upstream default) moves the logits (KLD 0.015)
    export GGML_HEXAGON_MM_SELECT=${GGML_HEXAGON_MM_SELECT:-2}
    export NPUD_MAX_MB=$MAX_MB
    exec "$B/npud" "$sock" HTP0:0
  ) >> "$D/logs/npud.log" 2>&1 &
  socks="${socks:+$socks,}$sock"
done
for sock in ${socks//,/ }; do
  for _ in $(seq 150); do [ -S "$sock" ] && break; sleep 0.1; done
  [ -S "$sock" ] || up=0
done
if [ "$up" = 1 ]; then
  export IP540_NPU="$socks"
  [ "$NPROC" -gt 1 ] && export IP549_LAYER_SPLIT="${QWEN4_LAYER_SPLIT:-20}"
  # data buffer of each coprocessor (IP-549 step 12): three regions of 57 MB for the tensors of product groups that
  # live in the buffer, the rest for hot expert dispatches (240 MB was too small for the largest of them)
  if [ "${PIPE2:-0}" -gt 0 ]; then
    # IP-549 step 21: five regions, so that the input of a product group outlives the other half's groups
    export IP540_NPU_IO_MB="${IP540_NPU_IO_MB:-360}" IP549_ZC_REGIONS="${IP549_ZC_REGIONS:-5}" IP549_PIPE2="$PIPE2" IP549_PIPE2_GROUPS=3
    export IP549_ASYNC=1 IP549_ASYNC_WINSTOP=1 IP549_ASYNC_EARLY=1 IP549_HOT_NODRAIN=1
    [ -f "$D/pipe2-costs.tsv" ] && export IP549_PIPE2_COSTS="$D/pipe2-costs.tsv"
    UB=$((2 * PIPE2))
  else
    export IP540_NPU_IO_MB="${IP540_NPU_IO_MB:-256}"
  fi
  export IP540_NPU_WEIGHTS='.attn_qkv.weight,.attn_gate.weight,.ssm_out.weight,.attn_q.weight,.attn_k.weight,.attn_v.weight,.attn_output.weight,.hc_attn_up.weight,.hc_ffn_up.weight,.hc_attn_down.weight,.hc_ffn_down.weight,.hc_attn_inject.weight,.hc_ffn_inject.weight,.indexer.q_proj.weight,.indexer.k_proj.weight,.ple_key.weight,.ple_value.weight,.ffn_gate_inp.weight,.ffn_down_shexp.weight'
  HOT=${QWEN4_HOT_FILE-$D/hot-usage.tsv}
  [ -n "$HOT" ] && [ -f "$HOT" ] && export IP540_HOT_FILE="$HOT" IP540_HOT_MB="$HOT_MB" IP540_HOT_TYPE="${QWEN4_HOT_TYPE:-auto}" IP540_HOT_MAX_K="${IP540_HOT_MAX_K:-256}"
  # IP-549 step 22 (patch 0019): the IQ2 and IQ3_XXS hot experts go to the NPU in their own type, counted at their VTCM
  # tile size (mode 2). QWEN4_HOT_NATIVE=0 in lane.env gives the step 21 upload (Q8_0 copies).
  export IP549_HOT_NATIVE="${QWEN4_HOT_NATIVE-2}"
  STATS=${QWEN4_STATS_FILE-}
  [ -z "${QWEN4_STATS_FILE+x}" ] && [ "$PORT" = 8091 ] && STATS=$D/stats/expert-use.tsv
  [ -n "$STATS" ] && export IP540_EXPERT_STATS="$STATS"
else
  echo "$(date -Is) qwen4-lane: the NPU coprocessor did not start; serving with CPU prefill" >&2
fi
# Draft head output table (IP-549 decode pass, patch 0015): the draft head scores only the token ids of draft-vocab.txt
# (and every control token); every draft is still verified by the full table. QWEN4_DRAFT_VOCAB= (empty) turns it off.
DV=${QWEN4_DRAFT_VOCAB-$D/draft-vocab.txt}
[ -n "$DV" ] && [ -f "$DV" ] && export IP549_DRAFT_VOCAB="${IP549_DRAFT_VOCAB:-$DV}"
CDIR=${QWEN4_CACHE_DIR:-$D/cache/$PORT}; CDM=${QWEN4_CACHE_DISK_MIB-102400}
# IP-555: the draft head warms in 512-token slices: its masks are context x slice (0.6 GB, not 2.4 GB at 307,200)
export IP555_MTP_UB="${QWEN4_MTP_UB-512}"
DISK_ARGS=""
[ "${CDM:-0}" != 0 ] && mkdir -p "$CDIR" && DISK_ARGS="--ctx-ckpt-spill-dir $CDIR --ctx-ckpt-live-n ${QWEN4_CKPT_LIVE:-2} --cache-disk-dir $CDIR --cache-disk-mib $CDM"
export LD_LIBRARY_PATH="$B"
# shellcheck disable=SC2086
exec "$B/llama-server" \
  -m "$MODEL" --ngram-file "$D/model/Qwen4-35B-A3B-ngram-BF16.gguf" --defer-ple \
  --alias qwen4-35b-a3b-iq3xxs --host 0.0.0.0 --port "$PORT" --device none -ngl 0 \
  -c "${QWEN4_CTX:-307200}" --ctx-checkpoints "${QWEN4_CKPT:-16}" --cache-ram "${QWEN4_CACHE_RAM_MIB:-512}" $DISK_ARGS -np 1 -t 8 -tb 8 -b "$UB" -ub "$UB" -ctk q8_0 -ctv q8_0 -fa on -rtr --jinja --chat-template-file "$D/chat_template.jinja" --reasoning-format deepseek --metrics \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --spec-type "$SPEC" -ctkd q8_0 -ctvd q8_0 \
  ${QWEN4_EXTRA_ARGS:-}
