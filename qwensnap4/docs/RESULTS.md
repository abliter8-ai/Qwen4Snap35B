# Results

Hardware: Lenovo "Purwa" mini PC, Snapdragon X X1-26-100 (8 Oryon cores), 32 GB LPDDR5X, Hexagon v73 NPU, NVMe.
Model: ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS (15.5 GB) + BF16 n-gram table. One request at a time.
"13K text" is a 12,995-token real document; prefill figures are for a warm process (second request) unless stated.

## History

| Step | Change | 13K prefill | Decode |
| --- | --- | ---: | --- |
| Start (IP-538) | ik_llama.cpp c1ff7dc1 on the CPU, stock kernel | about 108 | 18 to 19 tok/s; about 24 with one MTP draft |
| IP-540 | NPU product coprocessor: dense products of a prompt block on the Hexagon HTP (`npud`) | 158 to 161 (CPU 116 to 119) | no change |
| IP-542 | lane on three devices, MTP drafts on | 130 to 134 (drafts on: the output head ran for every prompt token) | greedy code / JSON / prose 33.4 / 32.9 / 29.1 |
| IP-543 | 7 December draft head, up to 4 drafts, draft controller, sampled drafts (patch 0005) | 132 to 137 | short prompts 31.9 to 35.5 median |
| IP-546 | 131,072-token context, 16 context checkpoints, 3 GiB prompt cache | - | 15 tok/s at 125K depth |
| IP-549 step 0 | kernel with Qualcomm's memory-latency governor | 140 to 141 | greedy 37.6 to 38.7, thinking 32.6 to 33.7 (+6 to +12 %) |
| IP-549 steps 7, 8 | no output head for prompt tokens (0006), two CPU paths (0007), 900 MB of routed experts on the NPU (0008) | 181 to 192 | no change |
| IP-549 steps 9 to 11 | threaded copies and expert-use counts (0009), two coprocessor processes with 3.5 GB of experts (0010), IQ4_XS as IQ4_NL on the NPU | 200.6 to 202.8 | no change |
| IP-549 step 12 | product tensors live in the NPU data buffer, 94 % of the copies removed (0011) | 201.7 to 207.5 | no change |
| IP-549 step 13 | SSM convolution and delta-net kernels for ARM, sparse-attention threshold (0012); FastRPC library without empty-queue monitor calls; per-layer-embedding convolution without transposes (0013) | 241.3 to 246.1; 31K: 215 | greedy 37.8, thinking 34.1 |
| IP-549 step 14 | sparse attention reads the selected K and V rows in place through row-pointer tables, no copy of 2.3 MB for each token (0014) | **255.2 to 260.8**; 31K: 237 | no change |
| IP-549 step 15 | the MTP draft head scores a cut output table of 67,479 token ids, 113 MB in place of 415 MB; every draft is still verified with the full table (0015) | no change | **panel median 39.7 to 45.5**, thinking 36.4; code / JSON / prose +10 / +12 / +8 % |
| IP-549 step 18 | draft depth 6 and controller thresholds 0.35 / 0.50 / 0.40 for the cheaper draft head (`serve.sh` defaults) | no change | +2.0 % greedy, +2.5 % thinking (6 arms against 5 controls); thinking about 38 |
| IP-549 step 19 | NPU runtime re-pinned to llama.cpp cc063c92 with fp16 HMX (`GGML_HEXAGON_MM_SELECT=2`): the same logits, NPU dispatches 7 to 19 % faster | about +1 to +2 % | no change |
| IP-549 step 21 | prompt blocks of 2,048 tokens built as two 1,024-token halves through all layers; their node lists merged by a schedule from measured node costs, so the NPU computes one half's products (sent asynchronously, read at their first reader) while the cores run the other half (0017, 0018); five NPU buffer regions (360 MB) keep the product tensors in the buffer; 1,450 hot experts so each NPU session stays 2.74 GB; KL divergence 0.0089 (rounding) | **264.8 to 271.4**; +3.2 to +3.6 % over 9 arms; 31K: 243 | no change |
| IP-549 step 22 | the IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS hot experts go to the NPU in their own type (they were Q8_0 copies): native IQ kernels for the Hexagon runtime, ported from Kyoufi/llama.cpp-sm8750-hexagon PR #4 (MIT) to cc063c92 with a fix of the expert product's column scale (0019); 1,695 hot experts counted at their VTCM tile size, NPU sessions 761 MB smaller | **+3.5 to +3.8 %; 268.7 to 278.3** | no change |
| IP-555 | 307,200-token context at q8_0 K/V. Paused conversations go to the NVMe and come back from it (300K: 4.3 GB saved, loaded in 1.5 s); 2 context checkpoints stay in RAM, the other 14 are on the NVMe; the prompt cache keeps 512 MiB in RAM and up to 100 GiB on disk (0020). The MTP draft head warms on the prompt in 512-token slices: its compute buffer 670 MiB, not 2,676 MiB; swap growth over a 300K run 2.6 GB, not 4.1 GB, and short decode right after a 300K turn no longer drops (it was 16 % lower) | 270 to 272 (no change) | short prompts no change; 17.6 / 14.4 / 13.0 tok/s at 100K / 200K / 300K depth; prefill of the next 100K at 100K / 200K depth 161 / 138 |

## Where a 13K prefill spends its time now (about 50 s, node profile)

| Part | Seconds | Note |
| --- | ---: | --- |
| Routed experts (up/gate and down) | 19.7 | CPU and NPU parts run in parallel and finish within about 1 ms of each other |
| Sparse attention over the KV cache | 6.4 | rows read in place; the K.Q products (int8) and the V sums (half precision) |
| Dense products on the NPU | about 9 | `attn_qkv` 2.3, hyper-connection products 3.4, `ssm_out` 1.0, others |
| Delta-net recurrence | 3.2 | NEON row form, about 40 % of the cores' vector peak |
| Normalization and hyper-connection mixing | about 5 | at memory speed |
| Indexer top-k | 1.2 | |

## Where a decode step spends its time (greedy panel, node profile)

| Part | Share | Note |
| --- | ---: | --- |
| Routed experts | about 35 % | memory reads of the experts each verified token selects |
| Nodes under 40 us | about 25 % | thread barriers of the small norm, scale and add nodes of the hyper-connection mixing |
| Output head of the main model | 6 % | 4.1 ms per step, 415 MB of Q6_K; needed for exact verification |
| Draft head output table | 4 % | 1.04 ms per call with the cut table (3.86 ms with the full table: 15 % of decode before step 15) |

## Measured with no gain, or slower

| Idea | Result |
| --- | --- |
| Split dense products between NPU and CPU cores by tokens | slower: every NPU product follows its input directly, so nothing overlaps |
| A third coprocessor process | slower: 189 to 191 against 197 to 200 tok/s (dense dispatch 2.7 to 2.9 ms against 2.2) |
| Deep CPU idle states off; real-time priority for the coprocessor; a sleeping reply wait | no prefill change |
| Delta-net row split alone (without the sigma-scaled state) | no change: the old code was at the limit of vector operations |
| One gather of the selected cells for a group of consecutive tokens | slower (188 to 213 against 223 to 237 tok/s): 16 tokens select 4,859 distinct cells against 2,050 for one |
| NPU expert share 3,000 / 3,250 / 3,500 MB (after step 13) | 240.9 / 243.3 / 241.7 tok/s: noise |
| Sparse-attention threshold 1.05 lists against 1.5 (after step 14) | attention 6.17 against 6.36 s; prefill 256.9 against 260.5 to 261.7 tok/s: noise |
| Draft table of the first 32,768 ids + the corpus (35K rows) against ids below 65,536 (67.5K rows) | same median (44 to 46 against 44.5 tok/s), but JSON drafts accepted 779 of 823 against 808 of 827: the wider table is served |
| Merged hyper-connection down and inject products in decode, spin barrier, OpenMP wait and binding, 6 or 7 decode threads | +1 to +2 % or noise: the small decode nodes are near their floor |
| The CPU weights in one memory half (1 GiB huge-page arena, physical layout read back: 93 % in one half) | no gain against a 40 / 60 % mix in the same boot |
| Draft depth 8; thresholds below 0.35 / 0.50 / 0.40 or between them and the old ones; draft controller off | equal or slower (controller off: -11 % thinking) |
| The new runtime's default W8A8 integer HMX | +4.5 % prefill, but KL divergence 0.0157 against the earlier logits (rounding floor 0.009): not used |
| 2,048-token prompt blocks alone | +1 % in step 11; served only with the two-halves path of step 21 (each half keeps the 1,024-token tensors of the regions) |
| NPU products sent asynchronously with the recurrent layers in halves joined before the experts (step 20) | no change: each layer's pipeline empties before the routed experts |
| Two halves in flight with 3 buffer regions | +2 to +3 %: in alternation a half's product groups get every second number, so the inputs no longer stay in the buffer (6.3 GB copied per 2,048 tokens against 1.0) |

## Quality

- Every change that should not change results was checked for the same bytes: 12 fixed greedy replies with the draft
  controller off (`IP543_CTL=0 IP543_SAMPLE=0`), perplexity to the last digit, 4 tiny prompts.
- Changes that only change rounding (the delta-net kernel, the attention threshold) were checked by KL divergence to the
  old path on 32K scored tokens of a mixed corpus (code, JSON, logs, markdown, prose; 8 chunks of 8K, sparse attention in
  use): mean KLD 0.009, same top token 96.7 %, perplexity ratio 0.9997. The control (old path again) gives 0. A kernel
  that differs by 1.7e-7 relative gives the same divergence, and two separate rounding changes together give no more than
  one: that is how much this model answers to any rounding change, not an error.
- A change of the drafts (step 15) changes which tokens a verification batch holds, and this model's greedy text then
  changes at near ties (3 of 12 fixed replies; the served build with the draft controller on gives the same text). Such a
  change is checked by the output distribution of sampled drafts instead (`exact2`: 500 samples of eight random digits,
  chi-square by position, pooled and by adjacent pair: p 0.19 / 0.80 / 0.998 against the served build).
- Each roll-out passed a qualification: a needle in the 13K text, prefix reuse and decode at depth, a marker at 31K
  tokens, tiny-prompt replies, decode panels, and a restart soak with a DSP mapping check.

## Power at the wall

13 December 2026, one box, the served lane (307,200 context, two NPU processes, draft controller on), one request at a
time. Smart plug on the box's own outlet (whole computer and its power supply); the plug's sensor updates about every
30 s and lags about 30 s, so each phase counts only readings from 45 s after its start. Four minutes per phase.

| Phase | Readings (W) | Median | Speed |
| --- | --- | ---: | --- |
| Idle, model loaded | 15.0, 16.3, 19.3, 15.4, 15.4, 15.1, 15.4 | 15.4 W | - |
| Prompt processing: the 13K-token real text 5 times, no prompt cache | 55.2, 54.2, 56.8, 56.3, 54.0, 58.1 | 55.7 W | 273.1 to 277.3 tok/s, median 275.1 |
| Generation: an interval-tree module with tests, greedy, thinking off, 3,000 tokens 3 times | 57.8, 55.2, 59.1, 60.4, 59.1, 54.5 | 58.4 W | 43.0, 43.0, 43.3 tok/s |

Derived: 0.377 kWh per million generated tokens and 0.056 kWh per million prompt tokens.
