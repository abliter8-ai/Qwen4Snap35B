# Qwen4Snap35B

**A 35-billion-parameter model on a €400 mini PC.** This fork of [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)
serves Qwen4-35B-A3B on a Snapdragon X mini PC, a complete computer bought on Amazon. It processes prompts at about 275 tok/s,
generates at about 43 tok/s and holds a 307,200-token context. The whole box draws 58 W at the wall while it generates
and 15 W while it waits.

The box is a Lenovo "Purwa" mini PC: Snapdragon X X1-26-100 (8 Oryon cores, Hexagon v73 NPU), 32 GB LPDDR5X, 512 GB
NVMe, Ubuntu 26.04 aarch64. The fork puts the whole chip to work. The CPU cores generate, with the model's own
multi-token-prediction head drafting ahead. The NPU computes the heavy products of each prompt block while the cores
run the rest. A kernel with Qualcomm's memory-latency governor (not in mainline Linux) drives the memory and cache
clocks, which adds 6 to 12 % to generation. Before this work the same box ran the same model at 18 to 19 tok/s.

## Cost, power and speed

Measured on 13 December 2026, one request at a time: the same 13K-token real text for prompt processing and a code
prompt (greedy, thinking off) for generation. Power is the whole computer at the wall, power supply included, read
with a smart plug (median of the readings over four minutes of each load).

| Measure | Value |
| --- | ---: |
| Price | €400 on Amazon, complete computer |
| Generation | 43.1 tok/s at 58.4 W |
| Prompt processing | 275 tok/s at 55.7 W |
| Idle, model loaded and ready | 15.4 W |
| Context | 307,200 tokens in 32 GB |
| Energy per million generated tokens | 0.38 kWh (€0.13 at 35.68c/kWh, the Irish average in December 2026) |
| Energy per million prompt tokens | 0.06 kWh (€0.02) |
| Idle for a year | 135 kWh (about €48) |

Three boxes behind a gateway with session affinity serve three conversations at once, each with its own 300K context
and NVMe cache, for €1,200 of hardware and about 175 W while all three generate.

Every power reading is in [RESULTS.md](../qwensnap4/docs/RESULTS.md#power-at-the-wall).

## Same box, before and after this work

| Measure (one request at a time) | Stock: ik_llama.cpp on the CPU, stock kernel | This fork | Gain |
| --- | ---: | ---: | ---: |
| Prompt processing, 13K-token real text | about 108 tok/s | 269 to 278 tok/s | 2.5x |
| Generation, greedy | 18 to 19 tok/s | 45.4 tok/s (six-prompt panel median) | 2.4x |
| Context | 32,768 | 307,200 | 9.4x |

| Measure | Value |
| --- | ---: |
| Prefill, 31K-token text | 243 tok/s |
| Decode, greedy (code / JSON / prose) | 42.4 / 54.1 / 32.7 tok/s |
| Decode, thinking at temperature 1.0 | about 38 tok/s |
| Context | 307,200 tokens, q8_0 K/V; needles found exactly at 100K, 200K and 300K |
| Decode at depth (greedy prose) | 17.6 / 14.4 / 13.0 tok/s at 100K / 200K / 300K |
| Paused 300K conversation back from the NVMe | 4.3 GB state in 1.5 s, then only the new tokens are prefilled |
| Memory available while serving | 4.1 to 6.1 GB of 32; lowest 3.6 GiB at 300K depth |

[qwensnap4/docs/RESULTS.md](../qwensnap4/docs/RESULTS.md) has every step, what it gave and what did not work.

## What makes it fast

- **NPU prompt processing.** Two coprocessor processes (`npud`) run the dense products of each 2,048-token prompt
  block and the 1,695 most used routed experts on the Hexagon NPU (fp16 HMX, IQ experts in their own format). The block
  runs as two halves in flight: the NPU computes one half's products while the cores run the other half.
- **Drafted generation.** The model's multi-token-prediction head drafts up to 6 tokens a step, with a draft controller,
  sampled drafts and a cut output table that makes each draft cheap. The main model verifies every draft, so the output
  distribution does not change.
- **ARM kernels** for the delta-net recurrence, the SSM convolution and sparse attention (rows read in place).
- **Memory clocks.** The memory-latency governor adds 6 to 12 % to generation (built from the kernel procedure in
  `qwensnap4/kernel/`).
- **Long context on 32 GB.** 8-bit K/V, context checkpoints and paused conversations on the NVMe.

## What is in this fork

`main` is ik_llama.cpp's own history up to `c1ff7dc1` (the pinned base), then:

1. **The engine changes, one commit each** (they were patches 0004 to 0020 of the lane): the NPU coprocessor client,
   the MTP draft controller and sampled drafts, no output head for prompt tokens, CPU prefill paths, hot routed experts
   on the NPU, two coprocessor processes, product tensors in the NPU data buffer, ARM kernels for the recurrent layers
   and sparse attention, a cut draft-head output table, asynchronous NPU product groups, two prompt halves in flight,
   hot IQ experts in their own type, and the prompt cache and context checkpoints on disk with a draft-head warm-up in
   slices. `git log --first-parent c1ff7dc1..main` lists them; each message names its
   switch and the old path.
2. **`qwensnap4/`**, the parts outside the engine:

| Folder | Contents |
| --- | --- |
| `qwensnap4/build.sh` | builds the lane on the device from this tree: engine, coprocessor, stage folder with `BUILD.txt` |
| `qwensnap4/install.sh` | puts a stage into the lane and restarts it; `--back` returns to the build before; `--unit` writes the systemd unit |
| `qwensnap4/npud/` | the NPU coprocessor (`npud`): a process that runs the products on the Hexagon HTP through FastRPC |
| `qwensnap4/hexagon/` | the Hexagon runtime that `npud` links: llama.cpp `cc063c92` + W8A8 switches + native IQ kernels, and its Docker cross-build |
| `qwensnap4/fastrpc/` | the lane's private FastRPC library: qualcomm/fastrpc `1bd8835` + queue-monitor changes, and its build |
| `qwensnap4/kernel/` | Linux 7.2.2 for the device + Qualcomm's memory-latency governor (+6 to +12 % decode), build and install |
| `qwensnap4/lane/` | `serve.sh`, the systemd unit template, chat template, hot-expert table, draft-head token table, node cost table, `lane.env.example` |
| `qwensnap4/docs/` | [BUILD](../qwensnap4/docs/BUILD.md), [RESULTS](../qwensnap4/docs/RESULTS.md), [TRAPS](../qwensnap4/docs/TRAPS.md) |
| `qwensnap4/research/` | the scripts of each development step with their own paths: generators, benches, gates, probes |

The upstream [README.md](../README.md) is unchanged.

## What runs

```
systemd snap-qwen4.service
  -> qwensnap4/lane/serve.sh (installed as ~/inference/qwen4-lane/serve.sh)
       npud x2            NPU coprocessor processes (Hexagon HTP through FastRPC); each holds the dense weights of half
                          the layers, half of the most used routed experts (1,695 in 40 layers) and a 360 MB data buffer
       llama-server       this fork: CPU decode with MTP drafts; prompt blocks of 2,048 tokens run as two halves in
                          flight, the coprocessors compute one half's dense products and hot experts while the cores
                          run the other half
```

- **Model:** [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
  revision `44ffdcf79f095f919c39039aec829d7591813fe9` (the IQ3_XXS file with the MTP layer released on 7 December 2026),
  plus the BF16 n-gram table of the same repository (`--ngram-file`, read from NVMe with `--defer-ple`).
- **NPU runtime:** llama.cpp `cc063c92ce1f190ae0613dc6128f3bfe85f20e5f` + `qwensnap4/hexagon/apply_hex_w8a8_min.py` +
  `qwensnap4/hexagon/hex-iq-native.patch` (native IQ2_XS, IQ2_S and IQ3_XXS kernels, ported from
  Kyoufi/llama.cpp-sm8750-hexagon PR #4, MIT), run with `GGML_HEXAGON_MM_SELECT=2` (fp16 HMX).
- **FastRPC library:** qualcomm/fastrpc `1bd8835` + the queue-monitor patch of qualcomm/fastrpc#377 +
  `apply_qm_async.py` + `apply_qm_skip.py`. The lane loads it from its own folder; the system library is not changed.
- **Kernel:** `7.2.2-jg-1-qcom-x1e` (jglathe/linux_ms_dev_kit) + Qualcomm's memory-latency governor driver (8 patches,
  not in mainline) + one device-tree node.

## Build and run

[qwensnap4/docs/BUILD.md](../qwensnap4/docs/BUILD.md). In short: kernel with the governor; `qwensnap4/hexagon/build.sh`
on an x86_64 host with Docker; on the device `qwensnap4/fastrpc/build.sh`, the model files, `qwensnap4/build.sh`,
`qwensnap4/install.sh --unit` once, then `qwensnap4/install.sh <stage>`.

Read [qwensnap4/docs/TRAPS.md](../qwensnap4/docs/TRAPS.md) before you stop, restart or test anything on the NPU: some
faults hold DSP memory until the host restarts.

## Upstream

The base is pinned at `c1ff7dc1`. To move to a newer ik_llama.cpp:

```
git remote add upstream https://github.com/ikawrakow/ik_llama.cpp
git fetch upstream
git rebase --onto upstream/main c1ff7dc1 <branch>
```

then rebuild and run the gates in [BUILD.md](../qwensnap4/docs/BUILD.md#6-gates-before-a-roll-out). The engine commits
touch `ggml/src/ggml.c`, the iqk CPU kernels, `src/llama.cpp`, the Qwen4 graph and the server; expect conflicts there.

`IP-5xx` and `CR-5xx` in comments and messages name the internal plan and report of each step; those documents are not
part of this repository. Their results are in [RESULTS.md](../qwensnap4/docs/RESULTS.md).

## Licences

ik_llama.cpp is MIT ([LICENSE](../LICENSE)); the engine commits are under the same licence. The Hexagon runtime changes
apply to llama.cpp (MIT), the FastRPC changes to qualcomm/fastrpc (BSD-3-Clause), the kernel procedure to the Linux
kernel (GPL-2.0); each change carries the licence of the code it changes.
