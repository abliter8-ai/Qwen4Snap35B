# QwenSnap4

A fork of [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) that serves Qwen4-35B-A3B on a 32 GB Snapdragon X
mini PC, with an NPU coprocessor for prompt processing.

One Lenovo "Purwa" mini PC (Snapdragon X X1-26-100, 8 Oryon cores, Hexagon v73 NPU, 32 GB, Ubuntu 26.04 aarch64)
serves the 35B-A3B hybrid model with a 307,200-token context at 8-bit K/V, multi-token-prediction drafts and
NPU-assisted prefill. Paused conversations and context checkpoints are kept on the NVMe and loaded back from it.

| Measure (one request at a time) | Value |
| --- | ---: |
| Prefill, 13K-token real text, warm process | 269 to 278 tok/s |
| Prefill, 31K-token text | 243 tok/s |
| Decode, greedy (code / JSON / prose) | 42.4 / 54.1 / 32.7 tok/s; six-prompt panel median 45.4 to 45.5 |
| Decode, thinking at temperature 1.0 | about 38 tok/s |
| Context | 307,200 tokens, q8_0 K/V; needles found exactly at 100K, 200K and 300K |
| Decode at depth (greedy prose) | 17.6 / 14.4 / 13.0 tok/s at 100K / 200K / 300K |
| Paused 300K conversation back from the NVMe | 4.3 GB state in 1.5 s, then only the new tokens are prefilled |
| Memory available while serving | 4.1 to 6.1 GB of 32; lowest 3.7 GB at 300K depth |

The CPU-only start point on the same box (ik_llama.cpp, no NPU, stock kernel) was about 108 tok/s prefill and 18 to 19
tok/s decode. [qwensnap4/docs/RESULTS.md](../qwensnap4/docs/RESULTS.md) has every step, what it gave and what did not work.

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
