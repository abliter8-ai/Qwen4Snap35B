# Build and run

The device is a Lenovo "Purwa" mini PC (Snapdragon X X1-26-100, Hexagon v73, 32 GB) on Ubuntu 26.04 aarch64 with the
cDSP firmware running (`/dev/fastrpc-cdsp`, remoteproc `cdsp` in state `running`). Paths below are the ones the scripts
use: the lane lives in `~/inference/qwen4-lane`, the NPU runtime in `~/inference/q9b-handoff/npu-iq`, the FastRPC
library and the kernel work in `~/inference/ip549`. The device user runs the lane; `sudo` is needed for the kernel and
the systemd unit only.

## 1. Kernel with the memory-latency governor

On the device: `qwensnap4/kernel/kernel_prep.sh` (pinned source `jglathe/linux_ms_dev_kit` branch
`jg/ubuntu-qcom-x1e-7.2.2-jg-1`, commit `87bcf07d`, plus 8 driver patches fetched by URL and checked by SHA-256),
`kernel_build.sh`, `sudo bash kernel_install.sh`, then `sudo bash memlat_deploy.sh` (installs `snap-memlat.service`,
which loads the governor before the lane). Healthy: `sudo bash memlat_deploy.sh status` shows the kernel
`7.2.2-jg1-memlat`, modules 2 of 2 and governor `remote`. Keep the old kernel and its boot entry as the rollback
(`memlat_deploy.sh stock`). Procedure and measurements: [kernel/STEP0-PREP.md](../kernel/STEP0-PREP.md),
[kernel/BANDWIDTH.md](../kernel/BANDWIDTH.md). The lane runs on the stock kernel too, with 6 to 12 % less decode speed.

## 2. Hexagon runtime

On an x86_64 host with Docker and git: `qwensnap4/hexagon/build.sh [work dir]`. It fetches llama.cpp `cc063c92`, applies
`apply_hex_w8a8_min.py` and `hex-iq-native.patch`, cross-builds with `ghcr.io/snapdragon-toolchain/arm64-linux:v0.8`
(preset `arm64-linux-snapdragon-release`) and writes `<work dir>/npu-iq/{lib,include,COMMIT.txt}`. Copy that folder to
`~/inference/q9b-handoff/npu-iq` on the device. The build is reproducible: `COMMIT.txt` shows `libggml-htp-v73.so
7e6d33ca672f3349` and `libggml-hexagon.so.1.2.0 ac41147700858a11`, the served runtime.

## 3. FastRPC library

On the device (git, autoconf, automake, libtool, gcc): `qwensnap4/fastrpc/build.sh`. It fetches qualcomm/fastrpc
`1bd8835`, applies `libcdsprpc-queue-monitor.patch`, `apply_qm_async.py` and `apply_qm_skip.py`, builds, and puts
`libcdsprpc.so.1.0.0` with its links into `~/inference/ip549/fastrpc-lane/`. The system library is not changed.

## 4. Model

Into `~/inference/qwen4-lane/model-mtp1207/` the two IQ3_XXS GGUF parts of ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF at
revision `44ffdcf` (7 December draft head, `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf`); into
`~/inference/qwen4-lane/model/` the BF16 n-gram table `Qwen4-35B-A3B-ngram-BF16.gguf` of the same repository.
`serve.sh` falls back to `model/` with one draft when the newer file is missing.

## 5. Engine, coprocessor, install

On the device, in a clone of this repository (cmake, ninja, gcc, g++). On a 32 GB device stop a running lane first
(`sudo systemctl stop snap-qwen4`): the build uses the 8 cores and some GB of memory.

```
qwensnap4/build.sh                       # stage: ~/inference/qwen4-lane/stage-qwensnap4 (or the folder you name)
qwensnap4/install.sh --unit              # once: /etc/systemd/system/snap-qwen4.service for this user, enabled
qwensnap4/install.sh ~/inference/qwen4-lane/stage-qwensnap4
```

`build.sh` builds `llama-server` and `llama-perplexity` from this tree, builds `npud` against the runtime of step 2,
and writes the stage with the FastRPC library of step 3, `serve.sh`, the tables and `BUILD.txt` (the commit of this
repository and the SHA-256 of every file). `install.sh` checks the stage against its `BUILD.txt`, keeps the files it
replaces as `bin.prev/`, `fastrpc.prev/` and `<file>.prev`, installs, waits for an idle slot and restarts the unit.
`install.sh --back` returns to the build before. The unit waits for the cDSP, stops with SIGTERM only and waits for the
coprocessors to close their DSP sessions.

`~/inference/qwen4-lane/lane.env` overrides the defaults of `serve.sh`: see `qwensnap4/lane/lane.env.example` (context,
draft profile, coprocessor count, expert budget, and the switches that select the old paths).

Healthy lane: `pgrep -x npud | wc -l` gives 2; `journalctl -u snap-qwen4` has `2 NPU coprocessors` and
`hot experts on the NPU: 1695 in 40 layers`, and no line `NPU coprocessor off`. The server answers on port 8091
(OpenAI API, `/health`, `/metrics`).

## 6. Gates before a roll-out

The gate scripts are in `qwensnap4/research/scripts/ip549/`; they expect their files in `~/inference/ip549` on the
device and a stopped lane (test port 18091). Run them detached:

- `s15_gate.sh` for a change of the drafts (fixed greedy replies with the table off, the `exact2` output distribution
  of sampled drafts, `stage_gate.sh`); `s14_gate.sh`: fixed greedy replies with the draft controller off, old path
  against new; perplexity (`ppl.sh`); `stage_gate.sh` (tiny prompts, two 13K prefills, decode panels, qualification,
  memory); restart soak with the DSP mapping probe (`s1_soak.sh`).
- `kld_arms.sh`, `kld22.sh`: KL divergence of a change against the old path on the mixed corpus. A change that is not
  the same bytes gives about 0.009 on this model with no change in perplexity: that is the rounding floor.
- `prefill_arm.sh`, `prefill_sweep.sh`, `ab22.sh`: A/B of builds and settings with controls on both sides;
  `IP540_PROF=<file>` writes a node profile.
