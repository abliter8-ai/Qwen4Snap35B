# IP-549: memory bandwidth of the CPU and the iGPU on a Snap (snap3, 9 December 2026)

Host: Lenovo Purwa, 8 Oryon cores at 2.96 GHz, Adreno X1-45 (Turnip, Mesa 26.0.8), 32 GB LPDDR5 at 8448 MT/s
(`dmidecode`). Bus figure: 8448 MT/s x 128 bits / 8 = 135.2 GB/s. The Qwen4 lane stayed up and idle
(`slots_processing` 0 before and after; its counters moved by gateway probes only). Tools: `scripts/ip549/bw2.c` (CPU,
sum of 64-bit words, 512 MiB per thread), `vkbw.c` + `vkbw4.comp` (GPU, Vulkan compute, 128 MiB buffer, 256-byte parts,
sum checked), `run_bw.sh`. Windows of 5 s. Raw: `bw-snap3-run2.txt`.

## Read rate, GB/s

| Reader | CPU | GPU | Total |
| --- | ---: | ---: | ---: |
| CPU, 1 / 2 / 4 / 6 / 8 threads | 23.6 / 46.8 / 75.5 / 89.4 / 88.7 to 90.3 | - | 89 to 90 at most |
| GPU alone | - | 54.7 to 55.8 | 55 to 56 |
| CPU 8 threads + GPU | 38.4 | 47.5 | 85.9 |
| CPU 6 threads + GPU | 38.3 | 45.8 | 84.1 |
| CPU 4 threads + GPU | 35.5 | 46.2 | 81.7 |
| CPU 2 threads + GPU | 32.8 | 45.7 | 78.5 |

- No reader and no pair of readers passed 90 GB/s. The practical limit is 66 % of the bus figure.
- The GPU keeps 83 to 87 % of its rate under contention; the CPU falls to 43 % (8 threads).

## GPU job size and round trip (GPU alone)

| Buffer | Time per job | Rate |
| ---: | ---: | ---: |
| 1 MiB | 0.07 ms | 14.4 GB/s |
| 4 MiB | 0.12 ms | 35.7 GB/s |
| 16 MiB | 0.35 ms | 48.5 GB/s |
| 64 MiB | 1.2 ms | 53.9 GB/s |
| 128 MiB | 2.4 to 2.6 ms | 52 to 56 GB/s |

- The round trip of one job is about 0.07 ms. With 8 CPU threads reading, a 1 MiB job takes 0.13 ms.
- Limits of the device: largest storage buffer 128 MiB (`maxStorageBufferRange`); heap 23 GiB.
- The shader shape matters: 64 KiB parts with one sum gave 4 to 5 GB/s; 256-byte parts with four sums gave 56 GB/s.

## Real kernels on the GPU (upstream llama.cpp Vulkan build of September on snap3, Llama-3.2-3B Q4_0, 1.78 GiB)

| Placement | Prefill 512 tokens | Decode | Effective read rate in decode |
| --- | ---: | ---: | ---: |
| All layers on the GPU | 51.6 tok/s | 8.95 tok/s | 17 GB/s |
| CPU, 8 threads (same build) | 50.4 tok/s (not a reference: this build's CPU path is not the lane's engine) | 38.9 tok/s | 74 GB/s |

IP-464 (7 November, Qualcomm-tuned OpenCL kernels, Qwen3.5-9B Q4_0, 5.05 GB): GPU decode 8.6 tok/s = about 40 GB/s.

## Reading

- The GPU cannot raise the decode ceiling: the bus limit is the same for both readers.
- Decode on the CPU uses 53 GB/s of 89, so 36 GB/s of the bus is free during decode. The GPU can read at that rate.
- The decode work is in small parts: one layer's dense product reads 4 to 12 MB and takes 0.1 to 0.2 ms on the CPU. A GPU
  job costs 0.07 ms before its own work, at 17 to 40 GB/s with real kernels. The one large product, the output head
  (0.42 GB, 5 ms), already runs at 83 GB/s on the CPU.
- Prefill is the place for a split: its products are large, it is limited by compute, and the GPU adds its own.

## Three devices in one window (snap3, lane stopped for 14 minutes; raw: `bw3-snap3-run3.txt`)

NPU reader: `scripts/ip549/npubw.c` (the IP-540 product benchmark with a time window): one product of a Q8_0 matrix of
32,768 x 4,096 (142.6 MB) with one input row, on one DSP session with the lane's libraries. GB/s = weight bytes per
second. DSP mapping probe 3,570 MiB before and after; every session closed cleanly.

| Readers | CPU (8 threads) | iGPU | NPU | Total |
| --- | ---: | ---: | ---: | ---: |
| CPU | 88.9 | - | - | 88.9 |
| iGPU | - | 55.9 | - | 55.9 |
| NPU | - | - | 58.2 | 58.2 |
| CPU + iGPU | 36.6 | 47.5 | - | 84.1 |
| CPU + NPU | 39.8 | - | 43.1 | 82.9 |
| iGPU + NPU | - | 39.8 | 35.8 | 75.6 |
| CPU + iGPU + NPU | 13.1 | 39.1 | 28.5 | 80.7 |

- The NPU reads as fast as the iGPU: 58 GB/s on a large matrix, and a layer-sized matrix (21.2 MB) in 0.38 to 0.46 ms
  with the round trip (46 GB/s).
- No mix of readers passed 89 GB/s. The iGPU and the NPU slow each other with the CPU idle, so the limit is not in the
  CPU's path to memory.

## Why 89 and not 135: the state of Linux on this chip family, not the hardware

Checked on snap3:

- The votes for the memory bus (`ebi`, `llcc_mc` in the interconnect summary) are at the maximum when idle, under CPU
  load and under GPU load. Huge pages do not change the CPU figure (90.2 against 89.3).
- `/sys/firmware/devicetree/base/firmware/scmi/` has only `protocol@13`. `/sys/class/devfreq/` has only the GPU. The
  kernel (7.2.2-jg-1-qcom-x1e) has no memlat driver (`CONFIG_ARM_SCMI_PROTOCOL=y`, `qcom_cpucp_mbox` loaded, no vendor
  protocol).

Public report (github.com/omacom/omarchy issue 18254, 9 November to 8 December 2026; three X1E-80-100 laptops with the
same LPDDR5X-8448 memory):

- Without the node `/firmware/scmi/protocol@80` the firmware's memory-latency governor (memlat, on the CPUCP) does not
  start. The cache controller clock stays at 466 MHz (1,066 MHz with it) and the memory QoS level at 1 (100 with it).
  The DDR clock is 4,224 MHz in both states.
- CPU read rate: 49 GB/s without, 107 to 117 GB/s with it (6 threads). Above 110 GB/s under Windows.
- llama.cpp decode of a 35B-A3B MoE model: 12.7 to 17.2 tok/s (+35 %).
- It needs Qualcomm's SCMI memlat driver (RFC series v8, not in mainline) and the node.
- Stability: one laptop model reset under GPU load in Chrome and had a black screen at the next warm boot; another ran
  6 hours of GPU load without a fault. The driver does not stop the governor at shutdown.

Our Snaps read 89 GB/s without the governor, not 49. The cause of that difference is not known (the chip is the 8-core
X1-26-100; the boot firmware may leave a higher state). What the governor adds on a Snap is not measured.

## Step 0 result: test kernel with the memory governor (snap3, 9 December 09:58 to 10:10 UTC)

Kernel `7.2.2-jg1-memlat` = the source of the installed kernel (`jg/ubuntu-qcom-x1e-7.2.2-jg-1`) + the eight driver
patches, the installed config + three options, the installed device tree + `/firmware/scmi/protocol@80`. Second boot
entry, one-time boot, up after 40 s. Scripts: `scripts/ip549/kernel_{prep,build,install}.sh`.

- The firmware has the protocol (`Loaded SCMI Vendor Protocol 0x80 - Qualcomm`). The driver started with its 12-core
  table and no fault. `ddr`, `llcc`, `ddr-qos` are in `/sys/class/devfreq` with the governor `remote`.
- Levels: idle `ddr` 547 MHz, `llcc` 300 MHz, QoS 1; under an 8-thread read `ddr` 4,224 MHz, `llcc` 1,066 MHz, QoS 100.

| Readers (8 CPU threads; 6 threads where named) | Stock kernel, 9 days up | Test kernel, fresh boot, governor off | Test kernel, governor on |
| --- | ---: | ---: | ---: |
| CPU, 6 threads | 89.4 | 111.8 to 112.6 | 127.2 |
| CPU | 88.9 | 106.2 to 109.0 | 125.0 to 125.6 |
| iGPU | 55.9 | 55.5 to 55.7 | 58.7 |
| NPU | 58.2 | 61.6 | 60.3 |
| CPU + iGPU | 84.1 | 110.0 | 123.1 |
| CPU + NPU | 82.9 | - | 126.9 |
| iGPU + NPU | 75.6 | - | 100.0 |
| CPU + iGPU + NPU | 80.7 | 107.7 | 122.4 |

- With the governor on, the CPU reads 94 % of the rated 135 GB/s.
- The fresh boot with the governor off already reads 108 to 112 GB/s, 20 % more than the stock kernel after 9 days.
  The cause is not yet known (fresh boot or kernel build); a fresh boot of the stock kernel decides it.
- Raw: `bw3-snap3-run4-memlat-on.txt`.

## What "89 GB/s" was: two halves of the memory (snap3, 9 December 10:36 to 11:20 UTC)

The stock kernel on a fresh boot reads 108 to 110 GB/s (8 threads) until the first large release of memory, then 87
to 95. Cross boots (stock kernel with the new device tree, test kernel with the stock device tree) read 108 to 112:
neither the kernel build nor the node is the cause.

Probe on a fresh boot of the stock kernel, lane not started (`scripts/ip549/drop_probe.sh`, `lane-ab/drop_probe.log`):

| Action | 6 threads | 8 threads |
| --- | ---: | ---: |
| Fresh boot | 110.9 | 109.7 |
| 17 GB of huge-page memory allocated, touched and freed | 94.1 | 94.2 to 95.3 |
| One NPU session opened and closed | 94.6 | 94.8 to 95.0 |
| Engine without the NPU loaded, then stopped | 90.2, then 88.1 | 94.5, then 93.6 |
| Engine with the NPU loaded, then stopped | 111.5, then 93.0 | 98.3, then 93.7 |

The test buffers are on huge pages in each state. The NPU and the engine are not the cause.

Read rate against physical address (`scripts/ip549/physmap.c`, root, 26 GiB allocated, 8 threads, `lane-ab/physmap-run2.txt`):

| Memory that is read | Rate |
| --- | ---: |
| Any 1 GiB of neighbours in physical memory (24 windows) | 96 to 108 GB/s, most 105 to 108 |
| 0.5 GiB at 34.6 GiB + 0.5 GiB of a window below 47 GiB | 100 to 105 GB/s |
| 0.5 GiB at 34.6 GiB + 0.5 GiB of a window above 49 GiB | 89 to 91 GB/s |
| 1 GiB taken evenly from the whole range | 86 to 93 GB/s |

- The memory has two halves with a boundary near 48 GiB of physical address (16 GB each; most probably the two ranks of
  the LPDDR5X). Reads inside one half run at full rate. Reads that alternate between the halves lose about 14 %.
- A fresh boot gives a test its buffers from one half. After a large release the free memory is a mix of both.
- The first figure of this record (89 GB/s, "the practical limit") was this mixed state.

## Lane on the stock kernel and on the test kernel (test server on port 18091, `scripts/ip549/lane_ab.sh`)

Prefill: real 13K text, twice. Decode: the four panels of IP-543 (tok/s).

| Arm | Prefill | Greedy | code | JSON | prose | Greedy thinking | Thinking | No thinking |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock kernel, 9 days up, 32K context (CR-543, snap3) | 130.6 | 33.2 | 33.3 | 43.9 | 27.0 | 30.9 | 29.7 | 31.1 |
| Stock kernel, fresh boot | 134.0, 137.3 | 35.1 | 35.9 | 46.3 | 28.0 | 32.3 | 31.4 | 33.2 |
| Test kernel, governor on | 141.9, 142.1 | 37.8 | 38.5 | 49.1 | 29.7 | 30.3 | 34.3 | 36.4 |
| Test kernel, governor stopped (levels stay where they were) | 140.4, 142.0 | 38.6 | 39.8 | 48.8 | 31.1 | 35.0 | 33.7 | 35.1 |
| Test kernel, second load refused (`-EBUSY`), so stopped again | 140.6, 142.3 | 38.3 | 39.4 | 48.1 | 31.7 | 35.0 | 34.2 | 36.5 |

- Test kernel against the stock kernel on a fresh boot: greedy +8 to +10 %, thinking +7 to +9 %, no thinking +6 to +10 %,
  prefill +4 %. These arms are on different boots (different memory layout).
- The on / stopped / on comparison inside one boot is not a control: a stop keeps the levels of that moment, and the
  firmware refuses a second configuration until a restart. A clean comparison (engine loaded once; governor never
  loaded, loaded, pinned at maximum) is `scripts/ip549/memlat_abc.sh`.
- Restarts: 7 warm restarts of snap3 between 09:58 and 11:15 UTC, each up in about 40 s, two of them from the test
  kernel with the governor stopped into the stock kernel. No GPU, SCMI or boot fault in the kernel log.

## Clean governor comparison for the lane (snap3, 9 December 11:16 to 11:44 UTC)

`scripts/ip549/memlat_abc.sh` on a fresh boot of the test kernel. The engine was started once and stayed loaded, so the
three arms have the same memory layout. Raw: `lane-ab/abc.log`, `lane-ab/levels-*.txt`.

| Arm | Prefill, 13K | Greedy | code | JSON | prose | Greedy thinking | Thinking | No thinking | Read rate, 8 threads, engine loaded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A: governor never loaded | 130.0, 138.0 | 33.0 | 36.0 | 36.4 | 27.7 | 30.5 | 31.9 | 32.3 | 107.9 before, 95.7 after |
| B: governor loaded | 139.9, 141.6 | 38.4 | 38.9 | 47.7 | 31.8 | 34.7 | 34.2 | 35.7 | 119.0 before, 115.6 after |
| C: governor loaded, levels pinned at maximum | 140.8, 140.6 | 38.6 | 39.8 | 49.3 | 31.7 | 33.4 | 34.3 | 34.8 | 115.2 before, 114.8 after |

- B against A: thinking +7 %, no thinking +11 %, greedy thinking +13 %, greedy code +8 %, greedy prose +15 %, prefill +5 %
  (mean of two).
- The JSON figure of arm A (36.4) is low against the stock kernel's fresh boot (46.3) with the same draft acceptance. It
  is one panel of four requests; the cause is not known. Without it the greedy gain is +8 to +15 %.
- C adds nothing to B. In arm B the governor held the top levels (`ddr` 4,224 MHz, `llcc` 1,066 MHz, QoS 100) in 85 of
  94 samples. The pin took effect only for `ddr`; `llcc` and `ddr-qos` did not take a higher minimum in that test.
- One arm each, no repeat. The soak gives the repeat for arm B.

## Soak (11:44 to 18:42 UTC, stopped at the owner's word)

`scripts/ip549/soak.sh` on snap3, out of service, governor loaded, test server on port 18091. the owner, 18:40 UTC: "I don't
need a 24 hour soak test. You can summarise the results now and establish the optimal Serving config." The loop was
stopped in round 70. Raw: `lane-ab/soak.txt` (one line per round).

| Reading, 69 rounds in 6 h 54 min | Median | Lowest | Highest | Standard deviation |
| --- | ---: | ---: | ---: | ---: |
| Prefill, 13K real text (138 requests) | 141.4 tok/s | 137.3 | 142.6 | 0.9 |
| Greedy decode (code, JSON, prose) | 38.2 tok/s | 36.9 | 39.1 | 0.4 |
| Thinking decode, temperature 1.0 | 34.7 tok/s | 29.0 | 35.6 | 0.8 |
| CPU read rate, 8 threads, engine loaded | 113.7 GB/s | 111.0 | 115.0 | 0.5 |
| Hottest sensor | | 56 °C | 62 °C | |

- No reset: one boot for the full time (uptime 2,093 s at round 1, 26,575 s at round 69).
- No new fault line in the kernel log. The count in the log file goes below zero because old lines left the kernel's
  ring buffer; it never went up.
- One low thinking value (29.0 in round 5; the next round read 34.3). Sampled text differs between rounds.
- The governor's levels at the moment of each sample moved between idle and maximum: it scales by load.

## Roll-out to the three lanes (18:44 to 19:12 UTC)

`scripts/ip549/memlat_deploy.sh`: `pack` on snap3 (179.8 MB, SHA-256 `3ea3d0b7...`), `install` on each Snap (kernel,
modules, device tree, initramfs built on the host, one boot entry `snap-purwa-7.2.2-jg1-memlat`, unit
`snap-memlat.service`), `try` (one-time boot), lane check, then `default`. The governor's two modules stay on the kernel
command line's block list, as in the tests; `snap-memlat.service` loads them before `snap-qwen4.service`. The unit does
nothing on the old kernel (it needs the `protocol@80` device-tree node and the module file).

Lane check: `lane_ab.sh` against the lane itself (`LANE_PORT=8091`), two 13K prefills and the greedy and thinking panels.
Raw: `rollout/`.

| Host | Greedy, before | after | Thinking, before | after | Prefill (mean of 2), before | after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| snap1 | 33.7 | 37.6 (+12 %) | 29.5 | 32.6 (+10 %) | 135.0 | 140.5 (+4 %) |
| snap2 | 34.4 | 38.1 (+11 %) | 31.6 | 33.5 (+6 %) | 136.4 | 141.3 (+4 %) |
| snap3 | 35.1 (test port, stock kernel, fresh boot) | 38.7 (+10 %) | 31.4 (same) | 33.7 (+7 %) | 135.7 (same) | 140.3 (+3 %) |

- "Before" on snap1 and snap2 is the lane on the old kernel after 2 and 10 days of uptime, one run each.
- Each host: lane healthy after the restart (5 to 6 polls of 5 s after SSH), `n_ctx` 131,072, governor `remote` on
  `ddr`, `llcc` and `ddr-qos`, CPU governor `performance`, no new fault line in the kernel log.
- snap2 and snap3 have the new entry as their default. snap1 runs the new kernel from a one-time boot; its default is
  still the old entry (see CR-549).
