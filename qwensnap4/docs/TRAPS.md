# Traps

Each of these happened on these devices.

## DSP memory and sessions

- **Never SIGKILL the server or `npud`.** A process killed inside a FastRPC call leaves its call context, and with it the
  whole DSP session (heap and every mapping), allocated until the DSP restarts. Stop the lane with
  `systemctl stop snap-qwen4` (SIGTERM; the unit has `SendSIGKILL=no`).
- **Never read `/sys/kernel/debug/dma_buf/*`** on these devices.
- **The DSP mapping room is 3,570 MiB for each host process.** That is why the lane runs two coprocessor processes. Keep
  each process under about 2.8 GB (about 2.4 GB of weights + a 360 MB data buffer since step 21; the engine's hot
  expert budget `IP540_HOT_MB` sets the weights, `NPUD_MAX_MB` does not bind): a closed session can hold 255 MiB for
  some seconds, and a 3.0 GB session failed once in 17 starts. A start 30 s after a close was refused once in about 60
  test starts of one day at the served 2.74 GB; the guard closed it and the probe read 3,570 MiB afterwards.
- A refused mapping must end in an error reply, not inside the failed call: a coprocessor that ended inside the call left
  the host unable to map any NPU session until it restarted. `npud_guard.cpp` turns the refusal into an error, and the
  lane then prefills on the CPU until its next restart.
- Check the room with the lane stopped: `iova-probe 255 0 64` (`qwensnap4/research/scripts/ip465/iova-probe.c`) reads 3,570 MiB on a sound
  host and 0 after that fault.
- The first prompt block after a start is slower: weights are mapped on the DSP at their first use (stalls up to 522 ms).

## FastRPC queue

- The queue-monitor firmware creates no DSP-side consumer thread; the host drives packet processing with
  `queue_monitor` calls. The library before step 13 started such a call on an empty queue each time one returned. That
  call waits 10.6 ms on the DSP and does not see a packet written meanwhile, so a product that came 11 to 21 ms after the
  previous one waited until about 23 ms. Symptom: a faster CPU kernel makes the next NPU product slower. A synthetic
  bench does not show it. `apply_qm_skip.py` fixes it; `apply_qm_trace.py` (`DSPQUEUE_QM_TRACE=<n>`) shows it.
- A stage started with its own library folder (`QWEN4_FASTRPC=<stage>/fastrpc`) needs the `libcdsprpc.so.1` link: the
  loader asks for that name, and without it the stock library loads and prefill halves.

## Comparing builds

- With the draft controller on, greedy replies differ between two starts of the same build (3 of 12 the same). Compare
  replies with `IP543_CTL=0 IP543_SAMPLE=0`, or compare perplexity.
- A change of the drafts themselves (a new draft table, a new draft head) changes the greedy text at near ties even
  with the controller off. Compare it by the `exact2` distribution test (`qwensnap4/research/scripts/ip549/s15_gate.sh`).
- Any rounding change moves this model: KL divergence about 0.009 and 96.6 to 97 % same top token, with no change in
  perplexity. Use a control arm (old path again: 0) and judge a change against that floor.
- The perplexity tool still prints a value when the NPU went off (CPU fallback): read the `NPU coprocessor off` count
  with every value.
- Measure prefill on the second request of a warm process; the first request after a start includes the mapping stalls.

## Kernel

- A kernel update needs the governor patches again (`kernel_prep.sh`); keep the stock kernel's boot entry.
- Without the governor the memory read rate is 108 to 110 GB/s on a fresh boot; with it 125 to 127 (114 with the engine
  loaded).

## Reordering a prompt block (two halves in flight)

- The NPU buffer regions bound any reordering: a product group's outputs must be read before the product of the group
  R - 1 places later on its coprocessor, and its input must be written after the previous group's product. With two
  halves alternating, a half's groups get every second number: 5 regions keep the inputs in the buffer, 3 do not.
- ik_llama computes some runs of nodes in one call by their types alone (router softmax/top-k/gathers, norm chains). An
  interleaved order may switch halves only after a run of products, where no fused run continues.
- The weights of a product pair can be view nodes of one merged weight between the two products; a cut at the view
  splits the pair into two NPU groups.
- View and reshape nodes read no data: never count them as the reader of a product.
- A hot expert job that first waits for every pending asynchronous product costs 2.1 ms per dispatch; send it behind
  them and read their replies before its own.

## Native IQ kernels on the Hexagon NPU (step 22)

- The runtime keeps weight tiles in memory at the GGUF block size; the gather scratch of the IQ kernels exists only in the VTCM copy. An NPU session counts the GGUF size of an IQ expert, not the padded tile.
- Kernels that fold a constant weight scale into the HMX column scale need it in every path. One path left at 1.0 makes every product of that op off by a constant factor: the test tool shows the same error for every case of the op (0.7656 here) while the other op passes.
- A larger hot set is not faster past the point where the CPU part of a dispatch ends before the NPU part. Watch the CPU wait after the CPU part; it rose from 0.8 to 2.7 ms per dispatch between 3,650 and 4,590 NPU pairs.
- The two-halves profile is not the same bytes from start to start (9 to 11 of 12 fixed replies). Measure that spread before you read a difference in replies as a change.

