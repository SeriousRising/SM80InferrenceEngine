# CUDA Rust and GPU acceptance on the A100

The December 23, 2026 trials found no useful end-to-end speedup for Muse Glimmer 1.5 30B. Keep the Rust host loop and deployed CUDA C++ kernels. A specialized Rust kernel matched specialized C++ closely enough to justify trying CUDA Rust for a new kernel. No trial replaced a serving binary or kernel on disk.

## What changed in the full model

One A100 80 GB PCIe with 126 SMs ran at a 300 W limit. All comparisons used the same release executable, 262,144-token capacity, DFlash-2, greedy decoding, CUDA graphs, and the deployed cuBLASLt plans. The temporary server disabled prefix reuse and served one request at a time. The control used the existing host decision loop. Each candidate changed one path.

The table shows median changes in decode tokens per second. Positive means faster. Each of eight blocks per prompt ran a control, five candidates in rotating order, then a second control. Each change uses the mean of those two controls as its denominator. The GPU warmed during the test, so comparing the first and last rates alone would confound the result. The 175 GPU samples showed no hardware or software thermal slowdown and no uncorrected ECC errors. The maximum sampled GPU temperature was 71 °C.

| Candidate | Math | Rust code | JSON |
|---|---:|---:|---:|
| GPU acceptance, one round per readback | −0.031% | −0.154% | −0.107% |
| GPU acceptance, up to two rounds | −0.069% | −0.093% | −0.110% |
| GPU acceptance, up to four rounds | +0.004% | −0.087% | −0.070% |
| CUDA Rust weighted RMSNorm | +0.062% | −0.018% | +0.020% |
| NVIDIA graph launch binding | +0.018% | −0.005% | −0.002% |

The 16 controls per prompt produced the following median and minimum to maximum rates in tokens per second. Math reached 628.56 (620.90 to 643.24), code reached 257.53 (254.28 to 263.20), and JSON reached 279.90 (276.26 to 285.94). Each response contained 256 tokens. The decode timer excludes the first token. Median paired changes in full HTTP request time stayed within 0.13%. All 168 timed responses matched the corresponding cold-prefix control on token ID digest, response digest, rounds, accepted count, and finish reason. The test covered three fixed prompts. It does not establish general model equivalence.

## Why fewer readbacks did little

A separate math trace measured 24 intervals from the end of verification to just before the host submitted the cache update. The median was 15.98 µs, with a range of 13.41 to 24.16 µs. This includes the readback, synchronization, CPU work, and event overhead. It accounts for about 0.10% of a 16.23 ms control round.

The prototype computed the accepted length on the GPU, replayed a dynamic-count cache update padded to 16 rows, and advanced the position and draft inputs there. Four-round groups cut readbacks from 61 to 20 on the code prompt. They also delayed streaming. Across three 128-token code streams per mode, the median per-stream 95th percentile gap between nonempty response chunks was 16.49 ms for the control, 16.49 ms for one round, 32.90 ms for two, and 65.70 ms for four. All 12 streams matched. The prototype may compute past a stop token and delays cancellation until the next readback. It clears cache metadata and requires prefix reuse to be off. It is unsuitable for production.

## What the kernel comparison isolated

The Rust port implements only aligned, weighted Gemma RMSNorm with 256 threads per row. The specialized C++ control uses the same restrictions and the original reduction helpers. Both specialized kernels used 32 registers and 32 bytes of shared memory. The deployed kernel also handles other input layouts and used 32 registers and 64 bytes. None spilled. NVIDIA CUDA Rust was pinned to [42786cc8](https://github.com/NVIDIA/cuda-rust/tree/42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e). The build used Rust 1.99.1, CUDA 13.1.80, and SM80.

The entries are median microseconds per call over 12 alternating pairs per shape after four warmup graph replays. Each pair of columns came from a separate run. Compare within each pair. Each graph repeated the same input buffers, so the small shapes benefit from cache reuse.

| Rows at width 6,656 | Deployed C++ | Rust in first test | Specialized C++ | Rust in second test |
|---:|---:|---:|---:|---:|
| 1 | 3.374 | 3.235 | 3.226 | 3.224 |
| 16 | 3.709 | 3.451 | 3.417 | 3.424 |
| 2,048 | 41.016 | 40.608 | 39.432 | 39.296 |
| 4,608 | 86.512 | 86.080 | 83.840 | 83.776 |

The first Rust port rounded the multiply before adding epsilon. It passed the tolerance check but differed from the deployed kernel at 21 and 52 BF16 elements on the two largest shapes. A short greedy completion also changed. The test stopped. Matching the deployed fused multiply-add eliminated every observed difference against both C++ versions across all four shapes and restored exact output on the short prompt. The CPU check used a separate high-precision reference and allowed one BF16 step on at most 0.1% of values.

## What the runtime comparison isolated

Three independent runs each used 12 blocks in A-B-B-A order, 24 observations per arm and suite, and matched default stream flags. The microbenchmark verified every counter and checked buffer lifetimes. The numbers below are medians of the three run medians, in microseconds. The timing intervals differ by row.

| Operation | Existing Rust wrapper | NVIDIA cuda-core and sys |
|---|---:|---:|
| Host submission of one direct launch in a burst | 2.290 | 2.234 |
| Single kernel and synchronization | 8.244 | 7.953 |
| Host submission of one 32-node graph replay | 1.784 | 1.796 |
| 32-node graph replay including amortized synchronization | 34.788 | 31.640 |
| Capture and instantiate a 32-node graph | 77.695 | 80.372 |

The synchronized replay improvement varied from 0.8% to 9.2% across runs. The wrappers use different context types and lifetime handling. The NVIDIA arm used an unsafe direct launch with caller-retained buffers and raw graph calls. The existing wrapper retains direct-launch buffers until completion. Host graph submission showed no consistent advantage. In the full model, the binding test routed 3,384 real graph launches through NVIDIA cuda-bindings while preserving engine ownership. It did not migrate the entire allocator or scheduler.

## Restoration and open question

The first restoration inherited an ignored termination signal. After draining requests and checking the PID, command, and idle GPU, I force-stopped that one Muse process for the next run. The corrected launcher reset the signal disposition. Final checks verified the original executable, launch arguments, kernel pack, tuning file, health, model list, and completions. NemoChonk on GPU 1 stayed online.

One cache-enabled code response differed before and after the window. The three additional code completions after restoration all reproduced the same post-window response. Initial cache history differed, and the cause remains unproven. Investigate cache-history sensitivity separately before relying on warm-prefix hashes across restarts.

The local experiment directory is `.local/cuda-trials/`. Run `python3 analyse.py` and `python3 runtime_results.py` there to summarize the private receipts without using a GPU. The source snapshot includes existing uncommitted project work. The patch in `reproduce/engine.patch` applies to that snapshot. The trial server and optional launch benchmark require explicit execution. No change was deployed.
