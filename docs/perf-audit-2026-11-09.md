# Performance audit and SM80 hardware research, 2026-11-09

Cody asked for a review of the native engine that looks for performance left on the table and for coding mistakes that cost speed. He also asked for research on the design and limits of the SM80 platform, with the A100 80GB as the reference card.

This report ranks what the review found. It changes no code. Every finding is a candidate unit that needs a GPU window and Cody's approval.

Baseline for all percentages is the final re-measure in [program-report-2026-11.md](program-report-2026-11.md): native 162 / 494 / 630 tok/s at c1 / c8 / c16 against vLLM 145 / 468 / 713, with the flags in [serving-best.md](serving-best.md).

## How to read the evidence

Each number carries one of three labels.

- **Measured.** The number comes from a repo doc, or from the read-only inspection of VM131 and `ai` on 2026-11-09 19:38Z.
- **Inferred.** The number is arithmetic on measured numbers, or follows from reading the code.
- **Guess.** No measurement backs the number.

Four reviewers worked in parallel on the executor and CUDA layer, the serving path, the kernels, and web research. I re-read the cited code for findings 1 to 8 and recounted the compiled PTX for finding 3. Reviewer claims that I did not re-read are in their own section. Nothing ran on a GPU.

## Summary

- **No single mistake explains the c16 gap.** The limiter in the program report stands. The reviewers found no wrong kernel choice, no polling loop, no pageable copy and no per-step allocation on the graph-replay path.
- **The largest items are host and transfer work on the pipeline's critical path.** The commit path, the drafter's host round trips and the unoverlapped prefill are each estimated at 3-6% on c8 and c16. Kernel work cannot remove them, because they are not in kernels.
- **One kernel is slower than its byte count requires.** The GDN recurrence spends about two thirds of its instructions on cross-thread reductions. The docs call it compute-bound and stop there.
- **One device buffer is dead.** `StatePools.position` is written on every commit and never read.
- **Two repo numbers steer decisions the wrong way.** The MoE weight floors assume 1.2 TB/s although the repo measured 1.43-1.59 TB/s. The small-M MoE gap is attributed to the Marlin GEMMs, which hold about a third of it.
- **The rig is not in the state the docs record.** Both cards link at PCIe Gen1 today, not Gen2. Both sat at their 85 C maximum operating temperature and GPU 1 sat at the 175 W cap under another workload.
- **The A100 premise is half right.** Per SM the CMP 170HX is an A100. In aggregate the unlocked card has 0.69 of the compute and about 0.83 of the memory bandwidth, and that ratio changes which kernels hit which limit.

The c16 gap to vLLM is 13%. Findings 1 to 3 each estimate 3-6% on that cell. They overlap, and two of the three estimates rest on guesses, so I do not claim they close the gap. They are the cheapest way to find out. The alternative in the program report is the multi-day expert-parallel redesign.

## Rig state found today

All values below are measured. The guest view is `nvidia-smi` on `vm131`. The host view is `lspci -vv` on `ai`. Another workload (`strata`, pid 46013, 43-45 GiB per card) held both cards during the check, so temperature and power describe that workload.

| Item | Recorded in the repo | Live, 2026-11-09 19:38Z |
| --- | --- | --- |
| PCIe link, GPU 0 | Gen2 x16 (`profiles/vm131-observed.json`, 2026-10-29) | 2.5 GT/s (Gen1) x16 |
| PCIe link, GPU 1 | Gen2 x4 | 2.5 GT/s (Gen1) x4, "downgraded" from an x16 capability |
| Link capability | not recorded | `LnkCap` advertises 2.5 GT/s only on both cards |
| Power limit | 175 W | 175 W. Default 250 W, maximum 300 W |
| Power draw | "at the cap" in multi-user decode (`STATUS.md:361`) | GPU 0 136.8 W, GPU 1 175.7 W |
| GPU temperature | not recorded | 84-85 C on both. Maximum operating 85 C, slowdown 95 C |
| Memory temperature | not recorded | 86-87 C. Maximum operating 95 C |
| SM clock | not recorded | 1410 and 1425 MHz. `nvidia-smi` reports a 1695 MHz maximum |
| Driver | not recorded | 610.43.02 |
| ECC mode | not recorded | N/A (not reported) |
| Guest vCPUs | not recorded | 16 |
| Uptime | not recorded | 16.6 h guest, 16.8 h host. Both restarted near 2026-11-09 03:00Z |

**The link speed matters to the engine.** Every pipelined round moves hidden rows across GPU 1's x4 link (finding 2). A Gen1 x4 link carries about 0.85 GB/s (measured on a stock CMP 170HX, blog source). Gen2 x4 carries about 1.7 GB/s (blog source).

**The link may already have been at Gen1 during the program.** On 2026-11-04 the 809 KB multi-row download took 0.99 ms (`docs/batched-serving.md:1180`, measured). That is 817 MB/s. It fits Gen1 x4 and is half of what Gen2 x4 would give (inferred).

I did not find out when or why the link changed, and I changed nothing on the rig. Restoring Gen2 is a rig change for Cody and the current operator. Record the link speed with every future benchmark.

**The clock held at 85 C.** One forum post claims the card drops to 800 MHz at 85 C. The live clock was 1410-1425 MHz at 85 C, so that claim did not hold at that moment. The card has no thermal margin left under that workload. Log clock, power and temperature during native benchmark runs.

## Ranked findings

| # | Finding | Cells | Estimated gain | Label | Effort | Output ids |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Commit issues one copy per request per GDN pool, then blocks. Rank 0 commits after the join. | c8, c16 | 3-6% | Inferred from a measured 1.74 / 1.78 ms | Medium | Unchanged |
| 2 | The drafter round-trips hidden rows through the host over GPU 1's x4 link. | c1, c8, c16 | 3-5% at c8 and c16, up to 2% at c1 | Inferred from byte counts. Host share is a guess | Medium | Device norm must match the host norm |
| 3 | The GDN recurrence reduces across threads. | c8, c16 | 3-5% | Guess. Instruction counts measured | High | Must stay bit-identical |
| 4 | Prefill on the batched server overlaps nothing, and the lm_head runs on every prefill row. | Long prompts, admissions | 2.6 s toward 1.8 s. 3-5% in bench cells | Gap measured. Gains inferred | Medium to high | Ordering only |
| 5 | A quarter of small-M MoE time is outside the Marlin GEMMs. | c1, serial | 3-6% | Attribution measured. Gain is a guess | Low to medium | Unchanged |
| 6 | 216 strided split copies sit inside the graphs. | c1 most | 0.2-1 ms per rank step | Guess | Low to medium | Unchanged |
| 7 | `StatePools.position` is written and never read. | All | 0.15-0.2 ms per commit per rank | Inferred | Low | Unchanged |
| 8 | Steps with uneven row counts run eagerly. | Drafter absorb | 0.2-0.3 ms per round | Inferred | Low | Unchanged |

Gains do not add. Findings 1 and 2 both shorten device 1's chain, and `--pp-split` has to be re-tuned before a saving on one device shows up in tok/s.

A pipelined step takes about 39-43 ms at c16 and 25-28 ms at c8. I derived both from the measured tok/s, the group size and 3.1-3.4 accepted tokens per round (inferred).

### 1. Commit is a storm of small copies that ends in a blocking wait

**What the code does.** `commit_many` (`runtime/src/executor/mod.rs:7285-7325`) calls `commit_state` for each request. `commit_state` (`7347-7387`) issues one `restore_conv` per GDN pool. `restore_conv` (`8070-8087`) is a strided 2D device copy of 10,240 rows of 3 elements. `commit_state` also copies one PLE state per request. `commit_many` then uploads the positions, fans them out pool to pool, and calls `stream.synchronize()` (`7323`).

**How many calls.** With `--pp-split 28` and an 8-request group, rank 0 has 21 GDN pools. That is 168 restore copies, 8 PLE copies and 21 position copies, about 197 driver calls and one blocking wait. Rank 1 has 15 pools and about 135 calls (inferred from code). A replayed step itself is one `cuGraphLaunch` plus the staging uploads.

**Why it is on the critical path.** `verify_pipeline_step` joins the device-1 worker (`runtime/src/executor/generate.rs:1928`) and then commits rank 0 (`1939`). Device 1 idles during that commit, so the commit adds to step wall time. The rank-1 commit runs in the worker before drafting (`generate.rs:595`).

**Evidence.** Commits cost 1.74 and 1.78 ms per rank at about 7.9 requests (`docs/batched-serving.md:1177-1181`, measured, before pipelining, 18 pools on rank 0). A rank-0 commit of 1.7-2.0 ms on a 39-43 ms step is 4-5% at c16.

**Fix.**
1. Delete the dead `position` buffer (finding 7). The comment at `mod.rs:7304-7308` gives that upload as the reason for the fence.
2. Replace the per-request copies. Either write one commit kernel per rank that takes a pool pointer table and the slot and accepted arrays, or let `gdn_conv_prepare` read its history from `conv_snapshots[slot, accepted]`. The recurrent state already commits by index flip (`mod.rs:7374`).
3. Send the accept counts to the parent thread right after `greedy_accept`, so rank 0 commits while device 1 drafts.

**How this differs from WWW and WWW2.** Those units changed what a step writes and added a replay. This keeps every snapshot and changes only how the accepted snapshot becomes current.

### 2. The drafter moves hidden rows through the host on the slow link

**What the code does.** The verify step downloads every multi row with a synchronous copy (`mod.rs:3792-3801`). The host runs two f32 RMS norms per row into fresh `Vec`s (`runtime/src/executor/mtp.rs:155-184`) and uploads the normed rows. Each further draft position is one more host round trip (`mtp.rs:786-811`). With `--mtp 4` that is the absorb step plus three chained steps. The last chained step also downloads its multi rows, and nothing reads them (inferred).

**Bytes per round for an 8-request group** (inferred from code):

| Transfer | Size |
| --- | --- |
| Verify multi rows down, 40 rows of 20,480 B | 819 KB |
| Absorb rows up, about 26 rows of 25,600 B | 676 KB |
| Three chained steps, 164 KB down and 205 KB up each | 1.1 MB |
| Total | 2.6 MB |

That is about 3.1 ms of link time at Gen1 x4 and 1.5 ms at Gen2 x4. Host norms and three extra blocking waits come on top (guess, 1-1.5 ms).

**Evidence.** The multi download alone measured 0.99 ms, and the draft phase measured 7.8-9.6 ms per round at about 7.9 requests (`docs/batched-serving.md:1177-1184`).

**Why the earlier decision no longer holds.** `docs/mtp.md:263-265` kept the norms on the host because the manifest was at its 20-kernel cap and no 10,240-wide norm kernel existed. The manifest now holds at least 32 kernels (`STATUS.md:180`).

**Fix.** Add a norm kernel that reads rank 1's `streams_a` in place. Download only the argmax ids. Then move the embedding gather to the device, so the absorb step and the chain are enqueued without host waits.

**Measure first.** Run one c8 cell with `--phase-timing`. It splits the draft phase into host glue, upload, GPU and download.

**How this differs from NNN.** NNN prefetched rank-0 pages during drafting. This removes host transfers from the drafter.

### 3. The GDN recurrence reduces across threads

**What the kernel does.** Per token, `kernels/layer0/gdn_fast.py:221-238` runs two sums over the key axis (lines 226 and 229), one rank-1 update (228) and one full state store (232-238).

**Why it is slow.** `docs/gdn-batch.md` records the layout as `threadsPerWarp=[1,32]`, `warpsPerCTA=[1,4]`. The 128 keys lie across the 128 threads. Every sum over keys is therefore a five-level warp shuffle followed by a shared-memory stage across the four warps.

**Evidence.** The compiled PTX of the `batch` variant contains 164 `shfl.sync`, 132 `add.f32`, 64 `mul.f32`, 48 `fma.rn.f32`, 36 `st.shared`, 35 `ld.shared` and 8 `bar.sync` (measured, CPU-only compile, recounted by me). Sixteen rows, two sums and five levels account for 160 of the shuffles. About 100 of the instructions in the token loop do arithmetic on the state. The kernel reviewer counted 644 instructions in that loop.

**Bytes are not the limit.** At 16 requests one layer reads 64 KB and writes five snapshots of 64 KB for each of 768 heads. That is 302 MB, or 0.21 ms at 1,429 GB/s (inferred). The kernel takes 0.39 ms per layer (7.02 ms over 18 layers, `STATUS.md:176`, measured). Unit WWW cut 80% of the writes and saved 11% of kernel time. The kernel is bound by instruction issue.

**Fix.** Write the recurrence in raw CUDA with 8 lanes per state row and 16 keys per lane. Each dot becomes local arithmetic plus three shuffle levels and no barrier. Bit-identity needs each lane's keys to form a subtree of Triton's reduction tree, with the same pairing and the same first-level FMA contraction.

**Bound.** With all five snapshots the kernel cannot beat 0.21 ms per layer at 16 requests, so the best case is 7.02 to about 3.8 ms per 18 layers.

**How this differs from WWW, WWW2 and UUU.** Those units changed the writes, the replay and the height of the value tile. None changed which axis lies across threads. A faster recurrence would also make the WWW replay cheaper, so WWW would deserve one re-measure afterwards.

### 4. Prefill on the batched server overlaps nothing

**What the code does.** While any request prefills and nothing is staged, decode falls back to the serial `mtp_round` (`runtime/src/serve/engine.rs:2473-2480`). `drain_mtp_pipeline` first finishes the staged group with no overlap partner, as its own comment says (`engine.rs:2491-2498`). `prefill_chunks_inner` then runs rank 0, the peer copy, rank 1 and both commits on one thread (`generate.rs:1618-1704`). One device idles throughout.

**Evidence.** The 2,629-token prompt takes 2.6 s on the batched server and 1.7-2.1 s on the serial path with `--pp-overlap-prefill` (measured). An 80-token chunk costs 31.2 ms on rank 0 and then 32.7 ms on rank 1 (`STATUS.md:107`, measured).

**A second cost in the same path.** `launch_step` calls `launch_final_head(tokens)` for every row (`mod.rs:5006-5008`). The drafter needs the final mixer's rows, so that part stays. The full-vocabulary lm_head GEMM and argmax also run for all 80 rows of every chunk, and only the last row of the last chunk is used. The lm_head reads 1,271 MB of weights, about 0.9 ms per chunk before any arithmetic (inferred).

**Fix.** Treat a prefill chunk as a third participant in the pipeline rotation, so its rank-0 half overlaps a device-1 finish. Run the lm_head on the last row of the last chunk only.

**How this differs from FFF and JJJ.** FFF overlapped prefill on the serial path. JJJ batched prefill across requests. Neither overlapped prefill across devices on the batched server.

### 5. A quarter of small-M MoE time is outside the Marlin GEMMs

**Evidence.** Unit AAAA's third round recorded rank-0 medians at one request of 2.09 ms for W13, 1.34 ms for W2 and 1.08 ms for everything else (`NEXT.md:93`, measured). The floor is 2.87 ms. The two Marlin GEMMs are 0.56 ms above the floor. The other kernels are align, `silu_and_mul`, the shared expert and the reduce, and they take 1.08 ms.

**What it means.** Open direction 2 in the program report proposes a new small-M MoE kernel for a 1.6 ms gap. The GEMMs own about a third of that gap. I did not confirm what the 2.87 ms floor includes, so the shared expert's own weight read may sit inside the 1.08 ms.

**One visible cause.** `silu_and_mul` is built with `BLOCK_N=128` and four warps (`tools/build_kernels.py:270-274`) and launched with one grid row per routed pair (`mod.rs:6249-6258`). Each block handles 128 elements with 128 threads. One request launches 250 blocks per layer and 16 requests launch 4,000.

**Fix.** Time every kernel in the `moe` family at one request under `--perf-inputs random`. Then give `silu_and_mul` many rows per block. The kernel is elementwise, so the result stays bit-identical.

### 6. 216 strided split copies sit inside the graphs

`launch_gdn` splits the `ba` GEMM output with two strided device copies per GDN layer (`mod.rs:5545-5556`). `launch_fused_mlp` splits the fused GEMM output with three per layer (`mod.rs:6080-6091`). That is 126 copy nodes per rank-0 step and 90 per rank-1 step (inferred). `docs/small-gemm.md:277-279` assumed the copies are close to free under graphs and recorded no measurement.

**Fix.** Pass an offset and a stride to the consumers. cuBLASLt layouts already take a leading dimension.

**Measure first.** Compare graph replay time with and without the copies at one request, where a rank step is about 7 ms.

### 7. A device buffer is written on every commit and never read

`StatePools.position` is written at `mod.rs:3411`, `3567`, `7309-7322` and `8065`. A search of `runtime/src/executor/` finds no kernel argument and no download that reads it (inferred from the search). Each commit pays one upload and one copy per further pool. `zero_slot` also waits once per pool for each admitted slot (`mod.rs:8050-8068`), which is 21 waits on rank 0 per admission.

**Fix.** Delete the buffer and its copies. This is the smallest change in the report and it unblocks step 1 of finding 1.

### 8. Steps with uneven row counts run eagerly

`graph_key` returns `None` when requests differ in token count (`mod.rs:4359-4365`). `launch_step` receives only the total row count and the batch size (`mod.rs:4434`). The drafter's absorb step has `accepted + 1` rows per request, so it is uneven in almost every batched round.

`docs/gdn-batch.md` states that uneven lengths stay eager, so the rule was a deliberate conservative choice. Keying the graph on total rows needs a device bit-identity test with uneven batches under replay.

### Smaller items

- **Tokenization blocks the engine thread.** `admit_job` calls `encode_chat` (`runtime/src/serve/http.rs:747-748`) from the engine loop (`http.rs:863`). Both devices idle during the helper call.
- **Each pipelined step spawns a thread.** `verify_pipeline_step` creates a scoped thread and two channels per step (`generate.rs:1893-1907`).
- **Rank 0 uploads each embedding row four times.** `embed_token` replicates the 2,560-wide row into four streams on the host (`mod.rs:8552-8564`).
- **Graph fallback is silent.** After 256 buckets, or below 1 GiB free, a new bucket runs eagerly with no log line (`mod.rs:4445-4451`).

## Repo numbers to correct

**The MoE weight floors use 1.2 TB/s** (`docs/moe-large-m.md:36`). The repo measured 1,429 GB/s on the lm_head GEMM (`docs/small-gemm.md:17`) and 1,592 GB/s for copies (`docs/kernels-moe.md:26`). Against 1,429 GB/s the large-M MoE runs at 68% (16.5 ms against 24.4 ms), not 80%. The small-M Marlin GEMMs run at 70%. "Near its weight-read floor" overstates the result. The hardware section explains why the remaining gap is probably instruction cost and not bytes.

**The "crippled FMA" hypothesis from Unit TT does not fit this rig.** At 16 requests one recurrence launch executes 189 million FP32 FMAs in 0.39 ms (inferred from the PTX count and the measured time). That is 968 GFLOPS from FMAs alone. A stock CMP 170HX manages 394 GFLOPS in total with FMA (blog source). The stock throttle is therefore not active here. The FMA GEMV kernels of Units QQ and TT lost for a design reason. The scalar FP32 peak of this card is about 12-13 TFLOPS and the tensor-core peak is about 185 TFLOPS (community figures). A ten-minute microbenchmark of `fma` against `mul` plus `add` would settle it.

**"CUPTI is unavailable" may be out of date.** A community unlock tool lists "GPU profiling" as working. Nothing says that means CUPTI, and I did not check how this rig was unlocked. Retest before the next kernel unit.

## What the SM80 platform can and cannot do

### A100 80GB facts

| Item | Value | Source |
| --- | --- | --- |
| Die | GA100, TSMC 7 nm, 108 SMs enabled | B |
| Per SM | 64 FP32 cores, 4 tensor cores, 64 warps, 32 blocks | B, T |
| Registers | 64K 32-bit registers per SM, 255 per thread | T |
| L1 and shared memory | 192 KB per SM, up to 164 KB shared | T |
| L2 cache | 40 MB | B |
| Memory bandwidth | 1,555 GB/s (40 GB), 1,935 GB/s (80 GB PCIe), 2,039 GB/s (80 GB SXM) | B, D |
| Peak rates | FP32 19.5 TFLOPS, FP16 or BF16 tensor 312 TFLOPS, INT8 624 TOPS | B, D |
| Clock | 1410 MHz boost | B |
| Power | 300 W (PCIe), 400 W (SXM) | D |
| Links | PCIe Gen4 x16, NVLink | B |

### What sm_80 gives a kernel author

- **Tensor-core types.** FP16, BF16, TF32, FP64, INT8, INT4 and 1-bit. The table has no FP8 or FP4 type, so the engine must decode NVFP4 inside the kernel. The Marlin port does that. (T)
- **Asynchronous copies.** `cp.async` from global to shared memory needs sm_80 and exists. `cp.async.bulk` needs sm_90. (P)
- **Shared memory.** Up to 164 KB per SM. Upstream Marlin uses 96 KB. (T, M)
- **L2 persistence.** A stream or a graph kernel node can reserve part of the L2 cache for a hot region. I found no clear target in this workload, because each layer reads different weights (guess). (L)
- **cuBLAS.** Kernel selection depends on the SM count. `cublasSetSmCountTarget` reserves SMs for a concurrent kernel. Nvidia recommends a 4 MiB workspace below sm_90, and the engine allocates 32 MiB. (C)
- **Streams.** OLCF training material calls overlap between streams "hard to witness" and less efficient than one kernel that fills the device. That is why the reviewers' two-stream idea ranks low. (O)
- **CUDA graphs.** Nvidia measured 3.4 us per small kernel inside a graph against 9.6 us with a wait after each launch (V100). The engine already replays graphs, so the remaining cost per node is the node itself. (G)

### CMP 170HX facts

| Item | Stock card | This rig | Source |
| --- | --- | --- | --- |
| SMs | 70 | 74 | N, repo |
| Memory | 8 GiB | 64 GiB | N, measured |
| Memory bandwidth | 1,355 GB/s measured, 1,493 GB/s theoretical | 1,429-1,592 GB/s | N, repo |
| FP32 with FMA | 394 GFLOPS, against 6,285 without | Not throttled (inferred above) | N |
| PCIe | Gen1 x4, 0.85 GB/s measured | Gen1 x16 and Gen1 x4 today | N, measured |
| Power | 250 W | 175 W cap, 250 W default | N, measured |

A community unlock tool lists full SM throughput, 64 GB memory geometry, PCIe Gen2, ECC and GPU profiling as working (U). A pull request on the same project reports 74 SMs as the ceiling for this die and field numbers of 185 TFLOPS for FP16 and BF16 tensor work and 1,599 GB/s of memory bandwidth (U2, U3). These are community reports, not Nvidia data.

One blog claims that driver 610.43.03 tightens memory timing and lifts bandwidth from 1.6 to 1.8 TB/s. The rig runs 610.43.02. The claim is unverified, and the project rule against changing drivers to make an experiment fit applies.

### Is the card an A100 80GB outside PCIe?

| Dimension | A100 80GB PCIe | This rig | Ratio |
| --- | --- | --- | --- |
| Per-SM design | GA100 | Same die | 1.0 |
| SMs | 108 | 74 | 0.69 |
| Memory | 80 GB | 64 GB | 0.80 |
| Memory bandwidth | 1,935 GB/s (spec) | 1,599 GB/s (community, measured) | 0.83 |
| Bandwidth per SM | 17.9 GB/s | 21.6 GB/s | 1.21 |
| Tensor FP16 or BF16 | 312 TFLOPS | 185 TFLOPS (community) | 0.59 |
| Power | 300 W | 175 W cap | 0.58 |
| PCIe | Gen4 x16, 31.5 GB/s | Gen1 x16 and x4 today, 4 and 1 GB/s raw | 0.13 and 0.03 |

The premise is half right. Each SM is an A100 SM, so every sm_80 kernel technique applies. In aggregate the card has 0.69 of the compute and about 0.83 of the bandwidth. The fair reference for this bandwidth-bound decoder is about 0.8 of an A100 80GB.

**The ratio changes which limit a kernel hits.** Each SM has 21% more bandwidth to serve than an A100 SM. A kernel that is bandwidth-bound on an A100 reaches its instruction limit sooner here. That fits three repo observations.

- FP4 dequant is "ALU-bound on the 74-SM part" (`STATUS.md:361`).
- The Marlin MoE GEMMs stop at about 70% of the measured bandwidth.
- The GDN recurrence is bound by instruction issue (finding 3).

On this card, cutting instructions per byte is worth more than cutting bytes in flight. Units ZZZ and BBBB tuned tiles and bytes in flight, and both lost. vLLM runs the same Marlin kernels, so that part of the gap is common to both engines (inferred).

**The Marlin paper supports this reading.** On an A10 the kernel holds its ideal 3.87x speedup up to batch 16-32 and falls to about 1.5x at batch 128. The authors attribute lower A100 per-layer speedups to fixed overheads that weigh more on small matrices (M).

### Power and temperature

- **A100 at 175 W.** LLaMA 65B on four A100 80GB cards ran 6.2-7.4% slower at 175 W than at 250 W, and used 22-24% less energy (W). STREAM Triad on an A100 settles just below 200 W without a cap (S).
- **This rig.** GPU 1 sat at the 175 W cap during the check. I expect a single-digit percentage from a higher cap (inferred, no CMP data). Cody kept 175 W on 2026-09-26. An A/B at 175 W and 225 W would measure it, but the cards already sit at 85 C.

## Checked and found fine

The reviewers checked these. I confirmed the graph replay path, the context flags and the build flags myself.

- **Graph replay.** A replayed step is one `cuGraphLaunch` (`mod.rs:4436-4443`). The string formatting, name lookups and allocations in the launch paths run only on eager steps.
- **Waits.** Each step has one blocking event wait. The engine loop has no sleep and no timed poll (`http.rs:834-852`).
- **Context flags.** Contexts use flags 0 (`runtime/src/cuda/ffi.rs:346-354`). With 16 vCPUs and two contexts the driver should spin instead of yield (my recall of the CUDA rule, not sourced this session).
- **Pinned memory.** Staging and output buffers are page-locked.
- **cuBLASLt.** Descriptors, layouts and the heuristic result are cached per shape.
- **Build flags.** Marlin builds with `-O3 -arch=sm_80` (`tools/marlin_moe.py:124-139`). Triton builds for target 80 with default FP fusion (`tools/build_kernels.py:555-558`). No `fmad` switch exists, and none is needed if the throttle is gone.
- **SM count.** The Marlin launches query the device, so 74 is picked up.
- **Peer payload.** One contiguous `cuMemcpyPeerAsync` behind a stream wait event.
- **Recurrent state.** Loaded once and held in registers across the five rows. Commit is an index flip.
- **Instrumentation.** Per-kernel timing is opt-in. Serving pays two boundary events per step.

## Reported by reviewers, not re-read by me

Treat these as leads.

- **QSA re-reads K and V once per verify row.** The five rows of one request gather nearly the same tiles (`kernels/qsa/qsa.py:366-378`). The reviewer estimates 2 ms at c16 with a 2,052-token context and little at the benchmark's short context.
- **Each HC mix is a chain of five small launches,** twice per layer (`mod.rs:5289-5398`). A persistent tensor-core kernel per mix differs from QQ and TT, which used FMA GEMVs. The reviewer's confidence is low.
- **Pipeline groups never rebalance.** A request keeps the group it got at admission (`engine.rs:1606-1610`). Tails run lopsided.
- **Staging issues 16 separate uploads per step** (`mod.rs:4649-4767`).
- **The drafter's graph statistics are not logged** (`generate.rs:1875-1878`), so its eager step count is invisible.

## Suggested order

1. **Rig.** Decide whether to restore Gen2. Record link speed, clock, power and temperature with every benchmark.
2. **Finding 7.** Delete the dead buffer. No GPU window is needed to write it. The ids-identical gate needs one.
3. **One timing run.** A c8 and a c16 cell with `--phase-timing`, plus per-kernel `moe` family times at one request. This sizes findings 1, 2 and 5 before anyone writes code.
4. **Findings 1 and 2,** then re-tune `--pp-split`.
5. **Finding 4** if long prompts or bursty admissions matter to the intended use.
6. **Finding 3** last. It has the highest effort and the strictest gate.

## Limits of this audit

- Nothing ran on a GPU. Every gain is inferred or a guess until a GPU window measures it.
- I did not read `NEXT.md` lines 95-123 or `STATUS.md` lines 201-354. A unit recorded only there could overlap a finding.
- The Marlin kernel sources were reviewed by one reviewer and not re-read by me. No ranked finding depends on them.
- Unlocked-card numbers come from community posts, not from Nvidia.
- I re-fetched sources B, N and U. The reviewer fetched the others, and I did not re-fetch them.

## Sources

- B. Nvidia, "NVIDIA Ampere Architecture In-Depth". https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth
- D. Nvidia A100 datasheet. https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
- T. Nvidia Ampere tuning guide. https://docs.nvidia.com/cuda/ampere-tuning-guide
- P. Nvidia PTX ISA, CUDA 12.4. https://docs.nvidia.com/cuda/archive/12.4.0/parallel-thread-execution/index.html
- L. Nvidia CUDA programming guide, L2 cache control. https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html
- C. Nvidia cuBLAS documentation. https://docs.nvidia.com/cuda/cublas/index.html
- G. Nvidia, "CUDA Graphs". https://developer.nvidia.com/blog/cuda-graphs
- O. OLCF, "Multithreading and CUDA Concurrency". https://www.olcf.ornl.gov/wp-content/uploads/2021/05/10-Multithreading-and-CUDA-Concurrency.pdf
- M. Marlin paper and kernel source. https://arxiv.org/html/2408.11743v1 and https://github.com/IST-DASLab/marlin
- W. Power capping study with LLaMA 65B on A100. https://arxiv.org/pdf/2310.03003
- S. STREAM Triad power study. https://arxiv.org/html/2510.06902v1
- N. niconiconi, "Nvidia CMP 170HX review" (blog). https://niconiconi.neocities.org/tech-notes/nvidia-cmp-170hx-review
- U. cmpunlocker README (community project). https://raw.githubusercontent.com/amoghmunikote/cmpunlocker/master/README.md
- U2. cmpunlocker pull request 55, SM count. https://github.com/amoghmunikote/cmpunlocker/pull/55
- U3. cmpunlocker pull request 58, field report. https://github.com/amoghmunikote/cmpunlocker/pull/58
- Gen2 link rates on an unlocked card (blog). https://bytwork.com/en/articles/cmp-170hx-unlock
