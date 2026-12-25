# A100 inference validation

December 23, 2026, Pacific time. **Keep Qwen4 at seven draft steps and use the corrected vocabulary selection.** The old sampler could omit the end-of-response tokens. It is unsafe to use the old seven-step sampled scores to choose a draft depth. Greedy decoding uses a different kernel.

The [initial measurements](../baselines/a100-inference-validation-2026-12-23.json) summarize isolated VM131 runs. They exclude response text, private paths, weights, and startup overlaps. The starting point was the working tree based on `ad4c2d3d`, which included local changes. GPU 0 had 126 SMs and GPU 1 had 122. Both were 80 GB A100 PCIe cards at 300 W. The first trials used the whole rig. The [V7 follow-up](#qwen4-on-the-nemochonk-card) used GPU 1 while Muse stayed on GPU 0. Candidate services used loopback addresses and separate binaries. No model, driver or VM settings changed.

## Qwen4 vocabulary coverage

The [CUDA top-k kernels](../kernels/topk_cuda/lm_topk_splitv.cu) read at most 16 logits per thread across 256 threads per block. At eight verification rows on GPU 0, the old launch used 32 splits to cover 248,320 logits. That allows at most 131,072 reads. The gaps between partitions included IDs 248044 and 248046, both valid stop tokens.

The [target selector](../runtime/src/executor/topk_cuda.rs) now enforces enough splits to cover the entire vocabulary. The [draft selector](../runtime/src/qwen_dflash2/drafter.rs) enforces the same bound when multiple requests share a launch. The [argmax path](../runtime/src/executor/mod.rs) and the batched presence kernel can loop over all values in each partition, so they retain their own launch sizes. No CUDA rebuild or new flag is required. Rebuild the Rust server before using the fix.

**Device check.** We gave eight rows known maxima at IDs 0, 4095, 4096, 7759, 131071, 248044, 248046 and 248319. With 32 splits, top-64, top-20 and presence-aware top-20 each missed both stop tokens. With 64 splits, all three kernels returned the expected maximum and every expected rank on every row.

### Single-request decode

The 262,144-token profile used one card, CUDA graphs, a maximum batch of three, two prefix slots, a 64-token prefix cut and 3,072-token prefill chunks. Each prompt generated 128 tokens with reasoning off. Greedy rates use six repeats. Sampled rates use the median across seeds 100 through 115 at temperature 1, top-p 0.95, top-k 20 and the profile's 1.5 presence penalty. The client counted tokens after the first and timed the rest of the stream.

| Prompt | Original sampled tok/s | Fixed sampled tok/s | Change | Original greedy tok/s | Fixed greedy tok/s |
|---|---:|---:|---:|---:|---:|
| Rust ring buffer | 200.6 | 282.3 | +40.7% | 314.7 | 314.3 |
| JSON planets | 384.8 | 489.9 | +27.3% | 501.3 | 499.8 |
| Prime numbers | 242.0 | 427.3 | +76.6% | 379.7 | 378.5 |
| Technical essay | 179.2 | 237.5 | +32.6% | 274.6 | 273.6 |
| **Geometric mean** | **240.5** | **344.2** | **+43.1%** | **358.1** | **357.1** |

All 64 sampled responses changed. The improvement includes the effects of restoring valid candidates and changing speculative acceptance. It does not measure a faster top-k kernel on identical text. The two original runs agreed on 64/64 sampled text hashes. The target-only fix and the version covering both target and draft also agreed on 64/64 on GPU 0. All four greedy text hashes matched the control.

**Answer checks.** A separate set of 24 short prompts required a normal stop and an exact integer, parsed JSON object or project label. The original seven-step sampler stopped normally on 0/24 and the corrected version on 22/24. Exact answers rose from 0/24 to 18/24. Greedy scored 18/24 both times. The six Python expression prompts failed the strict check even with the fix. One follow-up returned 20 for an expression whose value is 4. The failures include incorrect arithmetic as well as extra formatting. At two and three concurrent submissions the final build returned 18/24 exact and stopped normally on 24/24 in each set. On GPU 1 the target-only build achieved 348.7 sampled tok/s and 18/24 exact. Only two of its 64 sampled hashes matched GPU 0, so do not assume that a seed reproduces text across cards. This focused suite does not replace the V7 quality evaluation.

**Long-context checks.** The final seven-step build retrieved both labels and stopped normally on 8/8 requests. Both greedy and sampled requests used cold prompts of 128,035 and 248,901 tokens and warm follow-ups with 128,000 and 248,832 prefix hits. These were single-request tests. We did not run a simultaneous full-context soak.

### Why seven drafts still make sense

We reran the depth comparison with greedy and sampled requests in separate blocks. The corrected seven-step run emitted about one extra token per sampled round while verification time changed by only 0.05 ms. Five drafts reduced both verification cost and the number of emitted tokens. Its sampled rate was within 0.1% of seven. Three reduced greedy JSON throughput by about 14%. Neither alternative met the 5% aggregate target. The experimental per-request cap stayed out of the runtime.

| Build and drafts | Greedy tok/s | Sampled tok/s | Sampled tokens per round | Sampled verification, ms | Sampled round, ms |
|---|---:|---:|---:|---:|---:|
| Original, 7 | 357.88 | 240.63 | 2.12 | 8.05 | 9.12 |
| Fixed, 7 | 358.25 | 343.59 | 3.13 | 8.00 | 9.07 |
| Fixed, 5 | 364.24 | 343.91 | 2.93 | 7.48 | 8.55 |
| Fixed, 3 | 343.89 | 328.82 | 2.67 | 6.99 | 8.05 |

Rates are geometric means of the four domain medians. We used eight greedy repeats after two warm-ups and the same 16 sampled seeds per domain as above. Each configuration reproduced its own earlier text on all 40 greedy and 64 sampled requests. The original three- and five-step configurations already covered the full vocabulary for one request. Round metrics are medians of complete 256-round server intervals. We dropped the first interval in each block to exclude start-up and mixed-mode rounds.

**Verification.** Two eager diagnostic rounds attributed 31.9–32.7% of measured kernel time to the expert layers, 20.8–21.1% to Hyper-Connections and 16.0–16.4% to Gated DeltaNet projection. These shares exclude graph replay. The 180 independently tuned cuBLASLt entries on each card changed both greedy and sampled prose. Gains on the other three prompts were small. Both tuning tables remain experimental.

### Prefill

We compared the five-layer draft key/value cache against a reference that keeps full matrix dimensions and orders writes to its 2,048-token circular buffer. The probes covered the 2,048 and 8,192 boundaries, mixed prompt lengths, retained prefixes, forks and first drafts. The original full projection matched all 64 checkpoints in this run. A single successful run cannot establish that overlapping writes are safe.

| Variant | Draft rows on the 44,451-token prompt | Cache checkpoints matched | Decision |
|---|---:|---:|---|
| Original | 44,451 | 64/64 | Control |
| Keep individual surviving rows | 2,083 | 20/64 | Reject. A fixed-seed answer at 16,384 tokens also changed. |
| Skip only fully obsolete batches and order writes | 4,515 | 64/64 | Keep isolated. All 26 completion token sequences matched the ordered reference. |

For the whole-batch candidate, median cold time to first token was 3,323 ms versus 3,374 and 3,365 ms in the surrounding controls. Each run had five true misses. Six follow-ups per run reused 44,416 tokens and took about 24 ms. We excluded the first duplicate prompt when the server reported a cache hit. The 128,035 and 248,901 token spot checks improved from 9.96 to 9.81 s and 19.96 to 19.69 s. Both labels were retrieved cold and warm at every depth. The gain was below the 5% target.

## Qwen4 on the NemoChonk card

**Use greedy decoding as the baseline for text V7.** On December 23 we tested the corrected release on GPU 1, the 122-SM A100 normally serving NemoChonk. Greedy passed 11 more cases than sampling. Nine of those 11 points came from multi-step and recovery tasks. Sampling finished the suite 26% sooner and avoided all four token-limit failures. Each case ran once per mode, so the observed difference may vary on another run.

| Text V7, strict passes | Previous greedy | GPU 1 greedy | GPU 1 sampled |
|---|---:|---:|---:|
| Single turn | 311/340 | 311/340 | 309/340 |
| Multi-step | 22/40 | 21/40 | 14/40 |
| Recovery | 10/20 | 8/20 | 6/20 |
| **All cases** | **343/400** | **340/400** | **329/400** |
| Cases that hit the token limit | 0 | 4 | 0 |
| Generated tokens | 459,665 | 487,803 | 288,677 |
| Elapsed time for the full suite | Separate sessions | 11m 52s | 8m 47s |

The two new runs passed 306 cases in common. Greedy alone passed 34, sampling alone passed 23, and both missed 37. Greedy passed all 40 coding and 30 debugging tasks. It falsely approved one defective function in review. The sampled run had no false approvals. Neither run had transport errors, tool calls or actions flagged unsafe by the grader.

**Time and completion.** Four greedy cases used 134,411 tokens in total, 27.6% of the run. Three multi-step cases and one recovery case exhausted 32,768 tokens on their last turn without returning a final answer. We counted all four as failures. Two ended on the first turn with no model name in the harness record. The server logs accounted for all 595 greedy and 534 sampled turns, including those two. Sampling used 40.8% fewer tokens across the suite. Median case time was 1.38 seconds greedy and 1.47 seconds sampled, so the shorter total does not imply lower latency on a typical case.

**Comparison limits.** The [text suite](benchmark-v7.md) had the same 400 cases in the same order. We regraded all three sets of replies with the current text grader. Excluding the three added vision modules from the protocol fingerprint reproduced the original digest. The earlier 175 W run used a different build and schedule. The new greedy run gained 23 cases and lost 26. The vocabulary fix affects sampling, so the three-point difference between greedy runs cannot establish its effect on quality. There was no full V7 run of the broken sampler.

FreeHand 0.1.5 used high effort, thinking on, no tools and 32,768 tokens per turn. Each new run used three workers and the same seven-step NVFP4 DFlash2-QSA server with a 262,144-token context. Greedy used temperature zero. The server confirmed temperature 1, top-p 0.95, top-k 20 and no presence penalty for every sampled turn. A private copy of the harness recorded the requested temperature in the sampled run metadata. The original harness always writes zero there. The [measurements](../baselines/qwen4-35b-a100-gpu1-v7-2026-12-23.json) include the build digests and scores for all ten workflows.

### GPU 1 speed and short answers

We ran the original binary before and after the corrected release. Each speed test used the four prompts above, one request at a time, 128 tokens and reasoning off. For each prompt we timed 16 sampled seeds and the last eight of ten greedy repeats. Each column below shows the geometric mean of the four prompt medians. The percentage compares the corrected build with the average of the two original runs.

| Mode | Original before, tok/s | Corrected, tok/s | Original after, tok/s | Change |
|---|---:|---:|---:|---:|
| Sampled | 235.7 | 347.9 | 244.9 | +44.8% |
| Greedy | 378.5 | 380.0 | 379.5 | +0.3% |

Both original runs gave the same outputs. The corrected release changed all 64 sampled responses and preserved all 40 greedy ones. The sampled speedup includes the effect of generating different text. The corrected release matched the earlier target-only fix on all 64 sampled outputs on GPU 1. Only two matched the same release on GPU 0.

On the separate 24 short-answer prompts the original sampler scored zero exact answers and never stopped before the cap. The corrected sampler gave 18 exact answers and stopped normally 21 times. All six misses were Python expression prompts. Greedy gave 18 exact answers and 22 normal stops on all three runs.

**Restoration.** A first launch stopped before testing because Qwen4 lists its model under `/v1/models` and omits that field from `/health`. The guard restored NemoChonk before we corrected the check. After the full run the original service was back by 10:32:48 PM Pacific. Its command, executable, launch files and arithmetic response matched the saved state. Muse kept its original process throughout. GPU 1 reached 81°C core and 85°C HBM. Three-second telemetry showed no thermal slowdown or ECC errors, and the kernel journal contained no Xid events during the window.

## Muse Glimmer 1.5 30B

We used the 262,144-token profile on GPU 0 with vision loaded, CUDA graphs and 15 draft positions. Diagnostic runs recorded token IDs and decision margins separately from timing. The timing runs used six repetitions per prompt, one request at a time.

### Cache history and draft ranking

With the same 175-token Rust prompt, we reproduced three different greedy continuations. Reusing 174 tokens immediately after the cold query changed token 191, counting from zero. Running a math query first left 149 tokens in common. That changed token 202, where the two leading cold logits had tied at 112. The warm margin was 0.5. Repeating the math predecessor reproduced the same continuation. A single BF16 prefill of the remaining 26 tokens changed the result again.

The selected token agreed with the measured top logit in every inspected code position. Turning off speculative decoding did not eliminate all history dependence. A separate fork with 423 shared tokens matched the cold continuation on both routes. The results show sensitivity to numerical ties. They do not establish that the cache is corrupt or that every reused value is correct.

We replayed the selector on the completed target sequences, keeping the original starting point of each round. The desired token was missing from the top 16 on 99 of 436 first misses. It ranked second on 128. Changing the transition score did not improve both prompt sets.

| Transition weight | Change in matched draft tokens on first four prompts | Change on four held-out prompts |
|---:|---:|---:|
| 0 | −16 | −97 |
| 0.75 | +2 | −3 |
| 1, current | 0 | 0 |
| 1.25 | +5 | −14 |

Each set delivered 1,020 tokens after prefill. Different choices would change future starting points, so the replay does not predict tokens per second. Keep the current weights.

### Short prefill

We alternated 16-row Marlin chunks and a single BF16 call after the same predecessor. These are median engine prefill times over ten repetitions. They exclude image encoding and decode. We forced Marlin at 81 tokens for comparison. Production uses BF16 there.

| Uncached tokens | Marlin, ms | BF16, ms |
|---:|---:|---:|
| 16 | 14.55 | 38.15 |
| 32 | 28.69 | 40.11 |
| 48 | 42.62 | 39.30 |
| 64 | 56.78 | 39.59 |
| 80 | 71.08 | 45.04 |
| 81 | 83.53 | 44.99 |

The 48-token continuations agreed on the padded test. With a shared room ledger, four different tasks produced the same 128-token opening. We excluded that test from the answer-quality decision.

We then shortened the shared prefix and used eight distinct requests with 48–58 uncached tokens. Each request ran twice at each cutoff in reverse order, with a fixed predecessor and up to 384 generated tokens. **Six of eight prompts changed tokens** when switching from an 80-token cutoff to 32. Five diverged at the same position on both repetitions, including JSON at token 213. The second math prompt varied even within the control. Keep the 80-token cutoff.

**Vision.** Disabling prefix reuse still allows a cached image embedding. We used a 224×224 solid-color fixture with different PNG metadata for each cold request, then repeated the exact bytes. At the current cutoff, median image encoding took 10.54 ms cold and 0.06 ms with just the embedding cached. Reusing 225 prefix tokens skipped encoding and left a 34-token tail. Its prefill took 41.36 ms at cutoff 80 and 39.19 ms at cutoff 32. All 18 paired response hashes agreed across the three conditions.

### Full attention at long context

We doubled the number of queries per block from four to eight for the 16-row full-attention kernel. The 39 sliding-window layers and the merge reduction stayed unchanged. The new kernel used 198 registers per thread, 32 KiB of shared memory per block and no spills. With 31 splits, the merged BF16 output matched at all 11 positions. Each alternative split count we tried changed at least one element.

| Prompt tokens | Four queries, µs | Eight queries, µs | Original decode tok/s | Trial decode tok/s | Decode change |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 24.34 | 23.91 | 555.22 | 554.90 | −0.06% |
| 32,768 | 83.78 | 77.46 | 360.97 | 362.40 | +0.40% |
| 65,536 | 147.71 | 134.66 | 343.42 | 346.38 | +0.86% |
| 131,072 | 276.74 | 250.03 | 373.05 | 381.82 | +2.35% |
| 256,000 | 527.27 | 474.37 | 257.64 | 269.80 | +4.72% |

The microbenchmark timed attention and merge with CUDA events, bracketing each candidate with the original kernel in 16 pairs per length. The decode columns include the rest of the model. They use six warm requests with one uncached prompt token and 160 output tokens. Compare within a row because the number of accepted drafts varies by prompt. All 35 cold and warm pairs matched on response digest, length and finish reason. The largest decode improvement fell short of 5%.

Hardware counters explain why the change helped most at long context. With Nsight Compute flushing the caches, the two launches read 33.76 and 33.73 MB from HBM at 32,768 tokens. At 256,000 tokens the larger tile reduced HBM reads from 418.36 to 262.32 MB and L2 read requests from 43.46 to 22.60 million sectors. These are single-kernel observations. With no cache flush, the second 2,048-token launch could reuse already cached data. We recorded both counter runs separately and excluded profiling from the latency measurements.

**Retrieval.** The speed prompt asked for two labels followed by Rust advice. The server interpreted the unsupported reasoning level `none` as `high`. Neither variant returned both labels in the answer field within 160 tokens. A separate test requested just the two codes with low reasoning and a 768-token budget. Both variants passed at 2,048 tokens and reached the output limit without both codes at 32,768, 131,072 and 256,000 tokens. This test used repeated single words as filler. The original and trial messages matched at each depth.

The project's telemetry-archive template gave a different result. Both variants returned both codes and identical token IDs at 2,022, 14,203, 31,870, 129,253 and 253,434 tokens with a 384-token budget and low reasoning. This supports consistency across the kernel change. Retrieval success depended on the input.

## NemoChonk Nano 95B

The 122-SM A100 ran the original 1,048,576-token configuration. We measured single requests at short context. For sampled BF16 rows we tested filtering at the model's existing minimum-probability threshold on the GPU. Up to 1,024 surviving token IDs and original logits cost 8,200 bytes per row, down from 524,288. The CPU restores token order before summing probabilities and applying top-p. Overflow, a nonfinite logit or an empty result sends the entire batch through the original path before any random draw.

With `min_p=0.005`, eight 80-token checks produced 640 sampled rows. The median survivor count was 1, the 95th percentile was 9 and the largest was 34. With looser cutoffs even all 262,144 tokens could survive. A fixed top-64 limit would alter the distribution. The GPU check compared 2,250 rows against the full CPU calculation, including rows after a rejected draft. The stress cases triggered 516 full fallbacks in 1,354 batches. All 26 seeded responses agreed. Twelve synthetic device rows also passed, covering 1,023, 1,024 and 1,025 survivors, equal scores, nonfinite inputs, subnormals and buffer guards.

### Decode throughput

Each column uses eight seeds per case and 128 output tokens. Rates come from the server's decode timer. The change compares the candidate to the mean of the two surrounding controls. All 40 responses matched both controls by message digest, token count, stop reason, prefix reuse and MTP counts.

| Workload and draft steps | Before, tok/s | GPU filter, tok/s | After, tok/s | Change |
|---|---:|---:|---:|---:|
| Code, 1 | 255.27 | 265.55 | 253.61 | +4.37% |
| JSON, 2 | 284.17 | 297.37 | 282.96 | +4.87% |
| Math, 0 | 207.81 | 214.25 | 207.40 | +3.20% |
| Prose, 1 | 237.98 | 247.21 | 236.85 | +4.13% |
| **Sampled geometric mean** | **244.74** | **254.31** | **243.67** | **+4.14%** |
| Greedy math, 2 | 330.27 | 328.80 | 327.90 | −0.09% |

### Fallback costs

We repeated the trial with 96-token requests, six seeds and two surrounding controls. Each request used zero to three draft steps. We also tested a variant that combines appends from each warp into one atomic operation. All 42 responses and draft counts matched across all four runs. An additional 14 verification requests checked 1,874 GPU rows against the CPU implementation. A separate 12-row device check passed on the warp variant.

At the usual cutoff, the four sampled workloads gained 4.38% with the original filter and 4.25% with warp aggregation. With `min_p=0`, 376 of 384 sampled code and prose rows exceeded capacity in the diagnostic run. The changes in throughput on those workloads ranged from −0.34% to +2.06%. Warp aggregation brought no consistent benefit. Keep the original serving configuration and retain the first candidate for further testing. Both filters fell short of the 5% aggregate goal.

## Verification and restoration

The final Qwen4 release build matched the benchmarked build on all 64 sampled cases and all 48 greedy and sampled quality checks by text digest, length and stop reason. The [measurement file](../baselines/a100-inference-validation-2026-12-23.json) records both binary digests. The speed runs used the first build. The final rebuild followed comment and formatting changes.

All 360 default Rust tests passed across all targets. The four ignored tests passed separately with the archived v17 and v18 kernel packs, real cuBLASLt library, Qwen4 execution package and CUDA vector addition on both GPUs. The Python suite passed 296 tests and skipped 38.

Two-second GPU telemetry showed no volatile ECC errors or thermal slowdowns. Peak core and HBM temperatures were 73°C and 79°C on GPU 0, and 57°C and 67°C on GPU 1. The kernel journal showed no Xid events. Both cards retained their 300 W power limits.

The trial processes released both GPUs. The original Muse and NemoChonk launchers restored the services by 9:58 PM Pacific. We checked process identity, model listing and health, then ran the same arithmetic request as before the pause. Both returned 391, stopped normally and reproduced the original response digest. No trial binary was deployed.
