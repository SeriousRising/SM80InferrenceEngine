# Eight-request speculative decoding on VM131

**Keep v16’s existing group-wide, three-proposal MTP profile for this workload.** It pooled to 969.27 unseeded output tokens/s. Per-request MTP reached 955.11. Direct GPU transfer reduced the time DFlash2 spent saving features and updating its draft cache from 4.60 to 2.90 ms at full width. Its unseeded throughput was 595.05 tok/s against 603.63 for the pooled host controls. Pipelining the target while using direct transfer delivered 546.90 tok/s.

The workload is the eight coding prompts used for the published A100 Pro result. The concurrency is eight and the output limit is 800 tokens per request. The server samples with temperature 1, top-p 0.95, top-k 20, neutral penalties and thinking disabled. Throughput is the sum of the completion tokens reported by HTTP divided by the sum of batch wall times through the last response. [Original benchmark](https://github.com/misericorde98/a100pro-qwen38-flash-next-vllm/blob/d4bba8ae3cc43ac2345953d3c8da0a8f36ae5561/bench/conc8.py) · [Native benchmark client](../tools/bench_upstream_conc8.py)

The target is RadixArk’s NVFP4 Qwen3.8-Flash-Next on two 74-SM CMP 170HX cards at 175 W. Their PCIe links run at Gen2 x16 and x4. Each benchmark launch uses the dedicated 16-slot, 16,384-token profile, a prefill chunk of 2,048 and the same split after target block 25. The launch reserves zero slots for cached prefixes. Each timed launch runs the two known-answer probes, a warmup, a greedy check and 192-token-capped sampled requests before the 800-token timings. Different sampled outputs can change how long a batch spends decoding with fewer than eight active requests. Seeded, unseeded and fixed-order greedy runs are reported separately. [Starting profiles and earlier measurements](upstream-sm80-transfer.md)

## Proposal vocabulary

Both DFlash2 archives use compact grouped-query attention, the fused temporal convolution, seven greedy proposals and exact-width eager draft inference. All 83 non-head state tensors match. Every shortlisted projection row was checked against the corresponding row of the full target head. The lists share 65,274 IDs. Native DFlash2 excludes the tile-padding rows before proposal selection.

| Seven-proposal DFlash2 profile | Projection rows including padding | Unseeded output tok/s, 10 batches | Seeded output tok/s, 4 batches | Mean eight-request draft, ms | Mean target accepts per request at full width |
|---|---:|---:|---:|---:|---:|
| TensorFold 79,591 IDs, first boot | 79,616 | 605.03 | 611.87 | 11.48 | 3.94 |
| Native 65,545 IDs | 65,664 | 610.65 | 571.90 | 10.82 | 3.77 |
| TensorFold 79,591 IDs, repeat boot | 79,616 | 602.13 | 618.92 | 11.20 | 3.85 |

Against the pooled controls, the smaller head gained 1.17% unseeded and lost 7.05% seeded. It saved projection time and reduced proposal acceptance. Each boot repeated all eight fixed-order greedy sequences. Six of eight sequences matched across vocabularies. All 576 scheduled HTTP responses in this comparison matched native output ID sequences.

A later confirmation of the smaller head delivered 590.43 unseeded and 620.50 seeded. The surrounding 79,591-ID control boots pooled to 591.63 and 606.86 respectively. Across the two windows, neither vocabulary consistently improved delivered throughput.

## Per-request MTP draft depths

MTP's `--mtp-lane-threshold 0.4` lets a sampled request stop drafting when the product of its drawn proposal probabilities drops below 0.4. The request keeps the proposal that crossed the threshold. The remaining requests continue with a smaller draft batch. Both target ranks verify the resulting unequal lengths in packed rows and commit or undo each request independently. Uniform target shapes retain their existing graph eligibility. Mixed target shapes use eager execution. The incumbent `--adaptive-mtp` uses a group-wide stopping rule.

| Three- and four-proposal MTP | Unseeded output tok/s | Seeded output tok/s | Mean proposals verified per request | Mean accepted per request | Draft, ms |
|---|---:|---:|---:|---:|---:|
| Incumbent group rule, three proposals, first boot | 981.41 | 985.70 | 3.00 | 2.46 | 1.83 |
| Per-request rule, three proposals | 955.11 | 965.07 | 2.83 | 2.42 | 2.06 |
| Per-request rule, four proposals | 929.54 | 953.03 | 3.61 | 2.90 | 2.68 |
| Group rule, four proposals | 957.25 | 969.00 | 3.99 | 3.00 | 2.40 |
| Incumbent group rule, three proposals, repeat boot | 957.67 | 952.94 | 3.00 | 2.45 | 1.84 |

Each boot ran eight unseeded and three seeded batches at the 800-token cap. The time and acceptance columns use the server’s periodic samples that contained four requests per verify call. The default group confidence threshold was 0.35. The per-request threshold was 0.40. Across the two incumbent boots, throughput pooled to **969.27 tok/s unseeded and 968.90 seeded**. Per-request K3 reduced the rows sent to verification, but its smaller draft calls added about 0.23 ms against the first control. Of 5,127 target calls between timed counter readings, 1,970 verified different depths in the same call. All eight fixed-order greedy ID lists matched the incumbent.

A separate run held the threshold at 0.40 and compared three modes in the same executable. The group rule delivered 957.85 unseeded tok/s, true per-request early stopping delivered 955.19, and computing the full cached draft graph before trimming each request delivered 937.71. Their seeded rates were 955.41, 989.45 and 984.24. The cached variant recorded 4,870 graph replays across 4,896 completed whole-chain calls between timed readings. It computed 54,768 proposals and retained 50,698. This private diagnostic ran on binary `177005a7`. A subsequent error-path fix protects the QSA ring when proposal reconstruction fails. Its successful CPU traces matched the measured build byte for byte. The corrected binary has no separate GPU throughput measurement.

## DFlash2 target scheduling

DFlash2's `--pp-pipeline-dflash2` divides a full batch into two groups of four. Once rank 0 finishes the first group, rank 1 can verify that group while rank 0 verifies the second. Rank 0 saves features from blocks 5, 15 and 25. Rank 1 saves blocks 35 and 45. Each copy finishes before the next target call can overwrite the corresponding scratch. The draft model sees each request’s committed prefix. Both groups share one follow-up draft call when all eight requests continue.

The additional `--dflash2-device-taps` switch retains BF16 target features on the GPUs. The bridge waits on each producing stream, gathers committed rows into the draft device’s primary CUDA context, and fences the cache update before returning the snapshots. Device-mode prefill also skips an unused 20,480-byte rank-1 download per prompt token. The token selection and its small readback still run. [Target pipeline](../runtime/src/executor/generate/dflash2_pipeline.rs) · [Device handoff](../runtime/dflash2/device_taps.h)

| Target verification with host feature transfer | Unseeded output tok/s | Seeded output tok/s | Target, ms | Save target features, ms | Append to draft cache, ms | Next draft, ms |
|---|---:|---:|---:|---:|---:|---:|
| One group of eight, first boot | 576.93 | 586.36 | 40.16 | 1.09 | 3.48 | 11.62 |
| Two groups of four, run serially | 454.48 | 453.19 | 54.28 | 1.44 | 5.55 | 10.97 |
| Two groups of four, pipelined | 547.32 | 583.20 | 42.92 | 1.42 | 5.61 | 11.72 |
| One group of eight, repeat boot | 607.69 | 628.27 | 40.63 | 1.13 | 3.42 | 11.29 |

The pipeline gained **20.43% unseeded** against the same serial groups, taking 11.36 ms off target verification at full width. The unsplit control pooled to **591.63 tok/s** and remained 44.31 tok/s ahead of the pipeline. Splitting made two target passes and two draft-cache appends. Overlap recovered most of the extra target time. Saving and appending features still took about 2.47 ms longer per full round, of which about 2.16 ms came from the appends. Timing columns use eight active requests. The next-draft column additionally requires eight continuing requests. Throughput includes the entire batch through its last completion.

| Release bridge, 79,591-ID head | Unseeded output tok/s | Seeded output tok/s | Target, ms | Save and append features, ms | Next draft, ms | Accepted of seven at full width |
|---|---:|---:|---:|---:|---:|---:|
| Eight together, host transfer, first boot | 589.06 | 600.60 | 40.31 | 4.67 | 11.87 | 3.76 |
| Eight together, direct GPU transfer | 595.05 | 646.24 | 40.87 | 2.90 | 11.63 | 3.87 |
| Two pipelined groups of four, direct GPU transfer | 546.90 | 587.58 | 42.91 | 5.16 | 11.61 | 3.86 |
| Eight together, host transfer, repeat boot | 618.45 | 622.17 | 41.12 | 4.54 | 11.28 | 4.02 |

All four runs used the same server, bridge and draft archive. Their host controls pooled to **603.63 unseeded and 611.71 seeded tok/s**. Direct transfer reduced full-width feature handling by 1.69 ms against the round-weighted controls. Eight-request throughput moved **−1.42% unseeded and +5.64% seeded**. The unseeded result fell between the two host boots. Adding the target split to the direct path reduced throughput by another 8.09% unseeded and 9.08% seeded. Within the timed profiles, the unsplit direct and host paths matched on both repetitions of the eight fixed-order greedy outputs.

The original A100 Pro vLLM report gives 1,121–1,129 unseeded tok/s. Our 969.27 tok/s MTP control is about 86% of the midpoint, a gap of 156 tok/s. These experiments held the CMP hardware and its PCIe links fixed. Differences in target quantization, parallelism and hardware all remain in the cross-machine comparison. [Published reference and configuration](https://github.com/misericorde98/a100pro-qwen38-flash-next-vllm/blob/d4bba8ae3cc43ac2345953d3c8da0a8f36ae5561/README.md#numbers)

## Correctness

The CPU mixed-depth tests exercised individual RNG and proposal probabilities, unequal commit positions, recurrent-state rollback, PLE history, forced tokens, EOS, cancellation and slot reuse. Native SM80 correctness checks use a synchronous 4+4 reference so the pipelined computation sees the same target shapes. The host-transfer pipeline matched all 1,584 generated IDs in 33 ordered greedy responses, 404 whole-matrix BF16 tap hashes and 371 per-request acceptance and draft records. Both servers recorded a real streaming cancellation after four generated tokens. The seven surviving responses matched between servers, as did all eight fixed-order responses after the cancelled slot was reused. With ordinary concurrent admission, two incumbent MTP boots matched zero of 24 full generated sequences for identical prompt-and-seed pairs at the 800-token cap. The seeded rates measure delivered work under that admission policy.

The first device build passed a synthetic GPU transfer test and failed the first real-model request during CUDA context restoration. The corrected bridge explicitly selects the model device and restores the caller’s CUDA state.

On the bridge built at `2824f14e`, an early GPU check compared the first invocation of the device path with the second invocation of the host path. Five of seven proposals differed, so the operator skipped the three dependent device runs, 058, 063 and 064. We repeated the checkpoint test in four fresh processes, varying the order of host and device appends, then repeated all four orders with fingerprinting enabled. Host and device produced the same seven proposals at every matched invocation position. Both paths gave the same first-call result and the same different result on calls two through four. Fingerprints of the 716,800-byte input, both projected K/V tensors and both packed K/V tensors matched across every call. This traced the observed difference to inference after cache packing. Its precise operator remains unidentified.

The release bridge from `9497aac0` passed both synthetic transfer checks and the same-invocation test on VM131. Six fresh processes exercised four calls each, including all-host and all-device orders. All seven proposal IDs matched the all-host reference at each invocation position. Eight additional fresh processes started with different caller CUDA states, including private driver contexts, a nondefault stream and deferred device selection. Each preserved its caller and reproduced the independent host reference for both the first and second invocation. [Two-GPU checkpoint test](../tests/test_dflash2_device_taps.py)

Through the normal HTTP service, the release pipeline with direct GPU transfer matched all 33 ordered greedy responses and 1,584 generated IDs of the synchronous 4+4 host reference. The 371 per-request draft and acceptance records matched as well. All 24 fixed-admission sampled responses matched token for token (2,284 IDs). One stream disconnected after four tokens, the seven surviving requests completed with identical outputs, and all eight subsequent requests reproduced their earlier greedy output after slot reuse.

The combined device-transfer pipeline returned the correct planted answer on all ten long-context checks. The solo requests contained 8,103 and 15,929 input tokens. A further batch contained eight simultaneous requests of 15,929 input tokens each. All responses completed in eight output tokens in the 16,384-token benchmark profile.

CUPTI returned error 42 when asked to trace the two CMP GPUs. The separate hardware check instrumented the actual routed-expert matrix-multiplication kernels on both GPUs. At kernel entry and exit, one thread on each GPU published its launch ID and read its peer’s ID. The two-way observations placed the marked section of one kernel inside the marked section of a kernel on the other GPU four, four and three times in the three pipelined target pairs. Each of the three deliberately serialized pairs recorded zero. Every pair included 52 rank-0 and 44 rank-1 GEMMs, at the expected shapes and in distinct target contexts. These observations establish overlapping kernel lifetimes. Measuring their overlap duration or instruction-level utilization would require timestamps or utilization counters. The throughput runs used the regular kernels. [NVIDIA CUPTI result codes](https://docs.nvidia.com/cupti/api/group__CUPTI__RESULT__API.html) · [Hardware checks and evidence digests](../baselines/2026-11-30-qwen38-spec-scheduling.json)

## Reproducing the comparison

Use the `mtp` and `dflash2` argument lists under `native_launch_templates` in the previous benchmark record. The measurements for this study list each launch's added, removed and replaced flags, exact binary and archive digests, and per-batch token counts and wall times. For per-request MTP, replace `--adaptive-mtp` and its minimum-batch argument with `--mtp-lane-threshold 0.4`. The benchmark retains draft sampling and the two-rank MTP pipeline. [Starting launch arguments](../baselines/2026-11-29-qwen38-upstream-transfer.json) · [Scheduling measurements](../baselines/2026-11-30-qwen38-spec-scheduling.json)

Build the DFlash2 library with the serving version of PyTorch. The measured CUDA build used 2.13.0+cu130. Export each vocabulary to its own directory, with the matching bridge beside the archive. The benchmark used exact context widths for the draft model. Both additional serving switches default to off.

```bash
python3 tools/build_qwen_dflash2_bridge.py --fused-gconv --draft-graphs --device-taps \
    --output "$MODEL_DIR/libsm80_dflash2.so"
python3 tools/export_qwen_dflash2.py --drafter "$DRAFTER_DIR" --target "$TARGET_DIR" \
    --grouped-attention --fused-gconv --draft-vocab "$VOCAB_JSON" \
    --output "$MODEL_DIR/qwen-dflash2.pt"
python3 tools/bench_upstream_conc8.py --upstream-script "$UPSTREAM_CONC8" \
    --url "$BENCH_URL" --native-health --replay-greedy --ordered-greedy \
    --repeats 3 --unseeded-repeats 8 --output "$RESULT" --execute
```

The device bridge keeps snapshots and cache tensors alive until CUDA confirms their last use. The release build synchronizes the draft GPU's primary context around projection and cache writes. A permanently unresponsive driver can therefore hold the request and that model's queue until the worker process is restarted. The native fault tests exercise temporary and permanent failures separately. [Bridge implementation](../runtime/dflash2/bridge.cpp) · [Fault regression](../tests/test_dflash2_native_faults.py)

## Verification and service restoration

Across 21 timed launches, all 3,456 scheduled benchmark responses reconciled to the server's generated token IDs. On test commit `e5021cca`, all-target Rust tests passed 1,199 with 22 ignored. Python discovery passed 480 tests with 86 skipped. The matched CUDA libtorch build also passed the native fault regression. Hardware execution used server SHA-256 `129962d7` for the release DFlash2 comparison and bridge SHA-256 `e72efb71`. The machine-readable results include the complete digests and per-profile token counts. [Measured results](../baselines/2026-11-30-qwen38-spec-scheduling.json)

The operator restored the original live v16 MTP server after all five exclusive windows. At 08:49 UTC on November 30, a separate check verified the production binary and arguments, idle health, the same sole serving process on both GPUs, five slots, maximum batch three and a 262,144-token context. The multiplication probe returned 391 in four tokens. The counting probe returned 1 through 12 in 38 tokens.

Gemini 4 Neon on high independently reconciled the 21 timed profiles, checked the two-GPU correctness evidence and verified final service restoration. The final review passed. Its one bookkeeping correction aligned the skipped 058 job's name with the recorded launch plan.
