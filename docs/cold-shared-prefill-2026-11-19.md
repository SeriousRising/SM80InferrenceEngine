# Cold shared prefill on the CMP 170HX pair

We kept pipeline split 26 and the original QSA prefill selector for a fresh shared document on VM131. These trials measure the first visit to a document. A later visit can restore its saved prefix with the group cache. [Shared-cache measurements](shared-prefill-2026-11-19.md)

## Moving one layer between the cards

Three clients sent different questions about the same fresh document. One request computed their shared prefix in 80-token chunks. At the fork, each client resumed from that state and received 512 output tokens. All three runs used the same executable, kernel pack, MTP4 and peer copies. A fresh 96k prompt primed each process. Two split-26 processes bracketed split 25 in time. Each process served five cold groups at 8k and five at 96k. The clock started at the earliest completion POST and included admission and encoding. [Process settings, per-group times and telemetry](../baselines/2026-11-19-cold-shared-prefill.json)

| Cold context | Median time to first text, split 26 before / split 25 / split 26 after | Split 25, paired change in the last client's first text vs. before / after |
|---|---:|---:|
| 8k | 5.230 / 5.196 / 5.237 s | −0.65% / −0.77% |
| 96k | 63.223 / 63.582 / 64.141 s | +0.57% / −0.87% |

The split missed the 3% first-text target. All 15,360 generated group IDs and all 15,360 singleton control IDs per process matched. The controls also matched on prompt and text digests, finish reasons and cached-token counts.

Separate profiled processes measured when each rank finished its part of the same overlapping pair of chunks. Rank 0 worked one chunk ahead. Rank 1's return included the drafter on GPU 1. Across 2,394 middle chunks in two 96k groups, rank 0 finished later 2,133 times at split 26. Moving layer 25 to GPU 1 made rank 1 finish later 2,300 times. The median rank-1-minus-rank-0 return changed from −1.69 to +2.23 ms. The summed time to the later return was 122.798 and 122.911 s. The trace uses a common host clock and adds no device fence.

Each return time is measured from the same host timestamp. If both ranks could return at the mean of those two times, the interval would shrink by half their absolute difference. That gives 1.80% of the split-26 middle-chunk interval time at 96k. This estimate covers those two profiled requests and assumes the work can move between GPUs at equal cost.

## GPU time within a cold shared prompt

On one cold 185k group, CUDA events timed two adjacent 80-token chunks near each of four positions. The table gives the median milliseconds per chunk on rank 0. MoE time includes expert projections and the other kernels in the timed MoE section. The three QSA columns show the sparse attention kernel, compressed-key scoring, and selection individually. The columns cover part of the GPU step. Across both target ranks and the drafter, recorded launch intervals covered 94.9–97.6% of their enclosing stage intervals. [Per-stage events, host timings and request digests](../baselines/2026-11-19-cold-shared-prefill.json)

| Prompt position | Rank 0 GPU step | MoE kernels | GDN recurrence | Sparse attention | QSA scoring | QSA selection |
|---|---:|---:|---:|---:|---:|---:|
| 8k | 46.61 | 15.61 | 10.55 | 6.99 | 0.30 | 0.60 |
| 64k | 50.29 | 15.11 | 10.65 | 7.46 | 2.01 | 2.20 |
| 96k | 53.17 | 16.92 | 10.72 | 7.64 | 3.00 | 2.18 |
| 180k | 56.88 | 16.18 | 10.87 | 7.98 | 5.67 | 3.34 |

At 180k, the second target rank took 49.43 ms on its GPU and the drafter took another 4.48 ms on that card. Rank 0 processed the next chunk concurrently. The profiled group forked at 184,640 tokens, reported zero prior cache hits, and matched all 384 output IDs from the uninstrumented reference. Event recording can affect the overlap, so the group latency comparisons use separate uninstrumented runs. [Profiler source](https://github.com/SeriousRising/SM80InferrenceEngine/tree/07f986c8c96568a0d0852effbbae74093ab4880a)

## Keeping 80 tokens per prefill chunk

The same release executable processed each cold group with 80-token chunks and again with 64-token chunks. Both received identical request bytes. Their common-prefix cuts were fixed at 8,320 and 96,000 tokens, with a matching lookahead token for the drafter. All 30 clients in each arm reported zero cached tokens and completed 512 tokens.

| Cold context | Median earliest first text, 80 / 64 rows | Median paired change in the last client's first text | Fully matching replies |
|---|---:|---:|---:|
| 8k | 5.215 / 5.191 s | −0.41% | 0 of 15 |
| 96k | 63.578 / 62.831 s | −1.18% | 0 of 15 |

All 30 replies agreed on the first token. Their first differing token appeared between the second and 294th generated token. Only 1,838 of 15,360 token positions matched across the full replies. Changing the chunk width missed both the 3% latency target and the exact-output requirement. We kept 80 rows. The timing measures two fresh processes with a 96k warmup and five cold groups per depth. The experiment did not isolate which operation first changed the numerical state. [Paired timing, hardware samples and token differences](../baselines/2026-11-19-cold-shared-prefill.json)

## Choosing the QSA selector for 80 prefill rows

The parallel selector speeds up cached single-client decode, where it typically receives one or five rows. A full shared-prefill chunk supplies 80 rows. We captured the actual FP32 score rows and packed selections from two layers on each target rank and one on the drafter. Across three depths this gave 15 cells and 1,200 rows. Both algorithms matched all 2,052 packed integers per row on both cards. The isolated runs used the serving pitch of 65,536 scores, seven alternating pairs of 20 complete selector calls, and preallocated scratch. [Capture and reproduction commands](https://github.com/SeriousRising/SM80InferrenceEngine/blob/aca7aed/experiments/shared-prefill/README.md)

| Native context | GPU 0 stock / parallel | GPU 1 stock / parallel | Matched parallel time increase on the two cards |
|---|---:|---:|---:|
| 8k | 102.8 / 103.9 µs | 102.8 / 103.9 µs | 0.95–1.15% |
| 96k | 246.0 / 357.1 µs | 245.1 / 356.2 µs | 45.33–45.47% |
| 184k | 352.8 / 668.1 µs | 352.1 / 666.2 µs | 89.22–89.49% |

These timings cover selection from existing scores. The stock single-program-per-row selector was faster at every measured depth on both cards. The native dispatch already uses it for prefill. [Per-layer samples and capture hashes](../baselines/2026-11-19-cold-shared-prefill.json)

## Packing four queries into the index scorer

The stock scorer uses four BF16 index heads per query. We tried filling a 16-column matrix-multiply tile with four adjacent queries from the same request, which lets them share compressed-key loads. We captured query and key inputs at three positions from the last QSA layer on each target rank and from the drafter. Both cards passed a shuffled-page synthetic fixture. On the first native case, layer 23 near position 8,240, the candidate differed from the captured reference in 41,702 score-buffer entries on each card. The first score was 159.8836669921875 and the reference was 159.88368225097656. The stock scorer reproduced the capture. The exactness check stopped both trials before timing. [Capture source](https://github.com/SeriousRising/SM80InferrenceEngine/tree/8368324e9f62ee2a56f277a26c041462f03ebb41) · [Scorer and replay](https://github.com/SeriousRising/SM80InferrenceEngine/tree/92380be1353445282ea38087997a2fbc16d623db)

## Changing the GDN recurrence value tile

With 80 tokens from one request, reducing the stock value tile from 32 to 16 lowered the isolated update time by 0.77% on GPU 0 and 0.80% on GPU 1. The 8-wide tile took 11.13–11.35% longer and the 64-wide tile took 26.64–26.77% longer. The promotion threshold was a 12% reduction on each card. We kept the 32-wide implementation.

The test used the deployed reference cubin and synthetic inputs at the model's dimensions. Its FP32 query scale was one ULP below the serving value (`0x3db504f3` versus `0x3db504f4`). Each arm matched the reference's BF16 output and FP32 state on all four tested request layouts, including writes to the same slot indices in a separate destination buffer. Each timing used seven alternating pairs of 20 updates. [Benchmark source](https://github.com/SeriousRising/SM80InferrenceEngine/blob/92f4cc6534fc162eb3dee47d41a38850b6a361df/tools/bench_gdn_prefill_tiles.py) · [Samples, cubin hashes and scaling constants](../baselines/2026-11-19-cold-shared-prefill.json)
