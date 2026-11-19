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

## Exact scoring and contiguous pages in 80-row prefill

We recovered the stock scorer's FP32 result by changing the order in which the packed kernel adds its four head scores after ReLU. At position 8,240 in layer 23, all four head values matched on both cards for the 256 compressed-key blocks we inspected. The original packed kernel added heads `(0+2)+(1+3)`. Adding `(0+1)+(2+3)` reproduced all 65 differing scores in that row. We then checked nine native query/key captures from layers 23, 47 and 48 across three depths, plus two synthetic controls. The revised scorer matched every visible FP32 score, packed index and guard in eager execution and graph replay. [Paired CUDA measurements and capture hashes](../baselines/2026-11-19-full80-kernel-replays.json)

| Isolated latency reduction, GPU 0 / GPU 1 | 8k | 96k | 184k |
|---|---:|---:|---:|
| Four-query scoring | 57.14% / 58.97% | 74.70% / 74.68% | 72.53% / 72.58% |
| Four-query scoring plus stock selection | 21.22% / 21.32% | 42.16% / 42.41% | 44.45% / 45.20% |
| Direct attention with contiguous K/V pages | 34.69% / 34.99% | 34.24% / 34.71% | 36.36% / 36.47% |

Each percentage is the median across the captured layers of their matched latency reductions. At 96k, scoring plus selection took 769.2 → 441.9 µs on GPU 0 and 767.4 → 441.9 µs on GPU 1. A second exact scorer shared the key tile across four stock-shaped dot products. At both deep contexts, all seven of its samples took longer than every packed-scorer sample in the same cell. [Per-layer samples in launch order](../baselines/2026-11-19-full80-kernel-replays.json)

The attention trial used the selected token indices from 15 native cells and synthetic BF16 query, key, value and gate tensors. Contiguous pages let the kernel derive a physical address from the slot and logical token position. For each cell, 491,520 BF16 output words and the guards matched across each of three slot layouts. Forcing that address calculation on shuffled pages changed 490,561 words on each card. Each timed sample repeated 20 launches and checked the final buffer against the one-launch reference. Four pairs started with each arm. At 96k, giving the two launch orders equal weight yielded gains of 34.27% and 34.67%. [Paired measurements and layout hashes](../baselines/2026-11-19-full80-kernel-replays.json)

### GDN recurrence and attention warp counts

At the serving query scale `0x3db504f4`, preparing the FP32 inputs in a separate launch saved 9.85% and 9.83% on a synthetic full 80-row GDN update. Fusing that preparation with convolution and unpacking, then writing the final convolution state and running recurrence, saved 13.03% and 13.04% against the stock three-kernel chain. Both cards reproduced BF16 output, FP32 recurrent state and final convolution state on the fused trial. Both alternatives fell short of the 15% target. [Full-chain times by request layout](../baselines/2026-11-19-full80-kernel-replays.json)

Keeping stock page addressing and reducing the direct attention kernel from four warps to two changed three BF16 words on both cards. The parity check stopped timing. Eight warps matched the reference but took 14.9–17.2% longer at the two deep contexts. These trials support keeping the stock four-warp configuration. [Warp-count checks and timings](../baselines/2026-11-19-full80-kernel-replays.json)

### Cold serving with the two QSA kernels

With both kernels enabled, the last of three clients received first text in 59.14 seconds at 96k and 125.34 seconds at 185k. All five matched groups at each depth improved against both stock launches. At 185k all five groups also improved against each kernel alone. The paired median reductions were 4.36% against packed scoring and 4.40% against contiguous attention. Only 185k cleared the 3% incremental threshold against both single-kernel configurations. [Five-process serving receipt](../baselines/2026-11-19-full80-serving.json)

| Median seconds to last client’s first text / last completion | Stock before | Packed score | Both | Contiguous attention | Stock after |
|---|---:|---:|---:|---:|---:|
| 8k | 5.225 / 10.820 | 5.211 / 10.834 | 4.989 / 10.615 | 5.009 / 10.624 | 5.235 / 10.865 |
| 96k | 63.513 / 69.747 | 62.140 / 68.364 | 59.138 / 65.334 | 60.569 / 66.768 | 63.681 / 69.957 |
| 185k | 137.423 / 139.201 | 131.249 / 133.020 | 125.336 / 127.119 | 130.928 / 132.703 | 136.975 / 138.736 |

| Matched reduction in time to last client’s first text | 8k | 96k | 185k |
|---|---:|---:|---:|
| Both vs. stock before | 4.53% (5/5) | 6.91% (5/5) | 8.57% (5/5) |
| Both vs. stock after | 4.67% (5/5) | 7.13% (5/5) | 8.43% (5/5) |
| Both vs. packed score | 4.26% (5/5) | 4.77% (5/5) | 4.36% (5/5) |
| Both vs. contiguous attention | 0.41% (4/5) | 2.49% (5/5) | 4.40% (5/5) |

Each column represents one fresh process on the same pair of CMP 170HX cards. The two stock processes bracketed the three kernel configurations in the order shown. Each cell in the first table is the median of five groups. The second table uses the median of the five matched percentage changes. The clock starts at the earliest completion POST and ends when the indicated client streams text or completes. Three preparatory tokenization calls preceded each group. All cold branches reported zero cached tokens. [Group clocks and workload order](../baselines/2026-11-19-full80-serving.json)

Across 72 requests per process, all 28,296 generated token IDs, prompt and output text hashes, cache credits and finish reasons matched. The two fixed-seed groups matched as well. All 41 reported periodic speculative-decoding blocks agreed on acceptance, emission and call counts. Each enabled kernel was observed on rank 0, rank 1 and the drafter during the prime. At 8k and 96k the combined pack changed matched median cached-singleton decode rates by −0.08% to −0.22% against the two stock processes. [Per-request evidence and warm decode controls](../baselines/2026-11-19-full80-serving.json)

Each deep configuration needed at least 3% lower median last-client first-text latency and four faster groups against each stock process, with exact results and less than 3% loss in the controls. Scoring alone qualified at 185k. Contiguous attention and the combined pack qualified at 96k and 185k. At 96k the additional gain from scoring over contiguous attention alone was 2.49%. At 185k it was 4.40%. The workload repeated cases within one process per configuration. The stock-before and stock-after medians differed by less than 0.3% in the matched cases at all three depths. [Recompute the comparisons](../tools/check_cmp170_full80_results.py)

At 185k, the combined pack used 55.16 Wh across the two boards from the first to the last in-window energy sample of each group. The two stock processes used 60.18 and 60.32 Wh. These readings cover 626.59 seconds for the combined arm and 687.39 and 685.29 seconds for stock, with mean combined board power of 316.9, 315.2 and 316.9 W respectively. GPU 0 had a median SM clock of 1,140 MHz in the combined process and 1,155 MHz in both stock runs. Its software thermal limiter accumulated 243.7 seconds across the combined groups versus 107.4 and 49.0 seconds for stock. [Per-group board samples](../baselines/2026-11-19-full80-serving.json)

Recompute both tables and the qualification decisions from the checked-in timings with the Python standard library.

```bash
python3 tools/check_cmp170_full80_results.py baselines/2026-11-19-full80-serving.json
```

### Reproduce the five serving processes

Use a fresh native process for each pack in the order stock, score-only, both, attention-only, stock. Build the three overlays from the same parallel-selector pack with the original scorer. Use split 26 with rank 0 on GPU 0, rank 1 and the drafter on GPU 1, peer transfers, 80-row chunks, five slots, a maximum batch of three, two prefix-cache entries and MTP4. Set `--max-context 262144` and enable `--cuda-graph --batched-prefill --pp-overlap-prefill --pp-pipeline-mtp --model-card-sampling --draft-sampling`. The last two flags supply sampling defaults for the seeded groups and enable draft sampling. Omit the group prefix cache. Set `SM80_QSA_FULL80_DIAGNOSTIC=1` to record the first successful enqueue of each optional kernel on each executor. [Pack build instructions](kernels-qsa.md) · [Native serving configuration](qsa-parallel-runbook.md)

Prepare the recorded 994,437-byte corpus and export `DOC` as its absolute path. The fixed-cut runner below comes from the retained experiment branch. The prime, family and warm drivers use the checked public revision `08483cb891d7041bc8548abec427ee5cbd02276f`. Its two cut positions are divisible by 80 and 64. This experiment uses 80 throughout. Run from the repository root. [Corpus recipe](cmp170-native-2026-11-18.md) · [Fixed-cut workload at the recorded revision](https://github.com/SeriousRising/SM80InferrenceEngine/tree/aca7aedb1a6d44a2b8baf520fcf3ac7db7f6db3a/experiments/shared-prefill)

```bash
mkdir -p .local
replay=$(mktemp -d "$PWD/.local/full80-replay.XXXXXX")
git archive aca7aedb1a6d44a2b8baf520fcf3ac7db7f6db3a \
  experiments/shared-prefill tools | tar -x -C "$replay"
drivers=$(mktemp -d "$PWD/.local/full80-drivers.XXXXXX")
git archive 08483cb891d7041bc8548abec427ee5cbd02276f tools | tar -x -C "$drivers"
```

For each process, set `LOG` to its native stderr log and `OUT` to a fresh results directory. These commands use the loopback server on port 18431. They prime the process with eight output tokens before the timed cold groups. The final command sends an immediate repeat of each singleton request.

```bash
mkdir "$OUT"
url=http://127.0.0.1:18431
common=(--url "$url" --log "$LOG" --doc "$DOC" --execute)
python3 "$drivers/tools/bench_cmp170_replay.py" "${common[@]}" --workload cold \
  --tokens 8 --out "$OUT/prime.json" 96k:739:greedy
python3 "$replay/experiments/shared-prefill/width_study.py" --execute \
  --port 18431 --log "$LOG" --doc "$DOC" --out "$OUT/cold.ndjson"
python3 "$drivers/tools/bench_cmp170_groups.py" "${common[@]}" --family 211:215 \
  --rounds 1 --depths 185k --max-tokens 128 --out "$OUT/deep.ndjson"
python3 "$drivers/tools/bench_cmp170_groups.py" "${common[@]}" --family 207 \
  --rounds 1 --depths 8k 96k --sampling sample --seed 26 \
  --max-tokens 128 --out "$OUT/seeded.ndjson"
python3 "$drivers/tools/bench_cmp170_replay.py" "${common[@]}" --workload warm --warm \
  --tokens 512 --out "$OUT/decode.json" \
  8k:{0..4}:greedy 96k:{0..4}:greedy
```
