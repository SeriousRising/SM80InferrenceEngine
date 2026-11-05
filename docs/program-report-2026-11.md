# SM80 program report, 2026-11-01 to 2026-11-08

Cody asked for the planned milestones to continue until Sunday 2026-11-08 20:00Z. The two milestones were milestone 4 (Bend policy bridge and lifecycle laws) and milestone 6 (native Rust execution).

On 2026-11-05 Cody chose to spend the remaining days on consolidation. This report records where the native engine ended up, how it got there, which ideas were measured and dropped, and what is still open. Per-unit detail lives in `NEXT.md`, `STATUS.md` and `.audit/hillclimb.tsv`. How to run the result is in [serving-best.md](serving-best.md).

## Result

Final re-measure, main `a81c176` built fresh, two runs per cell. The setup was Qwen3.8-Flash-Next NVFP4 on 2x CMP 170HX (SM80, VM131), greedy without thinking, using `tools/bench_suite.py` cells against the matched vLLM baseline:

| Cell | Native (tok/s) | vLLM (tok/s) | Ratio |
| --- | ---: | ---: | ---: |
| decode_c1_256 (batched server) | 162.2 / 162.4 | 144.8 | 1.12x |
| decode_c1_256 (serial, `--max-batch 1`) | 159.9 / 160.2 | 144.8 | 1.10x |
| decode_c8 | 494.2 / 492.7 | 468.0 | 1.05x |
| decode_c16 | 630.7 / 629.4 | 713.1 | 0.88x |

- **Outputs:** solo ids were identical to the previous main in every run, and the reset check passed (hash reply unchanged after a 2,629-token request and an aborted stream).
- **Long prompt:** the 2,629-token request takes 1.7-2.1 s on the serial path and 2.6 s on the batched server.
- **Earlier milestones:** the engine passes the vLLM-capture correctness gates, with layers0-3 capture 8/8 and HC legacy-vs-fused comparison bit-identical 8/8. The Bend admission and lifecycle laws are checked by `experiments/bend/check.sh`.

## How it got here

The native engine had no output on 2026-11-01. In order:

| When (UTC) | Step | Evidence |
| --- | --- | --- |
| 11-01 | Layer 0, then layers 0-3, natively on SM80 (units A-T) | capture 8/8 PASS vs vLLM |
| 11-02 | Rank 0 (layers 0-23) and rank 1 (24-47 + head) in PP2; first greedy text identical to vLLM (GG) | 28.6 ms/token |
| 11-02 | Native MTP4 speculative decoding (JJ), MoE and GDN kernel work (KK, OO, RR, UU) | MTP round 77.6 -> 28.5 ms |
| 11-03 | Drafter vocabulary pruning, int8 draft head, GDN/HC fusion (XX, ZZ, VV2, BBB) | c1 115.6 -> 146.5 tok/s |
| 11-03 | OpenAI-compatible `sm80-serve` and Bend policy bridge (CCC); chunked/overlapped prefill (DDD, FFF) | c1 147.5 vs vLLM 146.8; 2,629-token prompt 12.7 -> 1.75 s |
| 11-04 | Continuous batching (GGG), batched MTP (III), batched prefill (JJJ), async detokenization (MMM) | c8 240.5 -> 387.1 |
| 11-04 | Pipelined batched MTP across devices (OOO), wide dense Marlin tiles (SSS), fused small GEMMs (RRR) | c8 444.9 -> 453.5, c16 563 -> 583.5, c1 159.3 |
| 11-05 | HC combine fusion (TTT), batched GDN tiles (UUU), PP layer split 28 (VVV), warp Marlin align and realistic perf routing (YYY) | c8 495.6, c16 629-640, c1 162.2 |

## Merged units, 2026-11-04 to 05

All of these are opt-in flags. The recommended set is in [serving-best.md](serving-best.md).

| Unit | Flag | Measured effect | Numerics |
| --- | --- | --- | --- |
| OOO | `--pp-pipeline-mtp` | c8 +15%, c16 +21% | solo ids identical |
| QQQ | serial async detok | serial c1 148.6 -> 153.7 | identical |
| SSS | `--marlin-dense-tiles wide` | c8 452.9, 8x5 rank-0 step 17.17 -> 15.87 ms | near-ties |
| PPP | explicit state machines | perf unchanged; fixed one API-reachable pinned-read bug | identical |
| RRR | `--small-gemm fused` | c1 159.3, serial 157.1 | near-ties, capture 8/8 |
| TTT | `hc_combine_norm` under `--hc-kernels fused-exact` | launches 253 -> 205 per rank step; small gains | bit-identical 8/8 |
| UUU | `--gdn-kernels fused-batch` | c8/c16 about +1% | bit-identical (device 73/73) |
| VVV | `--pp-split S` (28 recommended) | c8 453.5 -> 495.0, c16 583.5 -> 625.2 | solo ids identical |
| YYY | `--perf-inputs random`, `--moe-align warp` | c16 +1.8%; realistic MoE timing | align bit-identical |

## Measured and dropped

Every one of these was exact or within the near-tie rules, and none made serving faster. Their branches are kept.

| Unit or experiment | Idea | Result |
| --- | --- | --- |
| WWW `t3/gdn-snapshots` | write only the final GDN state; replay on rejection | perf-step -4.7% at r16, serving c8/c16 -1.2/-1.8%: the replay sat on the commit critical path |
| WWW2 `t3/gdn-replay-fold` | fold that replay into the next verify | c16 -1.6%, c8 -2.4%: the recurrence is compute-bound |
| XXX `t3/large-m` | split-K Triton for BF16 GEMMs above 16 rows | rank-0 r16 50.4 -> 52.8 ms |
| ZZZ `t3/moe-small-m` | per-projection Marlin tile tables | calibration chose the default tile everywhere |
| AAAA `t3/fused-moe-small-m` | fused NVFP4 decode MoE kernel, M<=5 | W13 2.09 -> 2.64 ms, W2 1.34 -> 1.60 ms |
| BBBB `t3/moe-large-m-sched` | K128/N128 Marlin tile for M>=40 | MoE r16 24.3 -> 27.1 ms |
| Triton LUT16 MoE | old GEMV MoE under realistic routing | 10.8 ms vs Marlin 4.5 ms at r1 |
| MTP depth 2/3 | fewer draft rows at c16 | within noise; changes near-tie ids |
| Full-vocab drafter | higher acceptance at c16 | about the same acceptance, slower drafting; c16 584-612 |
| Full-16 verify | one 80-row step instead of two pipelined groups | c16 -21% |

## What the program learned about this card and model

- **Zero-input `--perf-step` under-routes MoE.**
  - All-zero hidden states send every token to the same ~10 experts per layer.
  - Realistic routing touches 44.5 / 217.5 / 306 distinct experts at 1 / 8 / 16 requests x 5 rows.
  - Every MoE timing taken before Unit YYY was too optimistic. At r16, the realistic rank-0 step is 50.8 ms, of which MoE is 24.8 ms; the zero-input figures were 32.6 ms and 8.9 ms.
  - Use `--perf-inputs random` for any MoE decision.
- **Large-M MoE is near its weight-read floor; small-M MoE is not, but the cause isn't tiles or bytes in flight.**
  - At 16 requests, Marlin reaches about 80% of the weight floor (24.4 ms vs 19.7 ms).
  - At one request it reaches about 64% (4.5 ms vs 2.87 ms).
  - Tile tables, a bigger tile, a fused kernel and the old GEMV kernels all lost to the default Marlin path.
- **c16 is bound by expert-weight bytes per generated token.**
  - Pipelining two request groups keeps both devices busy, but each group re-reads ~218 experts per layer: about 1,110 MB of routed-expert weights per generated token, against an estimated ~729 MB for vLLM's single 80-row verify (Kimi's `docs/c16-gap.md` on `t3/c16-gap-research`).
  - Running one 80-row step natively loses 21% because the device overlap is gone.
  - Acceptance is not the gap: 3.1-3.4 tokens per round vs vLLM's 3.48.
- **The GDN recurrence is compute-bound at decode sizes.** Cutting 80% of its state writes saved only about 11% of kernel time.
- **CUDA graphs already save ~4.7 ms per rank step** at r8/r16 (eager 34.3 / 50.6 ms vs graph 29.7 / 45.8 ms), so launch overhead is mostly handled.

## Open directions

Neither was started, by Cody's 2026-11-05 decision.

1. **Expert-parallel c16.**
   - Split each verify across the two devices by expert halves rather than by layers, so every active expert is read once per step while both devices stay busy.
   - This is high risk and multi-day; it is the only identified path to vLLM's c16 byte budget.
2. **A new small-M MoE kernel design.**
   - About 1.6 ms per rank sits above the weight floor at one request.
   - The current schedule (AAAA) was instruction- and dependency-bound, so a different design would be needed: for example a persistent expert-streaming kernel with dequant amortised across rows.

## Process notes

- **Review loop.** Every delegate branch got a fresh Opus 5.5 review before merge. Reviews caught real defects that CPU tests missed:
  - vacuous NaN-equal interpreter tests;
  - a 4x roofline error;
  - the drafter silently inheriting experimental kernels;
  - pipeline-critical commit work.
- **Measure before fixing.** Running a measure-first GPU A/B before a fix round, when a review questioned a unit's premise, saved full fix rounds on XXX and BBBB.
- **Lessons** logged to the vault (`Notes/Lessons/`, 2026-11-01..05):
  - Triton interpreter exactness tests can pass on NaN.
  - perf-step gains can vanish when work moves to commit.
  - `setsid` forks in a background job.
  - A timed-out wrapper releases the next queued GPU job.
  - `pgrep -f` over ssh matches its own shell.
  - A shared-checkout delegate switched the main checkout's branch.
  - `cd` doesn't carry between tool calls.
  - A failed edit plus `git add -A` committed conflict markers.
  - Background jobs ignore SIGINT.
  - Piping `git merge` through `tail` hid a conflict.
