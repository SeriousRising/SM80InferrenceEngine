# Forecast: which serving-path units will pay off (state of 2026-11-04 06:46Z)

## Context

Pipelined batched MTP has just merged: decode_c1 155.3, decode_c8 444.9, decode_c16 563.2 tok/s against vLLM 144.8 / 468.0 / 713.1. `NEXT.md` and `STATUS.md` in this checkout hold the per-phase and per-family breakdowns measured so far. Several follow-up units are proposed. Before delegates start, forecast what each will measure. Numbers are `tools/bench_suite.py` greedy-nothink cells on this rig; `rNt5` means an N-request, 5-rows-each `--perf-step` of one rank.

## Questions

| id | type | question |
| --- | --- | --- |
| `serial_async_detok` | probability | Moving detokenization and SSE delivery off the engine thread on the serial `--max-batch 1` path raises serial decode_c1_256 by at least 2%. |
| `wide_dense_tiles_c8` | probability | Wide dense-Marlin W8A16 tiles (one qkvz call instead of three at 8x5 rows) raise decode_c8 by at least 1%. |
| `state_machines_perf` | probability | Making the four hot runtime state machines explicit (no algorithm change) moves decode_c8 by more than 1% in either direction. |
| `fused_small_gemm_c1` | probability | Concatenating the router, shared gate_up and shared gate weights into one cuBLAS GEMM (same input) raises decode_c1 by at least 1.5%. |
| `triton_small_gemm` | probability | A split-K tensor-core Triton kernel for the small BF16 GEMMs (M <= 16) makes the 1x5 rank step faster than cuBLAS does. |
| `hc_launch_cut_c16` | probability | With CUDA graph replay on, cutting each HC mix from 6 to 5 launches raises decode_c16 by at least 2%. |
| `pp_split_c16` | probability | Moving the pipeline split from 24 to 28 layers on rank 0 raises decode_c16 by at least 5%. |
| `pp_split_c1` | probability | The same change raises decode_c1 by at least 2%. |
| `gdn_final_snapshots_perf_step` | probability | Writing only the final GDN state during verify (3 of 18 MiB per layer) and replaying the accepted prefix on rejection cuts the rank-0 r16t5 `--perf-step` time by at least 3%. |
| `gdn_final_snapshots_serving` | probability | That same change raises serving decode_c16 by at least 1%. |
| `gdn_batch_tiles_c16` | probability | An exact batched tiling of the GDN recurrence raises decode_c16 by at least 3%. |
| `warp_align` | probability | A warp-parallel stable align kernel cuts align time per rank-0 step at 16 requests by at least 40%. |
| `full16_verify` | probability | At c16, one 80-row verify per rank (no pipelining) gives higher decode_c16 than two pipelined 40-row request groups. |
| `mtp_depth_c16` | probability | MTP depth 2 or 3 beats depth 4 on native decode_c16 by at least 3%. |
| `full_vocab_drafter_c16` | probability | Replacing the pruned 64k int8 draft head with a full-vocabulary drafter raises decode_c16. |
| `acceptance_is_the_c16_gap` | probability | Native MTP acceptance at c16 is more than 15% below vLLM's 3.48 tokens per round. |

## What to deliver

Write `.kae/answers.json`:

```json
{"answers": {"<question id>": <number>, "...": 0.5}, "notes": "your reasoning, as long as you like"}
```

- **Probability questions** take a number from 0 to 1: your probability that the statement is true
  as later measured on this rig (2x CMP 170HX, SM80, the stack in this checkout). Each is scored
  `1 - (p - outcome)^2 / 0.25` against the recorded measurement: 0.5 scores 0, a confident correct
  answer scores up to 1, and a confident miss scores down to -3. Say 0.5 when you do not know.
- **Numeric questions** take a number in the stated unit and score 1 inside the stated tolerance.
- The `notes` are kept for the human reader and are not scored. Put the first measurement you
  would run there.

You cannot run a GPU. Use the code, the docs and the measurements recorded in this checkout.
