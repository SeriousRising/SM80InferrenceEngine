# Forecast and diagnosis: the MoE and c16 units (state of 2026-11-05 04:41Z)

## Context

Realistic routing has just landed in `--perf-step` (`--perf-inputs random`). The single-user picture is now: rank-0 r1t5 MoE 4.5 ms on Marlin against a 2.87 ms weight-read floor, with 44.5 distinct experts per layer; at 16 requests MoE is 24.4 ms against 19.7 ms. Native c16 is about 640 tok/s against vLLM's 713. Several units are proposed for the small-M MoE gap and for c16. Read `NEXT.md`, `docs/kernels-moe.md` and `docs/moe-large-m.md`, then diagnose where the time goes and forecast each proposal.

## Questions

| id | type | question |
| --- | --- | --- |
| `recoverable_r1_ms` | number, within 10% | Upper bound, in ms per rank-0 r1t5 step, on what any MoE kernel change could recover (measured minus weight-read floor). |
| `tile_tables` | probability | Per-projection Marlin tile tables chosen by device calibration cut r1t5 MoE time by at least 5%. |
| `fused_decode_kernel` | probability | A fused NVFP4 decode kernel for M <= 5 (W13, SiLU and gate, W2 for all active experts in one wave) beats Marlin's r1t5 MoE time. |
| `lut16_gemv` | probability | The older Triton LUT16 GEMV MoE kernels beat Marlin at r1 under realistic routing. |
| `bytes_in_flight_small_m` | probability | The small-M gap is mainly a bytes-in-flight problem: a design that keeps more weight loads outstanding per SM, with the same instructions per weight, would close at least 30% of it. |
| `large_m_tile` | probability | A four-warp K128/N128 Marlin tile cuts rank-0 r16 MoE time by at least 3%. |
| `fused_large_gemm` | probability | Routing small-weight BF16 GEMMs above 16 rows to an M-tiled split-K Triton kernel cuts the rank-0 r16 step time. |
| `deferred_gdn_replay` | probability | Folding the rejected-prefix GDN replay into the next verify launch (so commit launches nothing) raises decode_c16 over main. |
| `commit_restore` | probability | Replacing the per-request strided commit copies, the position upload and the stream sync with one kernel launch per GDN pool raises decode_c16 by at least 3%. |
| `vllm_fewer_bytes` | probability | At c16, vLLM reads fewer routed-expert weight bytes per generated token than the native pipelined engine. |
| `graph_replay_saving` | probability | CUDA graph replay saves at least 3 ms per rank-0 step at 16 requests against eager launches. |
| `small_m_near_floor` | probability | At one request, Marlin's MoE time is within 30% of the weight-read floor. |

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
