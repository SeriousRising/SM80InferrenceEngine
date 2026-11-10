# Diagnosis: MoE weight-read roofline per rank step

## Context

Unit XXX is about to build a roofline for the 80-row rank step. Before anyone tunes a kernel against it, we want the MoE weight-read floor worked out carefully: bytes per routed expert, experts touched per layer, and the floor for a whole rank step. Find the expert shapes, the NVFP4 storage layout and the routing in this checkout (`docs/kernels-moe.md`, the exporter, the executor). Use a memory bandwidth of 1.2 TB/s and decimal units. A rank step runs every layer of the rank; `--perf-step` timings in this repo are per rank step.

## Questions

| id | type | question |
| --- | --- | --- |
| `bytes_per_expert` | number, within 1% | Bytes read for one routed expert in one layer: packed NVFP4 weights plus block scales of both projections (W13 and W2). Ignore the few bytes of global scales. |
| `distinct_m5` | number, within 2% | Expected distinct experts per layer for 5 rows, each routed to 10 distinct experts drawn uniformly from 512. |
| `distinct_m80` | number, within 2% | Same for 80 rows. |
| `floor_r1_ms` | number, within 3% | Weight-read floor in ms for one rank-0 step of 28 layers when 44.5 distinct experts per layer are active (the measured single-request figure). |
| `floor_r8_ms` | number, within 3% | Same with 217.5 distinct experts per layer (8 requests). |
| `floor_r16_ms` | number, within 3% | Same with 306 distinct experts per layer (16 requests). |
| `floor_fraction_r1` | number, within 5% | Marlin measures 4.5 ms for that single-request rank-0 step. What fraction of the measured time is the weight-read floor? Answer as a fraction between 0 and 1. |
| `zero_input_experts` | number, within 5% | `--perf-step` with its default all-zero hidden states: how many distinct experts per layer does a 16-request, 5-rows-each step route to? |
| `per_layer_vs_rank` | probability | A table lists the M=80 MoE floor as 0.94 ms and the measured MoE GEMM time as 6.86 ms from a 28-layer `--perf-step` run, and concludes the kernel reaches 13.7% of its bandwidth floor. That conclusion is sound. |
| `zero_input_is_representative` | probability | MoE time from a zero-input `--perf-step` at 16 requests is within 30% of MoE time under realistic routing. |
| `large_m_near_floor` | probability | Under realistic routing at 16 requests, Marlin's rank-0 MoE time is within 30% of the weight-read floor. |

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
