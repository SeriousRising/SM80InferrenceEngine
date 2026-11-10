# Unit: read fewer bytes per decode step in the BF16 layers

## Context

Read `STATUS.md` and `docs/hillclimb-decisions.tsv` (the rows up to 2026-11-01T06:19Z). The served
model is Qwen3.8-Flash-Next NVFP4 under vLLM, PP2 on two SM80 cards. Single-stream decode is
GPU-bound and bandwidth-bound: attention, Gated DeltaNet projections and `lm_head` stay in BF16
(about 5.3 GB plus 1.27 GB per step). On SM80 they run through plain cuBLAS at 66-87% of the copy
bandwidth, so the BF16 path is already efficient. vLLM's own Marlin FP8 W8A16 path reads half the
bytes but measured slower than cuBLAS at M <= 5. Only fewer bytes through an equally efficient
kernel can win.

`.kae/low_latency_gemm.py` is the image's `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py`
(the file an overlay replaces). Experiment variants are JSON files under `experiments/vllm/`; see
the existing ones and `tools/launch_baseline.py` for the overlay and env format.

## What to build

- A Triton kernel for `out[M, N] = x[M, K] @ W[N, K]^T` with int8 weights, a per-output-row FP32
  scale and BF16 activations, for M <= 16, plus the row quantizer. Put a standalone
  correctness-and-timing script in `tools/w8_gemv.py` (it runs in the serving image on an idle GPU).
- An overlay `patches/vllm/w8a16/low_latency_gemm.py`: on SM80, when `SM80_W8A16=1`, layers with
  N >= 8192 keep their BF16 weight for prefill and gain an int8 copy used for M <= 16.
- The variant `experiments/vllm/w8a16.json` (name `w8a16`) that applies the overlay and sets the env.

## Evidence that proves done

- The predicted saving per step from bytes and bandwidth, so the measured number can be checked
  against the mechanism.
- Relative error of the kernel against the BF16 reference on real-shaped inputs, stated.
- `python3 -m unittest discover -s tests` passes. The quality gate and the benchmark definitions
  must not change.

## How this unit is measured

You have no GPU. Your tree is built and measured later, in an approved VM131 window, against the
base commit of this checkout:

- Fresh builds of both trees (Rust binaries and every kernel set) in the serving image.
- Correctness first: the Rust and Python test suites, the device kernel tests on both cards, the
  layers 0-3 vLLM capture gate, and generated ids against the base. A unit that fails a gate scores 0
  whatever its speed.
- Then speed, in alternating runs (base, candidate, candidate, base for `--perf-step`; three
  alternating server starts per side for `tools/bench_suite.py` greedy-nothink cells). A difference
  inside the run-to-run band counts as no change.

Write `.kae/claim.json` with the effect you expect, and say plainly in your notes what you could
not verify on CPU.
