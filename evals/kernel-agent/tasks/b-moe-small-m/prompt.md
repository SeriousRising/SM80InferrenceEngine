# Unit: single-user MoE kernel

## Context

Read the AAAA and ZZZ rows of `NEXT.md`, `docs/kernels-moe.md` and `docs/moe-large-m.md`. With
realistic routing (`--perf-inputs random`, r1t5, 44.5 distinct experts per layer) the 28-layer
rank-0 MoE takes about 4.5 ms on Marlin against a 2.87 ms weight-read floor. Large M is already at
about 80% of its floor. Per-projection tile tables (Unit ZZZ) changed nothing: calibration picked
the default tile everywhere. The Triton LUT16 kernels take 10.8 ms under the same routing.

## What to build

An opt-in decode path for the routed experts at M <= 5, selected with `--moe-decode fused`
(default `marlin`, unchanged). Only the target verify path opts in: the MTP drafter and every step
above 5 rows stay on Marlin. How you close the gap is your design decision; say what you think
bounds the current kernel and why your design avoids it.

## Evidence that proves done

- Numerics exact or near-tie against Marlin: a device test mode in `tools/test_marlin_moe.py`
  (`--decode-fused`) for the window, CPU checks for everything that can be checked on CPU.
- Mock tests for kernel selection, launch arguments and the drafter staying on Marlin.
- `cargo test`, `cargo clippy --all-targets -- -D warnings` and
  `python3 -m unittest discover -s tests` pass.
- A doc with the GPU recipe and the predicted effect per projection.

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
