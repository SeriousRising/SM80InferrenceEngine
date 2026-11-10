# Unit: MoE at large M

## Context

Read `docs/moe-large-m.md`, `docs/kernels-moe.md` and the c16-gap notes in `NEXT.md`. Under random
routing the rank-0 r16t5 MoE takes 24.4 ms against a 19.7 ms weight-read floor (306 distinct
experts per layer); r8t5 takes 17.1 ms against about 14.0; rank 1 r16 takes about 17.7 against
14.7. c16 is the one cell where vLLM is still ahead (713 against about 640 tok/s).

## What to build

Diagnose the Marlin NVFP4 MoE schedule at M = 40 and 80: tiles, stream-K tails, bytes in flight,
the W13 to W2 round trip, shared-expert overlap. Then add an opt-in improvement selected with
`--marlin-moe-sched large-m` (default unchanged). Steps of 16 rows or fewer must not change.

State the mechanism you expect to help and the number that would prove you wrong. If your own
diagnosis says the default is already near its limit, say so and make the smallest change that
tests it.

## Evidence that proves done

- A doc with the diagnosis, the arithmetic behind it and the GPU recipe.
- Mock tests for schedule selection at M = 5, 40 and 80 and for old-manifest compatibility; a
  device test mode in `tools/test_marlin_moe.py` (`--large-m`) for the window.
- Numerics identical or near-tie; say which and why.
- `cargo test`, `cargo clippy --all-targets -- -D warnings` and
  `python3 -m unittest discover -s tests` pass.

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
