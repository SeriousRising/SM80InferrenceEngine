# Unit: take the commit work off the batched step's critical path

## Context

Read `docs/perf-audit-2026-11-09.md`, findings 1 and 7, and `docs/batched-serving.md`. After every
batched MTP verify step `commit_many` issues one strided 2D device copy per request and per GDN
pool, uploads the slot positions, copies them from pool to pool and then blocks on the stream. The
2026-11-05 serving logs put that at 2.32 + 1.49 ms of a 31.2 ms pipelined step at 16 requests.
`StatePools.position` is written and never read by any kernel launch or download.

## What to build

- One kernel launch per GDN pool that restores the accepted snapshot row of every committing
  decode request into its state slot, byte-identical to today's copies, with no index upload.
- Delete the unread position buffers and their staging.
- `commit_many` no longer synchronizes the stream, provided every later consumer is still ordered
  after the restores. Benchmark loops that need an idle stream must keep one.
- No new flag: this replaces the commit path. A kernel directory without the new kernel must fail
  at load with a rebuild message.

## Evidence that proves done

- An interpreter test of the kernel against a NumPy model of the strided copies, 1 to 16 requests.
- Mock tests: one launch per pool, the decoded (slot, accepted) pairs, no sync, no upload, no
  launch for prefill commits.
- `cargo test`, `cargo clippy --all-targets -- -D warnings` and
  `python3 -m unittest discover -s tests` pass; `tests/test_gdn_kernels.py --gpu` includes the
  restore check for the window.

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
