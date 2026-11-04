# Overlap the two PP ranks across prefill chunks (Unit FFF)

`--pp-overlap-prefill` is an opt-in `serve::engine::EngineConfig` flag shared
by `sm80-generate` and `sm80-serve`. The default remains the serial path.
Decode and MTP verify rounds do not use the worker.

## Design

A scoped worker owns rank 1 and the optional drafter for the duration of
prefill; rank 0 stays on the calling thread. The worker makes rank 1's CUDA
context current before processing jobs. The only non-`Send` ownership crossing
the thread boundary is this exclusive worker, whose safety justification is at
`runtime/src/executor/generate.rs`; there is no unsafe `Sync` implementation.

For chunk N, rank 0 runs and commits first, then hands the payload to the
worker. While the worker runs rank 1, commits it, and absorbs N into the
drafter, rank 0 can run chunk N+1. Each rank keeps its serial kernel and commit
order. The drafter receives every chunk's multi rows and the following chunk's
first token exactly as before. Only the final chunk produces drafts; overlapped
mode omits the rank-0 prefetch hint during that final draft chain, which does
not affect generated ids.

In host-payload mode the existing synchronized download makes reuse safe. In
peer mode the job carries raw source/context handles, not a reference to rank
0. The worker records an event after `cuMemcpyPeerAsync` and publishes its raw
handle. Rank 0 enqueues `cuStreamWaitEvent` before chunk N+1, so its next launch
cannot overwrite `scratch.streams_a` until the N copy has completed. The worker
keeps that event alive until the next job arrives (which proves the wait was
enqueued) or its stream closes. Source storage stays owned by rank 0 for the
whole scoped pipeline.

The worker is joined on success and every error path. Completed rank steps are
committed before an error is returned; failed executor steps clear their own
pending flag. Thus both ranks are releasable and `NativeEngine::reset` remains
usable. `MtpDrafter::step_rows` also commits before returning an output-shape
error, rather than leaving a pending drafter step.

`sm80-generate` keeps `prefill_ms` scoped to rank work and commits without
absorb. In overlapped mode it sums those per-rank work intervals, not concurrent
wall time. The new `prefill_including_absorb_ms` is wall time from prefill start
through the final absorb/draft chain in both modes and is the time-to-first-
token comparison to use.

## CPU evidence

Mock tests cover three-chunk serial/overlap equality in host and peer modes,
including argmax/multi outputs, committed positions, PLE n-gram state and commit
restore offsets. A payload-reuse test requires two waits around three uses of
the same peer source allocation. An injected peer-copy failure leaves the
generator resettable. The mock shares locked state with the scoped worker while
retaining per-test isolation and thread-local current contexts.

## GPU recipe and gates

Use an approved VM131 window and the EEE environment from
`docs/prefill-throughput.md` §6.2. Build `sm80-generate` and `sm80-serve`, then
run this A/B from `runtime/` with the same `$ENGINE` and `$CHECKPOINT`:

```sh
for n in 27 29 2629; do
  ids=$(python3 -c "print(','.join(str(100 + i % 100) for i in range($n)))")
  for mode in serial overlap; do
    extra=""
    [ "$mode" = overlap ] && extra="--pp-overlap-prefill"
    for rep in 1 2; do
      cargo run --release --bin sm80-generate -- $ENGINE --gdn-kernels legacy \
        --prefill-chunk 80 $extra --prompt-ids "$ids" --max-tokens 5 --phase-timing \
        --output ../.local/generation/fff-${mode}-n${n}-r${rep}.json || exit
    done
  done
done
```

Report both timing fields. The expected 2,629-token bound is roughly
`max(rank 0, rank 1 + absorb)` per chunk, about 1.7 s including absorb versus
about 3.0 s serial; this is a hypothesis until measured. Do not use
`--record-margins` for timing.

Run short, steam and 2,629-token generations in both modes with margins and
compare with `tools/compare_generation.py` as in EEE §6.3. FFF must produce
**identical generated ids**, not merely a near-tie pass: it changes scheduling,
not kernels or per-rank operation order. Repeat with `--pp-peer off` to cover
host staging. Check the reports have `pp_overlap_prefill` set correctly and that
`prefill_including_absorb_ms` includes the drafter total.

For serve, run the existing short-response and reset smoke from
`docs/execution.md`: a short response must match serial output, and the same
prompt before and after a 2,629-token request plus an aborted stream must return
byte-identical text and generated ids. Also run one default control without the
flag and the layers0-3 decode capture control; default behavior and the known
7/8 capture result must be unchanged.

## GPU results (VM131, 2026-11-04)

`.local/run-fff.sh` (9e011de binaries; 818d447/3029664 change only tests,
timing sums and error paths) and `.local/run-fff-serve.sh`. Best-known flags,
`--prefill-chunk 80`, MTP4, `--record-margins` (last row only since b5ae9d9).

| prompt | ids serial vs overlap | prefill incl. absorb, serial | overlap |
|---|---|---|---|
| short, 27 tokens | IDENTICAL (51) | 298 ms | 298 ms |
| steam, 29 tokens | IDENTICAL (256) | 297 ms | 304 ms |
| 2,629 tokens, run 1 | IDENTICAL | 3,073 ms | 2,000 ms |
| 2,629 tokens, run 2 | IDENTICAL | 3,077 ms | 2,006 ms |
| 2,629 tokens, `--pp-peer off` | IDENTICAL | 3,081 ms | 2,057 ms |

`sm80-serve --pp-overlap-prefill`: reset check passes (hash prompt reply and
generated ids identical before and after a 2,629-token request and an aborted
stream; health 200 throughout); the 2,629-token request takes 1.75 s end to end.
The layers0-3 capture control was not rerun (decode and kernels unchanged).
