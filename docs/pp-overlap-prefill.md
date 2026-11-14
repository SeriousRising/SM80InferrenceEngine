# Overlap the two PP ranks across prefill chunks (Unit FFF)

`--pp-overlap-prefill` is an opt-in `serve::engine::EngineConfig` flag shared
by `sm80-generate` and `sm80-serve`. The default remains the serial path.
Decode and MTP verify rounds do not use the worker. The sections up to the
2026-11-04 results describe the single-request generator (`sm80-generate` and
`sm80-serve --max-batch 1`). The batched path (`--max-batch` above 1) is the
last section.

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

## Batched path (Unit IIII)

`sm80-serve --max-batch N --pp-overlap-prefill` with N above 1 overlaps the two
ranks across consecutive prefill steps of the batched scheduler. It covers the
one-request prefill step and the multi-request step of `--batched-prefill`,
with and without MTP, in host and peer modes. Without the flag nothing changes.
CPU complete; no GPU result yet.

### Data shape

A scheduler prefill step is one flattened step per rank over one or more
requests' chunks. The serial path runs rank 0, rank 1 and the drafter absorb
inside one scheduler call. With the flag, one step can sit between its two
halves across calls:

- **What is staged.** `PendingPrefill` (`runtime/src/executor/generate.rs`):
  the step's requests, each chunk's token ids, each chunk's drafter inputs
  (drafter slot, the next chunk's first token, whether it drafts), the step
  form (one request or flattened), and the PP payload. The payload is the
  downloaded rows per request in host mode. In peer mode it is one raw handle
  per request into rank 0's `streams_a`.
- **Who owns it.** `BatchedGenerator`, in `PrefillOverlap::{Disabled, Ready,
  Staged}`. At most one step is staged. Rank 0 has stepped and committed it.
  Rank 1 and the drafter have not seen it. No executor holds a pending step,
  and no thread exists between scheduler calls, so the staged step is plain
  data.
- **Scheduler request states.** `SchedPhase` is unchanged. For a request with
  a staged chunk, `Prefilling { prefilled }` counts what rank 0 has committed,
  and rank 1 and the drafter trail by that one chunk. Such a request is always
  `Prefilling` and mid-prompt. A step that holds a prompt's last chunk never
  stays staged across calls, so no request is `Held` or `Decoding` while its
  last chunk is staged.

### Mechanism

Each prefill turn plans the next step exactly as before and calls
`prefill_overlapped`. A scoped device-1 worker finishes the staged step n: the
peer payload copy, the rank-1 step, the rank-1 commit, and the drafter absorb
(or the first draft chain). The calling thread meanwhile runs rank 0 for step
n+1, commits it on rank 0, and stages it. The worker is joined before the call
returns.

A **boundary step** is one in which some request reaches its prefill limit:
the end of its prompt, the shared-prefix cut of a start group, or the position
of a copy it owes the prefix cache (`--prefix-cache`, `docs/prefix-cache.md`).
The
scheduler drains a boundary step in the turn that staged it. Its rank-0 half
still overlaps the previous step's device-1 half. Its own device-1 half then
runs alone on the calling thread, and its outcomes (first tokens, drafts) are
applied in that turn.

### Ordering argument

1. **Each executor sees the serial sequence.** Rank 0 sees step then commit
   for every chunk, in plan order. A prefill chunk always commits whole, so
   rank 0 can commit at stage time, as in the serial generator's overlap.
   Rank 1 sees payload, step, commit. The drafter sees the same absorb with
   the same next-token ids. One thread drives each executor at a time. The
   overlapped path calls the same executor entry points as the unflagged path
   for the same step form, and the same absorb helper (`absorb_prefill`).
2. **The scheduler makes the same plans in the same turns.** Step n+1 is
   planned from the rank-0 cursors, which equal the unflagged `prefilled`
   values. Everything else that can change a plan or a turn comes from a
   boundary step: a first token, `Held`, the group's release into decode, a
   fork, a release at the cap. Boundary steps are drained in their own turn,
   so events, batch composition and the alternation of prefill and decode
   turns match the unflagged scheduler step for step.
3. **Peer mode.** The worker copies each request's rows with the same source,
   destination and length as `copy_peer_payload_into_inputs_batch`, then
   records one completion event and publishes its raw handle. Rank 0 enqueues
   `cuStreamWaitEvent` on it before the first launch of step n+1, so it
   cannot overwrite `streams_a` rows the copy still reads. The worker holds
   the event (`PeerCopyAck`, shared with pipelined MTP) until rank 0
   acknowledges the wait or drops out on an error.
4. **Host mode.** Rank 0's synchronized download happens at stage time and
   the rows move with the staged step. Rank 0 is then free to run.

### Drain points

`prefill_drain` finishes the staged step on the calling thread, in serial
order. The scheduler drains:

| Before | Why |
|---|---|
| a decode step or MTP round (every decode turn) | a decode turn steps rank 0, which would overwrite peer payload rows, and steps rank 1 and the drafter |
| a fork (`advance_groups`) | the cut chunk is a boundary step, so the owner's rank-1 and drafter state is complete before `fork` copies it |
| a first token, `Held`, or a release at the cap | the last chunk is a boundary step |
| `cancel` of any request | a staged request's slots cannot be released; draining on every cancel is the simplest rule |
| the pipelined-MTP stage | see below |

After an error nothing is staged: the state is taken before the work starts
and is only set again on success. A failed call resolves rank 0's pending
step for the new chunks and rank 1's for the finished ones, and the drafter
resolves its own, so every slot stays releasable. Shutdown needs no drain: the
worker never outlives a call, and a dropped staged step leaves no pending step.

The generator enforces the rule. While a step is staged it rejects every
decode, verify, pipelined-verify and serial prefill step, a fork, and the
release of a staged request. It accepts only the next overlapped step, the
drain, an admit, and the release of a request that is not staged.

**Prefill overlap and a staged MTP group exclude each other.** A prefill turn
drains the MTP pipeline before it stages anything (existing rule). An MTP
round does not stage a group while any request is prefilling (existing rule).
A decode turn drains the staged prefill step before its round (new). The
backend rejects an overlapped prefill step behind a staged MTP group, and the
generator rejects a pipelined verify stage behind a staged prefill step.

### Not overlapped

- The device-1 half of a boundary step: the last chunk of a prompt, the cut
  chunk before a fork, the chunk before a prefix-cache copy, and under
  `--batched-prefill` every step in which some request finishes its prompt. Short tails of a start group therefore run
  serially.
- Any prefill step while another request is decoding. Each decode turn drains
  first, so the work and its order are the same as without the flag.
- Decode and MTP verify rounds.

### CPU evidence

Scheduler over the fake backend (`runtime/src/serve/engine.rs`):

- `overlapped_prefill_scheduler_matches_the_unflagged_one_step_for_step`:
  same events in the same steps, same prefill chunks, batches, forks, MTP
  rounds and final slot states, with and without MTP, pipelined MTP and
  batched prefill.
- `overlapped_prefill_overlaps_every_chunk_but_the_last`,
  `overlapped_prefill_drains_before_a_decode_turn`,
  `overlapped_prefill_drains_before_cancel_and_release`,
  `overlapped_prefill_forks_only_a_finished_prefix`,
  `overlapped_prefill_and_a_staged_mtp_group_exclude_each_other`,
  `overlapped_prefill_error_leaves_every_slot_releasable`,
  `fake_backend_rejects_steps_behind_a_staged_prefill`.

Real scheduler and backends on the mock CUDA driver
(`runtime/src/executor/tests.rs`, module `overlap_prefill`):

- `overlapped_prefill_matches_serial_on_every_executor`: 24 configurations
  (host and peer, MTP on and off, batched prefill on and off; 6-row chunks,
  3-row chunks, and 3-row chunks with CUDA graphs replaying) times three
  scenarios (one long request, a mix with decode turns between prefill
  steps, a start group with a forked prefix). Events per step, rank-0
  positions per step, rank-1 and drafter positions whenever nothing is
  staged, each stream's launches and peer copies, upload contents per
  buffer, device copies, downloads and graph replays are equal with and
  without the flag.
- `overlapped_prefill_runs_rank0_ahead_and_waits_on_the_peer_copy`: the mock
  holds every other stream's launches until rank 0 launches, and rank 0's
  end-of-step synchronize until rank 1 launches, so the test passes only when
  rank 0's step n+1 and rank 1's step n are in flight at once (host and peer
  modes; a step that runs the two ranks in turn on one thread fails it). In
  peer mode rank 0 waits
  on its own stream on the event recorded after rank 1's copies, before its
  first launch, and the event is neither destroyed nor re-recorded first.
- `overlapped_prefill_hands_rank1_each_steps_own_payload`,
  `overlapped_prefill_cancel_drains_the_staged_request`,
  `overlapped_prefill_group_cancel_drains_the_staged_prefix` (the prefix
  owner and an unforked member),
  `rejected_overlapped_prefill_keeps_the_staged_step`,
  `staged_prefill_rejects_every_step_but_the_next_and_the_drain`,
  `overlapped_prefill_failure_leaves_no_pending_step`,
  `batched_engine_takes_overlapped_prefill_from_the_engine_config`.

Default path: with the flag off, 64 scenario digests are identical between
`main` at `e568816` and this unit. Each digest covers the events and rank
positions per step, every stream's launches and peer copies, upload contents
per buffer, device copies, downloads, and the whole stream log in global
order (the scenarios of the equality test plus a cancel, 16 configurations
each).

`sm80-serve --mock-engine --max-batch 4 --prefill-chunk 2` over loopback
gives the same six replies and usage with `--pp-overlap-prefill` as without
it, with and without `--batched-prefill`, and its startup line reports the
flag.

Twenty-three single mutations of the production code were run against these
tests. Twenty-two fail at least one test. The survivor removes the worker's
wait for rank 0's acknowledgement (`PeerCopyAck`). The worker already holds
the copy event until its device-1 half ends, and nothing records on rank 1's
stream after that inside the call, so the mock cannot show the event being
recycled early. The acknowledgement is kept so the event's lifetime does not
depend on that ordering, and `peer_copy_ack_drop_waits_for_the_ack_or_a_dropped_sender`
(`runtime/src/executor/generate.rs`) now fails under that mutation.

The mock holds no device memory. Byte equality of generated ids and the
timing need the GPU gate.

### GPU gate (not run)

Use an approved VM131 window and the best batched flags at `--pp-split 26
--max-context 16384 --max-batch 16`. Run each item with and without
`--pp-overlap-prefill`, alternating server starts:

1. **Ids.** The six solo prompts, the 2,629-token prompt and the 8,804-token
   prompt give identical generated ids with and without the flag. Repeat with
   `--pp-peer off`. This unit changes scheduling only, so a near-tie pass is
   not enough.
2. **Long prompt.** First text for the 8,804-token prompt, measured 9.1-9.2 s
   without the flag against 4.99 s on the serial server. The expected bound
   per chunk is `max(rank 0, rank 1 + absorb)`; this is a hypothesis until
   measured.
3. **Start group.** `tools/bench_branches.py` with the 12-member shared-prefix
   group (19.1-20.7 s without the flag): identical replies member by member
   against the unflagged grouped run, and the time.
4. **Ordinary serving.** `tools/bench_suite.py` c1, c8 and c16 and the reset
   check are unchanged, and the startup line reports `overlap prefill true`.
