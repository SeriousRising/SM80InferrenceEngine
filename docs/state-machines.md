# Runtime state-machine inventory (Unit PPP)

This inventory covers the Rust runtime at base `0403df8`, plus the pinned-buffer
fix in `70cf0ec`. Configuration booleans, optional features, result values, and
ordinary collection contents are not state machines by themselves. The entries
below cover values whose combinations encode a phase, ownership lifetime, or
transition protocol. SM22 and SM24 describe the request lifecycle prototype,
which was removed on 2026-12-24.

The Bend models are the control-plane reference. `experiments/bend/lifecycle.bend`
defines `Idle`, `Running{started}`, `Cancelling`, and `Released`, with explicit
rules for delivery and release. `experiments/bend/policy.bend` defines bounded
admission and reservation updates. The production Rust code has more detailed
executor and serving states, but the same rules apply: reject stale work, do not
emit after cancellation, and release exactly once.

## Inventory

"Illegal" below means a combination that the current representation can hold but
the transition contract does not allow. "Not found" means no production path to
that combination was found in this review. It does not prove absence. Public or
crate-internal APIs can still be misused by a future caller.

### SM01. Executor slot lifecycle

- **Encoding and states.** `Slot { active, pending_step, prefill_step, ... }` in
  `runtime/src/executor/mod.rs:1670` represents `Free`, `Ready`,
  `StepPendingDecode`, and `StepPendingPrefill`.
- **Transitions.** Acquisition initializes a free slot at
  `runtime/src/executor/mod.rs:3028`. Steps set pending at lines 3304 and 3763.
  Commits return to ready at line 6836. Failed generation steps resolve through
  commit at line 3249. Release returns to free at line 3227.
- **Illegal states.** Inactive plus pending, pending without a step kind, and
  prefill without pending are all representable. A free slot also retains stale
  position and token data by design.
- **Reachable illegal states.** None found. Validation, commit, and release
  reject inconsistent requests before mutation. **Refactor target.**
- **Hot path.** Every executor step and commit on both target ranks and the
  drafter.

### SM02. Executor-wide step mode

- **Encoding and states.** `generation_step: Cell<bool>` and
  `prefill_step: Cell<bool>` at `runtime/src/executor/mod.rs:1807` encode
  `Reference`, `GenerationDecode`, and `GenerationPrefill`. `mtp_step` and
  `record_kernel_timing` are independent launch modifiers.
- **Transitions.** Generation entry and exit set the flags at lines 3375, 3720,
  3753, and 3823. Batch validation reads prefill at line 3860. Graph keying and
  kernel selection read the modes at lines 3987, 4615, 4862, 5195, 5250, and 5410.
- **Illegal states.** `prefill_step=true` with `generation_step=false`, and a
  nested call overwriting an outer call's mode, are representable.
- **Reachable illegal states.** None found. Exclusive `&mut self` calls prevent
  nested entry, and each current exit clears the flags. **Refactor target for
  the two mode flags.** The other modifiers remain independent.
- **Hot path.** Every kernel-family selection and graph lookup in every step.

### SM03. Committed and staged slot data

- **Encoding and states.** `position`, `recurrent_index`, `ngram_context`, and
  `step_tokens` on each slot, plus `scratch.output_tokens` and
  `output_compact`, distinguish committed state from the latest staged step.
- **Transitions.** Staging writes token and row metadata at
  `runtime/src/executor/mod.rs:4135` and line 4183. Commit advances position and
  n-gram context at lines 6826-6845. Rewind changes only position-indexed state
  at line 3274.
- **Illegal states.** Stale output counts with no pending step, a recurrent
  index outside the snapshot pool, and position metadata inconsistent with the
  pending kind are representable.
- **Reachable illegal states.** None found. Scratch is write-only staged data
  until commit, and release discards the request identity rather than treating
  stale scratch as committed state.
- **Hot path.** Every row staged and every accepted token committed. The data
  should remain associated with SM01's pending state, but moving all scratch
  into a large typestate object is not a reviewable improvement in this unit.

### SM04. CUDA graph bucket lifecycle

- **Encoding and states.** `graphs`, `graph_nodes`, and `eager_only` at
  `runtime/src/executor/mod.rs:1750` encode `EagerUncaptured`, `Capturing`,
  `Instantiated`, `Replay`, and `EagerOnly`. `cuda_graph` disables the machine.
- **Transitions.** Lookup and replay occur at lines 4063-4073. Bucket-cap and
  1 GiB free-memory checks force eager at lines 4075-4081. Capture and
  instantiation occur at lines 4083-4122.
- **Illegal states.** A bucket in both `graphs` and `eager_only`, graph metadata
  without an instantiated graph, and replay after the free-memory floor is
  crossed are representable. The last is intentional. The floor gates new
  captures, not existing graph replays.
- **Reachable illegal states.** None found. Insertions are paired, and capture
  failure leaves only an eager-only entry.
- **Hot path.** A hash lookup per step. Capture and instantiation are cold per
  shape. Leave unchanged.

### SM05. Pinned host-buffer lifetime

- **Encoding and states.** `HostAllocation.in_flight` at
  `runtime/src/cuda/mod.rs:426` and the allocation pointer encode `Available`,
  `InFlight(n)`, and `Released`. Stream resource records retain the allocation.
- **Transitions.** Upload and download submission increments at
  `runtime/src/cuda/mod.rs:1229`, line 1265, line 1300, line 1368, and line 1410.
  Event reclamation decrements at line 1094. Host access checks the count at
  lines 570-604.
- **Illegal states.** The original Boolean could represent only zero or one.
  Reclaiming one of several shared reads cleared it while later reads remained
  in flight, permitting host mutation (the `Rc` count already prevented a
  premature free).
- **Reachable illegal states and bug.** **Reachable through the public API,
  fixed in `70cf0ec`; no current production path** (the only production
  caller, the weight loader, records one event after all its uploads).
  Two `copy_from_host_bytes_async` calls shared one source. After the first
  event completed, `as_slice()` incorrectly succeeded. The regression test at
  `runtime/src/cuda/tests.rs:335` failed before the counter fix and passes after
  it. This changes only the previously unsafe invalid transition.
- **Hot path.** Every asynchronous pinned copy and host access.

### SM06. Stream resource queues

- **Encoding and states.** `StreamInner.pending`, `in_flight`, `next_event`, and
  the stream handle at `runtime/src/cuda/mod.rs:935` encode `PendingNoEvent`,
  `RecordedInFlight`, `Reclaimed`, and `Closed`.
- **Transitions.** Submission appends resources at line 971. Event recording
  moves pending resources into the in-flight queue at line 975. Event
  synchronization reclaims through an ID at line 989. Full synchronization and
  close occur at lines 1015 and 1023.
- **Illegal states.** Out-of-order reclamation, duplicate reclamation, and a
  closed stream with pending work are representable at the field level.
- **Reachable illegal states.** None found. IDs are monotonic, the queue is
  FIFO, and close either drains or deliberately leaks resources after a failed
  synchronization to keep device work safe.
- **Hot path.** Every launch, copy, event, and reclamation. Leave unchanged.

### SM07. CUDA handle lifetimes

- **Encoding and states.** Nullable `Cell` handles on allocations, graphs,
  events, and streams represent `Live` and `Closed`. Weak stream links on events
  connect event completion to SM06.
- **Transitions.** Allocation release is at `runtime/src/cuda/mod.rs:406`, event
  close at line 862, and stream close at line 1023. Graph and graph-exec close
  paths are in the same module.
- **Illegal states.** Double close and use after close are representable as raw
  handles but guarded by null checks or driver errors.
- **Reachable illegal states.** None found in runtime-owned paths.
- **Hot path.** Event reuse is hot. Other transitions are cold per allocation or
  shape. Leave unchanged.

### SM08. Serial two-rank request lifecycle

- **Encoding and states.** `TwoRankGenerator.request0/request1`, executor
  positions, and `NativeEngine.dirty` at `runtime/src/serve/engine.rs:651`
  represent `Fresh`, `Prefilling`, `Verifying`, `PendingCommit`, `Dirty`, and
  `Released`.
- **Transitions.** Chunk verify and commit are at
  `runtime/src/executor/generate.rs:839` and line 1068. Reset is at line 1175.
  `NativeEngine::run` resets a dirty generator at
  `runtime/src/serve/engine.rs:705` and marks it dirty before generation at
  line 712.
- **Illegal states.** Dirty with a pending step, only one rank committed, and
  decode before prefill are representable through internal APIs.
- **Reachable illegal states.** An executor error can leave a partial pair.
  The serving contract deliberately marks the engine dead instead of resetting
  it. No path treats that error state as valid.
- **Hot path.** Chunks and rounds are hot. The dirty check is per request.
  Leave the serial generator and serial HTTP worker unchanged.

### SM09. Batched generator request lifecycle

- **Encoding and states.** `BatchedGenerator` has no request map. Its
  `BatchedRequest` pair plus the two executor slot states encode `Admitted`,
  `Prefilling`, `Decoding`, `PendingVerify`, `Committed`, and `Released`.
- **Transitions.** Admit and release are at
  `runtime/src/executor/generate.rs:1394` and line 1413. Prefill is at line
  1452, decode at line 1716, verify at line 1765, and failure cleanup at line
  1437.
- **Illegal states.** Cross-phase calls with a valid handle, mismatched rank
  progress, and release with a staged verify are representable by callers.
- **Reachable illegal states.** None found through the scheduler. Backend
  methods validate inputs and resolve failed steps before release.
- **Hot path.** Every prefill, decode, verify, and commit. SM01 covers the
  shared representation. Leave the orchestration unchanged.

### SM10. MTP drafter position lifecycle

- **Encoding and states.** `MtpDrafter.base_position` and the executor committed
  position at `runtime/src/executor/mtp.rs:302` represent `Fresh`,
  `TargetAbsorbed`, and `Speculative`. Batched slots use `base_positions` at
  line 520.
- **Transitions.** Absorb rewinds to base at line 450, steps and commits at line
  451, then updates base at line 452. Batched absorb does the same at lines
  695-707. Reset restores fresh at line 462.
- **Illegal states.** Base below -1, base above committed, and stale base after
  slot reuse are representable as integers.
- **Reachable illegal states.** None found. Admission resets each base, rewind
  validates the relation, and slot identity blocks stale requests.
- **Hot path.** Every target absorb and draft chain. The numeric relation is
  already compact and checked. Leave unchanged.

### SM11. Rank-0 staged verify

- **Encoding and states.** `PendingVerify` at
  `runtime/src/executor/generate.rs:1234` explicitly carries a group after rank
  0 has stepped and before rank 1, acceptance, commits, and drafting finish.
- **Transitions.** Creation is at line 1806. Serial finish is at line 1832, and
  concurrent finish plus the next stage is at line 1871.
- **Illegal states.** Wrong row counts, payloads, or drafter slots are possible
  only if construction or consumption is wrong. Fields are private.
- **Reachable illegal states.** None found. Input and output lengths are
  checked, and errors resolve both groups.
- **Hot path.** Every pipelined group. This type is already explicit. The
  optional ownership in SM12 is the part that needs work.

### SM12. Batched MTP pipeline ownership

- **Encoding and states.** `pipeline_mtp`, `pending: Option<PendingMtpGroup>`,
  and `next_fill_group` at `runtime/src/serve/engine.rs:1458` encode `Disabled`,
  `Ready`, and `Staged(group)`.
- **Transitions.** Fill takes `pending` at line 1859 and stores a group at line
  1878. Concurrent finish stores the other group at line 1944. Drain takes it at
  line 1969. Error cleanup takes and resolves it at line 1591.
- **Illegal states.** Disabled plus staged, staged group inputs changing before
  finish, and release of a staged slot are representable. Input changes already
  return an error. The scheduler prevents staged release.
- **Reachable illegal states.** None found through `BatchedScheduler`.
  **Refactor target.** The explicit state should also reject invalid direct
  transitions instead of relying only on caller discipline.
- **Hot path.** Every pipelined round and drain.

### SM13. Scheduler request phase

- **Encoding and states.** `SchedRequest { prefilled, decoding, generated,
  last_token, drafts, ... }` at `runtime/src/serve/engine.rs:2063` represents
  `Prefilling(prefilled)` and `Decoding { generated, last_token, drafts }`.
  Removal represents `Finished` or `Cancelled`.
- **Transitions.** Submit initializes prefill at line 2381. The last chunk sets
  decoding at lines 2195-2200 and 2465-2470. Decode and MTP outcomes advance at
  lines 2313-2332 and 2510-2516. Finish and cancel release at lines 2132 and
  2395.
- **Illegal states.** Prefill with generated tokens or drafts, decoding with an
  incomplete prompt or zero generated tokens, and arbitrary last-token data
  before the first token are representable.
- **Reachable illegal states.** None found. Draft-count validation catches
  malformed decoding state at runtime. **Refactor target.**
- **Hot path.** Every request in every scheduler step.

### SM14. Scheduler turn and deferred drain events

- **Encoding and states.** `prefill_turn` and `queued_events` at
  `runtime/src/serve/engine.rs:2055` encode `PrefillTurn`, `DecodeTurn`, and
  whether a cancel drain has deferred events.
- **Transitions.** Prefill selects and clears the turn at line 2431. Decode
  restores prefill preference at lines 2479 and 2483. Cancel queues drained
  events at line 2411, and the next step appends them first at line 2428.
- **Illegal states.** A decode-preferred turn with only prefill work is valid
  fallback behavior, not an error. Deferred events with no matching request are
  possible only after a logic error.
- **Reachable illegal states.** None found.
- **Hot path.** One branch per scheduler step. The Boolean is local and clear.
  Leave unchanged.

### SM15. MTP round-timing gap lifecycle

- **Encoding and states.** `MtpRoundTiming.last_round_end` at
  `runtime/src/serve/engine.rs:1276` represents `NoLiveRound` and
  `Live(last_round_end)`. Interval counters are independent measurements.
- **Transitions.** Round start accounts a gap at line 1354. Round end records
  the instant at lines 1361 and 1380. `batch_drained` clears it at line 1405.
  `take_interval` resets counters but preserves the live instant at line 1412.
- **Illegal states.** A remembered round end with no live batch would count
  idle time as a gap.
- **Reachable illegal states.** None found. Backend release calls
  `batch_drained` when the last slot leaves. The synthetic timing test covers
  an hour of idle time.
- **Hot path.** Every round and release. `Option<Instant>` is the natural
  representation. Leave unchanged.

### SM16. Serial HTTP request outcome

- **Encoding and states.** `run_job` locals `cancelled`, `decode_error`, event
  sends, and `GenerateOutcome` at `runtime/src/serve/http.rs:307` represent
  `Admitted`, `Started`, `Streaming`, `DecodeFailed`, `Cancelled`, `Finished`,
  and `EngineDead`.
- **Transitions.** Admission and `Started` occur at lines 320-339. The callback
  streams or records failure at lines 348-361. Terminal handling is at lines
  373-411. The outer worker marks engine death at line 181.
- **Illegal states.** Cancelled plus decode failure is possible during a race,
  but the explicit decode-error priority is intentional. An engine error with
  further queued work is handled by the dead-engine policy.
- **Reachable illegal states.** None that produce an invalid terminal order.
- **Hot path.** One callback per committed batch. **Do not restructure.** A
  parallel unit owns detokenization changes in this serial worker.

### SM17. Batched HTTP delivery and cancellation

- **Encoding and states.** `ActiveJob`, `DetokMsg`, the detok `states` map, and
  `DetokNotice` at `runtime/src/serve/http.rs:415` represent `Admitted`,
  `Streaming`, `Cancelling`, `Finished`, `Failed`, and `Released` across two
  threads.
- **Transitions.** Registration is at line 668. Token batches and terminal
  messages are sent at lines 817-837. Detok terminal removal is at lines
  526-590. Notice and disconnect sweeps cancel at lines 733 and 777.
- **Illegal states.** Engine-active with no detok state is valid briefly after
  a detok failure. Detok-active with no engine-active state is valid until a
  queued terminal arrives. Duplicate registration would replace state but IDs
  are unique.
- **Reachable illegal states.** None found. Unknown token or terminal IDs are
  ignored, and FIFO ordering preserves last-delta-before-finish.
- **Hot path.** Every token batch and terminal event. The message enum already
  makes the important protocol explicit. Leave unchanged.

### SM18. HTTP worker liveness

- **Encoding and states.** `WorkerHandle.dead`, `thread`, and channel closure at
  `runtime/src/serve/http.rs:105` represent `Starting`, `Running`, `Dead`, and
  `Stopped`.
- **Transitions.** Startup completes at line 188. Fatal error or panic sets dead
  at lines 181 and 895. Clean channel closure exits without setting dead.
- **Illegal states.** `dead=false` after clean thread exit is valid. Dead with
  a live thread is transient while it drains detok and exits.
- **Reachable illegal states.** None found.
- **Hot path.** Health checks only. Leave unchanged.

### SM19. Persistent tokenizer helper lifecycle

- **Encoding and states.** `PersistentTokenizer { child, writer, lines,
  container }` at `runtime/src/serve/tokenizer.rs:182` represents `Running`,
  `TransportFailed`, `Respawning`, and `Stopped`.
- **Transitions.** Spawn and respawn are at lines 196 and 208. Kill clears all
  fields at line 218. Calls retry transport failures once at line 298 and apply
  timeout handling at lines 244 and 266.
- **Illegal states.** A child without its writer or reader is representable
  during respawn, but no caller can observe the intermediate state because
  `&mut self` is required.
- **Reachable illegal states.** None found.
- **Hot path.** One call per prompt and one per detok batch. Leave unchanged.

### SM20. Window detokenizer commit boundary

- **Encoding and states.** `WindowDetokenizer { head, start, prefix }` at
  `runtime/src/serve/http.rs:221` represents `AccumulatingWindow`,
  `StablePrefixCommitted`, and `Finished`.
- **Transitions.** `push_batch` verifies and commits a segment at lines 255-290.
  `finish` performs the authoritative whole-prefix decode at line 294.
- **Illegal states.** `start` beyond the ID list or emitted text inconsistent
  with `head` would break slicing or prefix checks. IDs only append and `start`
  advances only by a verified segment.
- **Reachable illegal states.** None found. Split UTF-8 boundaries defer
  instead of forcing a commit.
- **Hot path.** One or more decodes per committed batch. The state is data, not
  competing phase flags. Leave unchanged.

### SM21. Prefix detokenizer hold-back

- **Encoding and states.** `PrefixDetokenizer.emitted` and the `finish` argument
  at `runtime/src/serve/openai.rs:429` represent `StreamingWithHoldBack` and
  `Finished`.
- **Transitions.** `push` trims trailing replacement characters while streaming
  and flushes at finish at lines 435-466.
- **Illegal states.** A push after finish is not rejected by this small type,
  but no runtime caller does it. Rewritten prefixes use the documented fallback
  rather than retracting delivered text.
- **Reachable illegal states.** None found.
- **Hot path.** Every detok batch. Leave unchanged.

### SM22. Frontend runtime delivery lifecycle (removed)

- **Encoding and states.** `Delivery::Running { started } | Cancelling` plus
  active-map removal and `worker_alive` at `runtime/src/runtime.rs:9` closely
  matches Bend's `Running`, `Cancelling`, `Released`, and worker-death model.
- **Transitions.** Submit is at line 74, cancel at line 118, worker events at
  line 159, release at line 209, and worker death at line 215.
- **Illegal states.** Dead worker with active requests is transient only inside
  the exclusive worker-death transition. Duplicate or stale events find no
  active request and are ignored.
- **Reachable illegal states.** None found. The Bend differential suite covers
  69,905 short event sequences.
- **Hot path.** Control-plane events only. Already explicit. Leave unchanged.

### SM23. Frontend lease and response-body lifecycle

- **Encoding and states.** `RequestLease.submission` and `ChannelBody.done` at
  `runtime/src/bin/sm80-frontend/main.rs:231` represent `Active`, `Completed`,
  `Failed`, and `Closed`.
- **Transitions.** Completion, failure, and channel close set done and finish
  the lease at lines 278-312. Dropping an active lease cancels at line 249.
- **Illegal states.** Done with an active lease is valid during error teardown.
  Not done with no lease is only a terminal frame being polled again, guarded
  by done.
- **Reachable illegal states.** None found.
- **Hot path.** Per SSE frame, not per executor token. Leave unchanged.

### SM24. Bend admission and reservation accounting (removed)

- **Encoding and states.** `Usage { admitted, reserved }`, `ReferencePolicy`,
  and `BendPolicy` represent the current reservation totals. There is no hidden
  request phase in the policy client.
- **Transitions.** Pure admission is in `runtime/src/policy.rs` and
  `runtime/src/bend_policy.rs`. Runtime reserve and release are at
  `runtime/src/runtime.rs:97` and line 209. Checked arithmetic is in
  `runtime/src/contract.rs:131`.
- **Illegal states.** Usage above capacity or a release larger than the
  reservation is representable as integers but rejected or trapped at the
  boundary.
- **Reachable illegal states.** None found. Differential tests cover the Bend
  policy corpus and lifecycle sequences.
- **Hot path.** Per admission and release only. Leave unchanged.

### SM25. Isolated layer-input usage

- **Encoding and states.** `LayerInputs.used` and its staged row list at
  `runtime/src/executor/mod.rs:7724` represent `NoInjections` and
  `InjectionsStaged` for the current step.
- **Transitions.** Staging sets the flag and rows at line 4320. Graph keying
  reads it at line 4016, and launch selection reads it at line 4508.
- **Illegal states.** `used=true` with no rows or stale rows from a previous
  step are representable.
- **Reachable illegal states.** None found. Staging recomputes the flag and
  rows together for each isolated call, and ordinary calls do not use the
  injection path.
- **Hot path.** Capture and isolated replay only, not production generation.
  Leave unchanged.

### SM26. Batched prefill overlap (Unit IIII, added after this inventory)

- **Encoding and states.** `PrefillOverlap::{Disabled, Ready,
  Staged(Box<PendingPrefill>)}` in `BatchedGenerator`
  (`runtime/src/executor/generate.rs`). `Staged` holds one prefill step that
  rank 0 has stepped and committed and rank 1 and the drafter have not seen.
- **Transitions.** `prefill_overlapped` takes the staged step, finishes it on a
  scoped device-1 worker while rank 0 runs the next step, and stages that one.
  `prefill_drain` takes and finishes it serially. Both leave `Ready` on error.
  `set_overlap_prefill(false)` is rejected while a step is staged.
- **Illegal states.** A decode, verify or serial prefill step, a fork, or the
  release of a staged request while a step is staged. The generator rejects
  each of them. A staged step beside a staged MTP group (SM12) is rejected by
  the backend and by `verify_rank0_stage`.
- **Reachable illegal states.** None found through `BatchedScheduler`, which
  drains before a decode turn, a fork, a cancel and a prompt's last chunk.
  `SchedPhase` (SM13) is unchanged: a request with a staged chunk is
  `Prefilling`, mid-prompt.
- **Hot path.** Every prefill step with `--pp-overlap-prefill` and
  `--max-batch` above 1. Design: `docs/pp-overlap-prefill.md`.

### SM27. Prefix cache and retained slots (Unit JJJJ, added after this inventory)

- **Encoding and states.** `PrefixCache { limit, entries, stats }` in
  `BatchedScheduler` (`runtime/src/serve/engine.rs`). Each
  `RetainedPrefix { tokens, slot }` is a backend slot in one state, `Retained`:
  committed at `tokens.len() - 1`, never stepped, no request. A request that
  still owes a copy is `SchedPhase::Prefilling { prefilled, retain_at:
  Some(position) }` (SM13), so only a prefilling request can owe one.
- **Transitions.** `submit` sets `retain_at`, and on a hit forks an entry and
  moves it to the most recently used end. `retain_prefixes` runs after every
  prefill step: at `prefilled == retain_at` it clears `retain_at` and calls
  `retain`, which releases one entry at the limit and adds the copy. A
  prefill step that carries more than one request clears `retain_at` of each
  without a copy. A failed step and
  dropping the scheduler release every entry.
- **Illegal states.** An entry whose slot is stepped or is in the request
  list; an entry forked or copied behind a staged prefill step (SM26); more
  slots held than the executors have. `BatchedMtpBackend` keeps a retained slot
  out of its pipeline groups and live count (SM12).
- **Reachable illegal states.** None found through `BatchedScheduler`. The
  copy follows a drained limit step. A hit drains the staged step first.
  `capacity()` and `retain` count entries against the `--slots` slots, and
  `sm80-serve` rejects `--max-batch` + `--prefix-cache` above `--slots`.
- **Hot path.** One lookup per ungrouped admission and one pass over the
  request list per prefill step. The pass also runs with the cache off and
  finds no request owing a copy. Design:
  `docs/prefix-cache.md`.

## Refactor scope

The behavior-preserving work targeted SM01, SM02, SM12, and SM13. These machines
are hot and previously permitted invalid combinations. SM05 is a separate bug fix.
The other entries either already have an explicit enum, use a natural optional
or counter with local validation, or are cold enough that restructuring would
add review risk without reducing a meaningful invariant.

The target shapes are:

- `SlotState::{Free, Ready, StepPending(StepKind)}` for executor slots.
- `StepKind::{Reference, GenerationDecode, GenerationPrefill}` for executor-wide
  launch selection and per-slot commit rules.
- `MtpPipelineState::{Disabled, Ready, Staged(Box<PendingMtpGroup>)}` with
  checked fill, finish, drain, and disable transitions.
- `SchedPhase::{Prefilling, Decoding}` with decode-only data carried by the
  decoding variant and a checked last-prefill-chunk transition.

No kernel launch, token order, commit order, scheduler turn, payload route, or
public serving behavior changed. Existing mock tests are the behavior pin. The
new transition tests are `slot_state_rejects_illegal_transitions` at
`runtime/src/executor/tests.rs:1374`,
`sched_request_rejects_illegal_phase_transitions` at
`runtime/src/serve/engine.rs:3229`, and
`batched_mtp_pipeline_rejects_invalid_staged_transitions` at
`runtime/src/executor/tests.rs:9233`. They cover rejected operations that the
old field-level representation could not reject as one coherent state.

## CPU measurement

**No measurable change.** Nine alternating release runs compared benchmark
commit `0b340e3` with refactor commit `42b5302`. Each process was pinned to core
8 on a 16-core host. The final load average was 6.58, so the interleaving
mattered. Each side ran the same ignored tests with this command.

```sh
cd runtime
cargo test --release ppp_ -- --ignored --nocapture
```

| Mock path | Baseline median and range | Refactor median and range | Median delta |
|---|---:|---:|---:|
| Scheduler, ns per step | 672, 659-1053 | 670, 655-977 | -0.30% |
| Two-rank executor, ns per verify | 564,917, 550,763-625,400 | 563,585, 554,735-580,340 | -0.24% |

The scheduler run completed 14,500 steps and emitted 128,000 tokens per run.
It covered batched prefill, MTP pipeline fills and finishes, drains, and all
2,000 request releases. The executor run completed 1,000 two-request verify
steps and emitted 2,000 tokens per run. Both tests checked the emitted counts
and released every admitted slot. No run failed.

The scheduler limiter was fake-backend work and allocation on one core. The
executor limiter was the mock CUDA driver, not state transitions or GPU work.
The ranges overlap and the median deltas are tiny. The correct conclusion is no
measurable CPU difference, not an improvement. These microbenchmarks do not
predict SM80 throughput. Existing `StepTiming` and `MtpRoundTiming` fields
remain the production GPU-phase measurements.

## GPU recipe for Claude

Do not run these steps in this unit. Use an approved VM131 window and the setup,
`$ENGINE`, and `$MTP` variables from `docs/batched-serving.md` stages 1 and 3.
Build the baseline and this branch separately. Run matched servers with the
same kernels and flags, and stop each server before starting the next.

The main comparison is origin/main `0403df8` against the PPP head. Also compare
PPP with `--pp-pipeline-mtp` off to detect an unexpected scheduler-only effect.

```sh
cd ~/SM80InferrenceEngine/runtime
export CARGO_HOME=$PWD/../.local/cargo RUSTUP_HOME=$PWD/../.local/rustup
export PATH=$CARGO_HOME/bin:$PATH
cargo build --release --bin sm80-serve --bin sm80-generate || exit

# Use stage 1's $ENGINE and stage 3's $MTP.
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
  --max-batch 8 --batched-prefill --pp-pipeline-mtp $MTP $ENGINE \
  > ../.local/generation/ppp-serve-b8.log 2>&1 &
server=$!
curl -fsS http://127.0.0.1:18431/health || exit
(cd .. && python3 tools/bench_suite.py \
  --base-url http://127.0.0.1:18431/v1 \
  --label native-ppp-b8 --cells decode_c1_256,decode_c8 \
  --sampling greedy-nothink \
  --output .local/generation/ppp-bench-b8.json) || exit
kill -TERM "$server"; wait "$server" || true

# c16 uses the same engine and MTP flags.
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
  --max-batch 16 --batched-prefill --pp-pipeline-mtp $MTP $ENGINE \
  > ../.local/generation/ppp-serve-b16.log 2>&1 &
server=$!
curl -fsS http://127.0.0.1:18431/health || exit
(cd .. && python3 tools/bench_suite.py \
  --base-url http://127.0.0.1:18431/v1 \
  --label native-ppp-b16 --cells decode_c16 \
  --sampling greedy-nothink \
  --output .local/generation/ppp-bench-b16.json) || exit
kill -TERM "$server"; wait "$server" || true

# Serial control. Keep the full MTP flags and do not pass batch-only flags.
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
  --max-batch 1 $MTP $ENGINE \
  > ../.local/generation/ppp-serve-b1.log 2>&1 &
server=$!
curl -fsS http://127.0.0.1:18431/health || exit
(cd .. && python3 tools/bench_suite.py \
  --base-url http://127.0.0.1:18431/v1 \
  --label native-ppp-b1 --cells decode_c1_256 \
  --sampling greedy-nothink \
  --output .local/generation/ppp-bench-b1.json) || exit
kill -TERM "$server"; wait "$server" || true
```

For ids, run the six stage-3/4 prompts sequentially and concurrently at batch 8.
Compare text and logged `generated_ids` with the baseline in both modes. The
refactor must not change ids, including near-ties. Repeat the concurrent pass
with `--pp-peer off`. Also compare `sm80-generate` short, steam, and long ids
against main.

For reset, use the stage-3 sequence against the pipelined server. Run the hash
prompt, a concurrent 2,629-token request, a concurrent aborted stream, the hash
prompt again, and eight concurrent hash prompts. Require byte-identical hash
replies and logged ids, `/health` 200 throughout, and reusable target and
drafter slots. Run the serial reset check from `docs/native-serve.md` section 4
as the `--max-batch 1` control.

Any bench error, failed request, `/health` 503, changed id list, or unfinished
request log is a failure, not a performance result. Report verify, draft, gap,
and pipeline overlap from the acceptance log. Compare them with baseline
timings before attributing a throughput change to this refactor.
