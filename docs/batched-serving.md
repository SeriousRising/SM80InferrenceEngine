# Continuous batching of concurrent greedy requests (Unit GGG, stage 1)

`sm80-serve --max-batch N` (1..=16, default 1) decodes up to N greedy
requests together. The default keeps today's path exactly: one request
at a time, MTP, full engine reset between requests
([docs/native-serve.md](native-serve.md)). Everything below describes
N > 1. CPU/mock complete; no GPU numbers yet (§GPU recipe).

## Design

Three layers, each independently testable:

- **`BatchedGenerator`** (`runtime/src/executor/generate.rs`) is the
  multi-request sibling of `TwoRankGenerator`. Where the serial
  generator owns one `request0`/`request1` pair, the batched one owns
  none up front: `admit()` acquires and zeroes one slot per rank (the
  executor's existing 16-slot pools), `prefill_chunk()` steps one
  request's chunk on both ranks and commits it (the serial chunk path,
  including the >5-row single-request prefill mode of Unit DDD), and
  `decode_step()` steps **every** listed request with one token each as
  a single flattened generation step per rank, then commits each
  request (accepted index 0) on both ranks. `release()` frees both
  slots. The PP payload covers all flattened rows in both modes: host
  mode reuses the per-request payload download `step_generation_timed`
  already does; peer mode uses the new
  `copy_peer_payload_into_inputs_batch`, which copies each request's
  rows from rank 0's `streams_a` (at the compact rows its step wrote)
  to rank 1's `inputs` at the same compact offsets the destination
  batch's staging assigns. `DecodeRequest::device_inputs` drops its
  single-request restriction and becomes all-or-none per batch (the
  inputs upload is skipped batch-wide, as its contract already said).
  An error in `prefill_chunk`/`decode_step` resolves every involved
  pending step (committing the stepped tokens via the executor's
  failed-step resolution) before returning, so every involved request
  stays releasable — no slot is ever left with a pending step.
  `TwoRankGenerator::into_batched()` converts a normally loaded serial
  generator (releasing its request pair) so `load_engine` stays the
  single construction path.

- **`BatchedScheduler`** (`runtime/src/serve/engine.rs`) drives any
  `BatchBackend` (`BatchedGenerator` in production, a deterministic
  fake in tests): FIFO submit up to capacity, chunked prefill of one
  request at a time (up to `--prefill-chunk`, default 5) **alternating**
  with batched decode steps over every decoding request, per-request
  release at EOS, the token cap, or cancel. There is no global reset:
  each request owns fresh zeroed slots from submit to release, which
  is what makes a request's ids independent of its batchmates. The
  first generated token is the final prefill chunk's next token, as in
  the serial engine.

- **Batched HTTP worker** (`serve::http::spawn_worker_batched`) is the
  same one-thread-owns-everything shape as `spawn_worker`: tokenize +
  validate + `Started` at admission (so those failures stay HTTP
  errors, before any stream), per-request `WindowDetokenizer` state
  across steps, cancel sweeps before every step (a disconnect releases
  the request's engine slots), and the same dead-engine policy — a
  scheduler step error fails every active request, sets `/health` to
  503 `engine_dead`, and stops the worker. Admission allows
  `max_batch + max_queued` in flight; requests past capacity wait in
  the job channel unadmitted (their HTTP response waits for `Started`,
  exactly like queueing behind one running request today), and the
  rest get 429 + `Retry-After: 1`. `sm80-frontend --policy bend` fronts
  it unchanged; Bend admission is untouched by this unit.

Startup (`sm80-serve`): with `--max-batch > 1`, MTP is stripped before
load (no drafter is built — batched decode is plain greedy 1 token per
request per step) and `--pp-overlap-prefill` is ignored (prefill is
serial per request); both are logged. With `--mock-engine`, the
batched worker runs the scheduler over `FakeBatchBackend`. (Later units
changed both: stage 3 keeps MTP, and since Unit IIII the batched path
honours `--pp-overlap-prefill`; see
[docs/pp-overlap-prefill.md](pp-overlap-prefill.md), "Batched path".)

## Correctness argument

Greedy decoding is position- and batch-independent at the executor
level: every kernel indexes state by slot (GDN conv/recurrent pools,
PLE state, QSA caches are per-slot; positions are per-request), so a
request's rows produce the same values whatever rows share the step —
**unless a kernel's numerics depend on the flattened row count M**.
The places M enters numerics today, all pre-existing executor
behavior, are exactly:

- cuBLASLt BF16 GEMMs: plans are cached per (M, N, K), and the
  heuristic may pick a different algorithm (tiling/split-K reduction
  order) at M = batch rows than at M = 1..5.
- W8A16 qkvz: the tuning table picks a build per M bucket, and dense
  Marlin (`--w8a16-backend marlin`) tiles at M <= 16; different builds
  round differently in the last BF16 step.
- NVFP4 MoE: Triton variant per M bucket (tuning table) and Marlin's
  own tiling; `marlin_moe_align8` grouping also changes with M.
- GDN `fused-exact` applied only at flattened M <= 5 until Unit KKK;
  it now covers every decode step (<= 5 rows per request; prefill uses
  the final-state-only builds). Unit BBB showed the two are bit-identical.

So batched-vs-solo ids are expected IDENTICAL unless one of those M
switches flips a near-tie argmax. The GPU gate (§2) is therefore:
identical ids pass; a divergence is accepted only as
`PASS_NEAR_TIE` from `tools/compare_generation.py` (both sides'
`--record-margins` gaps <= 2 BF16 steps with the same swapped pair at
the first differing token), never as a plain pass.

CUDA graphs: the graph bucket key (`GraphKey`) already contains
`batch` and `tokens_per_request` (plus layer range and the QSA host
scalars), so a 2-request decode never replays a 1-request graph — it
captures its own bucket (stage 1 capped at 32; stage 2 raises this to 256
and fixes the long-context score grid, then eager at the cap).
Unequal token counts have no bucket and stay eager, and prefill steps
are eager as before. The batched decode step is always uniform
(1 token per request), so its shape is fully keyed; a mock test
asserts both ranks' bucket counts grow when the batch grows from
1 to 2 requests. Nothing in the batched path replays a graph across
batch shapes.

## Limits (stage 1)

- **No MTP when batched.** One plain greedy token per request per
  step; expect per-request decode to look like the non-MTP rate
  (~65 tok/s single-stream equivalent per rank pair step time), with
  aggregate throughput coming from batching, not speculation.
- **Prefill is serial and alternates with decode.** One request
  prefills at a time, one chunk per scheduler step, alternating with
  one decode step: a 2,629-token prompt at `--prefill-chunk 80` takes
  33 prefill steps, during which decoding requests advance roughly
  every other step. TTFT under load and decode latency under prefill
  are both worse than an interleaved-chunk (vLLM-style) scheduler;
  chunked-prefill-into-the-decode-batch is a stage-2 candidate.
- **No `--pp-overlap-prefill`** in batched mode (logged and ignored).
  Lifted by Unit IIII: the flag now overlaps the two ranks across
  batched prefill steps
  ([docs/pp-overlap-prefill.md](pp-overlap-prefill.md), "Batched path").
- Batch composition is FIFO with no priorities, no preemption, and no
  prefix caching; a request holds its slots from admission to finish.
- Tokenization/detokenization still run on the worker thread at
  admission/emission, briefly blocking steps (unchanged from today).
- Decode batch M = active requests (<= 16): dense Marlin W8A16 covers
  M <= 16 in one call; above the W8A16 tuning buckets the manifest
  default build runs, as for any multi-request executor step.

## CPU evidence

Mock-backed, in `cargo test`:

- `executor::tests::batched_generator_*` (mock CUDA driver, real
  executor): two concurrent requests prefilled in interleaved chunks
  and decoded together produce the same per-request tokens and
  committed positions as solo runs, in host and peer payload modes;
  witnesses assert the flattened 2-row launch (`lm_argmax` grid
  [2,1,1]), two peer copies landing at compact rows 0 and 1 (or two
  payload downloads in host mode), join/leave mid-decode with slot
  reuse and double-release rejection, admission bounded at 16, an
  injected copy/download failure mid-decode leaving both requests
  releasable and the generator reusable, and CUDA-graph buckets
  splitting by batch shape. (Mock device memory reads back zeros, so
  these assert plumbing — slots, commits, copies, launches — not
  numerics; numerics are the GPU gate below.)
- `serve::engine::tests::batched_scheduler_*` (deterministic fake
  backend whose tokens are a pure function of prompt + generation
  index): three concurrent requests match solo runs token for token
  with `max_decode_batch == 3` witnessed; join and leave mid-stream
  (short request finishes while the long one continues, a third joins
  it); cancel releases its backend slot and frees capacity; an
  injected decode failure leaves every slot releasable and fresh work
  solo-identical; length caps and context validation.
- `serve::http::tests::batched_*`: three concurrent HTTP requests
  return the same text as sequential ones through the same batched
  worker; streaming + disconnect releases the slot and the server
  recovers; an engine failure gives 500 then `/health` 503
  `engine_dead`; `max_batch + max_queued` admission sheds with 429.
- `sm80-serve` args: `--max-batch` defaults to 1 (today's path,
  covered by every pre-existing serve test unchanged) and is bounded
  to 1..=16.

## GPU recipe and gates

Nothing below has been executed. Use an approved VM131 window
([docs/execution.md](execution.md)); sync and build as in
[docs/native-serve.md](native-serve.md) §GPU acceptance run, reusing
its `$CHECKPOINT`. The engine flags are the best-known set **without
MTP** (batched and solo reference runs must differ only in
`--max-batch`):

```sh
cd ~/SM80InferrenceEngine/runtime
export CARGO_HOME=$PWD/../.local/cargo RUSTUP_HOME=$PWD/../.local/rustup
export PATH=$CARGO_HOME/bin:$PATH
cargo build --release --bin sm80-serve --bin sm80-generate || exit

CHECKPOINT=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
ENGINE="--rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir $CHECKPOINT \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe \
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense \
  --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json \
  --hc-kernels fused-exact --gdn-kernels fused-exact \
  --prefill-chunk 80 --cuda-graph --pp-peer on \
  --max-context 4096 --device0 0 --device1 1 \
  --tokenizer-command ../tools/tokenize_image.sh"
GEN=../.local/generation; mkdir -p "$GEN"
```

### 1. Throughput: bench_suite c1/c8 vs vLLM's 445 tok/s

```sh
# Batched server (free the GPUs of any other sm80 process first):
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
  --max-batch 8 $ENGINE > "$GEN/ggg-serve-b8.log" 2>&1 &
curl -s http://127.0.0.1:18431/health; echo
cd ..
python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
  --label native-batched8 --cells decode_c1_256,decode_c8 \
  --sampling greedy-nothink --output .local/generation/ggg-bench-b8.json || exit
```

Report both cells' `agg=` lines. Reference points: vLLM retained
baseline `decode_c8` ≈ **445-460 tok/s** aggregate (STATUS.md
"Hillclimb on VM131": 8-way ~445-460, 16-way ~620-645) with MTP4;
native single-stream (MTP4) `decode_c1_256` was 147.5 tok/s end to
end. The batched server is non-MTP, so its `decode_c1_256` will be
slower than 147.5 (that is the MTP gap, not a batching regression);
the number that judges this unit is `decode_c8` aggregate vs both
that c1 figure (batching gain, expect ~3-5x if the step is
launch/memory-bound at these M) and vLLM's 445. Also rerun with
`--max-batch 1` (same flags minus nothing — MTP stays off only if
`--mtp` is not passed; this recipe never passes it) to isolate the
batching delta on identical non-MTP flags, and with `--pp-peer off`
to cover host payload staging. A `/health` 503, any bench `errors>0`,
or a request log line without a finish status is a fail, not a
throughput number.

### 2. Ids identity: concurrent vs solo

With the `--max-batch 8` server up, fire 4 of bench_suite's
SHORT_PROMPTS concurrently and then the same 4 sequentially through
the same server; the server log's `generated_ids=[...]` per request
must match pairwise (the recipe in native-serve.md §4 shows the log
extraction pattern; match lines to prompts by `prompt_tokens=` order
or run distinct `max_tokens` per prompt to make lines identifiable).
Then repeat the sequential four against a `--max-batch 1` server with
identical flags: batched-concurrent, batched-sequential and solo ids
must all be identical.

If any prompt diverges, do not waive it by eye. Reproduce that prompt
solo with margins in both shapes the binary can express and judge
with the near-tie rule:

```sh
cd runtime
cargo run --release --bin sm80-generate -- $ENGINE --max-tokens 256 \
  --record-margins --prompt "<diverging prompt>" \
  --output ../.local/generation/ggg-solo-margins.json || exit
```

`sm80-serve` does not record margins, so a batched-side margin pair
needs the diverging token judged from the solo margins plus the
identity of the swapped pair (batched token == solo runner-up,
`solo gap_steps <= 2`): write both id lists into the
`tools/compare_generation.py` native-vs-native report shape only if
a batched margins source exists; otherwise record the divergence
index, both ids, and the solo margin in STATUS.md and treat the gate
as FAIL until explained — an unexplained divergence is a batching
bug (slot/compact indexing), not a near-tie. The expected result is
identical ids everywhere; near-ties, if any, come only from the
M-dependent kernels listed in §Correctness.

### 3. Reset check

Same sequence as native-serve.md §4 against the `--max-batch 8`
server — hash prompt, a >2048-token prompt, an aborted stream
(`curl --max-time 1` while other requests run concurrently), hash
prompt again — with two additions: run the long prompt and the abort
**concurrently with** other short requests, and after the check fire
the hash prompt 8-wide concurrently. Every hash reply must be
byte-identical with identical logged `generated_ids`, and `/health`
stays 200 throughout. This is the slot-reuse gate: acquire must hand
each request zeroed state whatever its slot's previous occupant did.

### 4. Controls

- `--max-batch 1` (default) with the full MTP flag set from
  native-serve.md: the existing smoke + reset check + `decode_c1_256`
  bench must be unchanged from the recorded native numbers (the
  serial path is untouched code).
- layers0-3 capture control is not rerun: no kernel or serial-step
  code changed (the only executor change is the new batch peer copy
  and the `device_inputs` batch validation, both exercised above in
  peer and host modes).

## GPU results (VM131, 2026-11-04)

`.local/run-ggg.sh` (d34d5b4 binary) and `.local/run-ggg-margins.sh`; best-known
flags with `--max-batch 8` (MTP and prefill overlap dropped at startup).

- Ids: six prompts run one at a time, then all six at once. Short, poem and TCP
  are identical. Hash, steam and water diverge at token 43, 78 and 23. A solo
  `sm80-generate --record-margins` run (no MTP, same flags; its ids equal the
  solo serve ids) shows each divergence is the solo runner-up at a gap of 0, 1
  and 1 BF16 steps (steam is the known 264/279 pair). Batched GEMM shapes
  change rounding; no cross-request leak.
- Reset check: the hash reply is identical before and after a 2,629-token
  request (2.48 s; no prefill overlap in batch mode) and an aborted stream.
- `bench_suite --sampling greedy-nothink`: decode_c1_256 68.7 tok/s (decode
  median 69.9; prefill 388 prompt tok/s); decode_c8 240.5 tok/s aggregate
  (per-user decode median 32.9; prefill 155 prompt tok/s). vLLM: ~150 and
  ~445-460.

## Stage 2 (Unit HHH): decode pipelining and host-round-trip cuts

CPU/mock complete; no GPU run has been executed. Stage 2 is opt-in with
`sm80-serve --max-batch N --pp-pipeline-decode` (N > 1). The flag is ignored
at `--max-batch 1`; `sm80-generate` does not accept it. Without the flag the
stage-1 schedule and per-rank kernel shapes remain unchanged.

### Design and limits

- Each multi-request decode call splits its input order into stable group A
  (the first `ceil(N/2)` requests) and group B (the remainder). A scoped
  worker owns rank 1. Rank 0 steps A, then rank 1 steps A while rank 0 steps
  B; rank 1 then steps B. A request changes group only between calls, so a
  join, leave, or cancellation cannot move it within an in-flight step.
- Host payload mode transfers owned host vectors to the worker. In peer mode
  both groups share rank 0's `streams_a` row 0 and rank 1's `inputs` offset 0
  rather than owning separate contiguous regions. The worker records a
  completion event after group A's copy on rank 1's stream; rank 0 enqueues
  `cuStreamWaitEvent` on that exact event before B's first launch reuses the
  shared payload allocation. Joining the scoped worker drains group B before
  the next decode, prefill, release, or cancellation.
- `commit_many` validates every entry before any restore. Since the batched
  commit restore (2026-11-09) it issues one `gdn_restore_conv` launch per GDN
  pool for all of its decode entries, with the (slot, accepted) pairs packed
  into two 64-bit launch scalars, in place of one strided copy per request and
  pool. It uploads nothing and returns without synchronizing: the restores are
  ordered on the rank's stream ahead of the next step. The unread device
  position buffers and their upload are gone; positions are host state. Prefill
  entries launch nothing and the PLE history stays one copy per request. An
  older kernel directory fails at load with a rebuild message.
  `tests/test_gdn_kernels.py --gpu --manifest <built dir>/manifest.json` compares
  the built cubin's device output with a NumPy model of the strided copies.
  The `commits` columns of the serving log now time the enqueue only, so judge
  a commit change by step wall time and tok/s. Both serial and pipelined decode still delay commits until
  every group has stepped.
- Rank 1 downloads the compact argmax rows of an executor step in one copy.
  Thus serial decode has one argmax read per call and pipelined decode has one
  per group. Single-request non-MTP generation keeps its old last-row-only
  read; MTP still downloads every row and its multi rows. (Since 2026-11-09
  a batched MTP decode round downloads no multi rows: rank 1 keeps them on
  device and the drafter norms them there with `mtp_hidden_norm`. See
  "Device hidden norm" in `docs/mtp.md`. Prefill still downloads them.)
- CUDA graph accounting records replayed and eager decode steps per batch size;
  prefill is excluded. `sm80-serve` logs the counts and free device memory on
  both ranks on engine shutdown. Only graphed decode uses a fixed context-sized
  QSA score grid past the top-k budget (extra tiles return from the existing
  per-row position mask), so graph keys stop changing every four positions;
  non-graph runs and prefill keep the visible-sized grid. Attention split factors
  and their numerics are unchanged. The graph budget rises from 32 to 256
  buckets per executor; new shapes run eagerly at that cap or when free device
  memory is below 1 GiB.

The worker is scoped to one decode call, not a persistent cross-call double
buffer: rank 0 is idle while rank 1 runs group B. The expected rank-work
bound is three group times instead of four for balanced groups, before host
savings. Prefill still alternates with decode and always drains the pipeline
first, so newly admitted requests pay the existing serial-prefill latency;
there is no prefill/decode overlap in stage 2. Different A/B group sizes can
also change GEMM numerics relative to the full stage-1 batch.

### CPU evidence

Mock tests compare pipelined and unpipelined per-request ids and committed
positions for 2 through 6 requests in host and peer modes, with a leave and a
join mid-stream. A four-request matrix checks rank-0 embedding bytes, both
ranks' request slots and staged token ids, and per-request host payload rows
in every host/peer and serial/pipelined combination. Destination-and-length
mock download matching allows those fixtures to interleave across pipeline
threads. Other witnesses cover the exact peer copy event/stream/wait order,
one argmax copy, one commit restore launch per GDN pool with its packed
(slot, accepted) pairs, all-or-nothing `commit_many` validation, low-memory eager fallback, prefill
counter exclusion, long-context graph replay, and injected host/peer failures
leaving every request releasable. Existing scheduler cancel and HTTP
disconnect tests are unchanged and still pass. The full gates pass: Rust 265
passed/13 ignored in the library (318/17 across all suites), Python 159/18,
and fmt/clippy clean.

### GPU recipe and gates (not run)

Use an approved VM131 window and the `$ENGINE` environment above. Build the
HHH binary, then run both modes against the same prompts and flags. Each
server must be stopped before the next launch; keep the logs for generated
ids and graph counters.

```sh
cd ~/SM80InferrenceEngine/runtime
for mode in off on; do
  extra=""
  [ "$mode" = on ] && extra="--pp-pipeline-decode"
  cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
    --max-batch 8 $extra $ENGINE > "$GEN/hhh-serve-${mode}.log" 2>&1 &
  server=$!
  curl -fsS http://127.0.0.1:18431/health || exit
  (cd .. && python3 tools/bench_suite.py \
    --base-url http://127.0.0.1:18431/v1 \
    --label native-hhh-${mode} --cells decode_c1_256,decode_c8 \
    --sampling greedy-nothink \
    --output .local/generation/hhh-bench-${mode}.json) || exit
  kill -TERM "$server"; wait "$server" || true
done
```

Required gates:

1. Report `decode_c1_256` and `decode_c8` aggregate tok/s **with and without**
   `--pp-pipeline-decode`; compare with stage 1's 68.7 and 240.5 tok/s and
   vLLM's ~445 tok/s c8. Any bench error, failed request, or `/health` 503 is
   a failure, not a throughput result. Inspect both shutdown logs for
   per-batch replay/eager counts; steady-state uniform decode shapes must
   replay after capture, including past 2,048 QSA positions.
2. Repeat the six-prompt solo/concurrent ids check in both modes against the
   stage-1 (`50d09a1`) output. **Off must be bit-identical to stage 1**:
   commit and download changes are scheduling only. **On** must be identical
   except at a proven `PASS_NEAR_TIE` caused by the per-group M change; an
   unexplained divergence is a routing/state bug. Repeat the ids check with
   `--pp-peer off` to cover host staging.
3. Run the stage-1 reset sequence (hash, concurrent 2,629-token request,
   concurrent aborted stream, hash again, then eight concurrent hashes) in
   both modes. Every hash reply and logged id list must match, all slots must
   be reusable, and health must stay 200. Finally run the default
   `--max-batch 1` full-MTP smoke/control to confirm it is unchanged.

## Stage 2 GPU results (VM131, 2026-11-04)

`.local/run-hhh.sh` (6426395) and `.local/run-hhh2.sh` (537f34c), `--max-batch 8`.

| build / mode | decode_c1_256 | decode_c8 aggregate | c8 per-user decode |
|---|---|---|---|
| GGG stage 1 (50d09a1) | 68.7 | 240.5 | 32.9 |
| HHH, no flag (6426395) | 68.8 | 250.6 | 33.8 |
| HHH, no flag (537f34c) | 69.0 | 252.5 | 34.1 |
| HHH, `--pp-pipeline-decode` (537f34c) | 69.0 | 226.0 | 30.9 |

- `sm80-generate` steam (256) and long-prompt ids are identical to main.
- Solo replies equal GGG's solo replies on all six prompts in every mode;
  concurrent replies differ only where batch composition changes (see the
  stage-1 near-tie analysis).
- Reset check passes with the flag (hash reply identical around a 2,629-token
  request and an aborted stream).
- Graph counters (pipelined, rank 0): b1 3,752 replays / 11 eager, b2 703/10,
  b3 678/10, b4 3,390/10; free device memory ~20.7 GiB (rank 0) and ~19.5 GiB
  (rank 1) after the run.

Why pipelining loses here: one decode step at M = 4 rows costs about the same
as at M = 8 (weights are read once per step either way), so two half-batch
steps per rank per round double the weight traffic and cancel the overlap.
Pipelining can only pay off when each group alone is large enough that step
time grows with M. Keep `--pp-pipeline-decode` off; batched MTP verify
(1 + k rows per request per weight read) is the next throughput lever.

## Stage 3 (Unit III): batched MTP speculative decoding

CPU/mock complete; no GPU run has been executed. `sm80-serve --max-batch N
--mtp K` (N > 1) now keeps MTP: the drafter loads exactly as at `--max-batch
1` (this supersedes stage 1's startup stripping described above), and decode
rounds verify 1 + K rows per request in one flattened step per weight read —
the lever the stage-2 result pointed at. Without `--mtp`, batched serving is
stages 1+2 unchanged. `--max-batch 1` and `sm80-generate` are untouched.
`--pp-pipeline-decode` with MTP is ignored with a log line (verify rounds
run serially until stage 7's `--pp-pipeline-mtp`); without MTP it works
as in stage 2.

### Design

Same three layers, extended:

- **`BatchedGenerator::verify_step`** (`runtime/src/executor/generate.rs`)
  is the batched form of `TwoRankGenerator::verify_round`: every decoding
  request contributes `[current, drafts...]` (1 + K rows, K uniform across
  the batch) to one flattened generation step per rank — N · (1 + K) rows,
  40 at N=8/K=4, at most `MAX_FLAT_ROWS` = 80. The PP payload covers all
  rows in host and peer (`copy_peer_payload_into_inputs_batch`) modes.
  Each request's drafts are greedily accepted against its own rank-1
  per-row argmax (`head_multi`), and both ranks commit that request
  through its own accepted count via `commit_many`, so the existing
  per-slot MTP rollback snapshots (GDN conv/recurrent, PLE) restore
  exactly the state a plain chunk of `[current, accepted drafts...]` would
  leave, per slot independently. `prefill_chunk_mtp` adds rank 1's
  per-token multi rows to the serial prefill chunk for the drafter absorb
  (and errors when they are missing rather than absorbing nothing). The
  error contract is stage 1's: a failed verify resolves every involved
  pending step before returning.
- **`BatchedMtpDrafter`** (`runtime/src/executor/mtp.rs`) is the
  multi-slot form of `MtpDrafter` over the same layer-48 executor: each
  served request admits its own drafter slot with its own `base_position`
  and identical rewind semantics (MtpDrafter::into_batched converts a
  normally loaded drafter). Drafting flattens across requests instead of
  one drafter call per request: the absorb step is one generation step
  holding every request's `accepted + 1` new rows (eager when the counts
  differ per request, graphed when they are uniform), and each chained draft position is one
  flattened 1-row-per-request step. Prefill absorb stays single-request,
  keeping the 80-row prompt-chunk allowance.
- **`BatchedMtpBackend`** (`runtime/src/serve/engine.rs`) pairs the two
  behind the scheduler's `BatchBackend`: admission takes a target pair
  plus a drafter slot (a failed drafter admit releases the target pair);
  prefill chunks run `prefill_chunk_mtp` and absorb into the request's
  drafter slot, drafting the first round on the last chunk; an MTP round
  is one `verify_step` plus one `draft_next_round` across every decoding
  request (next drafts are drafted for all, discarded for requests the
  round finished). The scheduler keeps each request's drafts with the
  request, emits each round's tokens truncated at the cap and first EOS
  (the serial engine's rule), reserves max(K, 2K - 2) speculative positions
  in context validation (the finishing round's wasted draft chain; the
  serial `--max-batch 1` path reserves K), and releases drafter + target slots together at finish,
  cancel, or disconnect. Acceptance counters accumulate per
  request-round and log every 256 rounds (`mean accepted`, `mean emitted`
  tokens/round) in the serve log.
- CUDA graphs: verify steps are uniform (batch N, 1 + K rows) and draft
  chain steps are uniform (N, 1 row), so both key into their own buckets
  under the existing (batch, tokens-per-request) key, 256-bucket cap and
  1 GiB free-memory floor; absorb steps (uneven rows) and prefill stay
  eager, as before.

Correctness is the serial MTP argument per request — greedy acceptance is
lossless up to numerics — plus stage 1's M-dependent-numerics caveat at the
new flattened row counts (up to M = 80 on the target, M = N on the drafter
chain): batched-MTP ids must equal the same request's non-MTP greedy ids,
else diverge only at a proven 1-step near-tie (§Correctness argument).

Limits: draft count is uniform across the batch (one K for every request);
an uneven absorb step runs eager (uneven rows cannot capture); next-round
drafts are computed for requests that finish in the same round (one wasted
draft round per finished request, which is why validation reserves
max(K, 2K - 2) positions); the two target ranks still run serially inside
verify; prefill alternates with rounds as in stage 1. Stage 6 wires Unit
PP's rank-0 host-row prefetch into drafting.

### CPU evidence

Mock-backed, in `cargo test`:

- `executor::tests::batched_mtp_verify_*`: three requests in one verify
  step accept 0, 4 and 2 drafts against queued per-row argmax (host and
  peer), committing each slot to prefill + accepted + 1 on both ranks,
  with a flattened 15-row `lm_argmax` witness and per-request peer copies;
  a second round runs on the rolled-back state. The routing test asserts
  each slot's staged `[current, drafts...]` rows on both ranks, the
  row-to-request map, and per-request payload rows (host uploads) or peer
  copy offsets. Injected copy/download failures leave every request
  releasable and the generator reusable; the (batch 2, 5 rows) verify
  shape captures its own graph buckets.
- `executor::tests::batched_mtp_drafter_*`: two slots absorb uneven row
  counts in one flattened step, draft a round with different accepted
  counts, and rewind independently (absorbing one slot never moves the
  other's base/committed positions); a released slot re-admits fresh; an
  injected download failure leaves both slots releasable.
- `executor::tests::batched_mtp_backend_*`: the full stack (real
  generator + drafter on the mock driver): chunked prefill absorb, one
  verify round (accepts 4 and 2), per-slot target and drafter positions,
  acceptance stats (2 rounds, 6 accepted, 8 emitted), and an injected
  failure after which both slots release — no pending step on any of the
  three executors.
- `serve::engine::tests::batched_mtp_*` (fake backend whose tokens are a
  pure function of prompt + generation, whose drafts are the true prefix
  then a certainly-wrong token, and which rejects any slot presented with
  another slot's drafts or current token): for 2..=6 concurrent requests,
  batched MTP output equals per-request single-request MTP and equals
  plain non-MTP greedy; accepted counts cover 0..=4; per-slot committed
  positions advance by exactly accepted + 1; join mid-stream really
  batches rounds (`max_mtp_batch` 2); cancel releases and frees capacity;
  an injected round failure leaves every slot releasable and fresh work
  solo-identical; caps truncate inside a round and validation reserves
  the draft positions. `fake_mtp_backend_rejects_other_slots_*` pins the
  fake as the cross-request mutation oracle directly.
- `serve::http::tests::batched_mtp_concurrent_*`: concurrent HTTP text
  equals sequential text (and usage counts) through the MTP fake,
  including streaming.
- Mutation checks run during development (reverted after): swapping two
  requests' drafts in the scheduler fails the join test with the fake's
  "not this slot's drafts"; committing accepted + 1 in `verify_step`
  fails the executor position asserts ((4,4) vs (3,3)) and the backend
  test; rotating verify token rows across requests fails the routing
  test.

### GPU recipe and gates (not run)

Approved VM131 window, `$ENGINE` from §GPU recipe above plus the MTP flags
(best-known set from docs/native-serve.md). Build this branch, then:

```sh
cd ~/SM80InferrenceEngine/runtime
MTP="--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json"
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
  --max-batch 8 $MTP $ENGINE > "$GEN/iii-serve-b8-mtp4.log" 2>&1 &
server=$!
curl -fsS http://127.0.0.1:18431/health || exit
(cd .. && python3 tools/bench_suite.py \
  --base-url http://127.0.0.1:18431/v1 \
  --label native-iii-b8-mtp4 --cells decode_c1_256,decode_c8 \
  --sampling greedy-nothink \
  --output .local/generation/iii-bench-b8-mtp4.json) || exit
kill -TERM "$server"; wait "$server" || true
```

Required gates:

1. Throughput: report `decode_c1_256` and `decode_c8` aggregate tok/s
   against stage 2's 69.0 / 252.5 (no MTP) and vLLM's ~445 c8; the same
   server log's `batched MTP acceptance` lines give mean accepted per
   round and mean emitted tokens/round — expect the single-stream
   regime (~2.4-2.6 accepted, ~3.4-3.6 emitted), and aggregate c8 rising
   by roughly mean-emitted over the non-MTP row count. Any bench error,
   `/health` 503, or unfinished request log line is a failure. Also
   check the periodic graph-counter lines: steady-state verify (b8 at 5
   rows) and draft-chain shapes must replay after capture; absorb steps
   staying eager is expected.
2. Ids: the six prompts solo vs all-concurrent on the `--max-batch 8
   --mtp 4` server (stage-1 §2 procedure), and solo against
   `--max-batch 1` with the same MTP flags, and against non-MTP greedy:
   identical everywhere, else only a proven 1-step `PASS_NEAR_TIE` (solo
   margins via `sm80-generate --record-margins`, both with and without
   `--mtp 4`). An unexplained divergence is a slot/routing bug. Repeat
   the concurrent pass with `--pp-peer off`.
3. Reset: the stage-1 §3 sequence on the MTP server (hash, concurrent
   2,629-token request, concurrent aborted stream, hash again, eight
   concurrent hashes) — byte-identical replies and ids, health 200,
   every slot (target and drafter) reusable.
4. Controls: `--max-batch 8` without `--mtp` reproduces stage 2's 252.5
   row (same binary, MTP flags dropped); `--max-batch 1` with the full
   MTP flag set reproduces the recorded single-stream numbers and ids;
   `sm80-generate` steam/long ids identical to main. `--pp-pipeline-decode`
   with `--mtp 4` logs that it is ignored and still serves correctly.

## Stage 3 GPU results (VM131, 2026-11-04)

`.local/run-iii.sh` (11fd615 binary; later commits change validation, tests
and docs only) and `.local/run-iii-margins.sh`; `--max-batch 8 --mtp 4`.

- `bench_suite --sampling greedy-nothink`: decode_c1_256 142.1 tok/s (decode
  median 143.1), decode_c8 308.1 tok/s aggregate (per-user decode median 53.3,
  range 34.5-66.4; prefill median 130 prompt tok/s). Without MTP (stage 2):
  69.0 and 252.5. vLLM: ~150 and ~445.
- Acceptance logged by the server: 2.27 of 4 drafts, 3.27 tokens per
  request-round (5,888 request-rounds).
- Ids: solo MTP vs plain greedy (GGG solo) identical on short and TCP; hash
  (token 43, gap 0), steam (token 78, gap 1), poem (token 27, gap 1) and water
  (token 47, gap 0) diverge where MTP's 1+K-row verify picked the plain run's
  runner-up.
- Reset check passes (hash reply identical around a 2,629-token request, 2.83 s,
  and an aborted stream).
- Graphs replay in steady state (rank 0: b1 1,215 replays / 11 eager, b8 393+).

Per-user decode is now close to vLLM; the aggregate gap is the ramp: requests
prefill one at a time, alternating with decode rounds, so late arrivals start
decoding late. Batched prefill admission is the next lever.

## Stage 4 (Unit JJJ): multi-request prefill admission

CPU/mock and Triton-interpreter complete; GPU pending Claude. `sm80-serve
--max-batch N --batched-prefill` (N > 1, default off) packs waiting requests
into one flattened prefill step instead of always prefilling one request per
scheduler turn. Without the flag the stage-1/3 serial-prefill calls are
unchanged. `--max-batch 1` ignores the flag with a log line, and
`sm80-generate` does not accept it.

### Design and limits

- On each prefill turn the scheduler walks waiting requests FIFO. Each gives
  up to `--prefill-chunk` rows, truncated at the request's remaining prompt
  and the 80-row step budget. A partial final contribution is allowed. A
  single 80-row chunk therefore takes exactly today's single-request path;
  longer prompts continue on later prefill turns, still alternating with
  decode/MTP rounds.
- `BatchedGenerator::prefill_chunks` runs one eager step per rank with
  explicit final-state-only prefill semantics even when every request has at
  most five rows (including under `--gdn-kernels fused-exact`, whose fused
  decode kernels are skipped in prefill steps; review fix). Host and peer payloads cover all compact rows. Every
  request's next token is its own last argmax row, and all chunks commit
  whole through one `commit_many` per rank. No prefill CUDA graph is created.
- GDN sequential prefill already indexes `cu_seqlens` per request, QSA uses
  `token_request`/per-request slots, and the deferred ring write keeps only
  each request's last RING rows. `ple_final_history` was the remaining
  single-sequence kernel: its first grid axis is now request B and it reads
  that request's state index and query bounds. Both sequential and chunked
  GDN prefill work on the flattened batch; their numerics are unchanged.
- `BatchedMtpBackend::prefill_chunks` builds each request's absorb ids from
  its intra-chunk successors plus `next_first`, or its greedy next token on
  the last chunk. The drafter rewinds and absorbs every request in one
  flattened eager prefill step, then only requests needing a first draft
  chain further flattened steps from their own absorb's last row.
- Errors resolve every involved pending step on the target ranks or drafter
  before returning, so cancel/release cannot wedge a slot. The existing
  non-MTP batching, serial prefill, `--max-batch 1`, and `sm80-generate`
  paths do not call the new explicit-prefill entry points.

Only flattened GEMM M is intended to change numerics relative to solo
prefill. As in stage 1, generated ids must match the stage-3 output or differ
only at an explained one-step near-tie. The flag remains opt-in until the
throughput and correctness gates below are measured.

### CPU evidence

Mock tests cover solo-versus-batched next tokens, committed positions and
PLE n-gram context in host and peer modes; distinct token rows, compact
payloads, query bounds, QSA positions and next-token routing; whole-chunk
`commit_many`; short and long mixed prompts; join during decode; cancel
mid-prefill; and injected target/drafter failures with clean release and
reuse. The full-stack drafter test byte-compares each request's glue against
`MtpGlue::prepare`, including `next_first` versus greedy absorb and the
subsequent draft chain. Scheduler fakes additionally witness exact 80-row
FIFO packing, one 90-token request, and unchanged serial scheduling with the
flag off.

Interpreter tests compare flattened prefill directly with the same chunks
prefilled alone. GDN checks exact outputs and complete conv/recurrent pools
at B=3/T=10 and B=2/T=80; PLE checks exact per-request final history at
B=3/T=12 and B=2/T=80 in fresh interpreter processes; QSA checks exact Q
and index rows, K/V, compressed caches and deferred rings at B=2/T=80.

Four deliberate cross-request mutations were caught and reverted: reusing
request 0's target rows (payload row-count failure), rotating scheduler
outcomes (fake's wrong-slot last-output error), ignoring `next_first`
(byte-level glue mismatch), and forcing PLE request 0 (interpreter history
mismatch). Rust 345 passed/17 ignored across all suites, Python 160
passed/19 skipped, fmt/clippy clean; all three interpreter commands pass.

### GPU recipe and gates (not run)

Use an approved VM131 window and the stage-1 `$ENGINE` plus stage-3 `$MTP`
environment above. Rebuild the changed kernels and run their device tests
first; do not use an old manifest:

```sh
cd ~/SM80InferrenceEngine
python3 tools/build_kernels.py --set layer0 --out /tmp/jjj-layer0 || exit
cp /tmp/jjj-layer0/manifest.json docs/kernels-layer0.manifest.json
python3 tools/build_kernels.py --set qsa --out /tmp/jjj-qsa || exit
cp /tmp/jjj-qsa/manifest.json docs/kernels-qsa.manifest.json
python3 tests/test_gdn_kernels.py --gpu || exit
python3 tests/test_ple_kernels.py --gpu || exit
python3 tests/test_qsa_kernels.py --gpu || exit
cd runtime
MTP="--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json"
```

Run matched A/B servers with the same binary, prompts and flags. Report
`decode_c1_256` and `decode_c8` in both modes against stage 3's 142.1 and
308.1 tok/s and vLLM's ~445 c8. `errors=0`, finished request logs and health
200 are mandatory; also record per-user decode and prefill medians so the
ramp improvement is visible.

```sh
for mode in off on; do
  extra=""
  [ "$mode" = on ] && extra="--batched-prefill"
  cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
    --max-batch 8 $extra $MTP $ENGINE > "$GEN/jjj-serve-${mode}.log" 2>&1 &
  server=$!
  curl -fsS http://127.0.0.1:18431/health || exit
  (cd .. && python3 tools/bench_suite.py \
    --base-url http://127.0.0.1:18431/v1 \
    --label native-jjj-${mode} --cells decode_c1_256,decode_c8 \
    --sampling greedy-nothink \
    --output .local/generation/jjj-bench-${mode}.json) || exit
  kill -TERM "$server"; wait "$server" || true
done
```

Required correctness gates:

1. Repeat the six-prompt solo-versus-concurrent ids check in both modes
   against stage 3, with `--max-batch 8 --mtp 4`. Off must reproduce stage
   3. On must be identical or differ only at a documented one-step near-tie;
   an unexplained divergence is a prefill routing/state failure. Repeat with
   `--pp-peer off` to cover host payloads.
2. Run the stage-3 reset sequence with the flag: hash prompt, concurrent
   2,629-token request, concurrent aborted stream, hash again, then eight
   concurrent hashes. Replies and logged ids must be byte-identical and all
   target/drafter slots reusable.
3. Controls: without `--batched-prefill` reproduce stage 3; `--max-batch 1`
   with the full MTP flags reproduces the single-stream smoke and ids;
   `sm80-generate` short/steam/long outputs are unchanged. Prefill graph
   counters must show no captured prefill shapes, while steady-state verify
   and draft-chain graphs continue to replay.

Do not make batched prefill the default until A/B timing improves the c8
ramp without a c1 regression, all ids/reset gates pass, and the PLE/GDN/QSA
device tests pass on SM80.

## Stage 4 GPU results (VM131, 2026-11-04)

`.local/run-jjj.sh` (9f239f8 binaries; c8649a9 only changes small fused-exact
prefill steps, which these prompts never produce), `--max-batch 8 --mtp 4`.

- Device kernel tests (`--gpu`): PLE multi-request final history b3/t12 and
  b2/t80, GDN multi-request states+outputs b3/t10 and b2/t80, QSA multi-request
  cache+index+outputs b2/t80 all exact against solo prefill.
- `sm80-generate` steam (256) and long-prompt ids identical to main.
- Paired benchmarks on one build:

| mode | decode_c1_256 | decode_c8 aggregate | c8 per-user decode | prefill median |
|---|---|---|---|---|
| no `--batched-prefill` | 141.0 | 303.9 | 51.3 | 153 |
| `--batched-prefill` | 143.2 | 314.0 | 50.7 | 164 |

- Solo replies equal Unit III's on all six prompts in both modes; the reset
  check passes; acceptance 3.30 tokens per request-round.

The ramp was a small part of the gap. A batch-8 MTP4 verify round (40 rows)
takes ~65 ms against ~23 ms for one request's 5 rows, and per-user rates span
34-64 tok/s, so the slowest users set the aggregate. Next: a per-family profile
of the 8x5 verify step (MoE touches most experts at M = 40).

## Stage 5 (Unit MMM): detokenization and SSE delivery off the engine thread

Measured before this unit (SM80, `--max-batch 8 --mtp 4 --batched-prefill`,
best-known flags, round timing from f09e90b): per round call of ~6.2 requests,
verify 43 ms, draft 6.7 ms, **gap to next round 12 ms** (f09e90b's
cumulative formula, which also counted idle time between batches, so this
figure is an upper bound; the throughput numbers are unaffected). The gap was
`run_batched_loop` detokenizing on the engine thread: one synchronous JSON
round trip to the tokenizer helper per generated token, ~20 per round,
between GPU rounds. Matched `greedy-nothink` against vLLM: native c8 336.1
tok/s aggregate (per-user decode median 55.7) vs vLLM 468.0 (76.5); c1 142.4
vs 144.8.

### Design and limits

`spawn_worker_batched`'s factory now returns two tokenizer instances:

- **Admission tokenizer (engine thread).** `admit_job` still encodes the
  prompt synchronously — one `encode_chat` per request, before `Started`
  and engine submission, exactly as before. That cost was never per-token
  or per-round; keeping it inline preserves the
  tokenizer-failure-is-an-HTTP-error-before-`Started` contract. An admission
  burst still sits between rounds (one encode per *new* request, bounded by
  `--tokenizer-timeout-secs`).
- **Detokenization tokenizer (its own thread).** A second helper process
  (native) or second mock, moved to the detok thread at worker startup.
  The engine thread never calls `decode`.

The engine thread forwards over one FIFO `std::sync::mpsc` channel
(`DetokMsg`): `Register` at admission (event sender, prompt-token count,
inflight lease), one `Tokens` message per request per scheduler step
carrying *all* of that step's tokens for the request (so one
`WindowDetokenizer::push_batch` per request per step — at most a 32-id
window decode, the grouping `run_job` uses per engine batch, not the
per-token `push_batch` calls the old synchronous batched loop made), then
exactly one terminal:
`Finish` (final whole-prefix decode; tail `Delta` then `Finished`),
`Abort` (engine cancel sweep saw the disconnect flag), or one `FailAll`
listing every engine-active id on the fatal path. The engine thread sends
every step's `Tokens` batches before that step's `Finish` messages, and
the FIFO channel preserves per-request order end to end, so `Finished`
(and its usage counts) always follows that request's last `Delta`. A
`FailAll` queued after a request's `Finish` does not fail it — the state
is already gone — matching the synchronous loop, which flushed a finish
before the next step could fail.

The detok thread owns the per-request ids, `WindowDetokenizer`, event
sender and inflight lease; the engine thread keeps only (id, cancel flag).
Semantics are deliberately unchanged:

- Concatenated streamed text is byte-identical: one `push_batch` per
  request per step plus one final `finish`, so under MTP one SSE delta
  can carry a whole round's tokens — the deltas are coarser than the old
  per-token grouping, but they concatenate to the same text. Same
  U+FFFD hold-back via `PrefixDetokenizer`, EOS still decodes to nothing,
  stop/length reasons and usage/completion counts come from the same ids.
- A decode failure fails only that request (`Failed` from the detok
  thread) and a failed `Delta` send (client gone) drops it; both post a
  `DetokNotice`, and the engine thread releases that slot with
  `engine.cancel` on its next sweep (before the next step). The HTTP
  disconnect flag sweep also still runs every loop, so disconnects cancel
  promptly by whichever path fires first; the other is a no-op.
- An engine error is still fatal for every active request and marks the
  server dead (`/health` 503); only the delivery now goes through the
  detok queue so already-queued deltas precede the failure.
- Admission (queue + 429), reset, `--max-batch 1` (serial worker,
  untouched by this unit; Unit QQQ stage 8 later gives it the same
  detok thread) and `sm80-generate` are unchanged.

Shutdown: the worker drops the `DetokMsg` sender after the engine loop
ends (clean channel close, fatal error, or panic), the detok thread drains
queued finishes/failures and exits, and the worker joins it. The join
waits out the whole drain, not one decode: each queued `Tokens`/`Finish`
can cost one decode, each bounded by the helper's read timeout (default
30 s), and a helper that keeps wedging (killed and respawned after every
timeout) can make every one of those decodes take the full timeout — so
the worst case is roughly (queued decode calls) × 30 s.

Limits: the channel is unbounded, so a detok thread that lags the engine
queues token batches in memory (bounded by total completion tokens across
in-flight requests, each capped by `max_tokens`); there is one detok
thread for the whole batch, so total decode IPC throughput (~20 calls per
round before, now ~1 per request per round plus window commits) is serial
— per-request ordering needs no more. Admission encodes remain on the
engine thread (above). The per-request log line is now printed by the
detok thread at the request's terminal; its fields are unchanged.
`total_ms` now includes any detok queue lag.

### CPU evidence

All mock-backed (`MockTokenizer`, plus the new `ControlledMockTokenizer`
whose shared `DetokControl` can gate `decode` shut, delay it, or fail it
on a chosen token id; `decode_started` counts calls *before* the gate so a
test can prove a decode is blocked):

- `detok_thread_routes_per_request_and_orders_finish_after_last_delta`:
  two requests, tokens interleaved one at a time with multi-byte UTF-8
  split across messages and one request ending on a truncated lead byte
  (held-back U+FFFD delivered as the final tail delta): each receiver's
  deltas concatenate to exactly its own text, `Finished` carries its own
  prompt/completion counts and reason, and no `Delta` follows `Finished`.
- `batched_engine_keeps_stepping_while_detok_blocked`: gate shut,
  scheduler batch 1. Request A streams; once the detok thread is blocked
  in `decode`, request B is still admitted (`200`) — only possible if A
  finished generating and freed the only slot while detokenization was
  stuck. After the gate opens both streams complete with identical text.
- `batched_slow_detok_concurrent_text_and_usage_match_sequential`:
  25 ms per decode, MTP-2 fake rounds; concurrent text and usage equal
  the sequential run for three prompts.
- `batched_detok_error_fails_only_that_request`: decode fails on a token
  byte unique to one of two concurrent replies; that request gets the
  same status the synchronous path gave (400 helper error after
  `Started`), the other completes byte-identical, the engine is not dead,
  and the failed request succeeds once the failure clears (slot freed).
- Existing batched tests now exercise the async path unchanged:
  concurrent == sequential (plain and MTP), disconnect frees slots and
  the server recovers, capacity + queue then 429.
- `batched_engine_failure_marks_engine_dead_503` still passes: the fatal
  error is delivered through the detok queue, `/health` goes 503, later
  requests get 503.
- Review-fix round: `batched_concurrent_requests_decode_together_in_one_step`
  (and the MTP concurrent test, retuned to whole-prompt chunks +
  batched prefill) — the fake backend counts decode steps carrying
  more than one request and the tests assert that count is nonzero, so
  the concurrent text/usage assertions cover a step that carries
  several requests' tokens at once. With the original 2-token prefill
  chunks against long fake prompts no two requests ever decoded in the
  same step.
- Review-fix round: `detok_notice_cancels_never_finishing_request_after_decode_failure`
  drives `run_batched_loop` directly against a fake `BatchedEngine`
  that records `cancel(id)` and never finishes; after a decode failure
  the request leaves the engine only via the notice sweep's
  `engine.cancel` (its client cancel flag is never set).
  `cancel_sweep_failure_still_aborts_the_removed_request` covers
  `engine.cancel` itself failing in the disconnect sweep: the removed
  request now gets `DetokMsg::Abort` before `fail_all`, so it always
  sees a terminal event.
- Review-fix round: the engine-death test asserts the 500 body carries
  the engine's own message, and
  `batched_engine_failure_streaming_sends_sse_error_after_deltas`
  asserts the SSE error event with that message arrives after the
  queued content deltas and no finish/`[DONE]` follows.
- Review-fix round: `gap to next` accounting (`MtpRoundTiming`) stops
  counting when the last slot releases (batch drained), so idle time
  waiting for the next request is excluded, and the acceptance log
  line reports per-interval deltas since the previous line instead of
  totals since startup. `mtp_round_timing_excludes_idle_and_reports_per_interval`
  checks both with synthetic instants, including an hour of post-drain
  idle contributing no gap.
- `detok_thread_drains_and_joins_on_sender_drop`: queued `Finish` is
  delivered and the thread joins within a bounded wait after every
  sender drops.

Mutations (applied, observed failing, reverted):

1. **Cross-request routing**: detok `Tokens` handler took
   `states.values_mut().next()` instead of the addressed id's state →
   `detok_thread_routes_per_request_and_orders_finish_after_last_delta`
   FAILED.
2. **Finished before last Delta**: detok `Finish` handler sent
   `Finished` before the tail `Delta` → the same test FAILED ("Delta
   arrived after Finished").
3. **Engine-side ordering**: `run_batched_loop` sent the step's `Finish`
   messages before its `Tokens` batches →
   `batched_concurrent_requests_match_sequential_text` and
   `batched_slow_detok_concurrent_text_and_usage_match_sequential` FAILED.
4. **Step tokens under the first id (review M5)**: every step's `Tokens`
   batches sent under the first active id — survived the original suite
   (no step ever carried two requests), now →
   `batched_concurrent_requests_decode_together_in_one_step` and
   `batched_mtp_concurrent_requests_match_sequential_text` FAILED.
5. **Notice sweep ignores every notice (review M2)**: survived the
   original suite (the failed request finished on its own anyway), now →
   `detok_notice_cancels_never_finishing_request_after_decode_failure`
   FAILED (recorded cancels stayed empty).
6. **`FailAll` without `Failed` (review M4)**: the detok `FailAll`
   handler dropped states without sending `Event::Failed` — survived the
   original suite (status-only assertions still saw 500/503), now →
   `batched_engine_failure_marks_engine_dead_503` FAILED (generic
   "generation ended without a completion" body) and
   `batched_engine_failure_streaming_sends_sse_error_after_deltas`
   FAILED (stream ended on a content delta, no error event).

Full Rust suite, fmt and clippy results are in STATUS.md (Unit MMM).

### GPU recipe and gates (not run)

Use an approved VM131 window ([docs/execution.md](execution.md)); nothing
below has been executed. Sync and build as in
[docs/native-serve.md](native-serve.md) §GPU acceptance run, reusing the
stage-1 `$ENGINE` and stage-3 `$MTP` above. The A/B reference is
`origin/main` (44aa3e5 + f09e90b's timing line if gap numbers are needed
from the synchronous build; this branch already contains f09e90b, so for
the before/after gap build the old server from `44aa3e5` with f09e90b
cherry-picked, and the new one from this branch).

Note startup now spawns **two** tokenizer helpers (two
`sm80-tok-*` containers / processes); both must come up or startup fails.

```sh
cd ~/SM80InferrenceEngine/runtime
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
  --max-batch 8 --batched-prefill $MTP $ENGINE > "$GEN/mmm-serve.log" 2>&1 &
curl -fsS http://127.0.0.1:18431/health; echo
(cd .. && python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
  --label native-mmm --cells decode_c1_256,decode_c8 \
  --sampling greedy-nothink --output .local/generation/mmm-bench.json) || exit
grep "batched MTP acceptance" "$GEN/mmm-serve.log" | tail -3
```

Gates:

1. **Throughput and gap.** Report `decode_c1_256` and `decode_c8`
   aggregate + per-user decode median against main's 142.4 / 336.1 / 55.7
   and vLLM's matched 144.8 / 468.0 / 76.5. The mechanism gate is the
   acceptance log line's `gap to next` term: it must fall from 12 ms to
   well under it (residual = scheduler + admission encodes + prefill
   steps, expect low single-digit ms at steady state). The line's
   values are per-interval (since the previous line) and the gap stops
   counting once the batch drains, so idle time between benches does
   not pollute it; the first line of a burst still includes that
   burst's admission/prefill gaps between rounds. `verify`/`draft`
   terms and acceptance must be unchanged. Any bench `errors>0`, a
   `/health` 503, or a request log
   line without a finish status is a fail, not a throughput number.
2. **Six prompts solo vs concurrent, vs the previous output.** The six
   stage-3/4 prompts, sequential then 6-wide concurrent against the same
   server; replies and logged `generated_ids` must match the Unit
   JJJ/KKK outputs exactly (this unit changes no numerics — not even
   near-ties are excused; a divergence is a serving bug). Note the
   per-request log lines are printed by the detok thread at terminal, so
   concurrent lines may interleave in completion order; match by
   `prompt_tokens=`/ids as in §2.
3. **Reset check.** Stage-3 sequence: hash prompt, concurrent
   2,629-token request, concurrent aborted stream (`curl --max-time 1`
   amid other traffic, then confirm remaining requests still complete
   and a later request is admitted — the slot came back through either
   the cancel-flag sweep or the detok failed-send notice), hash again,
   then eight concurrent hashes. Replies and logged ids byte-identical,
   `/health` 200 throughout.
4. **Text equals `sm80-generate`.** With identical flags, the served
   greedy text for a bench prompt equals `sm80-generate`'s generated
   text exactly (native-serve.md §0 pattern, capture before starting the
   server).
5. **Controls.** `--max-batch 1` with the full MTP flags reproduces the
   single-stream smoke and ids (serial worker untouched by this unit,
   one tokenizer helper — superseded by Unit QQQ stage 8, which gives
   the serial worker the same two-helper detok thread);
   `sm80-generate` short/steam/long ids unchanged from main;
   `--max-batch 8` without `--batched-prefill` still serves (stage-3
   shape, async detok applies to every batched mode).

Do not merge on throughput alone: the gap term, exact-text, reset and
control gates above are the contract.

## Stage 6 (Unit NNN): batched verify host time

CPU/mock complete; GPU pending Claude. Main `b602d9f` at `--max-batch 8
--mtp 4 --batched-prefill`, best-known flags and about 7.9 requests per
round, measured verify 48.5 ms, draft 7.8 ms and gap 2.0 ms. The eager
`layer0-run --perf-step --perf-requests 8 --perf-tokens 5` comparison is
17.2 ms on rank 0 and 18.3 ms on rank 1, so at least roughly 13 ms of
verify is host work or serialization; graph replay may be cheaper. Matched
`greedy-nothink`: native decode_c1 155.0 tok/s, decode_c8 385.2 aggregate
with per-user decode median 65.7; vLLM 468.0 / 76.5.

### Design and limits

- `BatchedGenerator::verify_step_timed` returns the existing outcomes plus
  `BatchedVerifyTiming`. The periodic acceptance line averages every field
  per round call over the same interval as verify/draft/gap. Rank staging
  reuses `StepTiming.stage_inputs_seconds` and the PLE gather/dequant/upload
  fields; enqueue is `host_enqueue - stage`; GPU is the existing step event
  pair; wait is the host `end.synchronize`; peer is host enqueue time for
  the payload copies; payload is rank 0's host-mode download; argmax and
  multi are rank 1's downloads; accept and both `commit_many` calls are
  separate. These are component timings, not a sum of independent work:
  wait includes the GPU completing, and PLE parts are inside rank-0 stage.
  The line ends with `draft phases ms` (2026-11-09), the drafter's side of
  the same interval per round call: glue (embedding gather and host norms),
  stage, enqueue, wait, download and commit, summed over the absorb and
  chained steps of `draft_next_round`. Prefill absorbs are not counted.
  With the device hidden norm, glue is the embedding gather and its norm,
  download is the argmax ids, and the verify line's `multi` is zero. The
  norm launch is timed inside stage, and its device time lands in wait.
- `BatchedMtpDrafter::draft_next_round_with_hook` reports each request's
  own draft prefix after its absorb and every chained draft step. The
  backend first hints `[bonus]`, then `[bonus, d1]`, `[bonus, d1, d2]`, …
  against that request's rank-0 slot, exactly like the single-request Unit
  PP path. It calls the existing state-free `prefetch_token_inputs`, which
  hashes PLE n-gram rows against the slot's committed context and issues
  best-effort `madvise(MADV_WILLNEED)` for PLE and embedding rows. Errors
  remain dropped hints; drafts, target ids, acceptance and commits cannot
  change.
- Multi-request generation downloads each contiguous compact payload kind
  once instead of synchronizing once per request. Rank 0's host-mode PP
  payload and rank 1's multi rows each use one D2H copy and one event sync,
  then split the pinned host slice per request. (The multi copy is gone
  from decode rounds since 2026-11-09 and remains for prefill.) Argmax was already one
  compact copy. A one-request step keeps its previous copy sequence, so
  `--max-batch 1` and `sm80-generate` do not take the new path. Peer mode
  still copies device-to-device per request and has no rank-0 payload D2H.

The target ranks still run serially; rank-1 staging is not yet overlapped
with rank-0 GPU work. Argmax and multi remain separate downloads, and
prefetch is an OS page-in hint rather than a guaranteed cache. These are
host scheduling/data-movement changes only, so GPU output ids must be
bit-identical to main, without a near-tie allowance.

### CPU evidence

- `batched_mtp_backend_prefetches_each_requests_own_verify_rows` uses
  distinct drafts and next drafts for two requests and asserts the complete
  ordered `(rank-0 slot, token ids)` prefetch log: bonus first, then each
  request's own growing prefix. It also asserts emitted ids, next drafts
  and committed positions.
- `batched_mtp_drafter_hook_matches_unhooked_and_routes_each_prefix` runs
  the same drafter fixture with and without the hook and requires identical
  drafts, base positions and committed positions; only the hooked run emits
  the expected per-request prefixes.
- `batched_mtp_verify_routes_each_requests_verify_rows` now also requires
  one compact payload/multi download per rank plus one argmax download in
  host and peer modes, while retaining per-request byte and commit checks.
  Existing injected copy/download failure tests still release every target
  and drafter slot with no pending step.
- `mtp_verify_phase_timing_averages_per_call_and_resets` checks every phase
  with synthetic values, including enqueue-minus-stage, per-call averaging
  and reset. `two_rank_generation_orders_payload_copies_and_commits_every_chunk`
  retains the single-request two-download sequence.
- Mutation applied once and reverted: routing every draft-prefix prefetch
  to request 0's target made
  `batched_mtp_backend_prefetches_each_requests_own_verify_rows` fail with
  request 1's prefixes recorded against request 0's slot.

Full Rust/Python gate counts are recorded in STATUS.md. No GPU host was
touched.

### GPU recipe and gates (not run)

Use an approved VM131 window and the stage-1 `$ENGINE` plus stage-3 `$MTP`
environment above. Compare against main `b602d9f` built with identical
kernels and flags; do not change acceptance or sampling to make a timing
look better.

```sh
cd ~/SM80InferrenceEngine/runtime
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
  --max-batch 8 --batched-prefill $MTP $ENGINE > "$GEN/nnn-serve.log" 2>&1 &
server=$!
curl -fsS http://127.0.0.1:18431/health || exit
(cd .. && python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
  --label native-nnn --cells decode_c1_256,decode_c8 \
  --sampling greedy-nothink --output .local/generation/nnn-bench.json) || exit
grep "batched MTP acceptance" "$GEN/nnn-serve.log" | tail -3
kill -TERM "$server"; wait "$server" || true
```

Required gates:

1. **Throughput and phases.** Report decode_c1_256 and decode_c8 aggregate
   plus per-user decode median against main's 155.0 / 385.2 / 65.7 and
   vLLM's matched 144.8 / 468.0 / 76.5. Require `errors=0`, health 200 and
   finished request logs. Compare verify, draft and gap per round call and
   every new phase against the same measurement on main. The mechanism gate
   is materially lower rank-0 stage/PLE gather and rank-1 multi download or
   wait time, with no shift into an unnamed host phase. GPU fields come
   from step events; wait is host sync time, not extra GPU work.
2. **Six prompts solo vs concurrent, compared with main.** Run the six
   stage-3/4 prompts sequentially and six-wide concurrently with exactly
   main's flags. Text and logged `generated_ids` must be bit-identical to
   main in both modes. A near-tie is not an accepted explanation for this
   host-only change. Repeat concurrent mode with `--pp-peer off` to cover
   the folded host-payload download.
3. **Reset check.** Run the stage-3 sequence: hash prompt, concurrent
   2,629-token request, concurrent aborted stream, hash again, then eight
   concurrent hashes. Replies and logged ids must be byte-identical,
   `/health` stays 200, and all target/drafter slots remain reusable.
4. **Unchanged-path controls.** `--max-batch 1` with full MTP flags
   reproduces main's single-stream smoke, ids and copy behavior;
   `sm80-generate` short/steam/long outputs and ids match main. Also serve
   `--max-batch 8` without `--batched-prefill` to cover serial prefill with
   the new round path.

## Stage 6 GPU results (VM131, 2026-11-04)

`.local/run-nnn.sh` (c440341), `--max-batch 8 --mtp 4 --batched-prefill`.
Ids: sm80-generate steam (256) and long identical to main; solo replies identical
to Unit MMM; concurrent identical to MMM at batch 8; reset passes. Throughput:
c1 153.8, c8 379.1 (MMM 385-387), c16 459.6 (MMM 471.5). Per round call at
~7.9 requests: verify 50.0 ms (r0 stage 1.22 incl. PLE gather 0.24 / dequant
0.06 / upload 0.01, r0 GPU 21.35, r0 wait 21.73, peer 0.06, r1 stage 0.08,
r1 GPU 20.94, r1 wait 22.29, argmax 0.02, multi 0.99, commits 1.74 / 1.78),
draft 9.63 ms, gap 2.71 ms.

The rank-0 prefetch during batched drafting was removed after this run: it
cost ~1.8 ms per draft phase (MMM's draft was 7.8 ms) for a PLE gather that
takes ~0.25 ms. The folded downloads and the breakdown stay. The remaining
cost is the two ranks running back to back; device 1 carries rank 1 plus
the drafter (~30 ms per round) against device 0's ~21 ms, so pipelining two
request groups across the devices is the next lever.

## Stage 7 (Unit OOO): pipelined batched MTP across the two devices

CPU/mock complete; GPU pending. `sm80-serve --max-batch N --mtp K
--pp-pipeline-mtp` (N > 1, default off; ignored with a log line without
`--max-batch > 1` and `--mtp K`) splits the decoding requests into two
stable groups and software-pipelines their rounds across the devices:
while device 1 runs one group's rank-1 verify, acceptance, rank-1 commit
and drafting, device 0 runs the other group's rank-0 verify. The steady
bound per pair of half-rounds is about max(device-0 work, device-1 work)
instead of their sum (~51 ms at the stage-6 operating point: verify 50 ms
= rank 0 GPU 21.4 + rank 1 GPU 20.9 back to back, draft 7.8 on device 1).
Unlike stage 2's plain-decode pipelining — which lost because a 4-row
decode step costs about the same as an 8-row one — verify steps carry
1 + K rows per request (20 vs 40 rows at batch 8 / K 4) and step time
does grow with rows there (Unit KKK profile). Without the flag, batched
MTP is stage 3 unchanged; `--max-batch 1`, `sm80-generate` and plain
batched decode (including `--pp-pipeline-decode`) are untouched.

### Design and limits

- **Stable groups.** `BatchedMtpBackend` assigns each admitted slot to
  the smaller of two groups at `admit`; a request never changes group
  while its slot lives, so joins rebalance the pair and leaves can skew
  it until new admissions refill the smaller side. Groups are never
  rebalanced live: if one group empties, rounds take two scheduler
  steps each (stage, then serial finish) with no overlap but unchanged
  results.
- **Cross-call pipeline.** `BatchBackend::mtp_round_pipelined` replaces
  `mtp_round` when the flag is on. With nothing staged, a call runs only
  the first present group's rank-0 verify
  (`BatchedGenerator::verify_rank0_stage`) and returns no outcomes. The
  next call finishes that group on a scoped device-1 worker
  (`MtpPipelineRank1Worker`: peer copy, rank-1 step, acceptance, rank-1
  `commit_many`, `BatchedMtpDrafter::draft_next_round` — HHH's worker
  pattern, now also owning the drafter) while the calling thread stages
  the other group on rank 0 (`verify_pipeline_step`), then commits the
  finished group on rank 0. Returned outcomes cover the finished group
  only; the staged group's scheduler inputs are snapshotted by the
  backend, re-presented unchanged next call, and checked against the
  snapshot.
- **Payload reuse.** Each group steps as its own flattened batch, so in
  peer mode its payload is the compact rows from row 0 of rank 0's
  `streams_a`, copied device-to-device in one contiguous
  `copy_peer_payload_handle_into_inputs`. Both groups therefore share
  the same source and destination regions: the worker records a
  completion event after its copy on rank 1's stream and publishes the
  raw handle; rank 0 enqueues `cuStreamWaitEvent` on that event before
  its first launch of the next staged step, exactly HHH's ordering. In
  host mode the staged payload is the downloaded per-request rows,
  owned by the pending group.
- **Commit order.** Per request, every executor (rank 0, rank 1,
  drafter) sees exactly the unpipelined step/commit sequence with the
  same accepted indices; only the cross-device interleave changes (a
  finished group's rank-1 commit lands before its rank-0 commit — the
  ranks hold independent per-slot state, and the request's next rank-0
  step starts only after both). The executor already supports stepping
  other slots while a slot's step is pending (HHH's delayed
  `commit_many` relies on it): rollback snapshots, step tokens and
  positions are per slot.
- **Drain before prefill; staged slots are never released.** The
  scheduler drains the staged group (serial device-1 finish, outcomes
  applied through the usual emission path) before any prefill step —
  serial or `--batched-prefill`. Cancel drains first only when the
  cancelled slot is staged (its drained tokens are discarded, other
  requests' queue ahead of the next step's events); cancelling any
  other slot releases it directly, since it has no pending step, and
  a finished group's slots may be released while the other group is
  staged. Cost: during admission bursts every prefill turn first
  pays the staged group's serial rank-1 + draft finish (~15 ms at
  batch 8 / K 4) with no overlap partner, and decoding stalls
  meanwhile. Admission itself (slot acquire/zero) does not drain.
  While a request is prefilling and nothing is staged, decode turns
  run the serial `mtp_round` over every decoder instead of staging
  one group — the next prefill turn would drain it anyway, and
  staging would starve the other group (review fix; pipeline fills
  also alternate the preferred group). Errors on either thread
  clear the pending group and resolve every involved pending step
  on all three executors before returning, so `release` always
  works; the engine-death policy is unchanged.
- **Peer-copy event lifetime.** The device-1 worker holds its
  peer-copy completion event (`PeerCopyAck`) until the parent acks
  that it enqueued `cuStreamWaitEvent` on the raw handle — or drops
  the ack sender on its error path, which also releases it — so the
  event is never destroyed or recycled before the wait, on success
  and error paths alike.
- **CUDA graphs.** Group shapes are (group size, 1 + K) verify and
  (group size, 1) draft-chain steps, keying into the existing buckets
  under the 256 cap and 1 GiB free-memory floor. Uneven-accept absorb
  steps stay eager as before.
- **Overlap evidence.** The batched-MTP acceptance log line gains,
  when any concurrent step ran in the interval:
  `; pipeline (N concurrent steps): step X ms, device0 Y ms, device1 Z
  ms, overlap W ms` — host wall times per concurrent step (device0 =
  rank-0 stage + rank-0 commit; device1 = the worker's peer copy,
  rank-1 step, accept, commit and drafting; overlap = device0 +
  device1 − step wall). The verify/draft terms remain the per-group
  sums, comparable with the serial line.

Correctness: per request, the pipelined round is the unpipelined round
over a smaller flattened batch, so generated ids must equal unpipelined
batched MTP with the same group composition. The only sanctioned
divergence is the stage-1 flattened-M effect (§Correctness argument):
half-batch GEMM shapes may round differently and flip a 1-step near-tie
argmax; anything else is a routing, payload or commit bug.

### CPU evidence

All mock-backed (`cargo test`), with distinct per-request inputs,
`mock::enable_upload_contents`, `queue_download_contents` and
`mock::stream_log`:

- `executor::tests::batched_mtp_pipeline_matches_unpipelined_per_request`:
  the real generator + drafter + `BatchedMtpBackend` on the mock
  driver, 2–6 requests, 3 rounds, planned accepts `(i + r) % 5` mixing
  0..=4 in one round; pipelined (host and peer) records — emitted
  tokens, accepted counts, next drafts, and rank-0/rank-1/drafter
  positions after every round — equal the unpipelined run exactly,
  against an independent position oracle (prompt 3 + Σ(accepted + 1)).
- `executor::tests::batched_mtp_pipeline_routes_rows_and_waits_on_peer_payload`:
  distinct currents/drafts and distinct queued payload rows per group;
  each slot's staged `[current, drafts...]` on both ranks, per-group
  row-to-request maps, host-mode rank-1 payload rows arriving per group
  in order, and in peer mode one contiguous copy per group with the
  copy → record → `cuStreamWaitEvent` (rank-0 stream, that exact event)
  → next launch order from `stream_log`, the wait placed before the
  staged step that reuses the payload rows.
- `executor::tests::batched_mtp_pipeline_error_leaves_no_pending_step`:
  injected copy/download failures during staging, inside the concurrent
  step (either thread) and inside the drain, in host and peer modes:
  the call errors, no group stays pending, every slot releases, and a
  fresh slot completes a full staged + drained round.
- Scheduler (fake pipelined backend with the same snapshot contract):
  concurrent == solo MTP for 2–6 requests with per-slot
  accepts/positions; cancelling the staged request drains it, frees
  capacity and a late joiner stays solo-identical, while cancelling
  an unstaged request runs no drain round and leaves the group
  pending; both groups keep advancing while an 80-token joiner
  prefills (40 chunks; failed before the review fix with group 0 at
  4 → 6 tokens against group 1's 1 → 2 over two decode turns); the
  first prefill after a join runs only once drained; an injected
  round failure leaves no pending group and fresh work is
  solo-identical. HTTP: concurrent == sequential text/usage and
  disconnect recovery through the pipelined fake. `MtpRoundTiming`
  pipeline fields have a synthetic-instant per-device/overlap test.
- Review-fix executor tests: the fill after a drain stages the other
  group (`batched_mtp_pipeline_fill_alternates_groups_after_drain`),
  and between the peer copy's `Record` and rank 0's `Wait` in
  `stream_log` there is no `EventDestroy` and no re-`Record` of the
  copy event (`batched_mtp_pipeline_peer_copy_event_outlives_rank0_wait`;
  the mock now logs `EventDestroy` in `stream_log`).
- Mutations applied, observed failing, reverted: (1) accepting every
  request against request 0's drafts in the device-1 finish → the
  equality test fails (accepted counts diverge); (2) rank-1 commit
  count +1 (clamped) → the equality test fails on committed positions;
  (3) host-mode rank-1 inputs always sliced from payload row 0 → the
  routing test fails on rank-1 payload bytes; (4) dropping rank 0's
  `cuStreamWaitEvent` before the staged step → the routing test fails
  ("rank 0 waits once, before reusing the payload").

### GPU recipe and gates (not run)

Use an approved VM131 window and the stage-1 `$ENGINE` plus stage-3
`$MTP` environment above. Build this branch, then run matched A/B
servers (pipelined vs not) on the same binary and flags. Reference
points (stage 6 / Unit MMM+NNN, `--max-batch 8 --mtp 4
--batched-prefill`): decode_c1_256 ≈ 154-155 tok/s, decode_c8 ≈ 385-387
aggregate with per-user decode median ≈ 65.7; vLLM matched
greedy-nothink 144.8 / 468.0 / 76.5. At `--max-batch 16`: decode_c16 ≈
471.5 (MMM) / 459.6 (NNN binary).

```sh
cd ~/SM80InferrenceEngine/runtime
MTP="--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json"
for mode in off on; do
  extra=""
  [ "$mode" = on ] && extra="--pp-pipeline-mtp"
  cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
    --max-batch 8 --batched-prefill $extra $MTP $ENGINE > "$GEN/ooo-serve-b8-${mode}.log" 2>&1 &
  server=$!
  curl -fsS http://127.0.0.1:18431/health || exit
  (cd .. && python3 tools/bench_suite.py \
    --base-url http://127.0.0.1:18431/v1 \
    --label native-ooo-b8-${mode} --cells decode_c1_256,decode_c8 \
    --sampling greedy-nothink \
    --output .local/generation/ooo-bench-b8-${mode}.json) || exit
  grep "batched MTP acceptance" "$GEN/ooo-serve-b8-${mode}.log" | tail -3
  kill -TERM "$server"; wait "$server" || true
done
# c16 at --max-batch 16, both modes (same loop with --max-batch 16 and
# --cells decode_c16; the bench harness cell name for 16-way decode).
```

Required gates:

1. **Throughput and overlap.** Report decode_c1_256 and decode_c8
   aggregate + per-user decode median with and without
   `--pp-pipeline-mtp` at `--max-batch 8 --mtp 4 --batched-prefill`,
   and decode_c16 at `--max-batch 16` in both modes, against the
   stage-6 numbers above and vLLM's matched 468.0 / 76.5. The
   mechanism gate is the acceptance log line's pipeline segment from
   the `on` run: it must show concurrent steps with overlap materially
   above zero — device0 + device1 well above the step wall (the
   steady-state expectation is a step wall near max(device0, device1);
   the serial check is that `off` prints no pipeline segment).
   Acceptance (mean accepted/emitted) must be unchanged between modes
   beyond run noise. Any bench `errors>0`, a `/health` 503, or a
   request log line without a finish status is a fail, not a
   throughput number. Also check the graph counters: per-group verify
   (b4 at 5 rows for batch 8) and draft-chain shapes replay after
   capture; free memory must respect the 1 GiB floor.
2. **Ids: 6 prompts solo vs concurrent.** The six stage-3/4 prompts
   sequentially, then all at once, on the `--pp-pipeline-mtp` server,
   and against the `off` server: pipelined ids must equal unpipelined
   batched-MTP ids. A divergence is accepted only as a proven 1-step
   near-tie explained by the half-batch GEMM shapes (solo margins via
   `sm80-generate --record-margins`, §Correctness argument); anything
   else is a routing/payload/commit bug. Repeat the concurrent pass
   with `--pp-peer off` to cover host payload staging.
3. **Reset check.** The stage-3 sequence on the pipelined server:
   hash prompt, concurrent 2,629-token request (prefill drains the
   pipeline each turn), concurrent aborted stream (cancel drains),
   hash again, then eight concurrent hashes — byte-identical replies
   and logged ids, `/health` 200 throughout, every target and drafter
   slot reusable.
4. **Controls.** Without `--pp-pipeline-mtp` the same binary
   reproduces the stage-6 row (ids identical, throughput in noise);
   `--max-batch 8` without `--mtp` (plain decode, and with
   `--pp-pipeline-decode`) serves unchanged; `--max-batch 1` with the
   full MTP flag set reproduces the single-stream smoke and ids;
   `sm80-generate` steam/long ids identical to main.
   `--pp-pipeline-mtp` without `--mtp` or at `--max-batch 1` logs that
   it is ignored and still serves correctly.

Do not make `--pp-pipeline-mtp` the default on the bench alone: the
overlap segment in the log, the ids gate and the reset gate are the
contract, and a c8 regression (the stage-2 lesson: splitting can lose
when step time does not grow with rows) keeps it opt-in.

## Stage 8 (Unit QQQ): async detokenization for the serial worker

CPU/mock complete; GPU pending Claude. Stage 5 (Unit MMM) moved
detokenization off the batched engine thread and lifted single-user
throughput at `--max-batch 8` on `decode_c1_256` from 142.4 to 155.0
tok/s (vLLM matched greedy-nothink 144.8). The serial `--max-batch 1`
worker still called the tokenizer helper synchronously for each
step's tokens on the engine thread; it was last measured at 147.5
tok/s end to end (2026-11-03, before MMM), and it owns features the
batched path lacks, notably `--pp-overlap-prefill` (Unit FFF: a
2,629-token request in ~1.75 s end to end served).

### Design and limits

`spawn_worker` now takes the same factory shape as
`spawn_worker_batched`: the engine, an admission tokenizer that stays
on the engine thread (one `encode_chat` per request, before
`Started`, unchanged error contract), and a second tokenizer moved
to the **same** detokenization thread machinery as stage 5
(`spawn_detok_thread` / `run_detok_loop` / `DetokMsg` / `DetokNotice`
— shared, not copied). The second helper's lifecycle and container
naming are exactly stage 5's: `PersistentTokenizer::new` per helper,
`sm80-tok-<pid>-<seq>` containers, both spawned before engine load,
detok thread drained and joined when the worker exits (clean
shutdown, fatal error, or panic), with the stage-5 drain bound
(queued decodes × the helper read timeout in the wedging worst
case).

`run_job` keeps admission (encode, validate, `Started`) inline, then
sends `Register` and generates. The emit callback no longer
detokenizes: it drains detok notices (a notice for the current id
aborts; stale ids are ignored), checks the disconnect flag, and
forwards the committed batch as one `Tokens` message — the exact
batching the old inline `WindowDetokenizer::push_batch` calls used
per engine batch, so SSE deltas are not even coarser here; they are
the same deltas, produced on another thread. `Finished` sends
`Finish` after the last `Tokens` (FIFO order preserved, tail `Delta`
before `Finished`, same U+FFFD hold-back, usage and stop/length from
the same ids); a disconnect abort sends `Abort`; an engine error
sends `FailAll` with the one active id so queued deltas precede the
`Failed` event and the worker still marks the engine dead (`/health`
503). A decode failure or failed `Delta` send fails/drops only that
request from the detok thread and posts a notice; the serial
callback turns it into an abort at the next emit (there is no
scheduler slot to release — aborting *is* the release, and the
engine reset still happens inside the next `generate`, which may now
start while the previous request's detok work is queued). Queueing
and 429, `--pp-overlap-prefill`, MTP, and `sm80-generate` are
unchanged. The per-request log line is printed by the detok thread
at the request's terminal, fields unchanged; `total_ms` includes
detok queue lag, as in stage 5.

Limits: the detok channel is unbounded (bounded by the one running
request's `max_tokens` plus queued requests' forwarded batches —
each job forwards only while it runs, so at most one job's tokens
plus its finish are ever queued from the serial worker); a decode
failure is learned once the detok thread reaches the failing batch,
so rounds keep running until then (up to the end of generation if
detokenization lags; those tokens are dropped, never delivered); admission encodes remain on the engine
thread, as in stage 5.

### CPU evidence

All mock-backed, reusing stage 5's `ControlledMockTokenizer` gate on
the serial detok instance (admission keeps a plain mock):

- `serial_engine_keeps_stepping_while_detok_blocked`: gate shut.
  Request A streams; once the detok thread is blocked in `decode`,
  request B is still admitted (streaming `200`) — only possible if A
  finished generating and freed the serial engine while
  detokenization was stuck. After the gate opens both streams
  complete with the exact mock text.
- `serial_slow_detok_text_and_usage_match_synchronous_path`: 10 ms
  per decode; the reference is the synchronous path itself —
  `WindowDetokenizer` run inline over `MockEngine`'s 4-token batches.
  The reply is 112 tokens of split multi-byte UTF-8 (past the 32-id
  window) ending on a truncated lead byte; streamed text, final
  text, finish reason and usage equal the reference, incl. the
  held-back U+FFFD arriving as the tail `Delta` before `Finished`.
- `serial_disconnect_frees_engine_and_next_reply_is_exact`: a slow
  stream is dropped mid-generation; the next request completes with
  the exact reply and the engine is not dead. The pre-existing
  `concurrent_requests_queue_then_429_with_retry_after` (serial
  queue-full 429 + disconnect recovery) also runs on the new path
  unchanged.
- `serial_detok_error_fails_only_that_request`: decode fails on a
  token in the first reply only; it gets the synchronous path's 400
  (`detokenization failed` body) after `Started`, the next (clean)
  reply succeeds with the failure still armed, and the failed reply
  succeeds once the failure clears.
- `serial_detok_notice_aborts_never_finishing_engine`: drives
  `run_job` directly against a fake serial `Engine` that emits
  forever and never has its cancel flag set; after the decode
  failure the generation stops only via the notice path in the emit
  callback (emit count asserted small; `run_job` returns non-fatal).
- Engine error stays fatal with the error body:
  `mid_step_engine_failure_marks_engine_dead_503` now asserts the
  500 body carries the engine's own message (delivered via
  `FailAll`), and
  `serial_engine_failure_streaming_sends_sse_error_after_deltas`
  asserts the SSE error event with that message arrives after the
  queued content deltas and no finish/`[DONE]` follows; `/health`
  and later chats 503.
- Existing serial tests now exercise the async path unchanged:
  non-streaming/streaming shapes, usage, sampling/context/tokenizer
  400s, huge-`max_completion_tokens` survival, 413, health/models.

Mutations (applied, observed failing, reverted):

1. **Finished before the last Delta**: detok `Finish` handler sent
   `Finished` before the tail `Delta` →
   `detok_thread_routes_per_request_and_orders_finish_after_last_delta`
   FAILED ("Delta arrived after Finished") and
   `serial_slow_detok_text_and_usage_match_synchronous_path` FAILED
   (streamed text missing the final U+FFFD).
2. **Dropped `FailAll` delivery**: the detok `FailAll` handler
   dropped states without sending `Event::Failed` →
   `mid_step_engine_failure_marks_engine_dead_503` FAILED (generic
   "generation ended without a completion" body) and
   `serial_engine_failure_streaming_sends_sse_error_after_deltas`
   FAILED (no SSE error event after the deltas).
3. **Serial emit ignores every notice**: the `run_job` callback
   drained notices without acting on them →
   `serial_detok_notice_aborts_never_finishing_engine` FAILED
   (`run_job` never returned; the fake engine ran on past the decode
   failure).

Full Rust suite, fmt and clippy results are in STATUS.md (Unit QQQ).

### GPU recipe and gates (not run)

Use an approved VM131 window ([docs/execution.md](execution.md));
nothing below has been executed. Sync and build as in
[docs/native-serve.md](native-serve.md) §GPU acceptance run, reusing
the stage-1 `$ENGINE` and stage-3 `$MTP` above. The A/B reference is
the pre-QQQ `origin/main` serial build (0403df8). Note serial startup
now spawns **two** tokenizer helpers (two `sm80-tok-*` containers /
processes), exactly as batched mode has since stage 5; both must
come up or startup fails.

```sh
cd ~/SM80InferrenceEngine/runtime
MTP="--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json"
# Serial path with best-known flags + overlapped prefill. Run the
# bench once against the 0403df8 build (before) and once against
# this branch (after), same command and flags.
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
  --max-batch 1 --pp-overlap-prefill $MTP $ENGINE \
  > "$GEN/qqq-serve-serial.log" 2>&1 &
curl -fsS http://127.0.0.1:18431/health; echo
(cd .. && python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
  --label native-qqq-serial --cells decode_c1_256 \
  --sampling greedy-nothink --output .local/generation/qqq-bench-serial.json) || exit
# Same cell on the batched path, for comparison (stage 7 flags):
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
  --max-batch 8 --batched-prefill --pp-pipeline-mtp $MTP $ENGINE \
  > "$GEN/qqq-serve-b8.log" 2>&1 &
curl -fsS http://127.0.0.1:18431/health; echo
(cd .. && python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
  --label native-qqq-b8 --cells decode_c1_256 \
  --sampling greedy-nothink --output .local/generation/qqq-bench-b8.json) || exit
```

Gates:

1. **Single-user throughput on both paths (standing gate).** Report
   `decode_c1_256` end-to-end + decode median for `--max-batch 1
   --pp-overlap-prefill` before (0403df8; 147.5 tok/s measured
   2026-11-03) and after this unit, and for `--max-batch 8 --mtp 4
   --batched-prefill --pp-pipeline-mtp` (stage-7 reference c1 155.3;
   vLLM matched greedy-nothink 144.8). The serial number must not
   regress against its own before run. **Every future serving unit
   reruns `decode_c1_256` on both the serial and the batched path
   and reports both numbers.** Any bench `errors>0`, a `/health`
   503, or a request log line without a finish status is a fail, not
   a throughput number.
2. **Text equals `sm80-generate`.** With identical flags, the serial
   server's greedy text for a bench prompt equals `sm80-generate`'s
   generated text exactly (native-serve.md §0 pattern, capture
   before starting the server; this unit changes no numerics — not
   even near-ties are excused).
3. **Reset check.** The native-serve.md §4 sequence against the
   serial server with `--pp-overlap-prefill`: hash prompt,
   2,629-token request, aborted MTP stream, hash again — replies and
   logged `generated_ids` byte-identical, `/health` 200 throughout.
4. **2,629-token request time.** The long request above, end to end
   with `--pp-overlap-prefill`, stays in the Unit FFF family
   (~1.75 s served). Report the wall time, not just pass/fail.
5. **Controls.** `--max-batch 1` without `--pp-overlap-prefill` and
   without `--mtp` serve the native-serve smokes; batched mode
   reproduces its stage-7 row and ids; `sm80-generate` short/steam/
   long ids unchanged from main.

Do not merge on throughput alone: the exact-text, reset and
long-request gates are the contract.

## Stage 9 (Unit SSS): wide dense-Marlin W8A16 tiles

CPU/mock complete; GPU pending Claude. Nothing below has been run on a
GPU, and the cubins have not been built (no nvcc on the CPU host).

On SM80 the int8 qkvz projection runs on dense Marlin
(`--w8a16-backend marlin`). Since Units EEE/KKK every call is at most
16 rows, so each 16 rows re-read the whole 42 MB weight. Per-rank
`gdn_projection` is 1.76 ms at 1x5 rows, 3.25 ms at 8x5 (40 rows,
three calls) and 4.83 ms at an 80-row prefill chunk (five calls).
Native is at 0.95x vLLM at 8 users (444.9 vs 468.0 tok/s) and 0.79x
at 16 users (563.2 vs 713.1).

### Design and limits

- `--marlin-dense-tiles narrow|wide` (`sm80-serve`, `sm80-generate`
  through the shared engine options, and `layer0-run`). The default
  is `narrow`, which is exactly the Unit EEE/KKK split. It stays the
  default until the GPU timing below shows `wide` is faster and the
  ids gate passes.
- `wide` is upstream `marlin_mm`'s own M tiling (vLLM a5a30471). Of
  the remaining rows, `rest / 64` whole 64-row slots go into one
  call, capped at `max_par` (16 slots above N=4096, else 128). The
  kernel's `parallel` M-tiling runs them as 64-row tiles. A
  remainder below 64 rows is one call with
  `thread_m_blocks = ceil(rows / 16)`. So 40 rows (8x5 verify) is one
  m48 call, 80 rows is 64 + 16, and 128 rows is one call with
  `parallel = 2`. `marlin_dense::split_m` implements this, and
  `select_config` rejects a single call above 64 rows that is not a
  whole number of slots, because the kernel would silently drop the
  remainder.
- New instantiations: `thread_m_blocks` 2, 3 and 4 (tiles m32/m48/m64)
  with upstream's `large_batch_thread_configs` in priority order:
  `k64_n256_t256`, `k64_n128_t128` and `k128_n64_t128`. These are the
  configurations upstream `generate_kernels.py` emits for those
  tiles. With them the manifest has 15 GEMMs. Shared memory follows
  upstream's `get_kernel_cache_size`, where `sh_a` and `sh_red` scale
  with `16 * thread_m_blocks`. The m64 n256 tile takes 100,352 B.
  Calls of 16 rows or fewer keep the small-batch m8/m16 selection
  unchanged, so the M<=16 launch list is identical under either flag
  (mock-tested). The small-work override (narrow-N config when
  `N/thread_n * ceil(M/tile) * 4 <= SMs`) is generalized to the tile,
  as upstream does.
- The repack layout and scales are unchanged. Only the GEMM entries
  and the FP32 reduce buffer change: `c_tmp` is `sms * 64 * 256` FP32
  under `wide` (upstream's `min(round16(M), 64) * max_thread_n` bound;
  about 7 MB at 108 SMs) and stays `sms * 16 * 256` under `narrow`.
  Locks are unchanged (`sms * 4`).
- CUDA graphs: the tile choice is static per executor and a function
  of total M, which `GraphKey` already fixes through batch x
  tokens_per_request. No key change is needed, and the mock test
  captures and replays the 8x5 bucket with one m48 call.
- Numerics: Marlin accumulates in FP32 per tile. For rows in a full
  16-row block, the per-output K order inside one threadblock is the
  same, but the cross-SM K split is not. Upstream's wide configs use
  `thread_k = 64` and `thread_n = 256` (k_tiles 40, n_tiles 64 for
  qkvz) where the narrow `k128_n128` config uses k_tiles 20 and
  n_tiles 128. The stripe partition and the FP32 slice-reduction
  order therefore differ, and rare BF16 rounding flips are expected,
  so wide is **not expected to be bit-identical** to narrow. Narrow's
  `m8` remainder (a different MMA arrangement) is a second source. The
  device test reports the differing count and the max difference, and
  it requires wide to stay within ZZ's W8A16 tolerance
  (`0.02 + 0.02 |ref|`) of narrow, of Triton and of the float
  reference. If the ids gate shows non-near-tie divergence, the
  follow-up is a wide `k128_n128_t256` instantiation, which keeps
  narrow's K partition (m64 needs 132,096 B and fits). Upstream does
  not emit that instantiation, so it is not built here.
- Not done: no per-M timing table baked into the runtime. Selection is
  upstream's rule. If the GPU table shows a crossover (for example
  narrow winning at M=17), a minimum-M threshold in `split_m` is a
  one-line follow-up. The W8A16 draft head runs at M <= 16 (one row
  per request), so `wide` does not change it in practice, though the
  device test still covers its shapes.

### CPU evidence

- `cargo fmt --check`, `cargo clippy --all-targets -D warnings` and
  `cargo test` pass: 332 lib tests and 13 ignored. The new tests are
  in `executor::marlin_dense::tests` and `executor::tests`.
  `python3 -m unittest discover -s tests` passes: 160 tests and 19
  skipped.
- Selection: each tile's M range maps to its expected kernel (1..8
  m8, 9..16 m16, 17..32 m32, 33..48 m48, 49..64 m64, 128 m64 with
  `parallel`). M = 0, 65, 80, 127 and 129 are rejected as single
  calls. The small-work and shared-memory downgrades are tested at the
  exact 100,352 + 512 byte boundary.
- Split: for both flags and N in {16384, 65664, 1024}, every M in
  1..=600 splits into contiguous calls that cover M exactly, and each
  call is selectable on a tile that covers it. The upstream cases
  (80 -> 64+16, 65 -> 64+1, 1280 -> 1024+256 above N=4096, one call at
  N=4096) and narrow's Unit EEE cases are unchanged.
- Executor (mock, tiny package): under `wide`, 1x5, 4x4, 4x5, 8x5,
  16x5 decode steps and 64/65/80-row prefill steps launch the expected
  kernels with input and output pointers offset by `offset * 2560` and
  `offset * 16384` BF16 elements. The prob_m/N/K/lda, c_tmp and locks
  arguments are checked, and so are the grid, the block and the
  dynamic shared memory. Narrow on the same shapes is ceil(M/16)
  calls. At M <= 16 wide and narrow launch the same kernel with the
  same arguments. `ExecutorOptions::default()` is `narrow`. The wide
  footprint budgets the larger c_tmp.
- CUDA graph (mock): the 8x5 bucket captures one m48 call and replays
  with one graph launch. 4x5 is a second bucket with one m32 call.
- Build: `tools/marlin_dense.py` emits 15 GEMMs whose
  `M_BLOCKS`/`M_BLOCK_8` constexprs and shared-memory sizes match the
  formula. Every `MARLIN_DENSE_U8_ENTRY` in `marlin_dense.cu` is in
  the manifest and vice versa (tests/test_build_kernels.py, mock
  nvcc).
- Mutations applied, observed failing, then reverted:
  1. The second call's input offset was taken from `rows` instead of
     `row_offset`. Two executor tests fail.
  2. A single call was allowed to be a partial 64-row slot (M=65..127
     on m64). The selection test fails.
  3. The 80-row remainder rule was dropped (80 became one call). Four
     tests fail.
  4. `thread_m_blocks` was off by one (`M/16 + 1`). Five tests fail.
  5. c_tmp was left narrow under `wide`. The workspace test and the
     executor test fail.

### GPU recipe and gates (not run)

Use an approved VM131 window and the stage-1 `$ENGINE` with the stage-3
`$MTP` environment, changing only `--marlin-dense-kernels` to the new
build. Main's binary rejects the 15-GEMM manifest ("unexpected
entries"), so keep the main build in `build/kernels/marlin_dense` and
build this branch's kernels beside it:

```sh
cd ~/SM80InferrenceEngine
docker run --rm --network none --env NVCC=/usr/local/cuda/bin/nvcc --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set marlin_dense --out build/kernels/marlin_dense_sss || exit

# 1. Kernel numerics and per-M timing. The existing M=1..5,16 checks run
#    first, then wide vs narrow at M=17,24,32,40,48,64,65,80 for qkvz
#    [16384x2560], the padded N=1000, and the 65664/248320 draft-head
#    rows: the bit-identical count and max difference against narrow,
#    and the tolerance against narrow, Triton and the float reference.
#    It ends with a narrow vs wide microsecond table (qkvz and 65664).
docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/test_marlin_dense.py --execute --kernels build/kernels/marlin_dense_sss --device 0 --bench 50 \
  | tee .local/timing/sss-device-test.txt
```

```sh
# 2. Per-family A/B on both ranks (same binary, narrow vs wide):
#    8x5 verify and the 80-row prefill chunk.
cd ~/SM80InferrenceEngine/runtime
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin \
  --marlin-kernels ../build/kernels/marlin_moe --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json \
  --hc-kernels fused-exact --gdn-kernels fused-exact \
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense_sss"
for shape in "--perf-requests 8 --perf-tokens 5" "--perf-tokens 80"; do
  tag=$(echo $shape | tr -dc '0-9')
  for tiles in narrow wide; do
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-23.ref.qep $COMMON \
      --marlin-dense-tiles $tiles --layers 0-23 --perf-step $shape --bench 50 \
      --timing-json ../.local/timing/sss-rank0-$tag-$tiles.json || exit
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers24-47.ref.qep $COMMON \
      --marlin-dense-tiles $tiles --layers 24-47 --final-head --device 1 --perf-step $shape --bench 50 \
      --timing-json ../.local/timing/sss-rank1-$tag-$tiles.json || exit
  done
done
# Also --perf-requests 16 --perf-tokens 5 (the c16 verify shape, 80 rows).
```

```sh
# 3. Serving A/B: narrow vs wide on this binary, c1/c8 at --max-batch 8 and
#    c16 at --max-batch 16, with the full MTP pipelined flag set.
ENGINE_SSS=${ENGINE/marlin_dense /marlin_dense_sss }
for batch in 8 16; do
  cells=decode_c1_256,decode_c8; [ $batch = 16 ] && cells=decode_c16
  for tiles in narrow wide; do
    cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
      --max-batch $batch --batched-prefill --pp-pipeline-mtp $MTP $ENGINE_SSS \
      --marlin-dense-tiles $tiles > "$GEN/sss-serve-b$batch-$tiles.log" 2>&1 &
    server=$!
    curl -fsS http://127.0.0.1:18431/health || exit
    (cd .. && python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
      --label native-sss-b$batch-$tiles --cells $cells --sampling greedy-nothink \
      --output .local/generation/sss-bench-b$batch-$tiles.json) || exit
    kill -TERM "$server"; wait "$server" || true
  done
done
```

Required gates:

1. **Kernel numerics.** The device test passes at every N and M. The
   wide vs narrow differing count and max difference go in the
   results, and any difference must be within tolerance.
2. **Family time.** The rank-0 and rank-1 `gdn_projection` family at
   8x5, 16x5 and t80, narrow vs wide. The reference numbers are
   3.25 ms (8x5) and 4.83 ms (t80) per rank. Record the per-M kernel
   table from step 1 beside them.
3. **Throughput.** decode_c1_256 must be unchanged within noise, since
   M <= 16 is the same launch. Report decode_c8 aggregate and
   per-user median against 444.9 / 75.2 (vLLM 468.0 / 76.5) and
   decode_c16 against 563.2 (vLLM 713.1). A bench `errors>0` or a
   `/health` 503 is a fail.
4. **Ids against main.** Run the six stage-3/4 prompts solo and
   concurrently on the `wide` server, on the `narrow` server and on a
   main-binary server (old kernel dir). `narrow` must equal main
   exactly. `wide` must equal `narrow`, or diverge only at proven
   1-step near-ties (`sm80-generate --record-margins`). Also run
   `sm80-generate` steam/long with `--marlin-dense-tiles wide` against
   main.
5. **Default.** Make `wide` the default only if gates 2-3 show it is
   faster and gate 4 passes. Otherwise it stays opt-in.
