# Worker and policy contract v0

Status: historical. The CPU-only `runtime/` prototype that implemented it was removed on 2026-12-24, and `sm80-frontend` before that. The last commit with the prototype is `ad4c2d3d`. The protocol identifier is `sm80-worker/v0`. This contract covers lifecycle and ownership, not tensor layouts, CUDA buffers, HTTP, or a Bend transport.

## Identity and capabilities

A request carries a `RequestId`, a `Generation`, a `ModelFingerprint`, and a `Reservation`. The generation changes whenever a request ID is reused after its previous lifecycle ends. A submission receives a fresh, monotonically increasing `SubmissionId`; all worker commands and events use it together with request identity and generation where applicable. Events whose submission, request ID, or generation do not match the active request are stale and are ignored.

The model fingerprint exactly identifies the model, tokenizer revision, and generation/state semantics needed for safe cache reuse. v0 compares fingerprints by exact string equality and rejects mismatches. A real worker must advertise its fingerprint and `WorkerCapacities` before accepting submissions: maximum active requests, token budget, and cache budget. The prototype takes those advertised values at construction; negotiation and wire encoding are later work.

## Submission and reservations

Rust is the only lifecycle owner. It admits work, assigns submission IDs, tracks delivery state, and accounts for reservations. A worker executes accepted submissions and emits events; it does not independently admit, schedule, or reclaim Rust-owned work.

A reservation contains token and cache units. Admission requires all of the following: the worker is alive, the model matches, the request ID is not already active, the active count is below capacity, and both reservation totals fit. v0 rejects work that does not fit; it does not queue it. Each accepted submission reserves exactly once. A valid terminal event, cancellation acknowledgement, or worker-death transition releases it exactly once. Duplicate and stale terminal events release nothing.

Worker events are `Started`, `Token`, `Completed`, `Failed`, `UpstreamError`, and `CancellationAcknowledged`. `Token` carries text; `Failed` carries an error. `UpstreamError` carries an upstream HTTP status, body, and optional `Retry-After`; it is lifecycle-equivalent to `Failed` (terminal, releases the reservation exactly once, also while cancelling) and differs only in what the HTTP layer shows the client. Every event carries its submission ID, request ID, and generation. `Started` is delivered at most once. A valid completion or failure ends delivery and releases the reservation. A disconnected worker releases every remaining reservation exactly once; queued valid events are processed before the disconnect is handled.

## Cancellation

Cancellation is a request from Rust to the worker, identified by submission ID. Rust marks the request cancelling before sending that command. From that point, no further `Started`, `Token`, `Completed`, or `Failed` event is delivered to the client, including events already queued in the transport.

Cancellation stops delivery immediately but does **not** release the reservation. `CancellationAcknowledged` for the matching active submission releases it. A completion or failure received while cancelling also releases it, because the worker has finished with that submission, but it is not delivered; a worker need not acknowledge cancellation of work it already finished (vLLM aborts of finished requests emit nothing). An acknowledgement for running work, unknown work, or stale identity is ignored. Worker death is the exception that releases all outstanding reservations because no acknowledgement can arrive.

## Bend policy correspondence

`ReferencePolicy::plan(capacity, pending)` computes `min(capacity, pending)` admissions and the remainder queued, matching `experiments/bend/scheduler.bend`. Its per-request admission check applies the same count bound to live usage and adds token/cache budget checks. Runtime reservation/release accounting conserves both budgets.

The original laws cover count conservation, capacity, and examples. `BUDGET_LAWS.bend` adds token/cache bounds, monotonicity, and reservation conservation; compiled decisions and `ReferencePolicy` agree on the committed differential corpus. `BendPolicy` calls the committed Bend-generated C in process and matches `ReferencePolicy` on all 8,609 cases. The frontend defaults to `ReferencePolicy`; `--policy bend` selects the compiled policy. Inputs outside the checked runtime Nat range fail closed, increment a failure counter, and emit an error. `LIFECYCLE_LAWS.bend` proves the per-submission stale-event, cancellation, release, and worker-death rules; compiled Bend and `Runtime` agree on 69,905 exhaustive sequences through length four. The Bend experiment still does **not** prove the bridge, generated code, transport, multi-submission worker death, or the Rust implementation generally.

## HTTP worker mapping

The CPU-only `sm80-frontend` binary places this contract in front of an unchanged OpenAI-compatible vLLM HTTP server. It does not create a second admission path: `POST /v1/chat/completions` is admitted by `Runtime` and `Policy` before the HTTP worker receives `Submit`.

For each submission, the HTTP worker sends the original request-body bytes to the configured upstream `/chat/completions` endpoint. A successful upstream response maps to `Started`; each opaque response data frame maps to `Token` without parsing or regenerating SSE; clean end of body maps to `Completed`. An upstream **4xx** status (its own 400 validation body, a 429 shed) maps to `UpstreamError` before `Started`, and the frontend returns that status and body to the client unchanged, with the upstream's `Retry-After` when present — it is not masked as a gateway error. Connection failures, upstream 5xx/other non-2xx statuses, body transport, and UTF-8 failures map to `Failed`, which the frontend surfaces as 502 (or, mid-stream, a terminal SSE error event). Non-streaming responses use the same events and are buffered only until completion.

Client disconnect drops the response body, which calls `Runtime::cancel`. The worker aborts the upstream task, awaits its termination so the upstream connection is dropped, and only then emits `CancellationAcknowledged`. The reservation remains held until that acknowledgement (or a racing terminal event) is processed. Admission rejection returns HTTP 429 with `Retry-After: 1`.

The HTTP reservation uses `max_completion_tokens` when present (it wins over the deprecated `max_tokens`, as at the upstream), else `max_tokens`, else the frontend's `--default-max-tokens`, plus request-body bytes divided by three as a prompt-token estimate. This is an admission shortcut, not tokenizer-accurate usage; cache reservation is zero while vLLM owns execution and cache allocation. `GET /v1/models` is proxied without inference admission, and `GET /health` reports frontend/worker liveness.

## End-to-end check against vLLM (VM131, 2026-11-01)

`sm80-frontend` (release build) on 127.0.0.1:18430 in front of the recommended vLLM config. Same server, alternating direct and frontend runs of `tools/bench_suite.py --cells decode_c1,decode_c8`: single-stream aggregate 141.2 / 138.9 tok/s direct vs 142.1 / 140.3 through the frontend; 8-way 437.7 / 417.4 vs 433.8 / 425.1; zero errors either way, so the added latency is below the run-to-run spread. A streaming client that disconnected after 30 chunks of a 3,000-token request caused vLLM to stop generating within one 10 s stats interval, and the next request returned 200. Not yet exercised end to end: 429 under real overload and upstream failure mid-stream (both covered by the fake-upstream tests).
