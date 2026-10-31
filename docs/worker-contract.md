# Worker and policy contract v0

Status: implemented in the CPU-only `runtime/` prototype; pending review. The protocol identifier is `sm80-worker/v0`. This contract covers lifecycle and ownership, not tensor layouts, CUDA buffers, HTTP, or a Bend transport.

## Identity and capabilities

A request carries a `RequestId`, a `Generation`, a `ModelFingerprint`, and a `Reservation`. The generation changes whenever a request ID is reused after its previous lifecycle ends. A submission receives a fresh, monotonically increasing `SubmissionId`; all worker commands and events use it together with request identity and generation where applicable. Events whose submission, request ID, or generation do not match the active request are stale and are ignored.

The model fingerprint exactly identifies the model, tokenizer revision, and generation/state semantics needed for safe cache reuse. v0 compares fingerprints by exact string equality and rejects mismatches. A real worker must advertise its fingerprint and `WorkerCapacities` before accepting submissions: maximum active requests, token budget, and cache budget. The prototype takes those advertised values at construction; negotiation and wire encoding are later work.

## Submission and reservations

Rust is the only lifecycle owner. It admits work, assigns submission IDs, tracks delivery state, and accounts for reservations. A worker executes accepted submissions and emits events; it does not independently admit, schedule, or reclaim Rust-owned work.

A reservation contains token and cache units. Admission requires all of the following: the worker is alive, the model matches, the request ID is not already active, the active count is below capacity, and both reservation totals fit. v0 rejects work that does not fit; it does not queue it. Each accepted submission reserves exactly once. A valid terminal event, cancellation acknowledgement, or worker-death transition releases it exactly once. Duplicate and stale terminal events release nothing.

Worker events are `Started`, `Token`, `Completed`, `Failed`, and `CancellationAcknowledged`. `Token` carries text; `Failed` carries an error. Every event carries its submission ID, request ID, and generation. `Started` is delivered at most once. A valid completion or failure ends delivery and releases the reservation. A disconnected worker releases every remaining reservation exactly once; queued valid events are processed before the disconnect is handled.

## Cancellation

Cancellation is a request from Rust to the worker, identified by submission ID. Rust marks the request cancelling before sending that command. From that point, no further `Started`, `Token`, `Completed`, or `Failed` event is delivered to the client, including events already queued in the transport.

Cancellation stops delivery immediately but does **not** release the reservation. `CancellationAcknowledged` for the matching active submission releases it. A completion or failure received while cancelling also releases it, because the worker has finished with that submission, but it is not delivered; a worker need not acknowledge cancellation of work it already finished (vLLM aborts of finished requests emit nothing). An acknowledgement for running work, unknown work, or stale identity is ignored. Worker death is the exception that releases all outstanding reservations because no acknowledgement can arrive.

## Bend policy correspondence

`ReferencePolicy::plan(capacity, pending)` computes `min(capacity, pending)` admissions and the remainder queued, matching `experiments/bend/scheduler.bend`. Its per-request admission check applies the same count bound to live usage and adds token/cache budget checks. Runtime reservation/release accounting conserves both budgets.

This corresponds to the current Bend laws `conserves_requests` (admitted + queued = pending), `respects_capacity` (admitted <= capacity), and the four `examples`. The existing Bend experiment does **not** prove request identity, cancellation, token/cache conservation, stale-event handling, worker-death handling, or the Rust implementation. Those are tested at the Rust boundary. The real Bend bridge remains milestone 4.
