# Architecture decision — 2026-10-29

## Agreed language split

The user accepted **Bend + Rust + CUDA**, retaining Python for preparation and vLLM as the initial reference backend. This is an implementation direction, not a claim that these components are already integrated.

- **Bend:** pure admission and resource-policy functions, with explicit laws. Begin with request identity, bounded token/cache budgets and conservation of reservations. Keep effects and device access outside the proven functions.
- **Rust:** the main serving runtime. Own request lifecycles, HTTP/SSE, bounded queues, cancellation, CPU-side cache bookkeeping, worker communication and eventually CUDA resources/graph submission. Rust enforces policy at the execution boundary.
- **CUDA/C++ and existing kernel DSLs:** tensor computation, attention, quantized MoE, state copies and device-side operations. Reuse working SM80 implementations before developing replacements.
- **Python:** checkpoint loading/conversion, model preparation, compilation, numerical reference checks and development benchmarks. Initially the vLLM execution worker also remains Python-based. Removing Python from steady-state execution is a later milestone that requires a prepared-execution contract.

Rust is the integration foundation where Bend lacks mature systems facilities. Bend's first role is deliberately bounded; it does not introduce a second independent scheduler or own duplicate GPU state. The checked-in count experiment is only the first policy model.

## Integration boundaries

Initially a Rust frontend can use the existing vLLM API to verify streaming, cancellation and error handling. In this phase vLLM still owns batching, cache allocation and model execution; a Rust proxy is an integration step, not an inference optimization.

Before Rust takes over internal scheduling, define one versioned worker contract: request identity/generation, model fingerprint, supported capacities, reservations, submission IDs, completion/error events and cancellation acknowledgement. Transfer each responsibility explicitly. Never let both runtimes independently schedule or reclaim the same work.

GPU buffers remain owned until all referencing work completes. Cancellation can stop delivery immediately but only releases device resources after completion acknowledgement. Cache identity includes the model/tokenizer revision and relevant generation/state semantics. KV, DeltaNet state, n-gram history and speculative rollback must remain consistent across reuse and branching.

Evaluate a supported Bend integration mechanism with a small CPU prototype before choosing an ABI. An initial bounded worker protocol is acceptable; avoid spawning a process for each token. Test the Rust/Bend boundary against the pure policy reference and malformed inputs. Bend proofs cover the declared pure laws, not the transport, Rust implementation, generated code or CUDA execution.

The eventual Flare-style target is Python preparation producing a validated execution package that Rust can load and execute using SM80 kernels. Export/import of CUDA programs, buffers and state is substantial engineering; neither vLLM's graphs nor Flare's SM120-specific packages are assumed directly portable.

## Start from the existing vLLM work

The useful baseline is the customized image on VM131, not an unmodified vLLM wheel. Its recorded upstream revision is `a5a30471ff2bb7f0824f2da10e358af98d304472`; image identity and complete invocation are in `profiles/vm131-observed.json`. That upstream SHA alone does not reproduce the custom image. The image is local to VM131 and is not published by this repo.

Prior work in `~/Projects/cmp170hx/tuning-20260923/` contains PP2, MTP, Mamba block-table alignment, host PLE and SM80 FP8 byte-copy patches. Later changes also exist. Those files are research leads, not a verified reconstruction of the retained image. Before creating a source fork, extract its exact source tree, reconcile it against its upstream base, and preserve license notices and patch provenance. Avoid silently substituting today's upstream version.

The prior DeepSeek recipe in `~/Projects/ds41-flash-cmp170hx/` supplies relevant platform history. Its token rates are for a different model/backend and are not this project's baseline. CMP profiling restrictions make wall-clock kernel probes and end-to-end measurements particularly important.

## Model-specific work

[Qwen's official model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) identifies a hybrid QSA/Gated DeltaNet model with gated residuals and n-gram embedding tables. The local checkpoint declares `Qwen4ExpForConditionalGeneration` / `qwen4_exp`. It must not be treated as the older Qwen3-Next implementation.

The core has 125B parameters with 6B active per token, plus 51B n-gram embedding parameters and 4B MTP. A naive BF16 allocation already exceeds this rig's GPU memory. Selected experts per token reduce computation, not the need to store or fetch expert weights. Quantized weights plus deliberate host/table placement are foundational.

The PCIe x4 link makes frequent inter-GPU collectives and host transfers expensive. Preserve the existing PP2 baseline first; test TP or a new layer split only with paired measurements. Do not assume managed memory behaves like DGX Spark's memory system.

The completed [SM80 feasibility review](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/docs/qwen-sm80-feasibility.md) adds implementation gates: preserve the mixed NVFP4 checkpoint with host FP8 PLE; keep the QSA indexer BF16; verify actual Marlin expert execution and Triton/FLA GDN prefill on the retained build. Stock vLLM v0.32.0 rejects the relevant PP/PLE combination, while the reviewed newer source is still unvalidated on this rig. Do not upgrade or add FP8 cache flags to the baseline run. Checkpoint-size calculations are capacity estimates, not measured allocations or proof that local weights match the upstream artifact.

## Borrow Flare's boundaries

[Flare's design](https://github.com/NVIDIA/spark-local-inference) separates Python model preparation from Rust serving and makes buffers and conversation state explicit. Adopt those principles while retaining SM80 kernels:

1. Preparation: pinned tokenizer/checkpoint, quantization metadata, immutable model manifest and capacity plan.
2. Compute: long-lived CUDA worker, existing model implementation, persistent buffers and captured graphs where verified.
3. State: KV cache, DeltaNet recurrent state, n-gram history, position, reasoning history and speculative rollback travel together.
4. Control: Rust owns lifecycle and scheduling; Bend supplies bounded, independently checked policy decisions at this boundary.

Current `experiments/bend` proves count and bounded token/cache admission laws. No server uses them: the Rust prototype they were tested against was removed on 2026-12-24. It is not wired into vLLM, does not model full request state, and its proofs do not certify transport, external CUDA, or generated machine code.

## Ordered milestones and acceptance

1. **Foundation — complete:** read-only inventory, pinned launch plan, HTTP benchmark, Bend feasibility and verified tiny admission model. CPU tests pass; occupied hardware fails preflight. No speedup claim.
2. **Recover source and define contracts — source recovery next; the Rust contract/prototype was built, and removed on 2026-12-24 because no server used it any more; no GPU execution:** recover the retained vLLM tree and custom patch set without starting its container; record its base and build dependencies. Specify the Rust worker/policy contracts and build a small Rust lifecycle prototype against a fake worker. Accept when provenance is documented and tests cover bounded admission, disconnect/cancellation, duplicate or stale completions and worker failure without leaked reservations. Keep model execution in vLLM.
3. **Reproduce baseline — approved GPU window:** capture the current workload's restoration command; launch the pinned baseline on port 18421; verify health/model identity, a correct short answer and streaming; collect three identical measured requests after one warmup; stop only the experiment and restore/verify the prior service. Save raw data plus exact image/checkpoint metadata. Separately build the recovered source and verify it against the retained image before using it as a replacement.
4. **Integrate Rust and Bend control — CPU work can overlap window coordination:** implement the bounded policy bridge and extend laws to request identity and token/cache budgets. Test compiled policy decisions against a reference. Use the Rust frontend with the unchanged backend first; check streaming order, backpressure, cancellation and errors end to end. Rust remains frontend admission only until a worker contract explicitly transfers scheduling ownership. Record added latency; claim no inference acceleration from this step alone.
5. **Profile and optimize one measured bottleneck:** separate prefill, decode, PLE lookup/transfer, MoE matmul, PP transfer and host overhead. Include short and long contexts, warm/cold prefixes, concurrency 1/4/8, memory use and cancellation. Candidate changes include table row caching/prefetch, quantized MoE decode, graph buckets and MTP. Require paired timings and numerical/state/quality checks with the same workloads and sampling; retain rollback artifacts. Optimize the limiting component, regardless of language.
6. **Native execution runtime — research milestone:** prepare one bounded Qwen execution shape in Python and execute it from Rust with explicit CUDA buffer/context ownership. Compare logits within declared numerical tolerances, verify recurrent/cache state and speculative rollback, then measure host overhead. Expand supported shapes only after this passes. Keep the vLLM reference available; a Python-free serving loop is conditional on successful compatibility and performance evidence.

The first supported product is text-only Qwen3.8-Flash-Next on the existing two-card topology. Multimodal inputs, multiple model families, distributed clusters and broad vLLM feature parity are later scope. Initial HTTP compatibility is chat completions with streaming; long-context, tools and branching gain support only after dedicated correctness tests.

A whole new engine can grow from these boundaries. Starting with a large repository fork before recovering this rig's working modifications would discard useful evidence without accelerating the first measurement.
