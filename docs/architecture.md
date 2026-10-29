# Architecture decision — 2026-10-29

## Start from the existing vLLM work

The useful baseline is the customized image on VM131, not an unmodified vLLM wheel. Its recorded upstream revision is `a5a30471ff2bb7f0824f2da10e358af98d304472`; image identity and complete invocation are in `profiles/vm131-observed.json`. That upstream SHA alone does not reproduce the custom image. The image is local to VM131 and is not published by this repo.

Prior work in `~/Projects/cmp170hx/tuning-20260923/` contains PP2, MTP, Mamba block-table alignment, host PLE and SM80 FP8 byte-copy patches. Later changes also exist. Those files are research leads, not a verified reconstruction of the retained image. Before creating a source fork, extract its exact source tree, reconcile it against its upstream base, and preserve license notices and patch provenance. Avoid silently substituting today's upstream version.

The prior DeepSeek recipe in `~/Projects/ds41-flash-cmp170hx/` supplies relevant platform history. Its token rates are for a different model/backend and are not this project's baseline. CMP profiling restrictions make wall-clock kernel probes and end-to-end measurements particularly important.

## Model-specific work

[Qwen's official model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) identifies a hybrid QSA/Gated DeltaNet model with gated residuals and n-gram embedding tables. The local checkpoint declares `Qwen4ExpForConditionalGeneration` / `qwen4_exp`. It must not be treated as the older Qwen3-Next implementation.

The core has 125B parameters with 6B active per token, plus 51B n-gram embedding parameters and 4B MTP. A naive BF16 allocation already exceeds this rig's GPU memory. Selected experts per token reduce computation, not the need to store or fetch expert weights. Quantized weights plus deliberate host/table placement are foundational.

The PCIe x4 link makes frequent inter-GPU collectives and host transfers expensive. Preserve the existing PP2 baseline first; test TP or a new layer split only with paired measurements. Do not assume managed memory behaves like DGX Spark's memory system.

## Borrow Flare's boundaries

[Flare's design](https://github.com/NVIDIA/spark-local-inference) separates Python model preparation from Rust serving and makes buffers and conversation state explicit. Adopt those principles while retaining SM80 kernels:

1. Preparation: pinned tokenizer/checkpoint, quantization metadata, immutable model manifest and capacity plan.
2. Compute: long-lived CUDA worker, existing model implementation, persistent buffers and captured graphs where verified.
3. State: KV cache, DeltaNet recurrent state, n-gram history, position, reasoning history and speculative rollback travel together.
4. Control: bounded admission, cancellation and scheduling; Bend is an experiment at this boundary.

Current `experiments/bend` proves only count conservation and a capacity bound. It is not wired into vLLM, does not model full request state, and its proofs do not certify external CUDA or generated machine code.

## Ordered milestones and acceptance

1. **Foundation (this change):** read-only inventory, pinned launch plan, HTTP benchmark, Bend feasibility and verified tiny admission model. CPU tests pass; occupied hardware fails preflight. No speedup claim.
2. **Reproduce baseline:** arrange an exclusive VM131 window; capture the current workload's restoration command; launch on port 18421; verify health/model identity, a correct short answer and streaming; collect three identical measured requests after one warmup; stop only the experiment and restore/verify the prior service. Save raw data plus exact image/checkpoint metadata.
3. **Make a source fork reproducible:** recover the retained vLLM tree and custom patch set without starting its container, pin build inputs, build separately, validate output equivalence against milestone 2. Keep the baseline image intact.
4. **Profile the real workload:** separate prefill, decode, PLE lookup/transfer, MoE matmul, PP transfer and scheduler overhead. Include short and long contexts, warm/cold prefixes, concurrency 1/4/8, memory use and cancellation. Cache/state correctness is a gate, not a throughput tradeoff.
5. **Optimize one measured bottleneck:** candidate areas are table row caching/prefetch, quantized MoE decode, graph bucket sizes, scheduling or MTP. Require paired timings and quality checks with the same prompts, token budget and sampling. Short smoke timings are not evidence of long-context or tool-use quality.
6. **Bend integration:** extend laws to request identity and token/cache budgets, then integrate one explicit worker protocol. Measure boundary overhead. Consider Bend numerical kernels only after a standalone SM80 operation passes numerical comparisons and useful throughput tests.

A whole new engine can grow from these boundaries. Starting with a large repository fork before recovering this rig's working modifications would discard useful evidence without accelerating the first measurement.
