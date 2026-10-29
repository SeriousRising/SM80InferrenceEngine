# Status — 2026-10-29

Foundation implemented; inference and speedups remain unmeasured.

- Read-only VM131 and hypervisor inspection confirmed two 64 GiB SM80 GPUs, asymmetric Gen2 links, about 104 GiB guest RAM, and hypervisor `ai`.
- Captured the retained customized Qwen vLLM image and invocation in `profiles/vm131-observed.json`. Current Maya/DeepSeek work occupies the GPUs and changed during inspection. No remote files/services or GPU workloads were changed.
- Added read-only inventory, guarded dry-run-first baseline launch, and an SSE chat benchmark with pinned sampling, usage-based metrics and credential-safe redirect handling.
- GPT 6.1 Sol implemented and reviewed the benchmark and tested current Bend. Bend 2.0.39 admission laws pass independent Lean-backed verification; compiled JS passes 4,225 cases; native C examples pass.
- Python checks: 16 tests passed, including a real local HTTP fixture (not a model), occupied/idle GPU gates, host/config drift, mount isolation and redirect rejection.
- Kimi K3.1 Pro assigned current Qwen/vLLM/SM80 source feasibility research; findings tracked in `docs/qwen-sm80-feasibility.md` when complete.

No actual Qwen startup, CUDA/Bend GPU test, model correctness evaluation or performance measurement has run in this project. The launch recipe depends on the retained local Docker image; source reconstruction remains a milestone.
