# Status — 2026-10-31

Foundation implemented; inference and speedups remain unmeasured.

- User accepted the Bend + Rust + CUDA architecture. Python remains preparation/reference tooling and the initial vLLM worker. `docs/architecture.md` now defines ownership boundaries, migration gates and acceptance criteria. Milestone 2 Rust part: the `runtime/` worker-contract and lifecycle prototype (std-only, fake worker, 12 tests) is on branch `t3/rust-worker-contract-prototype`, awaiting Cody's merge; contract in `docs/worker-contract.md` on that branch.
- Read-only VM131 and hypervisor inspection confirmed two 64 GiB SM80 GPUs, asymmetric Gen2 links, about 104 GiB guest RAM, and hypervisor `ai`.
- Captured the retained customized Qwen vLLM image and invocation in `profiles/vm131-observed.json`. Current Maya/DeepSeek work occupies the GPUs and changed during inspection. No remote files/services or GPU workloads were changed.
- Added read-only inventory, guarded dry-run-first baseline launch, and an SSE chat benchmark with pinned sampling, usage-based metrics and credential-safe redirect handling.
- GPT 6.1 Sol implemented and reviewed the benchmark and tested current Bend. Bend 2.0.39 admission laws pass independent Lean-backed verification; compiled JS passes 4,225 cases; native C examples pass.
- Python checks: 16 tests passed, including a real local HTTP fixture (not a model), occupied/idle GPU gates, host/config drift, mount isolation and redirect rejection.
- Kimi K3.1 Pro completed the pinned-source feasibility review in `docs/qwen-sm80-feasibility.md`. It supports the retained NVFP4/host-PLE/custom PP2 baseline, with runtime verification still required. Stock v0.32.0 is not a drop-in replacement; preserve BF16 QSA indexer behavior and verify the actual SM80 expert and GDN kernel paths before tuning.

No actual Qwen startup, CUDA/Bend GPU test, model correctness evaluation or performance measurement has run in this project. The launch recipe depends on the retained local Docker image; source reconstruction remains a milestone.
- Retained vLLM source recovered read-only (`docs/source-provenance.md`): base `a5a30471` confirmed; upstream + Track B PLE + PP2 overlay + W4A16 MTP draft-head patch reproduces all 3,115 source files byte-for-byte. 19 substantive files changed, none unexplained; no QSA indexer change. All 18 shared objects match the upstream wheel. Raw artifacts are in `.local/recovered/`. Rebuild not yet attempted.
- 2026-10-31 20:22 UTC: Maya/DeepSeek (`maya-ds4`, PID 1845, port 8080, in an abandoned SSH session scope, not a systemd unit) still holds ~64 GiB on each GPU, idle. Baseline window awaits approval to pause it.
