# Status — 2026-10-31

Retained Qwen baseline reproduced once (smoke only); no optimization measured yet.

- User accepted the Bend + Rust + CUDA architecture. Python remains preparation/reference tooling and the initial vLLM worker. `docs/architecture.md` now defines ownership boundaries, migration gates and acceptance criteria. Milestone 2 Rust part: the `runtime/` worker-contract and lifecycle prototype (std-only, fake worker, 12 tests) is on branch `t3/rust-worker-contract-prototype`, awaiting Cody's merge; contract in `docs/worker-contract.md` on that branch.
- Read-only VM131 and hypervisor inspection confirmed two 64 GiB SM80 GPUs, asymmetric Gen2 links, about 104 GiB guest RAM, and hypervisor `ai`.
- Captured the retained customized Qwen vLLM image and invocation in `profiles/vm131-observed.json`. Current Maya/DeepSeek work occupies the GPUs and changed during inspection. No remote files/services or GPU workloads were changed.
- Added read-only inventory, guarded dry-run-first baseline launch, and an SSE chat benchmark with pinned sampling, usage-based metrics and credential-safe redirect handling.
- GPT 6.1 Sol implemented and reviewed the benchmark and tested current Bend. Bend 2.0.39 admission laws pass independent Lean-backed verification; compiled JS passes 4,225 cases; native C examples pass.
- Python checks: 16 tests passed, including a real local HTTP fixture (not a model), occupied/idle GPU gates, host/config drift, mount isolation and redirect rejection.
- Kimi K3.1 Pro completed the pinned-source feasibility review in `docs/qwen-sm80-feasibility.md`. It supports the retained NVFP4/host-PLE/custom PP2 baseline, with runtime verification still required. Stock v0.32.0 is not a drop-in replacement; preserve BF16 QSA indexer behavior and verify the actual SM80 expert and GDN kernel paths before tuning.

First GPU window, 2026-10-31 20:48–21:10 UTC (approved by Cody): Maya paused, retained image `a0188619…` launched via `tools/launch_baseline.py --execute` at repo `0ac0e4f`, then stopped and Maya restored and verified (same command, 64 GiB/GPU, correct answer). Results in `baselines/2026-10-31-retained-pp2-smoke.json`:
- Startup 11 min with a cold cache: weights 38.6 GiB (PP0) / 44.9 GiB (PP1) in ~270 s, 19.2 GiB KV on PP0, 870,094-token KV pool (3.32x at 262K), init 318 s. Marlin NVFP4 MoE and FP8 host PLE confirmed in logs. Peak used GPU memory 53.8 / 63.0 GiB; host RAM used 79 GiB of 104.
- Correctness spot check: 17×23 → `391` (temperature 0).
- Warm-prefix smoke, 19-token prompt, 256 output tokens, MTP4, concurrency 1: three runs at 2.058 / 2.056 / 2.060 s end-to-end (≈124 output tok/s including latency), first text 0.157 s. This is a smoke measurement, not cold prefill or throughput under concurrency.
- Attempt 1 failed: the DeepSeek project's `keep-serving` watchdog restarted Maya 52 s after it was stopped. See `docs/execution.md` for the lock/unit convention now required.

No cold-prefill, long-context, concurrency or quality evaluation has run yet. The launch recipe depends on the retained local Docker image; source reconstruction remains a milestone.
- Retained vLLM source recovered read-only (`docs/source-provenance.md`): base `a5a30471` confirmed; upstream + Track B PLE + PP2 overlay + W4A16 MTP draft-head patch reproduces all 3,115 source files byte-for-byte. 19 substantive files changed, none unexplained; no QSA indexer change. All 18 shared objects match the upstream wheel. Raw artifacts are in `.local/recovered/`. Rebuild not yet attempted.
