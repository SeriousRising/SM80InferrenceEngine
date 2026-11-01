# Status — 2026-11-01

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

## Hillclimb on VM131 (2026-10-31 21:45Z onward, Maya paused with Cody's approval until 2026-11-02 22:00Z)

Recommended config: `experiments/vllm/w8a16-mnbt8k.json` (retained image plus the W8A16 overlay and `--max-num-batched-tokens 8192`). Against the retained baseline in alternating launches: single-stream decode median 147.1 / 143.7 vs 137.0 / 134.1 tok/s (+7 %, paired by prompt +9 %), one cold 32k prompt +13.5 %, two concurrent 32k prompts +23 % aggregate; 8-way decode within its per-launch spread; arithmetic 24/24 and reference-text drift unchanged. KV pool 870k -> 754k tokens.

Measured and rejected (details in `.audit/hillclimb.tsv`, local): async scheduling (already on), MTP depth 3/5 (no robust gain), GDN metadata sharing (CPU saved, decode unchanged; host work is hidden under GPU work), vLLM online FP8 W8A16 for dense layers (Marlin FP8 slower than cuBLAS BF16 at M<=5), Humming MoE backend (-3.5 %). Findings: CUPTI kernel tracing is unavailable on the CMP 170HX; single-stream decode is GPU-bound; one long prompt keeps both GPUs at the 175 W power cap; Marlin NVFP4 MoE reaches 48.5 % of copy bandwidth at 5 tokens (~8.6 ms of a 20.8 ms step), the largest remaining lever.

Harness: `tools/bench_suite.py` (warmup converges before measuring; 8-way numbers vary ~15 % between launches, so they need two launches per side), `tools/quality_gate.py` (arithmetic, memorized passage, reference-text drift), `tools/compare_runs.py`, `tools/run_queue.sh`.

Update 2026-11-01 11:40Z:
- Reproducible image: `build/build.sh` rebuilds the serving image from the pinned CUDA base, 203 hash-locked wheels, the pinned vLLM wheel and the three recorded patch stages (on VM131: `sudo DOCKER_BUILDKIT=0 bash build/build.sh`, buildx is not installed). `build/verify.sh qwen38-pp2:rebuilt` passes against the retained image (all vLLM source and shared objects, vendored trees, 204 distributions, PLE helper); runtime A/B matches (decode_c1 137.6 vs 136.3, c8 452.8 vs 444.4, 32k prefill 5483 vs 5476, quality gate identical). Variants can now select the rebuilt image.
- Multi-user (corrected 13:15Z): two alternating rounds with 8- and 16-way cells as median of three passes. Recommended config (MTP4): single-stream 149.1 / 149.9, 8-way 449 / 441, 16-way 618 / 628 tok/s. MTP2: 137.5 / 145.1, 451 / 468, 638 / 659. Batch-size-dependent depth: 149.3 / 150.0, 435 / 440, 505 / 508. Earlier single-pass 16-way numbers (453, 529 for MTP4; "+46 % for MTP2") were JIT stalls on unseen batch shapes: first passes read 283 and 387. MTP4 stays the recommendation; dynamic depth is rejected (the drafter cudagraph fix in `patches/vllm/dynsd/` is kept for the record). All runs passed the quality gate.
- Rust frontend verified end to end in front of the recommended server (no measurable throughput cost, disconnect aborts generation). Bend budget admission laws merged (13 laws, 8,609 differential cases agree with Rust).
- Closed: custom NVFP4 MoE kernel (Triton prototype 0.22x Marlin; FP4 dequant ALU-bound on the 74-SM part), draft-vocab pruning (net +1-3 % estimated, below resolution).
