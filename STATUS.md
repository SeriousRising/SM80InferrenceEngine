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

## Milestone 6: native layer 0 on SM80 (2026-11-01, GPU window approved by Cody until 2026-11-02 17:29Z)

The Rust executor runs decoder layer 0 natively (29 launches per step, package v2, AOT sm_80 Triton cubins, optional cuBLASLt) and matches vLLM on a real capture.

- Capture mode, `SM80_QKVZ_BF16=1`, all 8 recorded decode steps (5 tokens each): **PASS with `--gemm triton` and with `--gemm cublas`**. Gates (`docs/execution-package.md`): 1.5x the tie-free capture-wide vLLM envelope (max and p99), one BF16 ulp for BF16-stored outputs, router mismatches only on near-ties, near-tie tokens excluded from MoE-derived outputs.
- With cuBLAS the native output is nearly bit-identical to vLLM (decode_000001: streams, conv history 0; recurrent max 5.6e-6; no router exceptions), since vLLM's BF16 projections use cuBLAS too. With Triton the same step needs 24 ulp allowances and one near-tie exclusion.
- GPU step median (`--bench`, CUDA events): capture steps 3.30 ms Triton -> 2.75 ms cuBLAS. E1 shapes Triton -> cuBLAS+tuned W8A16: b1 2.25 -> 1.74 ms, b4 6.16 -> 5.63-6.85 ms (noisy), b16 12.13 -> 11.64 ms. Host enqueue 1.1-3.6 ms per step.
- W8A16 tuning (`--tune`, in_proj_qkvz N=16384 K=2560): `n32_k512_w4` wins every M bucket, 12-14 % faster than the default tile (0.118 -> 0.101 ms at M=1). W8 qkvz stays opt-in; BF16 qkvz is the correctness path.

- Unit Q (layers 0-2 with PLE, CPU only, branch `t3/layer-range-ple`): range packages with a host-side PLE table (`host_tensor` records into the checkpoint's FP8 shards, hash-checked at load), NumPy and Rust range references, executor range step (90 launches for 0-2), `layer0-run --layers/--ple-dir`, and layer-indexed capture mode. On CPU: Rust vs NumPy pass on real weights (streams max 8.3e-7); NumPy vs the layers 0-3 vLLM capture tracks vLLM, with exact n-gram ids and no real router mismatches (layer 1 streams max 0.0117 isolated); host PLE lookup exact vs vLLM on all 8 decode steps. Not run on SM80 yet.

- **Layers 0-2 with PLE (Unit Q, 2026-11-01):** capture mode against `.local/captures/layers0-3-20261101`, `--gemm cublas`, BF16 qkvz: **all 8 decode steps PASS**; host PLE lookup (n-gram ids and BF16 rows) matches vLLM exactly on every token. GPU step for the 3-layer range: 7.05 ms on the 5-token capture steps; E1 b1 3.89 ms, b4 16.5 ms, b16 35.6 ms (NVFP4 MoE 19.6 ms of it). Host enqueue 2.1 / 7.4 / 25.7 ms at b1 / b4 / b16: the host-side PLE path scales badly and is the next host-overhead target. Load: 0.75 s upload + 0.3 s kernel load plus the 51 GB PLE hash pass.

- **Layers 0-3 (Unit T, CPU only, branch `unit-t-layers0-3`):** S merged; one `hybrid_decode 0-3` package (`.local/packages/layers0-3.qep`, 6,463,472,640 bytes, sha256 `a26f99ec077a9b7e077863ed45dc44af7e30115eee436f7b275e62006dfbf725`, 47 s export) and a range step of 117-118 launches with QSA layer 3 (mock-tested). Capture history rebuild complete on all 8 steps; NumPy chained layer-3 reference tracks vLLM (selections exact on 67/67 tokens, no real router mismatches). E1 0-3 references `.local/e1-range0-3-*`. Not run on SM80 yet; commands in docs/execution.md "Unit T".

- **Layers 0-3 in one step (Unit T, 2026-11-01):** three GDN layers + PLE + the first QSA full-attention layer, 117-118 launches, `--gemm cublas`, AOT cubins for both kernel sets. Capture mode against `layers0-3-20261101`: **all 8 decode steps PASS** (after revision 2026-11-01-P99N: p99 limits apply from 1,000 values; step 0's layer-3 router weights had n=40); QSA selections exact on every step; layer 0 router weights 4.5e-8 from vLLM. GPU step 8.6 ms on the 5-token capture steps; E1 b1 4.65 ms (host 2.37), b4 20.1 ms (host 11.0), b16 43.4 ms (host 33.7). Host enqueue at b16 is ~5,800 driver calls per step (per-token snapshot copies + one event per op); that is the next host-overhead fix.

- **Host enqueue fix (Unit V, 2026-11-01):** event pool + step-boundary events, opt-in `--kernel-timing`, one snapshot copy per array per layer: 181 driver calls per layers 0-3 step at every shape (was 1,306 / 4,726 / 9,766). SM80, layers 0-3, `--gemm cublas`: host enqueue 1.79 / 1.89 / 2.08 ms at b1 / b4 / b16 (was 2.37 / 11.0 / 33.7); GPU 3.57 / 14.5 / 31.1 ms (was 4.65 / 20.1 / 43.4 — the per-op events cost GPU time too); capture steps 6.3 ms GPU (was 8.6), **8/8 PASS**, QSA selections exact.

- **Caveat (Opus review, 2026-11-02):** the layers 1-3 envelopes behind the 0-3 PASS are inflated by reference router ties carried down from earlier layers (e.g. layer-2 router-weight limit ~7x vLLM noise), so the 0-3 PASS does not yet show layers 2-3 match vLLM to its real noise level. Fix in Unit Z.

- **CUDA graph replay (Unit Y, 2026-11-02, `--cuda-graph`, opt-in):** one graph per (batch, tokens/request, layer range, QSA split/scores) bucket, eager path unchanged; not captured past 2,048 positions. SM80, layers 0-3: capture 8/8 PASS with graphs; `--compare-eager` bit-identical on all 8 steps; capture steps GPU 6.3 -> 5.05 ms, host ~1.0 ms. E1 eager -> graph (GPU now excludes host staging): b1 2.66 -> 2.38 ms GPU, host 1.76 -> 0.93; b4 13.48 -> 13.25, host 1.89 -> 1.05; b16 29.94 -> 29.68, host 2.03 -> 1.18. Instantiate 0.8-2.7 ms per bucket, 187 nodes.

## Hillclimb on VM131 (2026-10-31 21:45Z to 2026-11-01 15:30Z, Maya paused with Cody's approval)

**Recommended config: `experiments/vllm/rec-v2.json`** = retained command + W8A16 overlay (`patches/vllm/w8a16/`, `SM80_W8A16=1`) + `--max-num-batched-tokens 8192` + `--gpu-memory-utilization 0.94` + `TRITON_CACHE_DIR=/root/.cache/triton`. It runs on either the retained image or `qwen38-pp2:rebuilt` (`build/`).

Measured against the retained baseline (means of per-launch medians; launches vary ~4 % single-stream and ~15 % concurrent, so concurrent cells use the median of three passes):
- Single-stream decode: 137.2 tok/s (16 baseline launches, 131.5-146.7) -> 148-151 (rec-v2 149.1 / 150.8; earlier 0.96 variant 147.9 mean over 7 launches): about +8 %.
- Cold 32k-token prompt: 5,455 -> ~6,120 tok/s (+12-14 %); two concurrent 32k prompts +23 %.
- 16-way decode: ~620-645 tok/s aggregate; 8-way ~445-460; 32-way no higher than 16-way (compute and power bound).
- Quality gate on every run: arithmetic 24/24, long-context recall 6/6 at ~27k and ~91k tokens, tool call parsed, reference-text drift inside the baseline range.
- Memory: KV pool 870,094 -> 547,992 tokens (2.09 full 262k requests). At 0.96 the same config logged CUDA allocator OOM warnings on GPU 1 during 32k prefill (KV 627,472); `--max-num-batched-tokens 16384` hit a fatal OOM. GPU 1 (lm_head, MTP, int8 copies) is the tight card.
- Restarts: with the Triton cache in the mounted cache directory, the second launch started in 433 s instead of ~600 s and skipped the cold-shape JIT stalls (first 8-way warmup pass 453 vs ~200 tok/s). The retained production config would benefit from the same env setting.

Measured and rejected (rows in `docs/hillclimb-decisions.tsv`): async scheduling (already on), MTP depth 2/3/5 and batch-size-dependent depth (MTP2 +4 % at 16 users but -8 % single-stream; dynamic depth -18 % at 16 users after fixing its drafter cudagraph bug), GDN metadata sharing (host work hides under GPU work), vLLM online FP8 for dense layers (Marlin FP8 slower than cuBLAS BF16 at M<=5), Humming MoE backend (-3.5 %), custom Triton NVFP4 MoE kernel (0.22x Marlin), draft-vocab pruning (estimated +1-3 %, below resolution), max-num-seqs 32, mnbt 16384 (OOM).

What limits it: single-stream decode is GPU-bound (~20 ms per speculative step; Marlin NVFP4 MoE ~8.6 ms at 48-62 % of copy bandwidth, FP4 dequant is ALU-bound on the 74-SM part); prefill and multi-user decode run both cards at the 175 W power cap. Remaining hardware lever: the power limit (Cody kept 175 W on 2026-09-26). CUPTI kernel tracing is unavailable on the CMP 170HX.

Also delivered: reproducible image (`build/`, verified identical, runtime A/B equal), Rust frontend verified end to end against vLLM (no measurable cost, disconnect aborts generation), Bend budget admission laws (13 laws, 8,609 differential cases), harness (`tools/bench_suite.py`, `tools/quality_gate.py` with failing thresholds, `tools/compare_runs.py`, `tools/run_queue.sh`, `tools/sync_vm131.sh`).

- **PP rank 0 natively (Unit W, CPU only, branch `rank0-layers0-23`):** one step for embedding + layers 0-23 (18 GDN + 6 QSA). Package `.local/packages/layers0-23.qep` (38,452,230,144 bytes, sha256 `bd97cde1…`, 3 min 31 s export; PLE table and `embed_tokens` stay in the checkpoint as host tensors). Device footprint checked at load: 42.4 GiB at `--max-context 4096` (weights 35.8, GDN state 4.7, QSA caches 0.8, 1 GiB reserve). Capture overlay: `SM80_CAPTURE_LAYERS` takes lists/ranges, `SM80_CAPTURE_FULL_LAYERS` keeps state for a subset (variant `capture-rank0.json`: 0-23, full 0-3, about 1 GB estimated). New gate: replay from position 0 (chained + isolated per layer) against envelopes `tools/compare_range.py` measures; on `layers0-3-20261101` the NumPy replay passes (selections exact, no real router mismatches). Not run on SM80; commands in docs/execution.md "PP rank 0 natively".

