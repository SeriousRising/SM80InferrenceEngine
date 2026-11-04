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

## Exact GDN convolution and recurrence (Unit BBB, CPU complete)

`--gdn-kernels fused-exact` keeps the legacy path as the default and replaces five GDN conv/recurrent launches with three at flattened M<=5. The fused convolution writes the same history and rolling state, prepares Q/K normalization and gating once per head, and preserves every FP32 recurrent snapshot for MTP rollback. Triton interpreter checks are bit-identical to the legacy sequence at M=1..5, for an uneven two-request batch, and for a second step after every MTP4 acceptance count. Mock tests cover launch counts, buffer flow, default selection, and M>5 fallback. The 28-kernel SM80 AOT build, full Python suite (153 passed, 16 skipped), and Rust fmt/clippy/test gates pass. GPU timing and device bit-identity remain unverified; commands and the 0.10-0.25 ms/rank M=5 gain hypothesis are in `docs/gdn-recurrent.md`.

## Large native prefill chunks (Unit DDD, CPU complete; GPU pending)

`sm80-generate` and `sm80-serve` accept `--prefill-chunk N` up to 80 (default 5), reusing the existing 80-row scratch on both ranks and PP payload copies. Long prefill is eager and writes only final GDN/PLE state; decode/MTP keeps five-row rollback pools and graphs. QSA defers its raw-index ring write until every compression group finishes, avoiding large-chunk ring aliasing. GDN and QSA interpreter checks are exact at T=80 against sequential 5-token chunks; PLE final-history has a GPU-only check because the unchanged PLE kernel is not a reliable repeated-launch interpreter oracle. Rust 236 passed/13 ignored, Python 159 passed/18 skipped, 13 focused Triton tests passed, and both kernel sets rebuilt (29 layer-0, 8 QSA). Numerics, the 27/256/2629 timing matrix, capture/replay gates, near-tie generation comparisons, reset check and matched bench commands are in `docs/long-prefill.md`. No GPU timing or PLE device result yet; the default remains 5.

## End-to-end parity with vLLM, single stream (main add3855, 2026-11-03 ~22:40Z)

`sm80-serve` with every merged flag (`--moe-backend marlin --w8a16-backend marlin --w8a16-tuning --hc-kernels fused-exact --gdn-kernels fused-exact --prefill-chunk 80 --mtp 4 --draft-head w8a16 --draft-vocab .local/draft-ids-65536.json --cuda-graph --pp-peer on`) under `tools/bench_suite.py --cells decode_c1_256 --sampling greedy-nothink` — the same harness, prompts and settings as the vLLM retained-baseline row: **147.5 tok/s end to end** (vLLM 146.8), decode median 156.1 tok/s (vLLM 160.2), prefill median **326 prompt tok/s** (vLLM 164; `prefill_med` is prompt tokens / time to first text, so higher is better — first text arrives in 75-102 ms vs 122-219 ms before DDD). Single-stream greedy decode is now at parity with vLLM end to end; vLLM keeps a small decode edge and remains far ahead on concurrent batches (native serves one sequence at a time) and on long-prompt prefill (2,629 tokens: native 5.6 s).

## Long prefill chunks (Unit DDD, merged 2026-11-03)

`--prefill-chunk 80` (sm80-generate and sm80-serve; default 5) lets one request process up to 80 prompt tokens per step, reusing the existing 80-row scratch; prefill steps run eagerly and write only the final GDN conv/recurrent and PLE state (no per-token rollback snapshots); QSA defers raw-index ring writes so large chunks cannot alias the ring; decode and MTP keep their 5-token steps and CUDA graphs. The review found a PLE final-history grid-axis bug (95 % of channels stale after a long chunk) and a QSA ring write race, both reproduced on SM80 and fixed before merge. On SM80 with the full flag set: prefill 27-token prompt 401 -> 290 ms, 29 tokens 406 -> 293 ms, 2,629 tokens 12.7 -> **5.6 s**; generated text identical to 5-token chunks except at the known 1-step near-tie on the steam prompt; the default path's capture and replay gates are unchanged.

## Prefill throughput at 80-token chunks (Unit EEE, merged 2026-11-04)

`layer0-run --perf-step --perf-tokens` now runs 1..=80 (above 5 the step is a single-request prefill chunk), so prefill is itemized per family on both ranks. Under their existing opt-in flags, dense Marlin W8A16 splits prefill GEMMs above M=16 into <=16-row calls (decode above 16 rows stays on Triton) and HC `fused-exact` applies at prefill shapes. `sm80-generate --record-margins` now downloads only the emitted last row of a prefill chunk; before, it pulled all 80 FP32 logits rows (79 MB, ~70 ms per chunk), which inflated every earlier long-prompt figure by ~2.3 s (serve never records margins).

On SM80 (best-known flags, `--prefill-chunk 80`):
- 80-token step per rank: rank 0 31.2 ms (GDN conv/recurrent 9.9, MoE 8.1, GDN projections 4.8, QSA 4.1, HC 3.6), rank 1 32.7 ms. The ranks run one after the other, so each chunk costs both.
- 2,629-token prompt: 5.55 s on main -> 5.19 s with EEE -> **2.76 s** with EEE + the margins fix (~950 prompt tok/s). 27/29-token prompts 290/293 -> 275/265 ms.
- Default-path generated ids vs main: short PASS, steam PASS_NEAR_TIE (token 78, known pair), long PASS. Layers0-3 capture was not rerun (decode unchanged).
- `--gdn-kernels chunk-prefill` (a fused WY chunked delta-rule kernel, now with an exact forward-substitution inverse) is **slower** on this card: GDN family at 80 tokens 9.9 -> 24.9 ms per rank, 2,629-token prompt 2.76 -> 3.76 s, and its steam output differs at token 97 (1-step margins). Kept opt-in; not recommended. Details in `docs/prefill-throughput.md` §7.

## Overlapped two-rank prefill (Unit FFF, merged 2026-11-04)

`--pp-overlap-prefill` (shared by `sm80-generate` and `sm80-serve`, default off) overlaps the two pipeline ranks across prefill chunks: a scoped rank-1 worker runs chunk n, its commit and the MTP drafter absorb while rank 0 computes chunk n+1. Per-rank kernels and commit order are unchanged, so outputs are bit-identical; in peer mode rank 0's stream waits on rank 1's copy-completion event before it rewrites the payload rows. Decode stays serial. `sm80-generate` reports `prefill_including_absorb_ms` (time to first token including drafter absorb) next to `prefill_ms`.

On SM80 (best-known flags, `--prefill-chunk 80`, MTP4):
- Generated ids **identical** with and without the flag on the short (51 tokens), steam (256) and 2,629-token prompts, in peer and host staging modes.
- 2,629-token prompt, time to first token including drafter absorb: **3.07 -> 2.00 s** (repeat 3.08 -> 2.01; host staging 3.08 -> 2.06). One-chunk prompts are unchanged (298 ms). About 60 ms per 80-token chunk against a ~50 ms bound (rank 1 + absorb); the ~10 ms gap is unexplained.
- `sm80-serve` with the flag: the reset check passes (same reply and generated ids before and after a 2,629-token request and an aborted stream); the 2,629-token request takes 1.75 s end to end.

Mock tests cover serial/overlap equality including the drafter (one-hot glue fixture; fails if the drafter gets the wrong next id), the payload wait's stream, event and position, and reset after injected copy/download errors. Design and recipe: `docs/pp-overlap-prefill.md`.

## Native serving behind the Bend frontend (Unit CCC, merged 2026-11-03)

`sm80-serve` serves the native engine as an OpenAI-compatible HTTP server (`/health`, `/v1/models`, `/v1/chat/completions` with SSE streaming and usage; greedy only, sampling parameters are a 400), sharing engine setup with `sm80-generate` (`serve::engine`). One worker owns the engine; requests queue (16) and reset the engine between requests; any engine error marks the server dead (`/health` 503). `sm80-frontend --policy bend` (milestone 4's Bend admission policy) fronts it unchanged. On VM131 with the best-known flags (Marlin MoE + dense Marlin, UU tuning, fused-exact hc, w8a16 draft head with the 64k draft vocabulary, MTP4, CUDA graphs, peer PP):
- Smoke: "1 ... 20" (51 tokens, stop), 17 x 23 = "391", temperature 1 -> 400; streamed text identical to `sm80-generate` (949 characters).
- Reset check: the same prompt gives byte-identical text and identical generated ids before and after a 2,629-token prompt and an aborted MTP stream.
- `tools/bench_suite.py --cells decode_c1_256 --sampling greedy-nothink` (same harness and prompts as the vLLM row above): native direct **141.6 tok/s** end to end (decode median 156.4, prefill median 190 prompt tok/s); through `sm80-frontend` with the Bend policy **140.5 tok/s** (155.3, 187 prompt tok/s); vLLM retained baseline 146.8 (160.2, 164 prompt tok/s). End to end native is **0.96x vLLM** for single-stream greedy decode; the Bend frontend costs about 1 %.

## Fused GDN conv prep (Unit BBB, merged 2026-11-03)

`--gdn-kernels fused-exact` fuses the GDN conv history, causal conv1d update, unpack and the Q/K normalization / decay / beta precompute into `gdn_conv_prepare`, followed by `gdn_recurrent_prepared` (5 -> 3 launches per GDN layer at <= 5 tokens). On SM80 it is bit-identical to the legacy kernels (device test 11/11 exact incl. every MTP4 rollback transition; long-prompt greedy ids identical; layers0-3 capture 7/8 as before) and trims gdn_conv_recurrent from 1.29 to 1.04 ms per rank at 5 tokens (0.79 -> 0.55 at 1 token); paired MTP4 rounds ~0.2 ms faster.

## Dense Marlin W8A16 (Unit ZZ, merged 2026-11-03)

`--w8a16-backend marlin --marlin-dense-kernels build/kernels/marlin_dense` runs the int8 GDN qkvz projection (and the int8 draft head, padded to 128 rows) through a raw-CUDA port of vLLM's dense Marlin GEMM (`kU8B128`, BF16 per-channel scales) at M<=16, repacked on the GPU at load (originals stay resident: ~0.76 GB qkvz + the draft head per rank). On SM80: repack and scale permutation byte-exact against vLLM's own; GEMM within 1-2 BF16 steps of the Triton W8A16 kernel (Marlin's BF16 scales are a per-row gain change of up to 2^-8); GDN projections at 5 tokens 2.83 -> 1.76 ms per rank; long-prompt greedy ids identical to the Triton path; paired MTP4 round **23.5 -> 21.4 ms** (rank GPUs 9.5 -> 8.6/8.4 ms, drafter 3.1 -> 3.0 ms), close to vLLM's ~20.8 ms step.

## Pruned draft vocabulary (Unit XX, merged 2026-11-03)

`--draft-vocab FILE.json` (with `--draft-head w8a16`) builds the drafter's int8 head from only the listed token rows (padded to a multiple of 32) plus a device id map, so `lm_argmax` returns full-vocabulary ids; verification keeps the full BF16 head. Paired A/B on the long prompt (alternating full, 64k, 32k): round 26.6-26.9 ms (full) -> **24.6-24.9 ms (64k)** -> 24.0-24.1 ms (32k); drafter GPU 4.1 -> 2.3 -> 1.9 ms; acceptance 3.00 / 3.00 / 2.74 tokens per round, so 64k gives the best throughput (113 vs 104 tok/s; 32k 106). Generated ids first differ from the full-vocabulary run at token 87, the known 1-step near-tie pair. The id files (`.local/draft-ids-{16384,32768,65536}.json`, from `tools/draft_vocab.py` on vLLM's own outputs) are sorted by id, so only whole files are accepted with `--draft-vocab-size`.

## Exact hc elementwise fusion (Unit VV2, merged 2026-11-03)

`--hc-kernels fused-exact` keeps the legacy hc combine + RMS kernels and the cuBLASLt projections, and replaces the low-rank SiLU plus two strided copies with one down epilogue and widens the gated mix. On SM80 it is bit-identical to the legacy path (device test 8/8, layers0-3 capture 7/8 as before, long-prompt greedy ids identical) and saves ~0.2 ms of hc per rank: greedy 16.0 -> 15.4 ms/token, paired MTP4 round 27.6 -> 26.4-26.7 ms. (Unit VV's `fused-elementwise`, which also reordered the RMS sum, saved a little more but lost capture step decode_000004 by one element and stays opt-in only.)

## MoE tail tiling and register router (Unit WW, merged 2026-11-03)

`silu_and_mul` and `moe_reduce_shared_gate` now tile over the hidden dimension (5 -> 25 and 5 -> 50 programs at 5 tokens) and `router_top10` keeps its top-10 in registers. On SM80: MoE at 5 tokens 3.02 -> 2.82 ms (rank 0) and 3.08 -> 2.92 ms (rank 1); long-prompt greedy ids identical to the previous main; layers0-3 capture 7/8 (decode_000005, as before); paired MTP4 round ~27.8 -> ~26.9 ms. The device test found the tiled reduce one BF16 step off the old kernel in 1 of 10,240 elements at 4 tokens, so it is not strictly bit-identical. The opt-in `--shared-int8` (int8 shared expert on the W8A16 GEMV) is slower on this card (MoE 4.49 ms at 5 tokens, round 30.4 ms).

## Native vs vLLM, matched single-stream benchmark (2026-11-03)

Same five `tools/bench_suite.py` SHORT_PROMPTS, greedy, chat template with thinking off, 256-token cap, MTP4, one request at a time, both on VM131's two CMP 170HX.
- **Native** (main 97fee80: `--cuda-graph --moe-backend marlin --w8a16-tuning --draft-head w8a16`, peer PP): decode **115.6 tok/s** mean (108.0 / 139.4 / 133.4 / 94.6 / 102.5 per prompt), 3.55 tokens/round mean, prefill 395-510 ms. Round ~27-30 ms.
- **vLLM retained baseline** (`decode_c1_256`, `--sampling greedy-nothink`, 2 requests per prompt): decode-only **174.4 tok/s** mean (first-text to end; per prompt ~160 / 223 / 212 / 135 / 141), end-to-end 146.8 tok/s aggregate, spec acceptance 3.4 per draft step, prefill median 164 prompt tok/s.
- **Re-run on main d28e13d (2026-11-03 11:20Z)** with every merged improvement (`--hc-kernels fused-exact --draft-head w8a16 --draft-vocab .local/draft-ids-65536.json` on top of the flags above): decode **134.2 tok/s** mean (125.4 / 158.8 / 161.8 / 104.2 / 121.0), generated ids identical to the earlier native run on all five prompts; native/vLLM ≈ **0.77**.
- **Re-run on main 7a2b795 with Unit ZZ (2026-11-03 ~15:00Z)**, adding `--w8a16-backend marlin --marlin-dense-kernels build/kernels/marlin_dense`: decode **146.5 tok/s** mean (140.7 / 173.7 / 171.6 / 114.9 / 131.4), 3.58 tokens/round mean; native/vLLM ≈ **0.84**. Ids differ from the previous native run on four prompts (Marlin's BF16 scales; the long-prompt greedy check showed identical ids, these MTP runs were not margin-checked). vLLM's `mean_acceptance_length` (3.40) is 1 + accepted drafts per round, the same quantity as native `mean_emitted_per_round`, so the remaining gap is round time (vLLM ~19.5 ms implied vs native ~21.4 ms on the long prompt), not acceptance.
- Ratio native/vLLM ≈ 0.66 on every prompt, i.e. a vLLM verify round is ~20 ms vs native ~28 ms. The gap is GPU kernel time (native round = rank 0 ~11 + rank 1 ~10 + drafter ~5 ms, host overhead ~1.5 ms). Earlier 137-151 tok/s vLLM figures used temperature-1 sampling with thinking on and are not comparable.

## Bit-exact HC elementwise subset (Unit VV2, CPU complete)

`--hc-kernels fused-exact` keeps legacy `hc_combine` + `hc_gemma_rms_norm` and VV's down epilogue + wide gated mix. A normal mix uses six launches and zero HC split copies (legacy: six launches plus two copies); rank 0 uses 289 launches and rank 1 uses 294. The unchanged combine/RMS inputs and reduction order, identical GEMMs, and bit-exact epilogues give an inductive end-to-end bit-identity argument. All 8 Triton interpreter cases require and observe exact-stage equality vs legacy; elementwise normed tolerance is separately capped at two BF16 steps. Mock tests now assert buffer identities and producer/consumer pointers, new HC kernels are classified as `hc`, and the split-K scratch borrow is documented. Gates: Rust 190 passed/13 ignored plus all other suites, Python 150 passed/14 skipped, focused Triton 7 passed, fmt/clippy clean. GPU device, t1/t5 both-rank perf, layers0-3 capture, and exact generated-id checks are prepared in `docs/hc-elementwise.md` but not run.

## Draft-only W8A16 lm_head (Unit SS, merged 2026-11-03)

`sm80-generate --draft-head w8a16` gives the MTP drafter an int8 per-row copy of the lm_head (quantized at load, +0.59 GiB on GPU 1) run through UU's GEMV build; target verification keeps the BF16 head, so emitted tokens are the target's greedy choices. Paired A/B on the long prompt (bf16, w8a16, w8a16, bf16; all with `--w8a16-tuning`): MTP4 round 28.5 -> **27.6 ms**, drafter GPU 4.77 -> 4.17 ms. The w8a16 run's text first differs at token 87, the same 0-1-step near-tie pair (5819/2279) earlier runs passed under the near-tie rule; on that text acceptance was 3.00 tokens/round and throughput 101 tok/s (vs 91.6 for the bf16-draft text at 2.77 tokens/round — acceptance depends on the text, round time is the like-for-like number). With the default kernel the w8a16 head was slower (drafter 7.9 ms), so it depends on UU.

## GDN projection GEMV (Unit UU, merged 2026-11-03)

New W8A16 GEMV kernels (all M<=5 rows per program, 512-program grid, 128-bit weight loads) are selectable through the W8A16 tuning table; a tuner run on SM80 picks them for M<=4 and keeps the tiled `n32_k512_w4` build at M>=5. GDN projections per 24-layer rank: 1 token 2.92 -> 1.58 ms, 5 tokens 3.16 -> 2.83 ms. Long prompt with `--w8a16-tuning .local/timing/w8a16-tuning-uu.json`: greedy **15.3 ms/token** (from 18.9), MTP4 round 28.5 ms (from 29.3; tok/s on this run 91.5 because acceptance fell to 2.77 on different text — round time is the like-for-like number). BF16 GEMVs for the other GDN projections (`--gemm-triton-ops gdn`) are slower than cuBLASLt (3.69 ms at t5) and stay opt-in. Layers0-3 capture gate with BF16 qkvz and the BF16 GEMVs: 8/8 PASS.

## Marlin align, GEMM routing (Unit RR, merged 2026-11-02)

`marlin_moe_align8` is now block-parallel (scan + stable rank scatter): bit-identical to the serial kernel, 17 us per launch instead of ~62 us, so MoE at 5 tokens drops to 3.02 ms (rank 0) / 3.08 ms (rank 1) per 24 layers. Long prompt with ids identical to PP: greedy 18.9 ms/token, MTP4 29.3 ms/round, **95.4 tok/s** (round = rank 0 GPU 11.5 + rank 1 GPU 10.5 + drafter 5.8 ms).

`--gemm-triton-ops hc,router,shared,qsa,gdn,ple,final|all` routes BF16 GEMM families to the Triton kernels under `--gemm cublas`; default off. Triton is ~3x slower at these M<=5 shapes (hc family 3.0 -> 9.1 ms/rank; everything 12.0 -> 22.0 ms/rank), but with the hc GEMMs on Triton the layers0-3 capture gate passes 8/8: the long-standing decode_000005 chained failure comes from cuBLAS rounding in the hc low-rank projections, not from a native-path bug. `--moe-backend marlin-hybrid` (Triton at M=1, Marlin at M>=2) needs both expert layouts and does not fit a 24-layer rank.

## Rank-0 staging (Unit PP, merged 2026-11-02)

Rank 0 spent 16.9 ms of every 49.7 ms MTP round in host `stage_inputs`; rank 1 spent 0.2 ms. PP hashes the PLE n-gram ids first and issues `madvise(MADV_WILLNEED)` on the needed PLE and embedding rows (memory-mapped host tables), marks those mappings `MADV_RANDOM` instead of `MADV_SEQUENTIAL`, prefetches the next round's rows while the drafter runs, and drops the staging fence. Ids are identical to the previous main build on the short MTP4, long greedy and long MTP4 runs. Long prompt, MTP4, `--phase-timing` medians: rank-0 staging 16.85 -> 0.43 ms (PLE gather 0.24 ms), round 49.7 -> 32.1 ms = rank 0 13.2 + rank 1 12.2 + drafter 6.3 ms, **87.4 tok/s** (from 58.1); greedy 20.4 ms/token; prefill ~450 ms. vLLM's retained config measured ~124-137 tok/s on the same kind of request.

## Marlin NVFP4 MoE (Unit OO, merged 2026-11-02)

`--moe-backend marlin` (with `--marlin-kernels build/kernels/marlin_moe`, built by `tools/build_kernels.py --set marlin_moe`) runs the routed experts with a raw-CUDA port of vLLM's Marlin MoE (a5a30471, Apache-2.0), weights repacked on the GPU at load one projection at a time. Default stays Triton. On SM80:
- Device test (`tools/test_marlin_moe.py`): preprocessing byte-exact with vLLM's `prepare_nvfp4_moe_layer_for_marlin`; gate/up and down each within 1-2 BF16 steps of our Triton kernels at M=1..5 incl. shared experts; chained mean drift ~0.4 % of mean |output|.
- MoE per 24-layer rank: 5 tokens 9.84 -> 4.25 ms (rank 0), 9.97 -> 4.31 ms (rank 1); 1 token 3.61 -> 4.17 ms (slower).
- Layers 0-3 capture gates unchanged (7/8, decode_000005 the known failure; graph == eager).
- Generation (with Unit NN): long prompt greedy 23.3 ms/token; MTP4 49.7 ms/round, 2.97 tokens/round, **58.1 tok/s** (from 44.2 before OO+NN). Text matches Triton until a 0-step tie at token 79.
- Round phases (medians): rank 0 wall 30.9 ms = host staging 16.9 + GPU 13.9; rank 1 12.7 ms; drafter 6.2 ms (GPU 5.2); peer copy 0.17 ms. Rank-0 host staging is now the largest single cost.

## MTP round overhead (Unit NN, merged 2026-11-02)

`sm80-generate` now copies the PP payload GPU0 -> GPU1 with `cuMemcpyPeerAsync` when peer access is available (`--pp-peer auto`, the default; `off` keeps the pinned-host path), skips per-layer snapshot copies generation never reads, fans commit positions out on the device (38 -> 2 host syncs per round), and reports a per-round phase breakdown with `--phase-timing`. On SM80 every run produced token ids identical to the host path and to the pre-NN outputs. Long prompt, MTP4, timing-only runs: 59.0 ms/round with peer copy vs 63.3 ms through host memory (47.0 vs 43.9 tok/s); greedy peer vs host differ by about 1 ms either way between runs. Phase medians per round: verify argmax download 4.4 ms (includes waiting for the GPU), drafter GPU 5.1 ms, commits 0.3 ms per rank.

## Verify-step profile and staging cut (Unit LL, merged 2026-11-02)

`layer0-run --perf-step --perf-tokens N` times synthetic steps per kernel family (docs/perf-step.md). Per rank, 1 -> 5 tokens (GPU ms, per-kernel timing adds a little overhead):

| family | rank 0 | rank 1 |
|---|---|---|
| MoE (LUT16 tuning) | 3.62 -> 9.82 | 3.72 -> 9.99 |
| hc (hyper-connection mix/combine) | 3.05 -> 2.95 | 3.18 -> 3.09 |
| GDN projections | 2.91 -> 3.16 | 2.97 -> 3.21 |
| GDN conv + recurrent | 0.78 -> 1.30 | 0.83 -> 1.33 |
| QSA attention | 0.78 -> 0.85 | 0.80 -> 0.87 |
| router | 0.59 -> 0.64 | 0.62 -> 0.66 |
| unaccounted (copies, gaps) | 2.8 | 2.9-3.0 |
| total | 14.6 -> 21.6 | 16.0 -> 23.0 |

MoE is nearly all of the 1 -> 5 token growth. Kernel time for a verify step is ~45 ms of a ~60 ms verify; the rest is host staging, the PP transfer and syncs.

`stage_inputs` now uploads only the rows kernels read (~2.5 MB -> ~0.15 MB per step). On SM80, with identical 256-token ids to the JJ runs: greedy 29.5 -> 25.7 ms/token, MTP4 round 77.6 -> 71.2 ms (42.7 tok/s). With KK's LUT16 MoE tuning: greedy 24.5 ms/token, MTP4 63 ms/round, 44.2 tok/s (the text differs from greedy at a 0-1 step near-tie at token 87, so acceptance on this run is 2.87). Both GPUs report peer access in both directions; the transfer still goes through pinned host memory. Layers 0-3 capture 7/8 and rank-0 replay failures unchanged from KK/HH.

## Native MTP speculative decoding (Unit JJ, merged 2026-11-02)

`sm80-generate --mtp 4 --mtp-package mtp.ref.qep` drafts on rank 1 (sharing the lm_head), verifies 1+4 tokens through both ranks, accepts greedily plus a bonus token, and commits or rolls back state on both ranks. Runs on SM80 with `--cuda-graph --record-margins`:
- Short prompt ("1 ... 20"): ids identical to greedy; 85 ms per round of up to 5 tokens.
- Long prompt (steam turbine, 256 tokens): 81 rounds = 3.16 tokens/round (vLLM ~3.1); round 77.6 ms steady, ~24.5 ms/token vs greedy 29.5 ms/token. `tools/compare_generation.py` reports PASS_NEAR_TIE: the first 73 tokens are identical, then both runs pick between ids 198 and 318 whose logits are one BF16 step apart (21.375/21.25 and 21.25/21.125), the same swapped pair; text after that stays on topic.
- The 5-token verify step (~65 ms) dominates the round; Unit LL profiles it. Outputs: `.local/generation/jj3-*` on VM131.

## First native end-to-end generation (Unit GG, 2026-11-02 10:0xZ)

`sm80-generate` runs the whole model natively on SM80: rank 0 (embedding + layers 0-23) on GPU 0, rank 1 (layers 24-47 + final mixer + lm_head + greedy argmax) on GPU 1, one process with two CUDA contexts, the [T,10240] BF16 PP payload copied through pinned host memory each step. Prompt "List the integers from 1 through 20, separated by spaces." (27 chat-template tokens, matching vLLM's capture prefill), greedy, no MTP:
- **Output text identical to vLLM's:** "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20", 51 tokens, stopping at <|im_end|> (248046); eager and `--cuda-graph` produce identical ids.
- Decode per token (median): 29.2 ms eager, 28.6 ms steady with CUDA graphs (~35 tok/s) — rank 0 ~12-13 ms, rank 1 ~11-12 ms, payload transfer ~2.7 ms; prefill 0.59 s (5-token chunks).
- vLLM (retained config) runs a ~22 ms step that yields ~3.1 tokens with MTP4 (~137 tok/s); per forward pass native is ~1.3x slower, per token ~4x slower until MTP and the kernel work land. Logs/outputs: `.local/generation/native-greedy-{eager,graph}.{log,json}`.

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

- **CUDA graph replay (Unit Y, 2026-11-02, `--cuda-graph`, opt-in):** one graph per (batch, tokens/request, layer range, QSA split/scores) bucket, eager path unchanged; not captured past 2,048 positions. SM80, layers 0-3: capture 8/8 PASS with graphs; `--compare-eager` bit-identical on all 8 steps; capture steps GPU 6.3 -> 5.05 ms, host ~1.0 ms. E1 eager -> graph (GPU now excludes host staging): b1 2.66 -> 2.38 ms GPU, host 1.76 -> 0.93; b4 13.48 -> 13.25, host 1.89 -> 1.05; b16 29.94 -> 29.68, host 2.03 -> 1.18. Instantiate 0.8-2.7 ms per bucket, 187 nodes.

- **Expert-grouped NVFP4 MoE (Unit X, 2026-11-02, `--moe-tuning`):** device-side `moe_align_block_size` (histogram + one sort, sync-free, graph-safe) groups token-expert pairs so each 16-row block loads and dequantizes an expert tile once. Tuned on captured router ids: grouped wins from M=5 up (per layer, M=48 gate_up 4.37 -> 2.19 ms, down 2.38 -> 1.28; M=80 7.27 -> 2.96 / 3.91 -> 1.76), default kept at M=1. SM80 layers 0-3: capture 8/8 PASS with the table, GPU 6.3 -> ~4.4 ms on capture steps; E1 b4 13.4 -> 11.3 ms, b16 29.7 -> 19.4 ms; outputs unchanged (identical E1 max errors). Alignment costs 0.14 ms per 4-layer step. Opus-reviewed in 3 rounds.

- **Long context past 2,048 positions (Unit AA, 2026-11-02):** the capture overlay records every chunked-prefill pass (vLLM max_num_batched_tokens 2048). `.local/captures/layers0-3-long2-20261102`: 2,418-token prompt in 2 chunks (1,616 + 802) + 8 decode steps, 2.6 GB, answer correct. Native layers 0-3 on it: every numeric output passes (layer 3 qsa_attention max 0.012 vs limit 0.068); QSA selections compared as sets (vLLM lists them in top-k order). Open: 2 of 5 tokens per step swap 1-2 whole 4-position blocks at the top-k cutoff (e.g. decode_000003 token 0: vLLM 2052-2055 vs native 1952-1955) — near-ties in indexer scores; needs a reference-scored near-tie rule before selections gate long context. GPU step 5.45 ms at ~2,450 positions.

- **Honest per-layer gates (Units Z + CC, 2026-11-02):** references route on BF16 logits with vLLM's tie order and teacher-force vLLM's set only on genuine ties; envelopes measured on decode steps only (2-19x tighter for layers 1-3, e.g. layer-3 streams max 0.054 -> 0.0028). Native capture mode now runs every layer ISOLATED from vLLM's captured inputs and state (acceptance gate) and then CHAINED (drift report, gated unless a native router tie occurred upstream). SM80, layers 0-3, current main incl. Unit X, with and without `--moe-tuning`: isolated 8/8 PASS; chained 7/8 — decode_000005 layer 1 has one pending_injection element 0.25 from vLLM (limit 0.218; isolated value exact), recorded as a real chained-drift failure, not waived.

- **Native PP rank 0, layers 0-23 (Units W + BB, 2026-11-02):** embedding + 18 GDN + 6 QSA layers in one step; packages reference checkpoint byte ranges (0-23: 0.78 GB instead of 37 GB; per-range SHA-256 over the staged bytes); 42.49 GiB device footprint; load ~70 s on VM131. SM80, `--gemm cublas --moe-tuning --cuda-graph`: E1 GPU per step 11.1 ms (1 token), 66.2 ms (4x5), 110.7 ms (16x3), host ~1 ms. First rank-0 vLLM capture `.local/captures/rank0-20261102` (full 0-3, light 4-23, 1 GB). Replay gate (whole request from position 0, isolated + chained): layers 0-3 PASS; layers 0-23: embedding exact, every output passes except two single elements of ISOLATED pending_block (MoE output): layer 5 0.00586 vs limit 0.00416, layer 21 0.00781 vs 0.00737 (p99 within half the limit) — open, not waived; Unit EE showed both are genuine multi-step BF16 errors (layer 5 at least 3 steps, layer 21 at least 2, bounded by the layer-wide max |captured| 0.3574 / 0.5156), not binade-boundary or router-tie effects; a native `--dump-worst` would pin the element and expert. CPU investigation on `t3/rank0-replay-adjacent-bf16-ulp` proved both are multi-BF16-step errors at the captured magnitudes, not binade-adjacent rounding or real router mismatches, so the allowance stays unchanged. Review fixes now cut on real chained QSA selection mismatches and FAIL on measured chained nonfinite values. The `pread`/one-pinned-buffer upload passes the full real package in 90.27 s. Chained gating stops at the first native tie (chunk 0 layer 1) or the reference's own first real chained mismatch (chunk 3 layer 17), because the fp32 reference and vLLM's BF16 run diverge after ~11 chained layers. Replay GPU step 20.2 ms for 5 tokens through 24 layers.

- **Decode MoE variants (Unit FF, 2026-11-02, `--moe-tuning`):** FMA GEMV builds (packed FP4 as uint32 words), fat-tile and deterministic split-K builds; the SM80 tuner (`.local/timing/moe-tuning-ff.json`, real captured router ids) picks GEMV for gate_up at M<=4 and M=8 and for down up to M=20, grouped elsewhere. Rank 0 (0-23) 1-token step 11.13 -> 9.93 ms GPU (-11 %); capture steps ~4.4 ms (down 0.94 -> 0.86 ms per 4 layers, gate_up unchanged at M=5). Gates unchanged: layers 0-3 capture 7/8 (decode_000005 known chained drift), 0-23 replay only the two known outliers. Expert MoE at M=5 is still ~7x off the bandwidth ideal.

- **Native PP rank 1 first replay (Unit DD, 2026-11-02, SM80 GPU 1):** layers 24-47 + final mixer + lm_head from the vLLM rank-1 capture `.local/captures/rank1-20261102/rank24` (1.0 GB; vLLM answer correct). Device footprint 43.68 GiB. **Final head isolated argmax matches vLLM on all 41 sampled rows (7 near-ties, 0 mismatches).** Isolated layer 36's "real" router mismatch is rounding, not a kernel bug (Unit HH `--dump-worst`, decode_000003 token 0, position 42): vLLM's 10th/11th logits are -5.0 / -5.0625 (2 BF16 steps apart), native has both at -5.03125 (each 1 step from vLLM, opposite directions); across the whole 512-logit row native is within 1 BF16 step of vLLM and the router GEMM recompute reproduces native exactly. The swapped expert set explains that token's 1,254 MoE-output elements (max 0.022 vs 0.0042). The single-element MoE outliers (rank 0 L5/L21, rank 1 L45, final_sample) show no expert difference: 2-3-step accumulation differences between the native NVFP4 kernel and vLLM's Marlin. Gate follow-up: Unit II; single-element outliers in isolated layer 45 pending_block and final_sample; chained layers 24-27 fail only p99 limits (gated on chunk 0 only vs an all-chunk envelope). GPU replay step 20.0 ms for 5 tokens. E1 (synthetic) 12.0 / 79.9 / 178.6 ms at 1 / 4x5 / 16x3.

- **Rounding-swap router rule (Unit II, 2026-11-02, revision ROUNDING-SWAP):** a router set difference counts as rounding when vLLM's 10th/11th gap is <= 2 BF16 steps, all 512 own logits are within 1 representable step of vLLM's row, and every differing expert is within 2 steps of vLLM's 10th; the token's MoE outputs are excluded like ties. SM80 rank-1 replay: layer 36 isolated now PASS (rounding_swap_exceptions=1, pending_block max 0.0039 vs 0.0042). Remaining rank-1 failures: L25 chained p99 (chunk-0 prefix, 0.00195 vs 0.00149), L45 isolated one MoE element, final_sample one element.

- **LUT16 decode MoE kernels (Unit KK, 2026-11-02):** one `prmt` decodes E2M1 through FP16, FP8 scale applied once per 16-value FP32 partial, split-K and GEMV builds. SM80 device tests (incl. exact 16-code decode) pass; tuner picks splitk5_lut16 gate_up and lut16 down for M=1..20. Per 4 layers at M=5: MoE 2.72 -> 1.79 ms (-34%); capture steps 4.4 -> 3.47 ms GPU; capture gates unchanged (7/8, decode_000005 chained drift). Table: `.local/timing/moe-tuning-lut16b.json`.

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

