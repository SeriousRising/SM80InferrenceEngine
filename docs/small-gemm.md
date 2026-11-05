# Small BF16 GEMMs at decode sizes (Unit RRR)

Status: merged on SM80. The original RRR modes are
`--small-gemm cublas|fused|triton` (default `cublas` = today's launches,
byte for byte). Unit XXX adds `fused-large`; see [large-m.md](large-m.md)
for its M=17..80 route and GPU recipe.

## 1. Why

On a 1-request x 5-row rank-0 step (~9.9 ms, `layer0-run --perf-step`),
cuBLASLt BF16 GEMMs take 4.39 ms (44%). The Unit YY tuning table
(`.local/timing/cublas-tuning-yy.json` on VM131, best algorithm per
shape at M=5) shows the large shapes are fine and the per-layer small
shapes are latency-bound:

| Shape (N x K) | Time at M=5 | Achieved bandwidth |
|---|---|---|
| lm_head 248320x2560 | 0.89 ms | 1,429 GB/s (HBM ceiling) |
| 12-16k x 2560 | 0.07 ms | 1.0-1.1 TB/s |
| 2560x6144 | 0.04 ms | 768 GB/s |
| 2560x2560 | 0.02 ms | 610 GB/s |
| 1280x2560, 336x10240, 320x10240, 10240x320, 2560x640, 512x2560, 96x2560 | ~15-17 us each | ~180-430 GB/s |

Unit YY (per-shape cuBLASLt autotuning) is parked: the default
heuristic is already near-best, so the remaining cost is split-K
reduction latency and low occupancy at tiny M, paid hundreds of times
per step. Unit UU's FMA GEMVs lost to cuBLASLt on this card (the
CMP 170HX FP32 FMA rate is the suspected reason, see Unit TT), and
Unit AAA's int8 projections only helped QSA. RRR therefore tries the
two remaining cheap levers: fewer launches (fuse same-input GEMMs)
and a tensor-core split-K kernel shaped for M <= 16.

## 2. Inventory: every BF16 GEMM per step

All shapes are `out[M,N] = in[M,K] @ W[N,K]^T`, BF16 in/out, FP32
accumulation in cuBLASLt. `M` is the flattened row count of the step
(1 request greedy: M=1; MTP verify: M=5; batched verify at 4/8
requests: M=20/40). Source: `Layer0Executor::gemm` call sites in
`runtime/src/executor/mod.rs` and `qsa::attention_ops` in
`runtime/src/executor/qsa.rs`.

### 2.1 Per decoder layer (both ranks, all 48 layers)

| Family | Weight (suffix) | N x K | Input buffer | Weight MB |
|---|---|---|---|---|
| hc | `attn_hyper_connection.input_mix_weight_down_block_inject` | 336x10240 | `normed` | 6.88 |
| hc | `attn_hyper_connection.input_mix_weight_up` | 10240x320 | `lowrank` (down + SiLU) | 6.55 |
| hc | `mlp_hyper_connection...down_block_inject` | 336x10240 | `normed` | 6.88 |
| hc | `mlp_hyper_connection...up` | 10240x320 | `lowrank` | 6.55 |
| router | `mlp.gate` | 512x2560 | `mlp_input` | 2.62 |
| shared | `mlp.shared_expert.gate_up_proj` | 1280x2560 | `mlp_input` | 6.55 |
| shared | `mlp.shared_expert.down_proj` | 2560x640 | `shared_hidden` (SiLU*mul) | 3.28 |
| shared | `mlp.shared_expert_gate` | 1x2560 | `mlp_input` | 0.01 |

GDN layers only (18 per rank; layers 0,1,2 mod 4 pattern):

| Family | Weight | N x K | Input | Weight MB |
|---|---|---|---|---|
| gdn | `linear_attn.in_proj_ba` | 96x2560 | `attn_input` | 0.49 |
| gdn out | `linear_attn.out_proj` | 2560x6144 | `gated` | 31.46 |

QSA layers only (6 per rank; layers 3,7,...,23 and 27,...,47):

| Family | Weight | N x K | Input | Weight MB |
|---|---|---|---|---|
| qsa q/k/v/index | `self_attn.qkv_index_proj` (12288 q + 1024 kv + 640 index rows, already one fused weight) | 13952x2560 | `attn_input` | 71.43 |
| qsa o | `self_attn.o_proj` | 2560x6144 | gated attention | 31.46 |

Not BF16 GEMMs in production (excluded deliberately): GDN
`in_proj_qkvz` 16384x2560 runs int8 W8A16 / dense Marlin (Units UU/ZZ);
the BF16 route exists only under the `SM80_QKVZ_BF16` diagnostic.
Routed experts are NVFP4 (Marlin/Triton), not dense GEMMs.

### 2.2 Per rank / executor

| Executor | Extra GEMMs | BF16 GEMMs/step | Of those in the latency band (<= 16 MiB) | BF16 weight read/step |
|---|---|---|---|---|
| rank 0 (layers 0-23) | ple `kv_proj` 12800x2560, layer 1 only, input PLE embeddings (65.5 MB) | 241 | 210 | 2,202 MB |
| rank 1 (layers 24-47 + head) | final mixer hc down 320x10240 + up 10240x320; lm_head 248320x2560 (1,271 MB) | 243 | 212 | 3,421 MB |
| MTP drafter (layer 48, QSA) | glue `mtp.fc_embedding` 2560x2560 (M rows), `mtp.fc_hidden` 2560x2560 (4M rows); one QSA layer set; shared lm_head (or W8A16 draft head) | 13 | 10 | 1,440 MB |

### 2.3 Same-input groups (fusion candidates)

| Group | Members (per layer) | Shared input | Fusable? |
|---|---|---|---|
| MLP input | router 512, shared gate_up 1280, shared gate 1 (all K=2560) | `mlp_input` | **Yes - implemented (`fused`)**: 1793 real rows (1800 padded), one launch |
| GDN input | ba 96 (+ qkvz 16384 in BF16 diagnostic only) | `attn_input` | No in production: qkvz is int8, ba stands alone |
| HC down -> up | down 336 then up 10240x320 | sequential (up reads SiLU(down)) | No |
| QSA input | qkv_index only | `attn_input` | Already one fused weight |
| MTP glue | fc_embedding (M rows, embed input), fc_hidden (4M rows, hidden input) | different inputs and M | No |
| Shared down | down 2560x640 | `shared_hidden` alone | No (the int8 path already fuses SiLU into it, Unit WW) |

### 2.4 Share of step time

Measured anchor (task brief, M=5, rank 0): all cuBLAS BF16 GEMMs
4.39 ms of a 9.9 ms step. Per-family M=5 estimates below multiply the
YY per-shape times by the counts above; they are estimates, and the
GPU gate (section 6) replaces them with `--perf-step` family numbers.
Times in the latency band depend weakly on M up to ~16 (fixed
launch/reduction latency); past that they move toward the weight-read
floor (weight bytes / 1,429 GB/s), which is M-independent until
activations matter.

| Family (per rank) | Count | Est. ms at M=5 | Weight MB | HBM floor ms | Notes by M |
|---|---|---|---|---|---|
| hc (down+up, both mixes) | 96 | ~1.5 (96 x ~16 us) | 645 | 0.45 | latency-bound at M=1..16; floor-bound by M=40 |
| router + shared (gate_up, down, gate) | 96 | ~1.5 (96 x ~16 us) | 299 | 0.21 | the N=1 gate is pure latency (5 KB in ~16 us) |
| gdn ba | 18 | ~0.29 | 8.8 | 0.01 | pure latency at every decode M |
| gdn out + qsa o (2560x6144) | 24 | ~0.96 (24 x 40 us) | 755 | 0.53 | 768 GB/s already; not targeted |
| qsa qkv_index | 6 | ~0.42 (6 x 70 us) | 429 | 0.30 | ~1 TB/s already; not targeted |
| ple kv (rank 0) / final hc + lm_head (rank 1) | 1 / 3 | 0.07 / ~0.92 | 66 / 1,284 | 0.05 / 0.90 | lm_head is at the HBM ceiling |

At M=1 the latency-band total is about the same in ms (the shapes do
not get faster), so its share of the shorter 1-token step is larger.
At M=20/40 (batched verify) cuBLASLt tiles fill better and times
approach the floor column; the gate measures the actual split.

## 3. What RRR changes

RRR introduced one flag with three modes on `layer0-run`, `sm80-generate`
and `sm80-serve` (shared engine flags): `--small-gemm cublas|fused|triton`.
Unit XXX's fourth mode is documented in [large-m.md](large-m.md).
Default `cublas`: no launch or weight change; the only scratch /
footprint delta vs the pre-RRR executor is the fused output's
1-element dummy allocation (+2 bytes) kept when the buffer is unused
(zero-length buffers are rejected) (mock-proven: the golden launch
lists and a dedicated A/B mock test see identical matmul counts and
no fused weight at load).

Both opt-in modes apply **only** to GEMMs that would otherwise go to
cuBLASLt. `--gemm triton`, `--gemm-triton-ops` families, the W8A16 /
Marlin / NVFP4 routes and prefill-specific paths are untouched. The
mode is part of the CUDA-graph bucket key (`GraphKey::small_gemm`),
and every routing predicate depends only on (mode, M, N, K) plus
executor-static flags, with M fixed per bucket, so captured graphs
freeze the eager choice.

### 3.1 `fused`: one MLP-input GEMM per layer

At load (`concat_fused_mlp_weight`), each executed layer's router
(512), shared gate_up (1280) and shared gate (1) BF16 weights are
concatenated into `layers.{L}.mlp.small_gemm_fused.weight`
[1800, 2560] - the 1793 real rows plus 7 zero pad rows, so the GEMM's
output stride is 1800 rather than the odd 1793 (9.22 MB/layer,
221 MB/rank; originals stay resident and the footprint accounts the
copies). The pad rows write zeros into scratch columns no split copy
reads, so the real rows' results are unchanged. Per step, `launch_fused_mlp` runs
one cuBLASLt GEMM into `scratch.small_gemm_fused`, then three strided
copies (`copy_device_strided`, the same primitive the HC/B-A splits
use) into `router_logits[position]`, `shared_gate_up` and `shared_gate`
- the exact buffers the three GEMMs wrote, so every consumer
(`router_top10`, `silu_and_mul`, `moe_reduce_shared_gate`) is
unchanged. One table, `fused_mlp_slices()` = [(0,512), (512,1280),
(1792,1)], drives both the weight concatenation and the split copies.

Active only when cuBLASLt is loaded, the BF16 gate_up path would run
(not `--shared-int8` at M <= 5), and neither `router` nor `shared` is
in `--gemm-triton-ops`. The executor-static part of that condition
(`fused_mlp_enabled`) also gates the load-time build, the footprint
charge and the fused scratch, so under `--gemm-triton-ops
router|shared|all` (or `--gemm triton`) no fused weight is built. Net per layer: 3 GEMMs -> 1 GEMM + 3 small
copies (48 fewer matmuls per rank step, 96 per round, +2 on the MTP
layer). The fused GEMM's perf-step time lands in the `router` family
(it launches under that section); read router+moe together when
A/B-ing families.

Numerics: still cuBLASLt, but at N=1800 the heuristic may pick a
different algorithm/split-K than at 512/1280/1, so individual results
can differ from the unfused run by reduction-order rounding (BF16
ulp scale). Not bit-identical; near-tie rules apply.

### 3.2 `triton`: deterministic split-K small-M kernel

New kernel `bf16_small_gemm` (`kernels/layer0/dense.py`): tensor-core
`tl.dot` tiles (BLOCK_M=16, BLOCK_N=64, BLOCK_K=64, FP32 accumulate),
K partitioned over SPLIT_K=8 programs writing FP32 partials
[8, M, N] into the borrowed `moe_splitk_partials` allocation, then the
existing `bf16_gemv_reduce/splitk8` build sums the partials in fixed
split order and rounds to BF16. Unlike UU's FMA GEMVs this uses MMA,
per the Unit TT hypothesis. Splits past the last K tile store zeros,
so short-K shapes (320, 640) are exact too.

Routing (`small_gemm_triton_eligible` + `small_gemm_partials_fit`):
M in 1..=16 and weight <= 16 MiB and 8*M*N fits the partials buffer.
That is exactly the latency band of section 2 (hc down/up, ba,
router, shared gate_up/down/gate, final hc, MTP glue at M=5 i.e.
fc_hidden at 20 rows stays cuBLAS, fc_embedding routes). Everything
else (2560x6144 out/o, qkv_index, ple kv, lm_head, M > 16 incl.
prefill chunks) stays on cuBLASLt. Per rank step at M=5 this reroutes
210-212 of 241-243 GEMMs (2 launches each: partial + reduce). The two
modes do not compose yet: `triton` does not fuse, `fused` does not
reroute other shapes.

Numerics: FP32 accumulation in both stages; the K partition depends
only on (K, BLOCK_K, SPLIT_K) and the reducer sums in fixed order, so
results are run-to-run deterministic for a fixed build, but the
reduction order differs from cuBLASLt's. Expect BF16-ulp differences
vs `cublas` mode, gated by capture + near-tie rules below. Bit
identity with cuBLAS is not claimed in either opt-in mode.

Build/ABI: `bf16_small_gemm` is a new top-level layer-0 kernel (33
total; manifest regenerated, `docs/kernels-layer0.manifest.json`).
The two `w8a16_gemm` GEMV variant hashes also changed in the
regenerated manifest: the new kernel's source sits above them in
`dense.py`, shifting embedded line info only. Old kernel directories
still load in `cublas`/`fused` modes (the kernel is required only for
`triton`); a rebuilt kernel directory is needed for `--small-gemm
triton` (load fails with a manifest error otherwise). For `triton`,
load also checks the builds' manifest constants against the
executor's tile contract (`BLOCK_M` >= 16, `SPLIT_K` = 8 in both
`bf16_small_gemm` and the `splitk8` reducer).

## 4. CPU evidence

Rust mock tests (`runtime/src/executor/tests.rs`):

- `small_gemm_parse_eligibility_and_fused_slices`: flag parsing,
  default `cublas`, the eligibility table (every latency-band shape
  in, 2560x6144/qkv_index/ple/lm_head/M>16 out), partials capacity,
  the slice table, and host-side concatenation order vs the slices.
- `small_gemm_fused_step_replaces_three_mlp_gemms_with_split_copies`:
  one-layer M=5 mock step A/B. Default: 10 cuBLAS matmuls, no fused
  weight. Fused: 8 matmuls, one of them over the concatenated weight
  into the fused scratch, three split copies witnessed by source
  offset (0/512/1792 rows), destination buffer, byte count and copy
  geometry (source pitch 1800, destination pitch = row length =
  slice rows, M rows, in elements); footprint grows by exactly one
  fused weight.
- `small_gemm_fused_weights_built_only_when_a_step_can_use_them`:
  under `--gemm-triton-ops router|shared|all` and `--gemm triton` no
  fused weight is built and neither weights nor scratch footprint
  grows; under `--shared-int8` it is built (M > 5 can still fuse).
- `small_gemm_fused_fallbacks_never_touch_the_fused_weight`: router
  family, shared family and `--shared-int8` at M=5 steps run no
  matmul over the fused weight.
- `small_gemm_triton_route_validates_dtype_and_lengths_like_cublas`:
  short weights, a non-BF16 weight and a short output are rejected
  with the cuBLAS errors before any `bf16_small_gemm` launch.
- `small_gemm_triton_load_checks_the_build_tile_constants`: load
  rejects `BLOCK_M` < 16 and `SPLIT_K` != 8 in either the
  `bf16_small_gemm` build or the `splitk8` reducer (manifest
  constants); `BLOCK_M` = 32 loads.
- `small_gemm_triton_step_routes_only_latency_bound_shapes_at_small_m`:
  M=5 grids in step order (hc 6/160, ba 2, hc 6/160, router 8,
  gate_up 20, down 40, gate 1; all x8 splits), one reducer per GEMM,
  one remaining matmul (out_proj); at M=20 nothing routes.
- `small_gemm_mode_is_part_of_the_graph_key`: keys for the three
  modes differ only in the mode field.
- `serve::engine::tests::engine_flags_parse_and_cross_check` covers
  `--small-gemm` parsing/rejection and the default.

Mutation proof (each applied, observed failing, reverted):

1. Swapped the gate_up/gate split destinations in
   `launch_fused_mlp` -> fused-step mock test FAILED.
2. Gate slice offset 1792 -> 1791 in `fused_mlp_slices` ->
   slice/concat test FAILED.
3. Kernel partial store `split * M` -> `split * N` in
   `bf16_small_gemm_kernel` -> interpreter check FAILED
   ("unwritten partials").
4. Split-copy source pitch 1800 -> slice rows in `launch_fused_mlp`
   -> fused-step mock test FAILED on the copy geometry.
5. Deleting each fallback guard in turn (router family, shared
   family, `--shared-int8` at M <= 5) -> the fallbacks mock test
   FAILED each time.

Triton interpreter tests (`tests/test_dense_kernels.py`, run with
`TRITON_INTERPRET=1` under the triton venv; `--gpu` runs the same
checks on device): `check_small_gemm` vs a NumPy FP32 reference
(rtol/atol 2e-2, the file's existing tolerance) at M in {1,5,16} for
hc_down 336x10240, hc_up aspect 1024x320, ba 96x2560, router
512x2560, gate_up 1280x2560, shared down 2560x640, gate 1x2560 and
mtp 2560x2560; partials start NaN (every split must store) and two
runs must be bit-identical. Note the file gained the
`patch_interpreter_bf16_dot` interpreter patch (same as
`tests/test_qsa_kernels.py`): without it the Triton interpreter feeds
BF16 dot operands to NumPy as raw uint16 bits.

## 5. Known limits

- No GPU timing yet. Hypotheses to falsify: fused saves up to
  48 latency-bound launches/rank (~0.5-0.8 ms if each really costs
  ~16 us and the copies are ~free in graphs); triton approaches the
  floor column of 2.4 for its 210 shapes (their HBM floor is
  ~0.67 ms/rank vs ~3.4 ms estimated today) but pays a second launch
  (reduce) per GEMM and a partials round-trip. Either can lose;
  that is what the A/B is for.
- `triton` mode at M=20/40 (batched verify) routes nothing. Unit XXX's
  `fused-large` adds independent 16-row tiles through M=80 without
  changing this older mode; see [large-m.md](large-m.md).
- `fused` does not cover the QSA plan's duplicate GEMM list in
  `qsa::plan` (that plan is not what the range executor runs for
  MoE; `launch_moe` serves both layer kinds), and does not fuse
  across the HC mixes (sequential) or into Marlin/int8 routes.
- Both modes change reduction order vs stock cuBLASLt shapes:
  expect near-tie-level generation differences, explained per gate.

## 6. GPU recipe and gates (Claude, SM80)

Rebuild kernels first (new `bf16_small_gemm` cubin):

```sh
.local/triton-venv/bin/python tools/build_kernels.py --set layer0 --out build/kernels/layer0
cd runtime && cargo build --release --bin layer0-run --bin sm80-generate --bin sm80-serve
```

Kernel device test:

```sh
.local/triton-venv/bin/python tests/test_dense_kernels.py --gpu
```

Perf A/B, per family, both ranks (docs/perf-step.md for COMMON):

```sh
for mode in cublas fused triton; do
  for req in 1 8; do
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-23.ref.qep $COMMON \
      --layers 0-23 --perf-step --perf-requests $req --perf-tokens 5 --bench 50 \
      --small-gemm $mode --timing-json ../.local/timing/rrr-rank0-$mode-r$req.json
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers24-47.ref.qep $COMMON \
      --layers 24-47 --final-head --device 1 --perf-step --perf-requests $req --perf-tokens 5 --bench 50 \
      --small-gemm $mode --timing-json ../.local/timing/rrr-rank1-$mode-r$req.json
  done
done
```

Read `benchmark.families`: for `fused`, router+moe together vs
cublas; for `triton`, hc/gdn_projection/router/moe. Replace section
2.4's estimates with these numbers in STATUS.

Correctness gates (each opt-in mode vs the same binary in `cublas`
mode, best-known flags):

- layers0-3 capture: 7/8 with the known `decode_000005` chained
  failure, or document any change per step.
- `sm80-generate` short/steam/long ids vs main through
  `tools/compare_generation.py`: PASS or PASS_NEAR_TIE only.
- Bench: `tools/bench_suite.py --cells decode_c1_256,decode_c8
  --sampling greedy-nothink` on `--max-batch 8 --mtp 4
  --batched-prefill --pp-pipeline-mtp` (baselines: c1 155.3, c8
  444.9 tok/s) and on `--max-batch 1 --pp-overlap-prefill`
  (baseline c1 148.6), each paired cublas vs fused vs triton.
- c16: `--max-batch 16` decode_c16 (baseline 563.2).
- ids checks against main and the serve reset check, as usual.

Graduation rule: a mode becomes recommended only if it wins the
paired perf-step families and at least one bench cell without
regressing the other, with capture/ids gates as above. Otherwise it
stays opt-in with the numbers recorded here.
