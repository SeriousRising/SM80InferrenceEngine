# Layer-0 SM80 Triton kernels

`tools/build_kernels.py` compiles 37 top-level kernels (16 for every layer, the commit-time convolution restore, the MTP drafter's hidden norm, three PLE kernels, MoE alignment, the final-head argmax, the final-head top-64 candidates for sampling (`lm_topk`, docs/sampling.md), two BF16 GEMV split-K stages, the opt-in small-GEMM split-K stage, five opt-in HC elementwise stages, two opt-in fused-GDN stages, and three opt-in chunk-prefill GDN stages), plus prefill state variants, 19 variants of `w8a16_gemm`, dense GEMV variants, and the NVFP4 expert variants, without importing torch, vLLM, or a CUDA driver. `M` is the flattened token count (`1..80`), and `B` is the request count (`1..16`). Every grid expression below has an implicit third dimension of 1. Dense GEMMs also take runtime `N` and `K`; the executor must supply the prepared layer-0 dimensions. No batch/token bucket has its own cubin.

## Reference order and launches

| Reference operation | Kernel | Grid |
| --- | --- | --- |
| `_combine`: pending HC block/injection | `hc_combine` | `(M, 4)` |
| `_mix`: per-stream Gemma RMSNorm | `hc_gemma_rms_norm` | `(M, 4)` |
| `_mix`: fused down + injection projection | `bf16_gemm` (`N=336,K=10240`) | `(cdiv(M,16),cdiv(336,32))` |
| `_mix`: low-rank SiLU | `hc_lowrank_silu` | `(M,1)` |
| `_mix`: up projection | `bf16_gemm` (`N=10240,K=320`) | `(cdiv(M,16),320)` |
| `_mix`: sigmoid gates and stream mean | `hc_gated_mix` | `(M,1)` |
| `_gdn`: fused QKVZ projection | `w8a16_gemm` (`N=16384,K=2560`) | `(cdiv(M,16),256)` |
| `_gdn`: B/A projection | `bf16_gemm` (`N=96,K=2560`) | `(cdiv(M,16),3)` |
| `run_decode_step`: raw-QKV history snapshot before in-place state update | `gdn_conv_history` | `(M,80)` |
| `_gdn`: four-tap convolution and committed rolling state | `causal_conv1d_update` | `(B,80)` |
| `_gdn`: split contiguous Q/K/V head layouts | `gdn_unpack_qkv` | `(M,80)` |
| `_gdn`: Q/K normalization, decay, delta rule, per-token recurrent snapshots | `fused_sigmoid_gating_delta_rule_update` | `(1,4,B*48)` |
| `_gdn`: value-head RMSNorm and sigmoid(Z) gate | `gdn_gated_rms_norm` | `(M,48)` |
| `_gdn`: output projection | `bf16_gemm` (`N=2560,K=6144`) | `(cdiv(M,16),80)` |
| `_moe`: router projection | `bf16_gemm` (`N=512,K=2560`) | `(cdiv(M,16),16)` |
| `_moe`: full softmax, stable top 10, selected renormalization | `router_top10` | `(M,1)` |
| Selected experts: gate/up projection and SiLU-and-mul | `nvfp4_gate_up` | `(M*200,1)` |
| Selected experts: down projection and router weighting | `nvfp4_down` | `(M*800,1)` |
| Shared expert: fused gate/up projection | `bf16_gemm` (`N=1280,K=2560`) | `(cdiv(M,16),40)` |
| Shared expert: SiLU-and-mul | `silu_and_mul` | `(M,5)` |
| Shared expert: down and scalar-gate projections | `bf16_gemm` (`N=2560,K=640`; `N=1,K=2560`) | `(cdiv(M,16),80)`; `(cdiv(M,16),1)` |
| `_moe`: routed sum plus sigmoid-gated shared output | `moe_reduce_shared_gate` | `(M,10)` |

PLE layer only (layer 1), between the entry `hc_combine` and the attention mix (`kernels/layer0/ple.py`):

| Reference operation | Kernel | Grid |
| --- | --- | --- |
| `kv_proj` on host-gathered BF16 embeddings | `bf16_gemm` (`N=12800,K=2560`) | `(cdiv(M,16),400)` |
| key/query grouped RMSNorm, gate, `normed` conv input (`ops/ple.py:185-240`) | `ple_gate` | `(M,4)` |
| dilated short convolution (dilation 3, 9-wide history) + outer residual, post-token history snapshot (`ops/ple.py:319-462`, spec mode with one accepted token) | `ple_short_conv` (8 warps) | `(M,20)` |

The attention and MLP HC sections reuse the same five HC/GEMM entries, for 29 kernel launches per layer and step; a layer range launches 29 per layer plus 3 for PLE (90 for layers 0-2). Rust runs the complete table once with `M = sum(T_request)` across all requests, up to 80; it does not repeat the layer per token position. Layer-entry pending HC is absent for layer 0, and each token's pending MoE output passes to layer 1 for that same token, so HC introduces no token-to-token dependency. Only GDN convolution/recurrent state and position advance within the request. Rust chooses accepted state slots on commit. The recurrent state needs only a host index. The convolution history is copied back by `gdn_restore_conv`, one launch per GDN layer on grid `(B,80)` with `B` the number of committing decode requests: request `i` copies the three history columns of snapshot row `slot_i * 5 + accepted_i` into state slot `slot_i + 1`, with `slot_i` and `accepted_i` read from nibble `i` of two 64-bit scalar arguments. It moves raw 16-bit values, so it is byte-identical to the per-request strided copies it replaced, and the commit returns without waiting for the device. The QKVZ base passed to convolution points at column 0 with token stride 16384. The Z pointer passed to gated norm points at column 10240 with the same stride. BA columns `0..47` are B and `48..95` are A.

Convolution uses seven columns per state slot (three committed plus four draft), while `gdn_conv_history` writes each token's `[10240,3]` snapshot to row `slot * 5 + token` of the per-slot snapshot pool (slot = state index - 1) and must launch before `causal_conv1d_update` mutates the source slot. Recurrent state uses `[slot,48,128,128]` FP32. Both vendored state kernels retain vLLM's slot-0-null convention, so native state indices must reserve slot 0. `num_accepted_tokens` selects the incoming rollback point; `ssm_state_indices[:,t]` receives the state after token `t`.

NVFP4 experts consume the original modelopt layout, not Marlin-packed weights: packed W13 `[512,1280,1280]` bytes, W13 FP8 scales `[512,1280,160]` bytes, W13 global scales `[512,2]` FP32; packed W2 `[512,2560,320]` bytes, W2 scales `[512,2560,40]` bytes, and W2 global scales `[512]` FP32. The gate global scale is selected with stride 2. FP8 scales are decoded from bits because SM80 Triton lacks the required FP8 conversion. Both expert kernels take sorted-pair metadata, block expert IDs, a block count and runtime `M` after their output pointer; pair-major builds ignore the metadata.

Each projection's top-level build is the pair-major `BLOCK_N=32`, `BLOCK_K=128`, four-warp default. Its seven `variants` are `n16_k128_w4` (smaller pair tiles), a fat-tile build (`n64_k256_w4` gate/up, `n64_k128_w4` down), `grouped_m16_n32_k128_w4`, two FMA GEMV builds (`gemv_n32_*`, `gemv_n16_k128_w2`) that load packed weights as `uint32` words, and the split-K pair `splitk5_n32_k128_w4` plus its `splitk5_n32_k128_w4_fin` finalize build. Split-K builds receive an FP32 partials buffer in the sorted-pairs argument slot and launch partial then finalize; every build keeps the default's argument list. When either grouped projection is selected, `moe_align_block_size` uses an expert histogram, cumulative offsets and one packed `(expert, pair)` sort to build padded 16-row blocks and the actual block count without a host sync. Grouped grids have an `M*10` block upper bound and exit beyond that count; each active block performs one K loop, loading and dequantizing its expert tile once for all 16 rows. Outputs scatter to their original pair rows and retain FP32 accumulation and the existing top-10 reduction order. The manifest carries each variant's grid, SHA-256 and hidden arguments; `layer0-run --tune-moe --capture DIR [--step NAME]` writes per-projection M-bucket choices from real decode/prefill routing and includes alignment in grouped timings. `--moe-tuning` applies the choices. See `docs/kernels-moe.md` for the analysis and `docs/execution.md` for the GPU gates.

## Reused and vendored sources

The recovered root is `/home/charrison/Projects/SM80InferrenceEngine/.local/recovered/final-reconstruction/vllm` (`$VLLM`). No recovered file is modified.

- `kernels/layer0/vllm_causal_conv1d.py`: `_causal_conv1d_update_kernel` from `$VLLM/model_executor/layers/mamba/ops/causal_conv1d.py:762-1093`, narrowed to the model's four taps and without PDL. The speculative serving call is at `$VLLM/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:1354-1367` and the fused-norm decode call at `:1728-1738`.
- `kernels/layer0/vllm_fused_sigmoid_gating.py`: kernel from `$VLLM/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py:24-178`, retaining its Apache/MIT provenance notices. Spec decode launches it at `qwen_gdn_linear_attn.py:1466-1484`. The packed `fused_recurrent_gated_delta_rule_packed_decode` path at `:1688-1699` is non-speculative only; using the speculative-capable kernel for every request keeps snapshot behavior uniform.
- `kernels/layer0/dense.py`: W8A16 math comes from `patches/vllm/w8a16/low_latency_gemm.py:249-265`; M tiling is added so one entry covers all 80 flattened tokens. The BF16 GEMM is the simple interim kernel permitted by Unit F.
- `kernels/layer0/moe.py`: E2M1/E4M3 decoding and expert kernels adapt `tools/nvfp4_moe_triton.py:26-117`, with fixed group size 16 and no autotuner or torch wrapper.
- HC, router, unpacking/snapshot, normalization, activation, and reduction entries are compact native kernels.

## GPU validation still required

Compilation and manifest checks do not establish numerical correctness. On an approved GPU window, compare every entry first, then the complete Rust launch sequence against `tools/reference_layer0.py` and a recovered-vLLM capture. Cover B=1/16, every token count 1..5, absent layer-entry HC pending and same-token pending outputs, zero and nonzero recurrent/convolution state, and rollback after every acceptance count. Check exact router expert sets and cutoff ties, router weights, FP8 subnormal scales, W8A16 saturation, and both profiles in `docs/execution-package.md`. Verify recurrent and convolution snapshots independently before accepting layer output.

Also validate the manifest ABI through `cuModuleLoadData`: entry symbols, argument order and widths, grid bounds, shared-memory limits, and BF16 intermediate layouts. The default tiles are correctness-oriented; the executor can replace `bf16_gemm` with cuBLASLt and pick W8A16 tiles from a measured table (`docs/execution.md`).

## Unit DDD: final-state-only prefill variants

Single-request generation prefill accepts up to 80 rows. The `prefill` variants of `causal_conv1d_update` and `fused_sigmoid_gating_delta_rule_update` retain the decode grids and arithmetic but commit only the final conv/recurrent state; `gdn_conv_history` is skipped. `ple_short_conv_prefill_kernel` preserves the convolution arithmetic without history writes, and `ple_final_history` gathers only the last nine-column window on `(1, cdiv(10240,512))`. The five-position rollback pools and decode builds are unchanged. See [docs/long-prefill.md](long-prefill.md) for exact GDN interpreter evidence, mock coverage, numerics and GPU acceptance.

## Unit EEE: chunked GDN prefill above M=5

`--gdn-kernels chunk-prefill` keeps the legacy sequence at M<=5 and, in single-request prefill chunks, replaces the sequential conv/recurrence with `gdn_conv_prefill` (token-parallel 4-tap conv on `(M, 80)`, bit-exact), `gdn_conv_final_state` (committed three-column window on `(B, 80)`), and `gdn_chunk_prefill` (WY chunked gated delta rule in 16-token sub-chunks on the recurrent kernel's `(1, 4, B*48)` grid and ABI, final FP32 state only). Interpreter evidence: conv exact at T=6/64/80; recurrence BF16-identical core outputs and FP32 state within 2.8e-08 vs the sequential kernel on conditioned inputs. Design, numerics and GPU gates: `docs/prefill-throughput.md`.

## Unit BBB: exact GDN preprocessing fusion at M<=5

`--gdn-kernels fused-exact` replaces `gdn_conv_history`, `causal_conv1d_update`, and `gdn_unpack_qkv` with `gdn_conv_prepare` on the same `(B,80)` convolution grid. The new kernel writes every legacy history and convolution output plus FP32-prepared Q/K, decay, and beta. `gdn_recurrent_prepared` retains the `(1,4,B*48)` grid and per-token FP32 state snapshots while removing repeated preprocessing. The gated RMS norm is unchanged. The default remains `--gdn-kernels legacy`. Since Unit KKK fused-exact covers every decode step (at most five rows per request); prefill steps use the final-state-only builds. See `docs/gdn-recurrent.md` for the state-traffic analysis, bit-identity evidence, expected gain, and GPU commands.

## MTP drafter hidden norm

`mtp_hidden_norm` runs on grid `(M,1)` with one program per drafter row. It reads a 10,240-wide BF16 multi row from a source buffer, applies the Gemma RMS norm with `mtp.pre_fc_norm_hidden.weight` and writes BF16 for the `fc_hidden` GEMM. Row `m` belongs to request `token_request[m]` and reads source row `first[request] + m - query_starts[request]`, where `first[i]` is byte `i` of two 64-bit scalar arguments. It is the only kernel built with FP fusion off (`KernelSpec.fp_fusion=False`), because it must match the host norm bit for bit: its PTX has `mul.rn.f32`, `add.rn.f32` and `sub.rn.f32` and no divide, square root or fused multiply-add. `docs/mtp.md` ("Device hidden norm") has the arithmetic and the evidence.

## Units VV/VV2: elementwise-only HC fusion at M<=5 (fused-exact extended to M<=80 by Unit EEE)

`--hc-kernels fused-elementwise` keeps both HC projections on the selected GEMM backend and changes only the small kernels around them. `hc_combine_norm_partial` and `hc_combine_norm_finish` use `(M,64)` grids for a deterministic 16-part RMS reduction, `hc_down_epilogue` replaces the low-rank SiLU and two strided split copies, and `hc_gated_mix_chunks` uses `(M,16)` instead of `(M,1)`. VV measured HC 2.96 -> 2.74 ms/rank, but its changed RMS reduction order added a layers0-3 capture failure. `--hc-kernels fused-exact` therefore keeps legacy `hc_combine` and `hc_gemma_rms_norm` unchanged while retaining the down epilogue and wide gated mix. The default remains `--hc-kernels legacy`; PLE, the rank-0 boundary, final head, and MTP drafter retain their special dataflow. Launch accounting, the exact-mode bit-identity argument, CPU evidence, and GPU gates are in `docs/hc-elementwise.md`. Exact-mode GPU results are pending.

## W8A16 tile variants

The `w8a16_gemm` entry keeps its default build (`BLOCK_N=64`, `BLOCK_K=128`, 4 warps) at top level and lists the other 17 points of `BLOCK_N` {16, 32, 64} x `BLOCK_K` {128, 256, 512} x `num_warps` {2, 4} under `variants`, followed by the M<=5 `gemv_n32_k128_w4` build and the shared-expert `gemv_silu_n32_k128_w4` build (Unit WW, `docs/kernels-moe.md`). The tile space is the autotune space of `patches/vllm/w8a16/low_latency_gemm.py:239-248` without `num_stages`: Triton 3.7.1 does not pipeline this loop, and stages 2, 3 and 4 produce byte-identical cubins, so every variant uses 3. Tiled `BLOCK_M` stays 16 with grid `(cdiv(M,16), cdiv(N,BLOCK_N))`. Each tile variant is named `n<BLOCK_N>_k<BLOCK_K>_w<warps>`; every variant has its own `w8a16_gemm.<name>.cubin`/`.ptx`, SHA-256, entry symbol, shared-memory size and the same `hidden_arguments`, and passes the same PTX parameter-count check at build time. Shared memory peaks at exactly 48 KiB (`n64_k512_*`); the executor rejects any build above 48 KiB because it does not set the opt-in launch attribute. At load the executor hash-checks and resolves every variant, not only the one a table selects. The tuner measures M=1, 2, 4, 5, 8, ... explicitly, skips GEMV above M=5, and rejects a table that assigns GEMV to a larger bucket.

The committed `docs/kernels-layer0.manifest.json` is a local Triton 3.7.1 metadata and test fixture. Rebuild in the image before a GPU window. The executor checks full cubin hashes against the manifest beside the cubins.

## Reproduce the shipped GDN cubins on the workstation

Triton emits source paths in PTX, and `ptxas -lineinfo` records source modification times in the cubin. A fresh compile from a different checkout can fail the shipped SHA-256 checks even when the instructions and ABI match. A warm Triton cache can hide this difference because its keys can match across checkouts.

The GDN fixture hashes came from four worktrees. In particular, the default and batch builds of `gdn_recurrent_prepared` use the same Python source file at different paths and modification times. The [fixture runner](../tests/reproduce_gdn_aot.py) records these inputs by kernel and uses them for line info while compiling the current checkout. It runs the regular tests against the checked-in manifest.

Use the workstation venv at `/home/charrison/Projects/SM80InferrenceEngine/.local/triton-venv`. The build used Triton 3.7.1 and its bundled SM80 `ptxas` 12.8.93. The venv's `lib/python3.12/site-packages/triton/language/standard.py` has Unix mtime `1793567273`. The command below uses Bubblewrap to expose timestamped copies of the current checkout at the four recorded build locations in a private mount namespace. Only the cache and temporary files are writable in that process. The old source trees can be absent. The five fixture builds have a separate temporary Triton cache so that ordinary compilation earlier in test discovery cannot supply cubins with different line information.

Run from the worktree root.

```sh
cache=$(mktemp -d ../../.local/triton-gdn-fixture.XXXXXX)
TRITON_CACHE_DIR="$cache" ../../.local/triton-venv/bin/python tests/reproduce_gdn_aot.py --stage-sources \
    discover -s tests -p test_gdn_kernels.py -k AotCompileTest -v
```

Expect two passing tests and five distinct `AOT verified` hashes. The tests check the complete image, reject a corrupt batch hash, and verify the runtime argument packing with a fake CUDA driver. To run the full suite with these same fixture inputs, use `discover -s tests -v`.

## Unit UU: GDN GEMV at M<=5 (CPU implemented, GPU validation pending)

The 5-token `--perf-step --moe-backend marlin` measurement is 3.16 ms per 24-layer rank for GDN projections: 2.13 ms of W8A16 qkvz and 1.03 ms of cuBLAS BF16 B/A + out. At 1 token the family is still 2.92 ms. The following floors use only weight bytes divided by 1.2 TB/s; inputs, outputs, the 65,536-byte qkvz scale vector and launch/reduce overhead are excluded. Per-layer measured time is the rank median divided by 18. B/A and out have only a combined measurement, not invented per-op medians.

| projection | N x K, weight dtype | weight bytes/layer | 1.2 TB/s floor us/layer | measured us/layer | floor ms/18 layers | measured ms/18 layers |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| qkvz | 16384 x 2560, int8 | 41,943,040 | 34.953 | 118.333 | 0.629 | 2.130 |
| B/A | 96 x 2560, BF16 | 491,520 | 0.410 | not split | 0.007 | not split |
| out | 2560 x 6144, BF16 | 31,457,280 | 26.214 | not split | 0.472 | not split |
| B/A + out | BF16 | 31,948,800 | 26.624 | 57.222 | 0.479 | 1.030 |
| all GDN | mixed | 73,891,840 | 61.577 | 175.556 | 1.108 | 3.160 |

Thus the weight-bandwidth target is 1.11 ms/rank (1.109 ms including qkvz scales), versus 3.16 ms measured. Current effective weight bandwidth is about 354 GB/s for qkvz and 558 GB/s for B/A + out. A planning range of 60-80% of the 1.2 TB/s effective-bandwidth assumption gives 1.39-1.85 ms/rank before accounting for extra split-K launches, or a 1.3-1.8 ms/rank saving. This is an expected range to test, **not a GPU result**.

The GEMV builds keep every real M row in one program (at most five active rows), accumulate in FP32, apply the W8A16 per-channel FP32 scale after accumulation, and round once to BF16 on output. `_weight_words` uses explicit `ld.global.nc.v4.u32` instructions, so each weight operation loads 128 bits; manifest tests reject builds that lose this instruction or reintroduce `mma.sync`. The real GDN N/K dimensions are exact multiples of the selected tiles.

- W8A16 qkvz `gemv_n32_k128_w4`: `(cdiv(16384,32),1,1)` = 512 programs, enough N parallelism for one stage. It is an ordinary W8A16 tuning variant; default remains the old tiled kernel until a measured table selects it.
- BF16 qkvz diagnostic: the same single-stage design and 512-program grid, selected only at M<=5 under `--gemm cublas --gemm-triton-ops gdn` when qkvz BF16 mode is active.
- BF16 B/A: split-8, 16-wide N tiles, grid `(6,8,1)` = 48 partial programs, then a deterministic split-0..7 reduce over FP32 partials.
- BF16 out: split-5, 32-wide N tiles, grid `(80,5,1)` = 400 partial programs, then a deterministic split-0..4 reduce. Reduce grids are `(cdiv(M*N,256),1,1)`.
- The split partials reuse the larger MoE FP32 scratch allocation. All uses are ordered on the executor stream, including graph replays, so scratch footprint does not grow.

`--gemm-triton-ops gdn` is the BF16 opt-in. Plain `--gemm triton` and M>5 retain the tiled BF16 kernel; plain cuBLAS and untuned W8A16 are unchanged. Accumulation order differs from both MMA and cuBLAS, so correctness gates are mandatory.

### CPU and device tests

On the desktop, the interpreter test uses the pinned Triton environment and NumPy at every real W8A16 qkvz and BF16 B/A/out shape for M=1..5, plus BF16 qkvz at M=1 and 5. Split partials start as NaNs and must be completely written before the ordered reduce.

```sh
TRITON_INTERPRET=1 /home/charrison/Projects/SM80InferrenceEngine/.local/triton-venv/bin/python \
  tests/test_dense_kernels.py
python3 -m unittest tests.test_build_kernels -v
```

In an approved VM131 window, rebuild and run the same checks on the GPU (from the repository root):

```sh
docker run --rm --network none --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set layer0 --out build/kernels/layer0
docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tests/test_dense_kernels.py --gpu
```

Require every `PASS w8a16_qkvz/m*`, `PASS bf16_ba/m*`, `PASS bf16_out/m*`, and `PASS bf16_qkvz/m{1,5}` line. Then tune W8A16 (from `runtime/`; the M=5 bucket is explicit):

```sh
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe"
cargo run --release --bin layer0-run -- \
  --package ../.local/packages/layers0-23.ref.qep $COMMON --layers 0-23 \
  --tune ../.local/timing/uu-w8a16-tuning.json --bench 50
```

### Perf-step A/B on both ranks

Run all four modes at t1 and t5. `baseline` is RR behavior, `w8` changes only qkvz, `bf16` changes only B/A + out, and `both` is the candidate full GDN path. Use medians from `benchmark.families` and per-kernel entries; keep the zero-input MoE caveat from `docs/perf-step.md`.

```sh
for mode in baseline w8 bf16 both; do
  case $mode in
    baseline) EXTRA="" ;;
    w8) EXTRA="--w8a16-tuning ../.local/timing/uu-w8a16-tuning.json" ;;
    bf16) EXTRA="--gemm-triton-ops gdn" ;;
    both) EXTRA="--w8a16-tuning ../.local/timing/uu-w8a16-tuning.json --gemm-triton-ops gdn" ;;
  esac
  for t in 1 5; do
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-23.ref.qep $COMMON $EXTRA \
      --layers 0-23 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/uu-$mode-perf-rank0-t$t.json || exit
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers24-47.ref.qep $COMMON $EXTRA \
      --layers 24-47 --final-head --device 1 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/uu-$mode-perf-rank1-t$t.json || exit
  done
done
```

The candidate must win on both ranks at both token counts before becoming a recommendation. Compare qkvz against its 0.629 ms/rank floor and B/A + out against 0.479 ms/rank, not only against the old kernel.

### Layers 0-3 capture gates

Run the actual W8A16 qkvz path and the BF16-qkvz diagnostic. Both use GEMV B/A + out; the BF16 diagnostic additionally exercises single-stage BF16 qkvz. Expected: isolated 8/8 and chained 7/8, with only the known `decode_000005` cuBLAS-hc rounding case. Inspect every `capture-range` verdict rather than relying on loop exit status; no new failure is waived.

```sh
for qkvz in w8 bf16; do
  if [ "$qkvz" = bf16 ]; then export SM80_QKVZ_BF16=1; else unset SM80_QKVZ_BF16; fi
  for step in decode_00000{0..7}; do
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-3.ref.qep $COMMON \
      --w8a16-tuning ../.local/timing/uu-w8a16-tuning.json --gemm-triton-ops gdn \
      --layers 0-3 --capture ../.local/captures/layers0-3-20261101 --step "$step" \
      --bench 10 --kernel-timing \
      --timing-json "../.local/timing/uu-$qkvz-gate-$step.json"
  done
done
unset SM80_QKVZ_BF16
```

For CUDA-graph parity, repeat with `--cuda-graph --compare-eager` and without `--kernel-timing`; graph and eager outputs must be bit-identical per step.

### Long-prompt generation and near-tie gate

Use the tuned W8A16 table and BF16 GDN route for both runs. Compare against the existing Unit RR outputs, and compare UU greedy directly with UU MTP4. Accept exact ids or the comparator's `PASS_NEAR_TIE` only when both recorded margins and the swapped pair satisfy its rule. `--record-margins` perturbs timing; use separate non-margins runs for speed measurements.

```sh
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep $COMMON \
  --w8a16-tuning ../.local/timing/uu-w8a16-tuning.json --gemm-triton-ops gdn \
  --cuda-graph --max-context 4096 --device0 0 --device1 1 \
  --tokenizer-command ../tools/tokenize_image.sh"
$GEN --max-tokens 256 --record-margins \
  --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
  --output ../.local/generation/uu-greedy-long.json
$GEN --max-tokens 256 --record-margins --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
  --output ../.local/generation/uu-mtp4-long.json
python3 ../tools/compare_generation.py \
  ../.local/generation/rr-greedy-long.json ../.local/generation/uu-greedy-long.json \
  --output ../.local/generation/uu-vs-rr-greedy.json
python3 ../tools/compare_generation.py \
  ../.local/generation/rr-mtp4-long.json ../.local/generation/uu-mtp4-long.json \
  --output ../.local/generation/uu-vs-rr-mtp4.json
python3 ../tools/compare_generation.py \
  ../.local/generation/uu-greedy-long.json ../.local/generation/uu-mtp4-long.json \
  --output ../.local/generation/uu-greedy-vs-mtp4.json
```

## Reproducible build

```bash
docker run --rm --entrypoint /opt/v/bin/python \
  -v "$REPO:/repo" -w /repo IMAGE \
  tools/build_kernels.py --out build/kernels/layer0
```

The manifest has no timestamps or host paths. JSON keys and kernel ordering are stable; cubin and PTX hashes can be compared across repeated builds in the same serving image.
