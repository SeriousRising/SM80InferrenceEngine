# Layer-0 SM80 Triton kernels

`tools/build_kernels.py` compiles 22 fixed model-shape specializations (16 for every layer, one final-head argmax, two PLE kernels, MoE alignment, and two fused HC kernels), plus 17 tile variants of `w8a16_gemm` and 11 variants of each NVFP4 expert projection, without importing torch, vLLM, or a CUDA driver. `M` is the flattened token count (`1..80`), and `B` is the request count (`1..16`). Every grid expression below has an implicit third dimension of 1. Dense GEMMs also take runtime `N` and `K`; the executor must supply the prepared layer-0 dimensions. No batch/token bucket has its own cubin.

## Reference order and launches

| Reference operation | Kernel | Grid |
| --- | --- | --- |
| `_combine`: pending HC block/injection | `hc_combine` | `(M, 4)` |
| `_mix`: per-stream Gemma RMSNorm | `hc_gemma_rms_norm` | `(M, 4)` |
| `_mix`: fused down + injection projection | `bf16_gemm` (`N=336,K=10240`) | `(cdiv(M,16),cdiv(336,32))` |
| `_mix`: low-rank SiLU | `hc_lowrank_silu` | `(M,1)` |
| `_mix`: up projection | `bf16_gemm` (`N=10240,K=320`) | `(cdiv(M,16),320)` |
| `_mix`: sigmoid gates and stream mean | `hc_gated_mix` | `(M,1)` |
| Optional fused combine, norm, down projection, injection split, and SiLU | `hc_fused_down` (`N=336`, or 320 for the final head) | `(M,cdiv(N,32))` |
| Optional fused up projection and gated mix | `hc_fused_up_mix` | `(M,80)` |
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
| Shared expert: SiLU-and-mul | `silu_and_mul` | `(M,1)` |
| Shared expert: down and scalar-gate projections | `bf16_gemm` (`N=2560,K=640`; `N=1,K=2560`) | `(cdiv(M,16),80)`; `(cdiv(M,16),1)` |
| `_moe`: routed sum plus sigmoid-gated shared output | `moe_reduce_shared_gate` | `(M,1)` |

PLE layer only (layer 1), between the entry `hc_combine` and the attention mix (`kernels/layer0/ple.py`):

| Reference operation | Kernel | Grid |
| --- | --- | --- |
| `kv_proj` on host-gathered BF16 embeddings | `bf16_gemm` (`N=12800,K=2560`) | `(cdiv(M,16),400)` |
| key/query grouped RMSNorm, gate, `normed` conv input (`ops/ple.py:185-240`) | `ple_gate` | `(M,4)` |
| dilated short convolution (dilation 3, 9-wide history) + outer residual, post-token history snapshot (`ops/ple.py:319-462`, spec mode with one accepted token) | `ple_short_conv` (8 warps) | `(M,20)` |

By default, the attention and MLP HC sections reuse the same five HC/GEMM entries, for 29 kernel launches per layer and step; a layer range launches 29 per layer plus 3 for PLE (90 for layers 0-2). With `--hc-fusion` at `M<=5`, a normal layer takes 21 launches. The PLE layer takes 25, including its three PLE launches and the standalone entry combine that PLE requires. Larger flattened batches retain the legacy sequence. See `docs/hc-fusion.md` for numerics and GPU gates. Rust runs the complete table once with `M = sum(T_request)` across all requests, up to 80; it does not repeat the layer per token position. Layer-entry pending HC is absent for layer 0, and each token's pending MoE output passes to layer 1 for that same token, so HC introduces no token-to-token dependency. Only GDN convolution/recurrent state and position advance within the request. Rust chooses accepted state slots on commit; those control operations are deliberately not GPU kernels. The QKVZ base passed to convolution points at column 0 with token stride 16384. The Z pointer passed to gated norm points at column 10240 with the same stride. BA columns `0..47` are B and `48..95` are A.

Convolution uses seven columns per state slot (three committed plus four draft), while `gdn_conv_history` writes each token's `[10240,3]` snapshot to row `slot * 5 + token` of the per-slot snapshot pool (slot = state index - 1) and must launch before `causal_conv1d_update` mutates the source slot. Recurrent state uses `[slot,48,128,128]` FP32. Both vendored state kernels retain vLLM's slot-0-null convention, so native state indices must reserve slot 0. `num_accepted_tokens` selects the incoming rollback point; `ssm_state_indices[:,t]` receives the state after token `t`.

NVFP4 experts consume the original modelopt layout, not Marlin-packed weights: packed W13 `[512,1280,1280]` bytes, W13 FP8 scales `[512,1280,160]` bytes, W13 global scales `[512,2]` FP32; packed W2 `[512,2560,320]` bytes, W2 scales `[512,2560,40]` bytes, and W2 global scales `[512]` FP32. The gate global scale is selected with stride 2. FP8 scales are decoded from bits because SM80 Triton lacks the required FP8 conversion. Both expert kernels take sorted-pair metadata, block expert IDs, a block count and runtime `M` after their output pointer; pair-major builds ignore the metadata.

Each projection's top-level build is the pair-major `BLOCK_N=32`, `BLOCK_K=128`, four-warp default. Its 11 variants cover smaller and fat tiles, grouped execution, two FMA GEMV builds, two LUT16 GEMV builds, and two split-K builds with their finalize builds. The GEMV and LUT16 builds load packed weights as `uint32` words. Split-K builds receive an FP32 partials buffer in the sorted-pairs argument slot and launch partial then finalize; every build keeps the default's argument list. When either grouped projection is selected, `moe_align_block_size` uses an expert histogram, cumulative offsets and one packed `(expert, pair)` sort to build padded 16-row blocks and the actual block count without a host sync. Grouped grids have an `M*10` block upper bound and exit beyond that count; each active block performs one K loop, loading and dequantizing its expert tile once for all 16 rows. Outputs scatter to their original pair rows and retain FP32 accumulation and the existing top-10 reduction order. The manifest carries each variant's grid, SHA-256 and hidden arguments; `layer0-run --tune-moe --capture DIR [--step NAME]` writes per-projection M-bucket choices from real decode/prefill routing and includes alignment in grouped timings. `--moe-tuning` applies the choices. See `docs/kernels-moe.md` for the analysis and `docs/execution.md` for the GPU gates.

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

## W8A16 tile variants

The `w8a16_gemm` entry keeps its default build (`BLOCK_N=64`, `BLOCK_K=128`, 4 warps) at top level and lists the other 17 points of `BLOCK_N` {16, 32, 64} x `BLOCK_K` {128, 256, 512} x `num_warps` {2, 4} under `variants`. That is the autotune space of `patches/vllm/w8a16/low_latency_gemm.py:239-248` without `num_stages`: Triton 3.7.1 does not pipeline this loop, and stages 2, 3 and 4 produce byte-identical cubins, so every variant uses 3. `BLOCK_M` stays 16 with grid `(cdiv(M,16), cdiv(N,BLOCK_N))`. Each variant is named `n<BLOCK_N>_k<BLOCK_K>_w<warps>`, has its own `w8a16_gemm.<name>.cubin`/`.ptx`, SHA-256, entry symbol, shared-memory size and the same `hidden_arguments`, and passes the same PTX parameter-count check at build time. Shared memory peaks at exactly 48 KiB (`n64_k512_*`); the executor rejects any build above 48 KiB because it does not set the opt-in launch attribute. At load the executor hash-checks and resolves every variant, not only the one a table selects.

Cubin hashes depend on the build path (PTX line info embeds source and site-packages paths). The committed `docs/kernels-layer0.manifest.json` is a local Triton 3.7.1 metadata and test fixture. Rebuild in the image before a window; the executor checks hashes against whatever manifest sits beside the cubins.

## Reproducible build

```bash
docker run --rm --entrypoint /opt/v/bin/python \
  -v "$REPO:/repo" -w /repo IMAGE \
  tools/build_kernels.py --out build/kernels/layer0
```

The manifest has no timestamps or host paths. JSON keys and kernel ordering are stable; cubin and PTX hashes can be compared across repeated builds in the same serving image.
