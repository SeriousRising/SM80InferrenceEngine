# Inkling-2-Mini Execution Package (`sm80-exec/v3`)

This document specifies the `sm80-exec/v3` execution package format extensions and exporter (`tools/export_inkling2.py`) for `thinkingmachines/Inkling-2-Mini`:

- **Target model (`inkling2_loop`)**: 24 physical layers executed on a 48-visit looped schedule (`[0..5] + [6..17]*3 + [18..23]`), mixed ModelOpt **NVFP4** (`layers.0..19`) and **MXFP8** (`layers.20..23`) routed MoE experts, hybrid SWA-1024 + Global NoPE banded-relative + dynamic sink attention, static/dynamic `K=4` short convolutions, block-6 `AttentionResidual`, and rank-64 cross-pass `MessageGate` controllers.
- **DSpark drafter (`inkling2_dspark`)**: 3-layer BF16 block-8 speculative drafter (`mtp.safetensors`) with DFlare tap fusion (`target_layer_ids = [5, 23, 41, 48]`), committed-only context KV projections, and rank-256 `MarkovHead`.

All existing `sm80-exec/v2` Qwen packages remain 100% backward compatible. `runtime/src/execution_package.rs` accepts both `"sm80-exec/v2"` (`FORMAT_VERSION`) and `"sm80-exec/v3"` (`FORMAT_VERSION_V3`).

---

## 1. New Layouts & Format Extensions

### 1.1 MXFP8 Layout Tags (`Layout`)

| Tag | Rust Variant | Required `DType` | Semantics |
| --- | --- | --- | --- |
| `mxfp8-e4m3-weight-v1` | `Layout::Mxfp8E4m3WeightV1` | `fp8e4m3` (`F8_E4M3`) | Checkpoint-native FP8 E4M3FN MoE weights, 1 element per byte, interleaved `[g0, u0, g1, u1, ...]` rows for `w13_weight`. |
| `mxfp8-ue8m0-scale-v1` | `Layout::Mxfp8Ue8m0ScaleV1` | `u8` (`U8`) | Checkpoint-native UE8M0 power-of-two block scales, 1 scale per 32 unpacked input columns (`weight_block_shape = [32, 32]`), matching weight row order. |

Dtype/layout mismatches on inline `tensor`, `host_tensor`, or `device_tensor` records fail validation with `PackageError::LayoutDTypeMismatch`.

### 1.2 Interleaved `w13_weight` / `w13_weight_scale` Convention

Both NVFP4 (`layers.0..19`) and MXFP8 (`layers.20..23`) checkpoints store `w13_weight` and `w13_weight_scale` with **interleaved gate/up rows `[g0, u0, g1, u1, ...]`** along dimension 1 (`2 * intermediate_size = 2304` rows per expert, where even rows `2*j` are gate and odd rows `2*j + 1` are up).

`tools/export_inkling2.py` **preserves this exact interleaved layout verbatim** (zero-copy, zero re-shuffling), so `--reference-weights` exports reference `model-00001-of-00001.safetensors` directly via single contiguous `device_range` records for every weight and scale tensor. Downstream loaders (`I2`, `I4`, `I7`) must read `w13` as interleaved `[g0, u0, g1, u1, ...]`.

### 1.3 NVFP4 `weight_scale_2` Computation

Upstream ModelOpt NVFP4 expert tensors store per-expert `w{13,2}_weight_amax` (`f32 [128]`) and a scalar `w{13,2}_weight_outer_scale_denominator` (`f32 [1]`). At export time, `tools/export_inkling2.py` computes and embeds the `f32 [128]` global scales:

```text
w13_weight_scale_2 = w13_weight_amax / w13_weight_outer_scale_denominator
w2_weight_scale_2  = w2_weight_amax  / w2_weight_outer_scale_denominator
```

- Layout: `modelopt-nvfp4-global-scale-v1` (`f32`, shape `[128]`)
- Transform: `amax-div-outer-scale-denom`
- Provenance sources: `<layer>.mlp.experts.w{13,2}_weight_amax,<layer>.mlp.experts.w{13,2}_weight_outer_scale_denominator`
- Note: Unlike Qwen's `[E, 2]` gate/up pair, Inkling-2-Mini shares one `f32` global scale per expert across gate and up (`shape = [128]`).
- Under `--reference-weights`, these 40 `f32 [128]` tensors (`20` NVFP4 layers × `2`, `20,480` bytes total) are the **only** inline `tensor` records in the target `.qep`; all other 742 tensors are `device_tensor` references. Under `dspark --reference-weights`, all 54 tensors are `device_tensor` references (`tensor_count 0`).

### 1.4 Execution Shapes (`ExecutionShape`)

#### Target: `inkling2_loop`

```text
shape inkling2_loop <first_layer>..<last_layer> visits <num_visits> batch <min>..<max> spec <max_spec>
```

Example for `Inkling-2-Mini`:

```text
shape inkling2_loop 0..23 visits 48 batch 1..32 spec 7
```

Validation rules:
- `first_layer <= last_layer`
- `num_visits >= (last_layer - first_layer + 1)`
- `1 <= batch.min <= batch.max <= 32`
- `0 <= max_spec <= 7`
- Required `state` records: `swa_key`, `swa_value`, `global_key`, `global_value`, `sconv_k`, `sconv_v`, `sconv_attn`, `sconv_mlp`, `position`.
- Required `tolerance` records: `layer_output`, `attention`, `sconv`, `logits`.

#### Drafter: `inkling2_dspark`

```text
shape inkling2_dspark layers <num_layers> block <block_size> batch <min>..<max>
```

Example for `Inkling-2-Mini`:

```text
shape inkling2_dspark layers 3 block 8 batch 1..32
```

Validation rules:
- `num_layers >= 1`
- `2 <= block_size <= 8`
- `1 <= batch.min <= batch.max <= 32`
- Required `state` records: `dspark_swa_key`, `dspark_swa_value`, `dspark_global_key`, `dspark_global_value`, `position`.
- Required `tolerance` records: `layer_output`, `logits`.

---

## 2. Canonical Tensor Names

`tools/export_inkling2.py` preserves exact upstream `model.llm.*` names for the target package and exact `mtp.safetensors` names for the DSpark package. All 422 `model.visual.*` tensors are excluded from text-only target exports.

### 2.1 Target (`inkling2_loop`) — 782 Package Tensors (from 822 Text Checkpoint Tensors)

#### Top-Level Tensors (54 tensors)

| Canonical Name | DType | Inkling-2-Mini Shape | Layout |
| --- | --- | --- | --- |
| `model.llm.embed.weight` | `bf16` | `[201024, 2304]` | `row-major` |
| `model.llm.embed_norm.weight` | `bf16` | `[2304]` | `row-major` |
| `model.llm.norm.weight` | `bf16` | `[2304]` | `row-major` |
| `model.llm.unembed.weight` | `bf16` | `[201024, 2304]` | `row-major` |
| `model.llm.attn_res.output_query` | `f32` | `[2304]` | `row-major` |
| `model.llm.attn_res.attn_queries.{i}` (`i+1` SWA, 19 tensors) | `f32` | `[2304]` | `row-major` |
| `model.llm.attn_res.attn_queries.{4,10,16,22}` (`i+1` Global, 4 tensors) | `f32` | `[3, 2304]` | `row-major` |
| `model.llm.attn_res.mlp_queries.{0..23}` (24 tensors) | `f32` | `[2304]` | `row-major` |
| `model.llm.middle_cycle_cross_pass_queries` | `f32` | `[24, 2304]` | `row-major` |
| `model.llm.middle_cycle_cross_pass_kv_queries` | `f32` | `[24, 2304]` | `row-major` |

#### Per-Layer Common Attention, SConv, Norms & Router (all 24 layers, prefix `model.llm.layers.{L}.`)

| Suffix | DType | Inkling-2-Mini Shape | Layout |
| --- | --- | --- | --- |
| `attn.wq_du.weight` | `bf16` | `[3072, 2304]` | `row-major` |
| `attn.wk_dv.weight` | `bf16` | `[1024, 2304]` | `row-major` |
| `attn.wv_dv.weight` | `bf16` | `[1024, 2304]` | `row-major` |
| `attn.wr_du.weight` | `bf16` | `[384, 2304]` | `row-major` |
| `attn.wo_ud.weight` | `bf16` | `[2304, 3072]` | `row-major` |
| `attn.gate_attn.weight` | `bf16` | `[3072, 2304]` | `row-major` |
| `attn.attn_sink_proj.weight` | `bf16` | `[24, 2304]` | `row-major` |
| `attn.q_l2_clip.scale` | `bf16` | `[24, 128]` | `row-major` |
| `attn.rel_l2_clip.scale` | `bf16` | `[24, 16]` | `row-major` |
| `attn.rel_logits_proj.proj` | `bf16` | `[16, 1024]` | `row-major` |
| `attn_sconv.weight` | `bf16` | `[2304, 1, 4]` | `row-major` |
| `mlp_norm.weight` | `bf16` | `[2304]` | `row-major` |
| `mlp_sconv.weight` | `bf16` | `[2304, 1, 4]` | `row-major` |
| `mlp.gate.weight` | `bf16` | `[128, 2304]` | `row-major` |
| `mlp.gate.bias` | `f32` | `[128]` | `row-major` |

#### SWA-Only Layers (`local_layer_ids = [0..4, 6..10, 12..16, 18..22]`, 20 layers)

| Suffix | DType | Inkling-2-Mini Shape | Layout |
| --- | --- | --- | --- |
| `attn_norm.weight` | `bf16` | `[2304]` | `row-major` |
| `attn.k_sconv.weight` | `bf16` | `[1024, 1, 4]` | `row-major` |
| `attn.v_sconv.weight` | `bf16` | `[1024, 1, 4]` | `row-major` |

#### Global-Only Layers (`L in {5, 11, 17, 23}`, 4 layers)

| Suffix | DType | Inkling-2-Mini Shape | Layout |
| --- | --- | --- | --- |
| `q_input_norm.weight` | `bf16` | `[2304]` | `row-major` |
| `k_input_norm.weight` | `bf16` | `[2304]` | `row-major` |
| `v_input_norm.weight` | `bf16` | `[2304]` | `row-major` |
| `attn.k_sconv.static_w` | `bf16` | `[4, 1024]` | `row-major` |
| `attn.k_sconv.weight_proj` | `bf16` | `[32, 2304]` | `row-major` |
| `attn.v_sconv.static_w` | `bf16` | `[4, 1024]` | `row-major` |
| `attn.v_sconv.weight_proj` | `bf16` | `[32, 2304]` | `row-major` |

#### Looped Core Controllers (`L in 6..17`, 12 layers × 4 branches × 3 weights)

For `branch` in `{attn, k, v, mlp}`:

| Suffix | DType | Inkling-2-Mini Shape | Layout |
| --- | --- | --- | --- |
| `controllers.{branch}.down_weight` | `bf16` | `[64, 4608]` | `row-major` |
| `controllers.{branch}.forget_weight` | `bf16` | `[2304, 64]` | `row-major` |
| `controllers.{branch}.gain_weight` | `bf16` | `[2304, 64]` | `row-major` |

#### Routed MoE Experts — NVFP4 (`L in 0..19`, 20 layers)

| Suffix | DType | Inkling-2-Mini Shape | Layout | Source / Transform |
| --- | --- | --- | --- | --- |
| `mlp.experts.w13_weight` | `u8` | `[128, 2304, 1152]` | `modelopt-nvfp4-weight-v1` | `copy` (interleaved `[g0,u0,...]`) |
| `mlp.experts.w13_weight_scale` | `fp8e4m3` | `[128, 2304, 144]` | `modelopt-nvfp4-block-scale-v1` | `copy` (interleaved `[g0,u0,...]`) |
| `mlp.experts.w13_weight_scale_2` | `f32` | `[128]` | `modelopt-nvfp4-global-scale-v1` | `amax-div-outer-scale-denom` (inline) |
| `mlp.experts.w2_weight` | `u8` | `[128, 2304, 576]` | `modelopt-nvfp4-weight-v1` | `copy` |
| `mlp.experts.w2_weight_scale` | `fp8e4m3` | `[128, 2304, 72]` | `modelopt-nvfp4-block-scale-v1` | `copy` |
| `mlp.experts.w2_weight_scale_2` | `f32` | `[128]` | `modelopt-nvfp4-global-scale-v1` | `amax-div-outer-scale-denom` (inline) |

#### Routed MoE Experts — MXFP8 (`L in 20..23`, 4 layers)

| Suffix | DType | Inkling-2-Mini Shape | Layout | Source / Transform |
| --- | --- | --- | --- | --- |
| `mlp.experts.w13_weight` | `fp8e4m3` | `[128, 2304, 2304]` | `mxfp8-e4m3-weight-v1` | `copy` (interleaved `[g0,u0,...]`) |
| `mlp.experts.w13_weight_scale` | `u8` | `[128, 2304, 72]` | `mxfp8-ue8m0-scale-v1` | `copy` (interleaved `[g0,u0,...]`) |
| `mlp.experts.w2_weight` | `fp8e4m3` | `[128, 2304, 1152]` | `mxfp8-e4m3-weight-v1` | `copy` |
| `mlp.experts.w2_weight_scale` | `u8` | `[128, 2304, 36]` | `mxfp8-ue8m0-scale-v1` | `copy` |

### 2.2 DSpark Drafter (`inkling2_dspark`) — 54 Package Tensors

All 54 tensors are `bf16`, `row-major`, exported directly from `mtp.safetensors`:

- Top-level (3): `fuse_weight` `[4, 4]`, `mask_embed` `[2304]`, `norm.weight` `[2304]`.
- Per-layer `L in 0..2` (3 × 15 = 45):
  - `layers.{L}.dflare_norm.weight` `[2304]`
  - `layers.{L}.input_layernorm.weight` `[2304]`
  - `layers.{L}.post_attention_layernorm.weight` `[2304]`
  - `layers.{L}.self_attn.q_proj.weight` `[3072, 2304]`
  - `layers.{L}.self_attn.k_proj.weight` `[1024, 2304]`
  - `layers.{L}.self_attn.v_proj.weight` `[1024, 2304]`
  - `layers.{L}.self_attn.k_proj_ctx.weight` `[1024, 2304]`
  - `layers.{L}.self_attn.v_proj_ctx.weight` `[1024, 2304]`
  - `layers.{L}.self_attn.o_proj.weight` `[2304, 3072]`
  - `layers.{L}.self_attn.q_norm.weight` `[128]`
  - `layers.{L}.self_attn.k_norm.weight` `[128]`
  - `layers.{L}.self_attn.k_norm_ctx.weight` `[128]`
  - `layers.{L}.mlp.gate_proj.weight` `[9216, 2304]`
  - `layers.{L}.mlp.up_proj.weight` `[9216, 2304]`
  - `layers.{L}.mlp.down_proj.weight` `[2304, 9216]`
- MarkovHead (6):
  - `markov_head.dflare_norm.weight` `[2304]`
  - `markov_head.markov_w1.weight` `[201024, 256]`
  - `markov_head.rnn_proj.weight` `[768, 5120]`
  - `markov_head.rnn_proj.bias` `[768]`
  - `markov_head.hidden_out.weight` `[2304, 256]`
  - `markov_head.hidden_out.bias` `[2304]`

---

## 3. CLI Usage

```sh
# Export target (inkling2_loop) by-reference (recommended; ~180 KiB .qep)
python3 tools/export_inkling2.py \
  --target target \
  --checkpoint .local/models/Inkling-2-Mini \
  --output .local/packages/inkling2-mini-target.ref.qep \
  --reference-weights

# Export DSpark drafter (inkling2_dspark) by-reference (~12 KiB .qep)
python3 tools/export_inkling2.py \
  --target dspark \
  --checkpoint .local/models/Inkling-2-Mini \
  --output .local/packages/inkling2-mini-dspark.ref.qep \
  --reference-weights
```

Omit `--reference-weights` to embed all weights inside the `.qep` file. Outputs are always written atomically via temporary file + `os.replace`, and writing inside the read-only checkpoint directory is rejected.
