# Prepared execution package v1

Status: CPU-only contract and Rust validator. No exporter or CUDA executor exists yet. The package boundary follows Flare's separation of Python preparation from Rust execution; it does not reuse Flare's SM120 kernels or package format.

## Package design choice

The choices below compare cold-weight loading from NVMe, not model execution. No load-time measurements have been taken on VM131.

| Design | NVMe load and upload | Validation | Kernel layouts and revisions |
| --- | --- | --- | --- |
| Safetensors files plus JSON manifest | Familiar exporter and selective tensor reads, but many header/data operations and no single sequential stream. mmap works per file; pinned upload still needs alignment and lifetime handling. | Strong dtype/shape metadata and per-file hashes, but cross-file completeness and offset rules are extra work. | Arbitrary layout tags are possible. Marlin and W8A16 copies become additional tensors. Model, tokenizer, and kernel versions need a separate manifest schema. |
| **One flat file with an aligned tensor table (chosen)** | One sequential read or one mmap, with no Python object materialization. Every tensor starts at a 256-byte file offset, suitable for staged pinned copies and later direct uploads. The mmap itself is page-aligned; individual device copies must still honor the CUDA API's alignment rules. | One validator checks identity, required counts, physical shapes, byte lengths, overlap, alignment, file size, and SHA-256 before execution. | Physical post-preparation shapes are explicit. Layout tags name the exact Marlin/W8A16 transform; kernel and exporter revisions are mandatory. |
| Original checkpoint shards by reference plus offset/layout manifest | Fastest preparation and no duplicate multi-gigabyte package. mmap can reuse shard pages, but reads remain split across large files and a package is not self-contained. | Weakest at the boundary: source paths can move, lazy loaders can change layout, and every source shard must remain available and hash-verified. | Good for unchanged checkpoint tensors, awkward for fused, padded, Marlin-repacked, or newly quantized W8A16 tensors. Sidecar files reintroduce the first two designs. |

Choose the flat file. The first package is small enough to validate as a unit, and later layer packages can use the same streaming/mmap path. It trades a one-time export and duplicate storage for an immutable, relocatable execution artifact. A package is immutable after export; changing a weight, layout, tokenizer, or kernel requires a new package.

## File and manifest format

A `.qep` file is UTF-8/ASCII manifest lines, zero-byte padding, and binary tensor bytes. There is no JSON parser in the runtime library: the library is std-only, while `serde_json` is currently a crate-wide dependency used by the binary. Moving validation into that binary would make every other library consumer repeat the safety checks. The deliberately small line grammar below is sufficient and keeps validation next to the execution types.

The first line is exactly `sm80-exec/v1`. The last manifest line is exactly `end`; every line ends in `\n`. No comments, quoting, blank fields, or unknown record types are allowed. Fields are separated by one or more ASCII spaces. Names and revisions are nonempty ASCII strings without whitespace. Dimensions are comma-separated positive decimal `u64` values. Offsets and byte counts are decimal `u64` values. SHA-256 values are 64 lowercase hexadecimal digits. All numeric tensor data is little-endian and densely packed in physical row-major order unless its layout tag says otherwise.

```text
sm80-exec/v1
model <model-id>
config_sha256 <sha256-of-original-config.json-bytes>
checkpoint <logical-shard-name> <sha256-of-complete-original-shard>
tokenizer <source-revision>
tokenizer_file <relative-logical-name> <sha256-of-file>
kernel <logical-kernel-name> <source-revision> <sha256-of-source-or-binary>
exporter <exporter-name> <source-revision>
shape gdn_decode <zero-based-layer> <min-batch> <max-batch> <max-speculative-tokens>
alignment 256
file_bytes <complete-file-size>
state <state-name> <dtype> <physical-shape> <layout-tag>
tolerance <comparison-name> <absolute-f64> <relative-f64>
tensor_count <positive-count>
tensor <name> <dtype> <physical-shape> <layout-tag> <absolute-offset> <byte-length> <sha256>
end
```

Singleton records are `model`, `config_sha256`, `tokenizer`, `exporter`, `shape`, `alignment`, `file_bytes`, and `tensor_count`; repeats are rejected. At least one `checkpoint`, `tokenizer_file`, and `kernel` is required. `checkpoint` covers **every original checkpoint shard**, including shards that contribute no tensor to this bounded package, so the fingerprint identifies the complete source model. `tokenizer_file` covers the tokenizer JSON/configuration, special-token map, and chat template when present. The logical names are identities, not paths that the executor may open.

`tensor` is repeated in any order and its count must equal `tensor_count`. Names must be unique. `shape` is the **physical stored shape**, not a pre-quantization logical shape. Expected byte length is the checked product of dimensions times the dtype size; it must equal `byte-length`. Supported v1 dtypes are `u8`, `i8`, `i32`, `i64`, `bf16`, `f16`, `f32`, and `fp8e4m3`, with sizes 1, 1, 4, 8, 2, 2, 4, and 1 bytes respectively.

Every tensor offset is absolute from the start of the file, at least the byte after `end\n`, and divisible by 256. Tensor ranges must fit `file_bytes` and must not overlap. `file_bytes` must equal the actual mapped/read length. Padding is not interpreted as a tensor. SHA-256 covers exactly the tensor's byte range. Validation rejects unknown versions/dtypes/layouts, duplicate or missing records and tensors, zero or overflowing shapes, invalid bounds/tolerances, dtype/layout inconsistencies, size mismatches, out-of-bounds ranges, overlap, misalignment, and hash mismatches. A validated package exposes tensor slices; unvalidated descriptors cannot be used to access payload bytes.

### Layout tags

- `row-major`: dense row-major physical elements.
- `dim-major`: GDN convolution state `[channels, history]`, matching vLLM's DS orientation.
- `head-value-key`: recurrent state `[state-slot, value-head, value-dim, key-dim]`.
- `hc-down-inject-v1`: rows are 320 low-rank mix rows, four injection rows, then 12 zero padding rows; columns are 10,240 HC values.
- `gdn-conv-v1`: `[Q,K,V] channels` by four convolution taps.
- `marlin-nvfp4-v1`: `i32` output of `gptq_marlin_repack` for one NVFP4 expert stack, group size 16.
- `marlin-nvfp4-scale-v1`: BF16 group scales after Marlin permutation and S0E5M3-compatible rescaling.
- `per-expert-scale-v1`: one BF16 processed global scale per expert.
- `w8a16-sm80-v1`: signed int8 row-major weights from `patches/vllm/w8a16/low_latency_gemm.py`, with round-to-nearest values clamped to `[-127,127]`.
- `w8a16-sm80-scale-v1`: one FP32 scale per output row, `max(abs(row))/127`, clamped below by `1e-8`.

A `marlin-nvfp4-v1` tensor must be `i32`; Marlin group scales and per-expert global scales must be `bf16`; W8A16 weights/scales must be `i8`/`f32`. These tags version semantics independently of tensor names. No tag may silently change meaning within `sm80-exec/v1`.

## First bounded execution shape

Implement **layer 0, one complete Gated DeltaNet decoder layer, TP1/PP1, decode batch 1..16, and 0..4 speculative tokens per request**. Thus each request presents `T = 1 + S` tokens, at most five. Prefill, PLE, QSA, embeddings, LM head, MTP, pipeline parallelism, and cross-GPU collectives are outside this package. Initial execution is eager; a later CUDA graph may capture only declared `(batch,S)` buckets.

This is the smallest useful boundary with both real state and the dominant MoE kernel. It exercises BF16 GEMMs, GDN convolution and recurrent updates, HC delayed combine/mix, top-10 routing over 512 experts, shared expert, and Marlin NVFP4 experts. Layer 0 avoids the layer-1 PLE table and every fourth layer's QSA caches. A GDN-only submodule would be smaller but would miss the measured Marlin bottleneck; a full-attention layer would add QSA selection and three cache families before basic state ownership is proven.

Layer 0 starts with no pending previous-block output or injection. Its output contract is the materialized HC streams plus pending MoE block output and injection for layer 1. Request state and speculative state indices travel together. On rollback, the executor selects the state slot for the accepted token count; unaccepted recurrent slots and trailing convolution history are not committed.

### Required prepared tensors

Names below are prefixed with `layers.0.`. Every BF16 tensor uses `row-major` unless another tag is given. The W8A16 copy is included for the one GDN projection meeting the current `N >= 8192`, `K >= 1024` policy; its BF16 source remains for cuBLAS/prefill reference.

| Suffix | Dtype and physical shape | Layout |
| --- | --- | --- |
| `attn_hyper_connection.hc_norm.weight` | BF16 `[10240]` | `row-major` |
| `attn_hyper_connection.input_mix_weight_down_block_inject.weight` | BF16 `[336,10240]` | `hc-down-inject-v1` |
| `attn_hyper_connection.input_mix_weight_up.weight` | BF16 `[10240,320]` | `row-major` |
| `mlp_hyper_connection.hc_norm.weight` | BF16 `[10240]` | `row-major` |
| `mlp_hyper_connection.input_mix_weight_down_block_inject.weight` | BF16 `[336,10240]` | `hc-down-inject-v1` |
| `mlp_hyper_connection.input_mix_weight_up.weight` | BF16 `[10240,320]` | `row-major` |
| `linear_attn.in_proj_qkvz.weight` | BF16 `[14336,2560]` | `row-major` |
| `linear_attn.in_proj_qkvz.sm80_w8a16_q` | i8 `[14336,2560]` | `w8a16-sm80-v1` |
| `linear_attn.in_proj_qkvz.sm80_w8a16_scale` | f32 `[14336]` | `w8a16-sm80-scale-v1` |
| `linear_attn.in_proj_ba.weight` | BF16 `[96,2560]` | `row-major` |
| `linear_attn.conv1d.weight` | BF16 `[10240,4]` | `gdn-conv-v1` |
| `linear_attn.dt_bias` | BF16 `[48]` | `row-major` |
| `linear_attn.A_log` | f32 `[48]` | `row-major` |
| `linear_attn.norm.weight` | BF16 `[128]` | `row-major` |
| `linear_attn.out_proj.weight` | BF16 `[2560,6144]` | `row-major` |
| `mlp.gate.weight` | BF16 `[512,2560]` | `row-major` |
| `mlp.shared_expert_gate.weight` | BF16 `[1,2560]` | `row-major` |
| `mlp.shared_expert.gate_up_proj.weight` | BF16 `[1280,2560]` | `row-major` |
| `mlp.shared_expert.down_proj.weight` | BF16 `[2560,640]` | `row-major` |
| `mlp.experts.w13_weight` | i32 `[512,160,2560]` | `marlin-nvfp4-v1` |
| `mlp.experts.w13_weight_scale` | BF16 `[512,160,1280]` | `marlin-nvfp4-scale-v1` |
| `mlp.experts.w13_weight_scale_2` | BF16 `[512]` | `per-expert-scale-v1` |
| `mlp.experts.w2_weight` | i32 `[512,40,5120]` | `marlin-nvfp4-v1` |
| `mlp.experts.w2_weight_scale` | BF16 `[512,40,2560]` | `marlin-nvfp4-scale-v1` |
| `mlp.experts.w2_weight_scale_2` | BF16 `[512]` | `per-expert-scale-v1` |

The Marlin shapes include no intermediate-size padding because 640 already satisfies the TP1 tile rule. W13 combines gate/up and uses one selected global scale per expert, matching the retained post-load implementation. The package stores the processed BF16 scales, not the checkpoint's original FP8 scale tensors. Python must export the actual post-`prepare_nvfp4_moe_layer_for_marlin` values and must not rerun repacking on the Rust side.

### Executor-owned state

The following `state` records are mandatory for `gdn_decode`. Shapes are per request at the package's maximum `S=4`; smaller shapes use prefixes or declared logical lengths without changing allocation. These buffers are allocated and owned by Rust/CUDA, never pointed into the immutable package.

| State name | Dtype and maximum shape per request | Meaning |
| --- | --- | --- |
| `gdn_conv` | BF16 `[10240,7]`, `dim-major` | Three committed convolution history columns plus four speculative columns. |
| `gdn_recurrent` | f32 `[5,48,128,128]`, `head-value-key` | Initial state plus one recurrent state slot for each possible accepted-token count. |
| `hc_streams` | BF16 `[5,4,2560]`, `row-major` | Token-major, four-stream HC input/output state. |
| `hc_pending_block` | BF16 `[5,2560]`, `row-major` | Delayed MoE block output returned to the next layer. |
| `hc_pending_injection` | BF16 `[5,4]`, `row-major` | Delayed injection logits paired with `hc_pending_block`. |
| `position` | i64 `[1]`, `row-major` | Committed logical position used by request/state identity. |

The executor also owns bounded metadata: request-to-state indices `[16] i32`, speculative state indices `[16,5] i32`, query starts `[17] i32`, accepted counts `[16] i32`, and token-to-request indices `[80] i32`. These are execution metadata rather than persistent model state, so they need no `state` record.

Later packages use the same state grammar. At maximum native context `L`, a QSA layer needs main K and V `[L,2,256] BF16` each, raw circular index keys `[R,1,128] BF16` where `R = 4 * ceil((4+S)/4)`, compressed keys `[ceil(L/4),1,128] BF16`, and packed top-k indices `[T,513] i32` for the 512-entry budget plus count column. PLE at one-based layer 2 needs short-convolution state `[10240,9+S] BF16` and n-gram context `[2] i32`. These are contractual state families, not allocations made by the layer-0 package.

## Numerical and rollback gates

Required tolerance records are `layer_output`, `gdn_recurrent`, `gdn_conv`, `hc_pending`, and `logits`. Values must be finite and nonnegative. For each element, with `r` the recovered-vLLM reference and `a` the native result, require `isfinite(a)` and `abs(a-r) <= atol + rtol*abs(r)`. NaN or infinity on either side fails.

| Comparison | atol | rtol | Additional gate |
| --- | ---: | ---: | --- |
| `layer_output` (`hc_streams`) | 0.02 | 0.02 | Same physical/logical shape and request order. |
| `gdn_recurrent` | 0.0001 | 0.0001 | Compare the selected accepted state for every acceptance count 0..S. |
| `gdn_conv` | 0.01 | 0.01 | Compare committed history; unaccepted trailing columns are excluded. |
| `hc_pending` | 0.02 | 0.02 | Applies to pending block and injection. |
| `logits` | 0.05 | 0.05 | Later reference-LM-head gate; top-1 must also match when the reference top-two gap exceeds 0.1. |

Router selected expert sets must match exactly for each token; router weights use the BF16 `layer_output` tolerance. After a speculative rollback, restored committed conv/recurrent/HC state, position, and state-index metadata must be byte-identical to a run that never emitted rejected tokens. Numerical tolerance does not apply to rollback identity. These are initial acceptance thresholds, not measurements; loosening one requires captured failing evidence and a package-format revision note.

## Source pins

The shape and layout contract follows the recovered `qwen4_exp` implementation, `qwen_gdn_linear_attn.py`, `mamba_utils.py`, `modelopt.py`, and `marlin_utils_fp4.py`, plus the [pinned NVFP4 checkpoint configuration](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4/blob/fc694b54fb0174e0913e6adf86691ef85a4ead47/config.json). Important dimensions are 16 key heads, 48 value heads, 128-wide key/value heads, four convolution taps, hidden size 2560, four HC streams with low rank 320, 512 experts with top 10, and intermediate/shared-expert width 640. Source recovery identity remains the customized composition in `docs/source-provenance.md`, not merely upstream vLLM `a5a30471`.
