# Opt-in FP8 dense weights

`SM80_FP8_DENSE` enables load-time, per-tensor FP8 weight quantization for selected BF16 Linear layers in the retained ModelOpt mixed-NVFP4 checkpoint. Unset, empty, or unknown-only values select nothing: the LM head and shared-expert gate keep `quant_config=None`, the homogeneous-FP4 QSA guard is unchanged, and ModelOpt follows its original dispatch. No group is skipped.

The variants are `experiments/vllm/fp8-{attn,gdn,shared,lm_head,mtp,all}.json`. They overlay only:

- `model_executor/layers/quantization/modelopt.py`
- `model_executor/models/qwen3_next.py` for `shared`, `mtp`, and `all`
- `models/qwen4_exp/nvidia/model.py` for `attn`, `lm_head`, `mtp`, and `all`
- `models/qwen4_exp/nvidia/qsa.py` for `attn`, `mtp`, and `all`

## Selected modules and byte estimates

Names below are runtime names. Target decoder prefixes are `model.language_model.model.layers.N`; QSA layers are N = 3, 7, …, 47 and GDN layers are the other 36 of 0–47. `attn` and `shared` also select their counterparts in the MTP layer. The estimates are full logical BF16 weight bytes per target or draft forward. FP8 is approximately half, excluding small scales and workspace. PP ranks hold only their local layers and TP divides sharded weights.

| Group | Exact projections | Target BF16 GiB | Draft BF16 GiB |
|---|---|---:|---:|
| `attn` | 12 target + 1 draft × `self_attn.qkv_proj`, `self_attn.o_proj`, `self_attn.indexer.index_qk_proj` | 1.150 | 0.096 |
| `gdn` | 36 × `linear_attn.in_proj_qkvz`, `linear_attn.in_proj_ba`, `linear_attn.out_proj` | 3.884 | 0 |
| `shared` | 48 target + 1 draft × `mlp.shared_expert.gate_up_proj`, `mlp.shared_expert.down_proj`, `mlp.shared_expert_gate` | 0.440 | 0.009 |
| `lm_head` | `model.language_model.lm_head` (`ParallelLMHead`, 248320 × 2560) | 1.184 | 0 |
| `mtp` | `mtp.fc_embedding`, `mtp.fc_hidden`, and all Linear layers in `mtp.layers.48`: the same QSA and shared-expert names above | 0 | 0.129 |

The attention QKV shape is 13312 × 2560, output projection 2560 × 6144, and indexer projection 640 × 2560. GDN QKVZ is 16384 × 2560, BA is 96 × 2560, and output is 2560 × 6144. Shared gate/up is 1280 × 2560, down is 2560 × 640, and the shared gate is 1 × 2560. Checkpoint `in_proj_qkv`/`in_proj_z`, `in_proj_b`/`in_proj_a`, and shared `gate_proj`/`up_proj` map into the fused runtime projections listed above.

With four draft steps, all groups cover about 7.175 GiB of BF16 weights per target-plus-drafts sequence, reducing those weight bytes to about 3.587 GiB. This is a bandwidth estimate, not a measured speedup.

## Kernel path

The patch returns vLLM's existing `Fp8PerTensorOnlineLinearMethod`. It loads BF16 through the online/meta-device path, computes a per-tensor scale (with TP reduction where required), quantizes once, transposes, and prepares the kernel after loading. On capability 8.0, native FP8 scaled-MM candidates are unavailable, so `init_fp8_linear_kernel` selects `MarlinFP8ScaledMMLinearKernel`; Marlin discards activation scales and runs BF16 activations against FP8 weights (W8A16). `get_marlin_input_dtype(prefix)` is preserved. One log at first use per rank lists every selected runtime prefix and its local pre-quantization BF16 byte total.

NVFP4 routed experts, `mlp.gate` routers, norms, embeddings, `conv1d`, `A_log`, `dt_bias`, and hyper-connection weights are never selected.

## Risks and validation limits

- Fused QKV/gate, QKVZ, BA, and shared gate/up weights receive one tensor-wide scale. This is supported by the existing loader/kernel lifecycle but may hurt accuracy, especially for small gating projections; the routing router itself stays BF16.
- A shared expert fused into `RoutedExperts` cannot be split from NVFP4 by this plumbing. The retained model is expected to use the standalone shared expert; verify the per-rank selection log before benchmarking.
- Quantization and Marlin repacking finish before CUDA graph capture, so no new capture-time operation is introduced. Actual FULL_AND_PIECEWISE capture, speculative rollback, numerical quality, memory headroom, and performance still require GPU validation.
- PP2 loads only local layers. TP uses vLLM's existing amax reduction and shard repacking, but non-PP2/TP configurations are unverified.
- `VLLM_MTP_DRAFT_HEAD_PATH` is untouched. The W4A16 draft `lm_head` uses its own AutoGPTQ config and is outside `mtp.*`; `lm_head` selects only the target head. Without the W4A16 override, vLLM may share the quantized target head with the draft.
- A `head_dtype` different from the model dtype does not support this quantized target head. The retained BF16 configuration has no such mismatch.
