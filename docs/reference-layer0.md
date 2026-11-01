# NumPy layer-0 decode reference

`tools/reference_layer0.py` implements the TP1/PP1 layer-0 boundary in `docs/execution-package.md`. It reads the original checkpoint safetensors directly, uses only the standard library and NumPy, and does not import the exporter or vLLM. The recovered source root below is abbreviated as `$VLLM`; all line references are to that read-only tree.

## Calling and state contract

`run_decode_step(layer, input_streams, states)` accepts 1–16 requests. Each input is `[T,4,H]`, with `T=1+S` and `S=0..4`; each request has independent convolution history, recurrent state, position, and optional pending HC block/injection. Outputs retain token order. Recurrent/convolution snapshot index `k` is the state after `k+1` tokens, so selecting snapshot `k` rolls back to `k` accepted speculative tokens. The input state is copied before recurrence and is not mutated. `positions`, pending outputs, router IDs, and router weights are also retained per token.

This mirrors the layer sequencing in `$VLLM/models/qwen4_exp/nvidia/model.py:276-331`: consume the previous pending combine, attention-HC mix, GDN, MLP-HC combine/mix, MoE, then return the materialized streams and new pending MoE block/injection.

## Shared primitives

All linear projections are `y = W @ x` with no bias. Activations are `sigmoid(x)=1/(1+exp(-x))`, `SiLU(x)=x*sigmoid(x)`, and `softplus(x)=log(1+exp(x))`; the implementation uses their stable `logaddexp` forms. Softmax is `p_i=exp(logit_i-max(logit))/sum_j(exp(logit_j-max(logit)))`, followed for selected router indices by `r_i=p_i/sum_selected(p)`. These are the operations used by the HC kernels (`$VLLM/models/qwen4_exp/nvidia/ops/hc.py:100-105,153-156`), GDN gating (`$VLLM/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py:128-141`), and router (`$VLLM/model_executor/layers/fused_moe/router/fused_topk_router.py:26-42`).

## Hyper-connections

For each token, `x_s` is stream `s`, `b` a pending block output, and `j_s` its injection logits. If no block is pending, combine is identity. Otherwise (`$VLLM/models/qwen4_exp/nvidia/ops/hc.py:218-232`):

```
a_s = 2 * sigmoid(j_s / HC)
x'_s = x_s + a_s * b
```

Per-stream Gemma RMSNorm uses a separate affine value per flattened stream element (`$VLLM/models/qwen4_exp/common/hyperconnection.py:73-87`, `$VLLM/models/qwen4_exp/nvidia/ops/hc.py:42-52`):

```
n_s = x'_s / sqrt(mean(x'_s^2) + eps) * (1 + w_s)
r = W_down @ flatten(n)                  # low-rank portion only
j_next = W_inject @ flatten(n)
u = SiLU(r / HC)
g = sigmoid(W_up @ u)
block_input = mean_s(g_s * n_s)
```

The divide by `HC` before SiLU and the mean over streams follow `$VLLM/models/qwen4_exp/nvidia/hyperconnection.py:128-151` and `$VLLM/models/qwen4_exp/nvidia/ops/hc.py:100-105,150-160`. Checkpoint down and injection matrices are loaded separately but compute the same two logical shards as the fused projection in `$VLLM/models/qwen4_exp/nvidia/model.py:141-155`.

## Gated DeltaNet

The checkpoint's separate projections are concatenated logically as `[q,k,v]` and `z`; this is the non-interleaved Qwen3.5 layout selected at `$VLLM/models/qwen4_exp/nvidia/model.py:209-215` and unpacked at `$VLLM/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:699-708`.

For raw projected QKV `p_t`, three committed history columns `p_{t-3..t-1}`, and four convolution taps (`$VLLM/model_executor/layers/mamba/ops/causal_conv1d.py:995-1085`):

```
c_t = SiLU(sum_{j=0..3} W_conv[:,j] * p_{t-3+j})
history_t = [p_{t-2}, p_{t-1}, p_t]
```

History stores pre-convolution QKV, not activated outputs. Split `c_t` into Q/K/V, reshape Q/K over 16 key heads and V over 48 value heads. Each value head uses key head `floor(h_v / 3)`. Following `$VLLM/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py:122-153`:

```
q = q / sqrt(sum(q^2) + 1e-6) / sqrt(D_k)
k = k / sqrt(sum(k^2) + 1e-6)
g = -exp(A_log) * softplus(a + dt_bias)
beta = sigmoid(b)
S <- exp(g) * S
delta = beta * (v - S @ k)
S <- S + outer(delta, k)
o = S @ q
```

`S` has layout `[value_head,value_dim,key_dim]`. GDN output applies per-value-head RMSNorm without a `1+weight` affine, then multiplies by `sigmoid(z)` because this checkpoint sets `output_gate_type=sigmoid`; see `$VLLM/model_executor/layers/layernorm.py:271-297` and `$VLLM/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:480-494,840-857`. The final output is `W_out @ flatten(norm(o) * sigmoid(z))`. Position is carried for state identity but is not used by GDN math.

## Router, experts, and shared expert

The router computes `logits = W_router @ x`, a full softmax over all 512 experts, selects the largest 10, and renormalizes the selected probabilities to sum to one. This is the default `renormalize=True` setup at `$VLLM/model_executor/models/qwen3_next.py:217-237` and the `RenormalizeNaive` semantics at `$VLLM/model_executor/layers/fused_moe/config.py:105-115,167-171`; selection is dispatched at `$VLLM/model_executor/layers/fused_moe/router/fused_topk_router.py:80-113,156-174`. NumPy uses stable descending order for deterministic ties; exact CUDA tie ordering is not asserted.

Each selected NVFP4 expert uses group size 16. Packed bytes contain the even-column E2M1 value in the low nibble and odd-column value in the high nibble (`$VLLM/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py:22-45`). For weight element `q`, FP8 E4M3 block scale `s`, and global scale `G`:

```
W_dequant = E2M1(q) * FP8_E4M3(s) * G
```

The shapes and group-16 scales are defined at `$VLLM/model_executor/layers/quantization/modelopt.py:857-948`. Gate and up rows are concatenated in that order. Both use the gate projection's `weight_scale_2`, matching the explicit selection at `$VLLM/model_executor/layers/quantization/modelopt.py:985-1016`; down projection uses its own global scale. This is W4A16, so checkpoint `input_scale` values are not applied (`$VLLM/model_executor/layers/quantization/modelopt.py:836-847`, `$VLLM/model_executor/layers/fused_moe/oracle/nvfp4.py:446-465`). Marlin's scale transformations preserve this same product by compensating its global scales (`$VLLM/model_executor/layers/quantization/utils/marlin_utils_fp4.py:60-124,420-459`).

For each selected expert (`$VLLM/model_executor/layers/fused_moe/experts/marlin_moe.py:131-219,390-401`):

```
[gate, up] = W13_dequant @ x
h = SiLU(gate) * up
expert_out = W2_dequant @ h
routed = sum_k(router_weight_k * expert_out_k)
```

SiLU-and-mul uses the first half as gate and second as up (`$VLLM/model_executor/layers/activation.py:115-144`). The independent BF16 shared expert computes the same MLP, then multiplies its down output by `sigmoid(W_shared_expert_gate @ x)` (`$VLLM/model_executor/models/qwen2_moe.py:73-120`). MoE output is `routed + shared`.

## Precision choices

The checkpoint's dense tensors and conv history are BF16 in serving, and vLLM returns BF16 at linear/HC/conv/GDN-output boundaries. GDN recurrent state is FP32; the recurrence, L2 normalization, HC normalization/gating, and RMSNorm arithmetic use FP32 (`$VLLM/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py:102-170`, `$VLLM/models/qwen4_exp/nvidia/ops/hc.py:42-52,150-160,218-232`). Marlin uses FP32 reduction (`$VLLM/model_executor/layers/fused_moe/experts/marlin_moe.py:131-155,195-218`).

This reference deliberately keeps inputs, dequantized weights, activations, outputs, conv history, and recurrent state in FP32 and does not insert BF16 rounding at serving boundaries. NumPy BLAS accumulation is therefore FP32, but reduction order is not claimed to match CUDA. These choices make the implementation an independent mathematical reference, not a bit-exact vLLM capture; later comparisons use the tolerances in `docs/execution-package.md`.

## Real-checkpoint CLI

```bash
python3 tools/reference_layer0.py \
  --checkpoint /home/charrison/Projects/SM80InferrenceEngine/.local/model-layer0 \
  --output .local/reference-layer0.npz --seed 0 --batch 1 --speculative 0
```

The NPZ contains the per-request seeded input streams, output streams, pending state, per-token conv/recurrent snapshots, positions, and router selections. The JSON report separates load, forward, and write time and gives SHA-256 over each output array's contiguous bytes. No weights are written.

The output NPZ contains per-request streams, pending state, per-token conv/recurrent snapshots, positions, and router selections. The CLI also writes a compressed input companion, by default `.local/reference-layer0.inputs.npz`, containing the exact generated streams; `--input-output` overrides its path. These two files are the input/expected pair consumed by `layer0-run` and `layer0_gpu`. The JSON report separates load, forward, and write time, names both files, and gives SHA-256 over each output array's contiguous bytes. No weights are written.
