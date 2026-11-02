# NumPy layer-0 decode reference

`tools/reference_layer0.py` implements the TP1/PP1 layer-0 boundary in `docs/execution-package.md`. It reads the original checkpoint safetensors directly, uses only the standard library and NumPy, and does not import the exporter or vLLM. The recovered source root below is abbreviated as `$VLLM`; all line references are to that read-only tree.

## Calling and state contract

`run_decode_step(layer, input_streams, states)` accepts 1–16 requests. Each input is `[T,4,H]`, with `T=1+S` and `S=0..4`; each request has independent convolution history, recurrent state, position, and optional pending HC block/injection. Outputs retain token order. Recurrent/convolution snapshot index `k` is the state after `k+1` tokens, so selecting snapshot `k` rolls back to `k` accepted speculative tokens. The input state is copied before recurrence and is not mutated. `positions`, pending outputs, router IDs, and router weights are also retained per token.

The layer-entry pending HC block/injection applies independently to every token in the input tensor. It does not advance from one token to the next: only convolution history, recurrent state, and position advance. Each token's new pending MoE output goes to the next decoder layer for that same token. This mirrors `$VLLM/models/qwen4_exp/nvidia/model.py:308-331`, which consumes one pending tensor across the whole token dimension, and `$VLLM/models/qwen4_exp/nvidia/model.py:537-543`, which passes the result to the next layer. NumPy and Rust were corrected on 2026-11-01 after the capture exposed their previous incorrect token-to-token pending carry.

The remaining layer sequence is: consume the previous pending combine, attention-HC mix, GDN, MLP-HC combine/mix, MoE, then return the materialized streams and new pending MoE block/injection.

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

The NPZ contains the per-request seeded input streams, output streams, pending state, per-token conv/recurrent snapshots, positions, router selections, and router logits. The JSON report separates load, forward, and write time and gives SHA-256 over each output array's contiguous bytes. No weights are written.

The output NPZ contains per-request streams, pending state, per-token conv/recurrent snapshots, positions, router selections, and router logits. The CLI also writes a compressed input companion, by default `.local/reference-layer0.inputs.npz`, containing the exact generated streams; `--input-output` overrides its path. These two files are the input/expected pair consumed by `layer0-run` and `layer0_gpu`. The JSON report separates load, forward, and write time, names both files, and gives SHA-256 over each output array's contiguous bytes. No weights are written.

## Native capture mode

```bash
cargo run --release --bin layer0-run -- \
  --package .local/packages/layer0.qep \
  --kernels build/kernels/layer0 \
  --capture .local/captures/layer0-20261101 \
  --step decode_000003
```

Capture mode uses the same layout interpretation as `tools/compare_layer0.py`. `spec_token_indices`/`non_spec_token_indices` gather flattened tokens using the group query starts (or the global `input_streams` order when absent). M-RoPE `[3,T]` positions must have identical rows. For speculative requests, slot 0 convolution columns `accepted_count-1..+3` and recurrent slot `accepted_count-1` form the initial state; output convolution is the rolling three-column window in slot 0 for each token and output recurrent snapshots are slots `0..T-1`. Non-speculative inputs use convolution columns `0..3`, the complete recurrent state, and the initial-state mask; only final non-speculative post-step states are compared. Empty entry pending arrays mean `None`; nonempty arrays broadcast each request's first-token pending block/injection over its tokens. Router weights are aligned by expert ID.

The native executor normalizes the selected initial convolution history into its committed columns `0..3`, runs all gathered tokens in one pass, and compares against captured outputs/post-step states. The same run also evaluates the Rust CPU reference when available. Per-output p50/p99/max and `excluded_tokens` are printed for native-vs-vLLM and reference-vs-vLLM. Every native element must be within 1.5 times the decode-only capture envelope max, and each output's p99 within 1.5 times the envelope p99 (`VLLM_ENVELOPE_2026_11_02`); prefill remains diagnostic. BF16-stored outputs also pass within `min(ulp(captured), ulp(native))`. Router sets may differ only when every differing expert is within one BF16 ulp of the tenth logit; native exception tokens exclude pending block and router weights, while the reference teacher-forces the captured set (revision 2026-11-02-TIES in `docs/execution-package.md`).

## Agreement with vLLM (capture 2026-11-01)

Command:

```bash
python3 tools/compare_layer0.py \
  --checkpoint .local/model-layer0 \
  --output .local/captures/compare.json \
  .local/captures/layer0-20261101
```

The capture contains one 27-token prefill and eight five-token MTP decode steps. The comparison interprets M-RoPE `[3,T]` positions as identical text rows; uses the first three committed convolution columns and the complete per-request recurrent state for non-speculative/prefill paths; reads speculative convolution history from slot 0 at column `accepted_count-1` and its post-token histories from rolling three-column windows in slot 0; reads speculative initial recurrent state from slot `accepted_count-1` and post-token recurrent snapshots from slots `0..T-1`; and aligns router weights by expert ID before comparing them. Five-token prefill chunks preserve the layer-entry pending HC values. No additional capture arrays are required.

The pending-HC sequencing correction described above was the only reference math correction. Its evidence is `$VLLM/models/qwen4_exp/nvidia/model.py:308-331` (one pending combine over the token tensor) and `$VLLM/models/qwen4_exp/nvidia/model.py:537-543` (pending output passed to the next layer). NumPy and Rust now implement the same rule.

**Verdict: FAIL against the unchanged `docs/execution-package.md` gates.** Fifty-one of 72 checks pass. All layer-output checks pass, and the independent FP32 reference closely tracks vLLM after the correction, but all nine recurrent-state checks, three convolution checks, one HC-block check, four router-selection checks, and their four associated router-weight checks fail. Router exact-set match is **59/67 = 88.06%**. Every one of the eight mismatched tokens has an exact tie between the tenth and eleventh captured BF16 router logits; 16 tokens have such a cutoff tie in total. Thus the capture does not show a non-tie router-selection disagreement.

Each numerical cell below is **max absolute error / max relative error**. Infinite relative errors come from a zero captured value with a nonzero reference difference; large finite relative errors usually come from near-zero values and do not by themselves determine gate failure. `NaN` router-weight maxima mean the selected sets differ, so weights for missing IDs are deliberately marked nonfinite and failed rather than compared by position.

| Step | Layer output | GDN conv | GDN recurrent | HC block | HC injection | Router weights | Router exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill_000000 | 0.0016 / 380 | 0.0774 / 15 | 0.0283 / 1.12e+03 | 0.0463 / inf | 0.271 / 0.0128 | NaN / NaN | 92.59% |
| decode_000000 | 0.000766 / 50 | 0.0763 / 159 | 0.0233 / 4.91e+04 | 0.00425 / inf | 0.13 / 0.00409 | 0.00315 / 0.0283 | 100.00% |
| decode_000001 | 0.00062 / 175 | 0.0804 / 31.1 | 0.0183 / 1.47e+03 | 0.00596 / inf | 0.126 / 0.0041 | NaN / NaN | 60.00% |
| decode_000002 | 0.000853 / 375 | 0.0763 / 375 | 0.0187 / 2.79e+04 | 0.00648 / inf | 0.169 / 0.00516 | 0.00289 / 0.0233 | 100.00% |
| decode_000003 | 0.000703 / 817 | 0.0763 / 87.8 | 0.0178 / 1.73e+20 | 0.0046 / inf | 0.144 / 0.00434 | 0.00173 / 0.0225 | 100.00% |
| decode_000004 | 0.000583 / 123 | 0.0763 / 31.1 | 0.019 / 2.59e+03 | 0.00734 / inf | 0.239 / 0.00693 | 0.00223 / 0.0205 | 100.00% |
| decode_000005 | 0.000725 / 598 | 0.0763 / 159 | 0.0237 / 9.65e+03 | 0.0118 / inf | 0.132 / 0.0045 | NaN / NaN | 80.00% |
| decode_000006 | 0.000713 / 699 | 0.0804 / 31.1 | 0.0206 / 2.83e+03 | 0.00556 / inf | 0.224 / 0.00632 | 0.00233 / 0.0182 | 100.00% |
| decode_000007 | 0.000595 / 234 | 0.0763 / 375 | 0.0248 / 5.28e+03 | 0.0272 / inf | 0.217 / 0.00625 | NaN / NaN | 40.00% |

For the failed BF16 numerical gates, absolute-error percentiles are:

| Step | Output | p50 | p90 | p95 | p99 | Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| prefill_000000 | gdn_conv | 0.00179 | 0.00622 | 0.00914 | 0.0182 | 0.0774 |
| prefill_000000 | gdn_recurrent | 1.94e-06 | 2.68e-05 | 5.22e-05 | 0.000193 | 0.0283 |
| decode_000000 | gdn_recurrent | 8.14e-07 | 9.57e-06 | 1.9e-05 | 8.09e-05 | 0.0233 |
| decode_000001 | gdn_conv | 0.000852 | 0.00411 | 0.00631 | 0.014 | 0.0804 |
| decode_000001 | gdn_recurrent | 6.88e-07 | 7.84e-06 | 1.58e-05 | 7.02e-05 | 0.0183 |
| decode_000002 | gdn_recurrent | 6.65e-07 | 7.65e-06 | 1.53e-05 | 6.78e-05 | 0.0187 |
| decode_000003 | gdn_recurrent | 6.98e-07 | 7.97e-06 | 1.59e-05 | 6.92e-05 | 0.0178 |
| decode_000004 | gdn_recurrent | 6.83e-07 | 8.12e-06 | 1.63e-05 | 7e-05 | 0.019 |
| decode_000005 | gdn_recurrent | 6.71e-07 | 7.84e-06 | 1.57e-05 | 6.73e-05 | 0.0237 |
| decode_000006 | gdn_conv | 0.000875 | 0.0041 | 0.00628 | 0.0139 | 0.0804 |
| decode_000006 | gdn_recurrent | 6.7e-07 | 7.95e-06 | 1.6e-05 | 6.98e-05 | 0.0206 |
| decode_000007 | hc_pending_block | 0.000455 | 0.00317 | 0.00428 | 0.00712 | 0.0272 |
| decode_000007 | gdn_recurrent | 7.05e-07 | 8.15e-06 | 1.63e-05 | 7.09e-05 | 0.0248 |

**Re-run under revision 2026-11-01-BF16: still FAIL, 13 of 72 checks** (down from 21). All four router-selection checks and their router-weight checks now pass. The eight mismatched tokens are all exact ties (`router_tie_exceptions` 8, `router_near_tie_exceptions` 0, `router_mismatches` 0), and weights are compared only for experts both sides selected. The BF16 ulp allowance admitted 0 elements, because the fixed rtol (0.01–0.02) already exceeds one BF16 ulp (2^-7 relative). The remaining failures are all nine `gdn_recurrent` checks (float32, no allowance), three `gdn_conv` checks and one `hc_pending_block` check. The worst failing conv/HC elements are 7–28 BF16 ulps away (for example error 0.0141 at captured value 0.393, ulp 0.00195; error 0.0272 at 0.190, ulp 0.00098). That is accumulated BF16-versus-FP32 divergence, not a single storage rounding step, so the allowance correctly leaves them failing.

**Re-run under revision 2026-11-01-ENV: 12 of 72 checks fail** (`.local/captures/compare-p.json`). The eight exact-tie tokens (prefill 2, decode_000001 2, decode_000005 1, decode_000007 3) are excluded from `hc_pending_block` and `router_weights` (`excluded_tokens` in each check). decode_000007's pending block, whose 0.0272 max came from a tie token, now passes at 0.0042. The remaining failures are the nine `gdn_recurrent` checks and three `gdn_conv` checks. The report's `vllm_envelope` is the capture-wide envelope under this rule. It changed only these rows:

| Output | p99 before → after | Max before → after |
| --- | ---: | ---: |
| pending block | 0.007121767690405254 → 0.001161567158997059 | 0.04630017280578613 → 0.0073767900466918945 |
| router weights | 0.0026791304349899282 (unchanged) | 0.005165308713912964 → 0.0031527280807495117 |

The JSON report records the same percentiles for every numerical check. Revision 2026-11-01-HC1 in `docs/execution-package.md` derives the native `vllm-envelope` from these measurements and permits router-set differences only at an exact reference top-10 cutoff tie. The original elementwise profile remains available for FP32 reference-vs-reference comparisons.

The corrected Rust CPU reference still agrees with NumPy on real checkpoint weights. `layer0-compare --package .local/packages/layer0.qep --npz .local/reference-layer0-unit-k.npz` passes for one five-token request, with maximum absolute errors of 7.15e-7 (streams), 4.77e-6 (convolution), 1.79e-7 (recurrent), 1.86e-7 (HC block), and 7.15e-6 (HC injection); router IDs and positions match exactly.

## Layer range with PLE (2026-11-01)

`tools/reference_layer0.py --layers 0-2` and the Rust `RangeReference` (`runtime/src/reference/mod.rs`) run contiguous GDN layers token-parallel: each layer takes the previous layer's per-token streams and pending block/injection (`model.py:535-543`). Layer 1 adds PLE, following the recovered sources under `vllm/models/qwen4_exp/nvidia/`:

- placement: `model.py:313-331` (materialize pending HC with the plain combine, add PLE, then `mix`, not `combine_and_mix`);
- n-gram ids: NumPy ports the CPU path `ngram_embedding.py:897-945`, Rust (`runtime/src/ple.rs`) the CUDA path `ops/ple.py:24-113`; 200 random EOS-boundary cases agree, plus a shared golden case;
- context: the two tokens before the step, EOS before the sequence start (`model_state.py:95-121`);
- lookup and dequantization: equal row shards (`ngram_embedding.py:1003-1035`), `fp8 * scale` (`:406-417`);
- forward: `ple_layer.py:394-429`; gate `ops/ple.py:185-240` (grouped RMSNorm with `1 + weight`, `g = sigmoid(sign(d) sqrt(max(|d|,1e-6)))`, value broadcast over the four streams); dilated short convolution `:319-486` (taps `x[t-9], x[t-6], x[t-3], x[t]`, output `hidden + gated + silu(conv)`).

The references stay float32, without vLLM's intermediate BF16 rounding. Self-consistency tests (NumPy and Rust) check a 5-token step against five 1-token steps with commit in between, and every accepted-count rollback against a prefix-only run, including PLE history and n-gram context.

Agreement on real weights (`.local/packages/layers0-2.qep`):

- Rust vs NumPy (`layer0-compare --ple-dir`, batch 2, 3 tokens): every output passes the fixed profile; max abs error 8.3e-7 on streams and 8.6e-6 on PLE history; router ids and positions are exact.
- NumPy vs vLLM, capture `layers0-3-20261101` (all 9 steps, `.local/captures/compare-range.json`). N-gram ids are exact on every token. There are no real router mismatches (59 exact-tie and 4 near-tie exceptions across all layers). Isolated maxima (each layer fed vLLM's own inputs): layer 1 streams 0.0117 (p99 2.7e-4), PLE output streams 0.0104, PLE key 0.0050, value 0.0017, embeddings 9.2e-5 (BF16 rounding of the product), PLE history 0.149. Layer 2 streams 0.0030. The PLE convolution input reaches at most 1.4 BF16 ulp of vLLM (0.088 at magnitude 12), the expected result of vLLM's BF16 rounding along the gate chain. As for layer 0, the fixed-tolerance profile fails on GDN state (and here on PLE history); the envelope is the gate. Chained maxima are in the layer 1-2 envelope table in `docs/execution-package.md`.
- Rust capture-mode parsing on the same capture (CPU): host n-gram ids and BF16 embeddings match vLLM exactly on all 8 decode steps (`real_capture_ple_lookup_matches_vllm`). The Rust reference driven through capture mode (`real_capture_reference_through_the_mock_driver`, decode_000003) stays inside the chained envelopes.
