# PP rank 1: layers 24-47, final HC mixer, lm_head

What the second pipeline stage computes in vLLM's `qwen4_exp` model, and how
the native executor reproduces it. Citations are to the capture overlay copy
(`patches/vllm/capture/models/qwen4_exp/nvidia/model.py`, identical to the
recovered serving source except capture hooks, see
[docs/source-provenance.md](source-provenance.md)) and to the recovered tree
under `.local/recovered/final-reconstruction/vllm/` (not in git).

Config (checkpoint `config.json`, `text_config`): 48 layers, layer types
`[linear, linear, linear, full] x 12`, `hidden_size=2560`, `hc_count=4`,
`hc_lowrank=320`, `rms_norm_eps=1e-6`, `vocab_size=248320`,
`ple_layer_ids=[2]` (zero-based layer 1 only), `tie_word_embeddings=false`,
model dtype BF16. PP2 splits layers 0-23 / 24-47 via `make_layers`
([model.py:448](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:448)).

## PP boundary payload: one materialized tensor

Rank 0 does **not** send the delayed HC tuple. After its last layer it
materializes the pending combine with that layer's MLP hyper-connection and
returns a single `hidden_states` tensor of shape `[T, hc_count*hidden] =
[T, 10240]` BF16:

- [model.py:602](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:602):
  "PP transports one tensor, not the delayed HC tuple. Materialize with the
  HC module that produced the pending injection" —
  `hidden_states = last_layer.mlp_hyper_connection.combine(hidden_states,
  block_output, injection)`, then
  `return IntermediateTensors({"hidden_states": hidden_states})`.
- The empty-tensor factory confirms the width: `make_empty_intermediate_tensors_factory(["hidden_states"], hidden_size * hc_count)`
  ([model.py:456](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:456)).

Rank 1 receives it at
[model.py:541](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:541)
(`hidden_states = intermediate_tensors["hidden_states"]`) and starts with
**no pending state**: `block_output = injection = None`
([model.py:546](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:546)).
The first rank-1 layer therefore takes the plain `mix` path, not
`combine_and_mix` ([model.py:340](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:340)).

Unit W/BB's capture name `rank_output` (see `NEXT.md` Unit BB) is this same
materialized `[T, 10240]` tensor after layer 23 — not streams plus pending
block/injection. A native rank-1 run must be fed the materialized tensor
with `entry_pending = None`; feeding rank 0's un-materialized tuple would
double-apply layer 23's combine.

## Layers 24-47

Identical code to 0-23: `Qwen4ExpDecoderLayer.forward`
([model.py:296](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:296)).
Layer types repeat with period 4, so QSA (full-attention) layers are
27, 31, 35, 39, 43, 47. No PLE: PLE attaches only when `layer_idx + 1` is in
`ple_layer_ids=[2]`
([model.py:215](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:215)),
so layer 25 is a plain GDN layer. Each layer returns
`(hidden_states, mlp_out, injection)` — the delayed-combine tuple — which
the model loop threads through
([model.py:569](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:569)).

## After layer 47: final HC mixer (there is no separate final norm)

The last rank owns `hyper_connection_mixer`, a `GatedResidual` built with
`use_combine=False`
([model.py:462](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:462)).
The model returns only its single-stream output:

```python
multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
    hidden_states, block_output, injection)
return sample_hidden_states
```

([model.py:611](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:611)).
`multi_hidden` `[T, 10240]` is copied into the MTP hidden buffer when MTP
spec-decode is on ([model.py:618](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:618));
the native head returns it too, for the future MTP unit.

`GatedResidual.combine_and_mix` (recovered
`models/qwen4_exp/nvidia/hyperconnection.py:153`) does, per token:

1. `hc_combine_norm`: materialize streams = streams +
   `2*sigmoid(injection/4)` per stream × pending block, fused with the
   grouped GemmaRMSNorm (`hc_norm.weight` `[10240]`, per-stream groups of
   2560, Gemma `1+weight` form) → `multi_hidden` (pre-norm) and `xn`
   (normed). This norm **is** the "final norm"; the checkpoint has no
   `model.norm.weight` — only
   `model.language_model.hyper_connection_mixer.hc_norm.weight`.
2. Low-rank gate: `lora = xn @ W_down^T` with
   `input_mix_weight_down.weight` `[320, 10240]` BF16 (no injection rows,
   no padding — `use_combine=False` branch, hyperconnection.py:109),
   `hc_silu` (silu of `lora/4`), `gate = lora @ W_up^T` with
   `input_mix_weight_up.weight` `[10240, 320]` BF16.
3. `hc_gate_mix`: `sample[h] = mean_s sigmoid(gate[s,h]) * xn[s,h]`
   (hyperconnection.py:186), giving `[T, 2560]` BF16.

All three mixer weights are BF16 (`params_dtype=torch.bfloat16`,
[model.py:466](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:466));
checkpoint names are under `model.language_model.hyper_connection_mixer.`
The checkpoint's `hyper_connection_mixer.block_inject_weight` is skipped at
load ([model.py:646](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:646)).

## lm_head and logits

`compute_logits` is `self.logits_processor(self.lm_head, hidden_states)`
([model.py:874](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:874)).
`lm_head` is an untied `ParallelLMHead(vocab_size, hidden_size)`, no bias
([model.py:712](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:712));
checkpoint tensor `lm_head.weight` is BF16 `[248320, 2560]` (1.27 GB) and
excluded from NVFP4 quantization (`ignore: ["lm_head", ...]` in
`config.json`). With TP=1 the logits processor is a plain projection:
scale 1.0, no soft-cap ([model.py:717](patches/vllm/capture/models/qwen4_exp/nvidia/model.py:717);
recovered `model_executor/layers/logits_processor.py:98` forward,
`:136` `_apply_head`, `:180` `_get_logits`). Vocab padding: 248320 is
already divisible by the default padding size, and TP=1 keeps the full row;
logits are `[T, 248320]`. Greedy next token = argmax over that row (vLLM
sampling happens after `compute_logits`; the native head returns logits
plus device argmax and does no other sampling).

**Served-config caveat:** the recommended serving config
(`experiments/vllm/rec-v2.json`) sets `SM80_W8A16=1`, which replaces the
lm_head projection with an int8 per-row-scaled copy at decode batch <= 16
(`patches/vllm/w8a16/low_latency_gemm.py:270,305,323-335`). The native BF16
head therefore matches the capture overlay (which runs without that
overlay swap on the head path), not necessarily the greedy tokens the
served rec-v2 config emits. An optional W8A16 lm_head (int8 copy computed
at export, like the existing W8A16 qkvz) is a follow-up if served-token
parity is ever gated on.

## Native design

- **Range**: the existing range executor runs `--layers 24-47` from a
  `hybrid_decode 24-47` package. Input is the PP payload above
  (`DecodeRequest.tokens_bf16` = materialized streams,
  `entry_pending=None`) instead of an embedding lookup — the executor never
  did embedding; rank 0's package/step produces the payload.
- **Final head** (`ExecutorOptions::final_head`, CLI `--final-head`): after
  the last layer, reusing the layer-0 kernel set — `hc_combine` (pending
  block/injection from layer 47's MLP mix), `hc_gemma_rms_norm` with the
  mixer norm, BF16 GEMM down `[10240->320]`, `hc_lowrank_silu`, BF16 GEMM
  up `[320->10240]`, `hc_gated_mix` → sample, BF16 GEMM lm_head
  `[2560->248320]` (cuBLASLt under `--gemm cublas`, the Triton `bf16_gemm`
  otherwise), then `lm_argmax` (new kernel in the layer-0 set) → one i32
  token id per token row. Outputs land in `StepOutput.head` (sample,
  logits, argmax per request). The native head computes all T token rows;
  vLLM's captured logits rows are sampled rows (`logits_indices`: one per
  request plus speculative rows), which map to the native rows at each
  request's cumulative token end (and its speculative positions). The capture client must not request prompt logprobs:
  those add sampled rows the replay mapping cannot place. The
  argmax kernel matches `torch.argmax`: first index on ties, and a NaN
  logit's index wins over any finite value. Both CPU references round to
  BF16 at every point vLLM stores a BF16 tensor in the final mixer: the
  combine output and normed `xn` (`out`/`y = residual.new_empty(...)`,
  recovered `ops/hc.py:370-371`), the `input_mix_weight_down` output and
  the `input_mix_weight_up` gate (BF16 `ReplicatedLinear`,
  `hyperconnection.py:109-122`), the `hc_silu` output
  (`ops/hc.py:112`), the `hc_gate_mix` sample (`ops/hc.py:171`), and the
  logits. They flag rows whose top-1/top-2 gap is within 1 BF16 ulp
  (`near_tie`), where a different correct implementation may pick the
  runner-up. Sequential combine+norm replaces vLLM's
  fused `hc_combine_norm`; the math is identical, rounding may differ by
  the usual BF16 intermediate (both store BF16 between ops in the native
  path — flagged for the GPU gate).
- **Range execution**: Unit BB (merged to main in `6bd6bb2`, merged into
  this branch in `38482eb`) removed the one-QSA-layer limit with
  per-QSA-layer caches, so the full 24-47 range (six QSA layers) loads
  and steps: the mock-driver test
  `rank1_range_24_47_with_final_head_runs_from_the_pp_payload` steps it
  from the PP payload through the head with an exact footprint match.
- **References**: `tools/reference_rank1.py` (NumPy) and
  `FinalHeadReference` in `runtime/src/reference/mod.rs` implement
  combine+mix+lm_head+argmax directly from checkpoint/package tensors.
  Layers 24-47 reuse the existing per-layer references
  (`run_decode_step_range` / `RangeReference` are layer-index generic).
- **Package**: `tools/export_package.py --layers 24-47 --head [--mtp]` (`--head` and the executor's `--final-head` both require the range to end at layer 47)
  appends `hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}.weight`
  and `lm_head.weight` as ordinary embedded tensors (detected by presence,
  like the QSA marker — no manifest format change). `--mtp` adds the 31
  `mtp.*` checkpoint tensors verbatim as an unexecuted section. By-reference
  device tensors exist only on Unit BB's branch, not on main, so this
  branch embeds (see sizes below); when BB merges, the head tensors should
  move to its checkpoint-range records like the layer tensors.
- **Capture**: the overlay gains `SM80_CAPTURE_FIRST_LAYER` (default 0)
  and `SM80_CAPTURE_FINAL`. With `SM80_CAPTURE_FIRST_LAYER=24
  SM80_CAPTURE_LAYERS=24 SM80_CAPTURE_FINAL=1` the record starts at layer
  24 in the PP-rank-1 worker (same container filesystem, same `ARM` file;
  rank-0's worker sees no layer 24 and stays idle). `SM80_CAPTURE_FINAL=1`
  defers the record write from the last layer's finish to
  `capture_logits`, so `capture_final`/`capture_logits` hooks in the
  overlay `model.py` can add `final_multi`, `final_sample`, `logits_topk`
  (ids+values per sampled row, k=32), the full last sampled row
  (`logits_last`) and `logits_argmax`. Without it the record is written at
  layer 47 and both hooks are no-ops. With it, the captured range must end
  at the last model layer or the overlay raises (the deferred write would
  never happen). Each rank writes its own directory: rank 1 records go to
  `$SM80_CAPTURE_DIR/rank24/` (rank 0 keeps the historical top-level
  names), so the two workers never collide on step file names. Use one
  `SM80_CAPTURE_DIR` per capture session still, since `ARM` and the step
  counters are per-process.

## Memory budget (rank 1, one SM80 64 GiB card)

Weights: measured embedded package `.local/packages/layers24-47-head.qep`
is 39,671,070,976 bytes (586 tensors, sha256
`40a3ebff49dce705bffa05e7491c84690d4434bd022c200b223b6be2c0db8708`), mixer ≈ 13 MB,
lm_head 1.27 GB BF16. Device scratch adds logits
`80 tokens × 248320 × 2 B ≈ 39.7 MB`, sample/argmax < 1 MB; the rest is
the existing per-range scratch and per-QSA-layer caches (six QSA layers ×
`max_context` positions — the dominant variable term, same accounting as
rank 0). Total stays well under the 44.9 GiB vLLM PP1 weight footprint
recorded in `STATUS.md`, before KV cache sizing.

## Verification on this branch (CPU only)

- Rust and NumPy final-head references agree on the real checkpoint
  weights for a fixed pseudo-random input, BF16-rounded like vLLM:
  identical argmax (34192), sample[0] -2.5625 and max logit 4.96875 in
  both; the row is flagged `near_tie` (top-2 within 1 BF16 ulp).
- The exported 24-47 package parses and validates in Rust
  (`ExecutionPackage::validate`, `FinalHeadReference::from_package`).
- Mock-driver executor test: the head appends exactly
  combine/norm/GEMM/silu/GEMM/gated-mix/GEMM/lm_argmax after the layer
  launches and fills `StepOutput.head`.
- Not yet run: anything on SM80 (device step, capture gate, CUDA graphs
  with the head), the rank-1 capture in a live PP2 worker, and a full
  `--mtp` export (unit-tested on a synthetic checkpoint; real MTP section
  is ≈5.4 GB of BF16 by shape accounting).
