# Prepared execution package v2

Status: deterministic Python exporter, Rust validator, and a std-only Rust/CUDA layer-0 executor verified against the mock driver; real-SM80 numerical execution remains unverified. The package boundary follows Flare's separation of Python preparation from Rust execution; it does not reuse Flare's SM120 kernels or package format. Version 2 replaces v1's Marlin-repacked expert tensors with the original ModelOpt NVFP4 layout and adds mandatory per-tensor provenance. This is a format revision rather than new v1 tags because the expert tensor shapes, dtypes, and scale semantics are incompatible with v1.

Revision 2026-11-01-HC1: the executor is token-parallel within a step, HC pending block/injection are same-token cross-layer outputs rather than persistent request state, and native numerical acceptance uses the measured `vllm-envelope` below. The `sm80-exec/v2` manifest grammar and package version are unchanged. Existing `hc_pending_*` state records remain accepted for package compatibility but are not required or allocated as persistent executor state.

Revision 2026-11-01-BF16: comparisons against vLLM now allow one BF16 rounding step on outputs that vLLM stores in BF16, and allow router-set differences at BF16 near-ties. Evidence: native capture runs on main @ 386a25b (`SM80_QKVZ_BF16=1`, decode steps 0, 3, 7) passed streams (max 0.00049) and recurrent state (max 0.009–0.013, below the reference's 0.018–0.025). They failed only by one BF16 step: conv history max 0.125 against a limit of 0.114 (p50 0, p99 0.00195), at magnitudes 16–32 where one BF16 ulp is 0.125, and pending block max 0.0078 against 0.0064 on one step, at magnitudes 1–2 where one ulp is 0.0078. Router weights were 0.0035 against 0.0030 on one step, and step 3 had one non-exact-tie expert-set mismatch. The f32 reference cannot bound a one-ulp disagreement between two BF16 results. The capture's float32 arrays show which outputs are BF16: streams, pending block/injection, conv history and router logits have all-zero low mantissa halves, while router weights and recurrent state do not. Router weights therefore keep the envelope alone. The same revision fixes a capture-mode bug where the reference router-weight statistic compared captured weights against themselves instead of the reference's weights. That statistic is the denominator of the native router-weight limit, so the 0.0030 limit above was not meaningful. Weights are now compared only for experts both sides selected. That makes the four tie-token router-weight checks finite, so the capture max rose from 0.0031527 to 0.0051653 (prefill_000000, where differing tie sets renormalize the shared weights differently). The table below uses the new value.

Revision 2026-11-01-ENV: one gate definition for capture mode, E1 and `compare_layer0.py`. (1) **Router-exception tokens.** When a token's expert set differs from the expected one at an allowed tie or near-tie, that side's MoE-derived outputs for the token are excluded from the element gates and counted as `excluded_tokens`; they must still be finite. In layer 0 only the pending block (the MoE output) and router weights (shared-expert weights renormalize over a different set) depend on the expert set: streams and pending injection are computed before the MoE, and later tokens of the request carry only conv/recurrent state and the entry pending values (`tools/reference_layer0.py` `token`/`run_decode_step`, `runtime/src/reference/mod.rs:529-546`). A real router mismatch keeps the token in every gate and still fails the router gate. (2) **Capture-wide envelope.** Capture mode now gates each native output against 1.5 times the capture-wide envelope below (per-element max, plus p99), with the BF16-ulp allowance unchanged, instead of 1.5 times the same-step reference max. Evidence (main @ 1fa08e3, `SM80_QKVZ_BF16=1`, all eight decode steps, per-token dump): steps 2, 4, 5 and 6 passed. Every remaining failure was a tie artifact or limit noise. decode_000001's pending-block max 0.0234 (7 elements) was all on token 3, a near-tie where native picked a different expert set; its other tokens were at most 0.0078, and decode_000003 token 3 is also a near-tie. decode_000000 and decode_000007 failed pending block at 0.0078 on same-set tokens against a per-step limit of 0.00638 (1.5 × the same-step reference max 0.00425). Router weights at steps 1, 3 and 7 failed on same-set tokens at 0.0025–0.0031 against per-step limits of 0.0024–0.0028. With n=50 values per step, the reference maxes swing 0.0016–0.0031 between steps and the native maxes 0.0018–0.0035: the same distribution, judged by a noisy limit. Per-step limits are therefore dropped. The previous envelope constants also counted tie tokens, where the reference and vLLM used different experts (8 exact ties), which inflated pending block to 0.0463 and router weights to 0.00517. `compare_layer0.py` now reports the envelope (`vllm_envelope`) under rule (1), and the constants below come from that report (`.local/captures/compare-p.json`). Only the pending-block and router-weight rows changed.

Revision 2026-11-01-P99N: the p99 limit applies only to outputs with at least 1,000 compared values (`P99_MIN_SAMPLES`). Below that the p99 is the max or next to it, so the p99 limit acted as a second, tighter max limit. Evidence: the layers 0-3 capture, decode_000000, layer 3 router weights (n=40): p99 0.00806 over the p99 limit 0.00677 while max 0.00839 was inside the max limit 0.01194; the other 7 steps passed. The max limit and the ulp/tie rules are unchanged.

Revision 2026-11-02-TIES: references now round router logits to BF16 before top-k, break equal scores toward the lower expert index, and teacher-force vLLM's captured expert set on an allowed tie/near-tie. This prevents a reference-only set difference from feeding later layers and recurrent/convolution state. The tie exception is narrower: set sizes must match and every differing expert's expected logit must be within one BF16 ulp of the tenth logit. Native router-exception exclusions remain; the teacher-forced reference normally has none. E1 router weights are aligned by expert ID, E1 envelopes use the same ULP-aware `over_limit` path as capture mode, missing layer-N arrays and out-of-range PLE windows are errors, and the BF16 allowance is `min(ulp(captured), ulp(native))` on both sides of a power of two. vLLM's path is `qwen3_next.py:217-227` -> `fused_topk_router.py:80-113` -> CUDA `topkGating`; its lower-index tie rule is explicit in `.local/recovered/trackb-reconstruction/csrc/libtorch_stable/moe/topk_softmax_kernels.cu:515-537`.

The nine-step layers 0-3 rerun (isolated and chained) is `.local/captures/compare-range0-3-ties-decode-20261102.json`. Natural BF16 routing matched 438/469 router checks (93.3902%); teacher forcing changed 31 allowed tie/near-tie sets, for final agreement 469/469 with zero mismatches and zero reference exclusions. The report's fixed-tolerance status remains `FAIL` (105 checks, versus 116 in the old report); this is the pre-existing fixed-profile diagnostic, not the native envelope verdict. Native capture mode gates decode steps only (it rejects `prefill_*` steps), so `vllm_envelope*` aggregates only `decode_000000..7`. E1 is not decode-like: it feeds N(0,1) synthetic streams into a fresh request, the same first-token regime as the prefill outlier, so E1 verdicts against these constants are unverified until rerun on SM80; prefill remains in the step checks and summary as diagnostics. Constants below are capture p99/max. The superseded prefill-inclusive column preserves the review baseline; native limits are 1.5x the decode-native values.

| Layer | Output | Pre-TIES p99 / max | Prefill-inclusive p99 / max | Decode-native p99 / max |
| --- | --- | --- | --- | --- |
| 0 | streams | 0.000224898 / 0.00160256 | unchanged | 0.000120388 / 0.000852950 |
| 0 | pending block | 0.00116157 / 0.00737679 | 0.00122095 / 0.0342848 | 0.00122095 / 0.00760061 |
| 0 | pending injection | 0.261453 / 0.271309 | unchanged | 0.231825 / 0.239147 |
| 0 | GDN convolution | 0.0181695 / 0.0804291 | unchanged | 0.0141897 / 0.0804291 |
| 0 | GDN recurrent | 0.000192758 / 0.0283108 | unchanged | 0.0000808835 / 0.0247653 |
| 0 | router weights | 0.00267913 / 0.00315273 | 0.00356301 / 0.00392836 | 0.00345837 / 0.00345996 |
| 1 | streams | 0.000901523 / 0.0136279 | 0.000460410 / 0.0116173 | 0.000232228 / 0.00278624 |
| 1 | pending block | 0.000795088 / 0.00162451 | 0.000511353 / 0.00163131 | 0.000499735 / 0.00163131 |
| 1 | pending injection | 0.259914 / 0.268198 | 0.153237 / 0.171429 | 0.134837 / 0.145538 |
| 1 | GDN convolution | 0.0458865 / 0.144807 | 0.0117221 / 0.0653477 | 0.0113325 / 0.0653477 |
| 1 | GDN recurrent | 0.000112124 / 0.00368470 | 0.0000834627 / 0.00152842 | 0.0000372423 / 0.00152842 |
| 1 | router weights | 0.00349666 / 0.00437626 | 0.00315489 / 0.00336772 | unchanged from prefill-inclusive |
| 1 | PLE short-conv history | 0.00748529 / 0.183221 | 0.00751477 / 0.182371 | 0.00432394 / 0.182371 |
| 2 | streams | 0.00112860 / 0.0120333 | 0.000515782 / 0.00962770 | 0.000241906 / 0.00281148 |
| 2 | pending block | 0.00322541 / 0.0205393 | 0.00204493 / 0.0276244 | 0.000943493 / 0.00335342 |
| 2 | pending injection | 0.221657 / 0.332881 | 0.208741 / 0.217010 | unchanged from prefill-inclusive |
| 2 | GDN convolution | 0.0765232 / 0.233942 | 0.0158670 / 0.0554676 | unchanged from prefill-inclusive |
| 2 | GDN recurrent | 0.000197492 / 0.00654799 | 0.0000745465 / 0.00175869 | 0.0000579026 / 0.00150850 |
| 2 | router weights | 0.00931412 / 0.0120589 | 0.00376484 / 0.00475335 | unchanged from prefill-inclusive |
| 3 | streams | 0.001934855 / 0.04447865 | 0.000975185 / 0.0537510 | 0.000319882 / 0.00280134 |
| 3 | pending block | 0.001232446 / 0.004352674 | 0.000486588 / 0.00119589 | unchanged from prefill-inclusive |
| 3 | pending injection | 0.2484645 / 0.2755184 | 0.115696 / 0.150438 | 0.112309 / 0.117771 |
| 3 | router weights | 0.004511257 / 0.007956862 | 0.00459127 / 0.00479105 | unchanged from prefill-inclusive |
| 3 | gated attention | 0.004113573 / 0.04521045 | 0.00177707 / 0.0104031 | 0.00158597 / 0.00859743 |
| 3 | K rows written | 0.09367798 / 0.1875 | 0.0234375 / 0.046875 | unchanged from prefill-inclusive |
| 3 | V rows written | 0.03515625 / 0.1003418 | 0.00878906 / 0.02734375 | 0.00878906 / 0.015625 |

The large prefill-inclusive layer-0 pending-block max came from one token: `prefill_000000`, non-spec request 0, token 0, element 268 (reference 3.37197, vLLM 3.40625). Experts 142/368 are a genuine tie at -4.875. Its MoE input has max |x| = 7.44, versus at most 2.75 for every other layer-0 token; even vLLM's own weights leave a 0.0357 residual, so this is rounding amplified by input magnitude rather than tie-driven downstream drift. That token accounts for the 0.0342848 spike. The same prefill's upstream drift accounts for layer-2 pending-block max 0.0276244 and layer-3 streams max 0.0537510; prefill also supplied layer-0 router-weight max 0.00392836 and layer-1 PLE p99 0.00751477. Native execution gates decode steps, so these prefill outliers remain visible as diagnostics but do not loosen every decode token's limits.

The remaining increases over pre-TIES are decode BF16 effects. Layer-0 pending-block p99/max rose slightly to 0.00122095 / 0.00760061, layer-1 pending-block max to 0.00163131 (decode_000004), layer-3 router-weight p99 to 0.00459127, and layer-0 router weights to 0.00345837 / 0.00345996. BF16 rounding moves float32 logits straddling a BF16 boundary a full step apart, matching vLLM, and changes the selected-weight renormalization. For example, decode_000000 layer-0 router-weight max changed from 0.00315273 to 0.00333369. All other final constants are unchanged or lower than pre-TIES.

Revision 2026-11-02-ISOLATED: native capture mode runs each step twice. The acceptance gate is the isolated run (`Layer0Executor::step_isolated_timed`, capture-only and always eager): every layer after the first takes vLLM's captured inputs for that layer (`layerNN_input_streams`, per-token `layerNN_input_pending_*`, the already-captured `*_before` states and positions) instead of the previous native layer's outputs, so each layer's error is its own. It gates against the isolated envelopes below (`VLLM_ENVELOPE_ISOLATED_2026_11_02`, from `vllm_envelope_layers.*.isolated` in the same decode-only report; layer 0 has no predecessor and keeps its table in both modes). The chained run (the previous behavior) then re-initializes from the same captured states and stays as a drift report gated against the chained table above, except that a request's layers downstream of its first native router tie/near-tie exception are skipped (`chained: skipped (upstream tie at layer N token t)`): native BF16 logits can land one ulp differently from vLLM's at the cutoff once native inputs drift, the different expert set then drives every downstream output, and the teacher-forced reference never diverges that way. Evidence (SM80, native at the TIES head, `--gemm cublas`, `SM80_QKVZ_BF16=1`): layer 0 passed every decode step while layers 1-3 failed 7/8 steps only downstream of such exceptions (1-2 per layer); the one exception-free step passed chained. `capture-range PASS/FAIL` is the isolated gate plus the chained gate where it applies. The teacher-forced reference statistics accompany only the chained run. `tools/compare_layer0.py` mirrors the split: `summary` counts fixed-tolerance checks per mode (`isolated_*`/`chained_*`) alongside the unchanged overall `status`. Isolated native limits are 1.5x these capture p99/max values:

| Layer | Output | Isolated p99 / max |
| --- | --- | --- |
| 1 | streams | 0.000120158 / 0.00246066 |
| 1 | pending block | 0.000515991 / 0.00126982 |
| 1 | pending injection | 0.151175 / 0.158533 |
| 1 | GDN convolution | 0.00636244 / 0.0556736 |
| 1 | GDN recurrent | 0.0000254389 / 0.00100628 |
| 1 | router weights | 0.00343445 / 0.00371197 |
| 1 | PLE short-conv history | 0.00377601 / 0.149032 |
| 2 | streams | 0.000104622 / 0.000446908 |
| 2 | pending block | 0.000676444 / 0.00294149 |
| 2 | pending injection | 0.121557 / 0.131523 |
| 2 | GDN convolution | 0.00630903 / 0.0358438 |
| 2 | GDN recurrent | 0.0000339158 / 0.00145945 |
| 2 | router weights | 0.00301147 / 0.00345293 |
| 3 | streams | 0.000124701 / 0.000813320 |
| 3 | pending block | 0.000348727 / 0.000929356 |
| 3 | pending injection | 0.0895732 / 0.0963058 |
| 3 | router weights | 0.00384919 / 0.00438334 |
| 3 | gated attention | 0.00109317 / 0.00492293 |
| 3 | K rows written | 0.015625 / 0.03125 |
| 3 | V rows written | 0.00390625 / 0.015625 |

Revision 2026-11-01-RANGE: one package may hold a contiguous range of GDN layers, and the PLE n-gram table stays outside it. Both grammar additions are new record forms, so older readers reject such packages instead of misreading them; single-layer packages are unchanged.

- `shape gdn_decode <first>-<last> <min-batch> <max-batch> <max-speculative-tokens>` (a single `<layer>` still means `<layer>-<layer>`). Every layer must be a `linear_attention` layer; tensors are named `layers.<L>.*` with the per-layer table below.
- `host_tensor <name> <dtype> <shape> <layout> <file> <offset> <byte-length> <sha256>`: a tensor that lives in `<file>` (a plain file name, resolved in a directory the caller supplies) at an absolute byte offset. It needs a `provenance` record like any tensor, does not count toward `tensor_count`, and is never in the package bytes. The exporter writes one per checkpoint shard of the FP8 table (128 x `[2500012,160]`, 51.2 GB) pointing straight into `model-plefp8-0000N.safetensors`, with transform `host-copy`: zero copies, and the `checkpoint` records cover those files. The executor maps each file read-only (`mmap`, `runtime/src/host_tensors.rs`) and checks every host tensor's SHA-256 before use, in parallel across tensors (51 GB in 17-30 s on the desktop with warm page cache). Validation is not optional.
- PLE layer tensors (`layers.1.ple.`, from `ple_layer.py:96-134`): `kv_proj.weight` BF16 `[12800,2560]` (key then value, `model.py:159-160`), `norm_key/norm_query/norm_conv.weight` BF16 `[10240]`, `conv1d.weight` BF16 `[10240,4]`, `ple_embedding.{layer_multipliers [3], ngram_heads_vocab_sizes [16], ngram_heads_offsets [16], eos_token_id [1]}` i64 (EOS has transform `config-value`, source `config.json:text_config.eos_token_id`), `ple_embedding.ngram_embedding.weight_scale` BF16 `[1]`.
- PLE states: `ple_conv` BF16 `[10240,9]` `dim-major` and `ngram_context` i64 `[2]`. The executor commits eagerly from per-token snapshots, so it needs only the 9 committed columns, not vLLM's `9+S` window.

PLE placement: vLLM applies PLE at zero-based layer 1 (`(layer_idx + 1) in ple_layer_ids`, `model.py:209-224`, `ple_layer_ids=[2]`), on the materialized streams after layer 1's entry combine and before its attention mix (`model.py:313-331`). The executor hashes and gathers on the host: token ids are known before the step, the gather is 16 rows x 160 B per token (at most 205 KB per step), and dequantization to BF16 (`bf16(fp8) * bf16(scale)`, `ngram_embedding.py:417`) is exact on the host. The result rides the step's existing metadata upload (one 1 MB pinned copy). The alternative, vLLM's UVA lookup, would need 51 GB of page-locked memory on a 104 GiB shared VM. On the real capture the host ids and BF16 embeddings match vLLM exactly on all 8 decode steps. Cost: cold rows page-fault from NVMe during staging; this is unmeasured.

Before revision 2026-11-02-TIES, gates for layers 1 and 2 used these capture-wide envelopes, measured chained by `tools/compare_layer0.py --layers 0-2` on capture `layers0-3-20261101` (superseded by `VLLM_ENVELOPE_LAYERS_2026_11_02`; the old/new table above is authoritative):

| Layer | Output | Capture p99 | Capture max |
| --- | --- | ---: | ---: |
| 1 | streams | 0.000902 | 0.0136 |
| 1 | pending block | 0.000795 | 0.00162 |
| 1 | pending injection | 0.260 | 0.268 |
| 1 | GDN convolution | 0.0459 | 0.145 |
| 1 | GDN recurrent | 0.000112 | 0.00368 |
| 1 | router weights | 0.00350 | 0.00438 |
| 1 | PLE short-conv history | 0.00749 | 0.183 |
| 2 | streams | 0.00113 | 0.0120 |
| 2 | pending block | 0.00323 | 0.0205 |
| 2 | pending injection | 0.222 | 0.333 |
| 2 | GDN convolution | 0.0765 | 0.234 |
| 2 | GDN recurrent | 0.000197 | 0.00655 |
| 2 | router weights | 0.00931 | 0.0121 |

Native limits are 1.5x these, as for layer 0. Layers without a measured envelope fail the gate.

Revision 2026-11-01-HYBRID: one package may mix GDN and QSA layers. `shape hybrid_decode <first>-<last> ...` names such a range; each layer's kind follows from its tensors (`layers.<L>.self_attn.qkv_index_proj.weight` marks a QSA layer, whose attention tensors replace `linear_attn.*`, docs/kernels-qsa.md). A hybrid package needs the GDN states and tolerances plus `qsa_key`, `qsa_value`, `qsa_index_ring`, `qsa_index_compressed` and `qsa_attention`; records both kinds share (`hc_streams`, `position`, `layer_output`, ...) appear once. `shape qsa_decode <layer>` stays single-layer, and `gdn_decode` packages may not hold QSA layers. The exporter picks the kind from `layer_types` (`--layers 0-3` writes `hybrid_decode 0-3`, 107 tensors plus the 128 PLE host tensors). The executor allocates QSA caches for `--max-context` positions per slot rather than the package's 262,144-position maxima.

Layer 3's envelope (`tools/compare_layer0.py --layers 0-3`, chained, capture `layers0-3-20261101`, 67 tokens; cache rebuilt teacher-forced from the capture's written rows):

| Layer | Output | Capture p99 | Capture max |
| --- | --- | ---: | ---: |
| 3 | streams | 0.00193 | 0.0445 |
| 3 | pending block | 0.00123 | 0.00435 |
| 3 | pending injection | 0.248 | 0.276 |
| 3 | router weights | 0.00451 | 0.00796 |
| 3 | gated attention (`qsa_attention`) | 0.00411 | 0.0452 |
| 3 | K rows written (`kv_key`) | 0.0937 | 0.1875 |
| 3 | V rows written (`kv_value`) | 0.0352 | 0.100 |

Selections must match exactly (they did on all 67 tokens, chained and isolated, but the capture never exceeds the 512-block budget). Chained K/V errors are about 6x the isolated ones (0.031 / 0.016 max): they are layer 3's projections of inputs that already carry layers 0-2's drift, so a native-only regression in the cache-write kernel smaller than that drift would pass this gate; `tests/test_qsa_kernels.py --gpu` is the tighter check of those kernels.

Revision 2026-11-01-RANK0: PP rank 0 in one package and one gate. (1) **Embedding.** `export_package.py --embedding` (ranges starting at layer 0) adds `host_tensor embed_tokens.weight bf16 <vocab>,2560`, pointing into the checkpoint shard that holds `model.language_model.embed_tokens.weight` (`model-bf16-00012.safetensors`, hash-checked at load like the PLE table; the shard joins the `checkpoint` records). The executor embeds requests that carry token ids and no streams, repeating each row once per HC stream as vLLM does (`model.py:539-540`): a host gather into the step's existing input upload, no kernel and no device copy of the table. No grammar change: host tensors already exist (RANGE). (2) **Several QSA layers per range.** Each QSA layer owns its caches and its gated-attention/selection outputs; scratch and per-step metadata are shared. (3) **Replay gate.** Capture mode `--replay` (`runtime/src/executor/replay.rs`) needs no layer state: it replays the request from position 0 and gates each (layer, chained|isolated) output against 1.5x the envelope `tools/compare_range.py` measures for the NumPy reference under the same schedule (`sm80-replay-envelope/v1` JSON, errors pooled over the whole replay), with the BF16-ulp, router tie/near-tie and P99N rules unchanged. Outputs the file does not list fail. The built-in step-mode tables (layers 0-3) are unchanged. (4) **QSA state and kernels (Opus review 2).** `initialize` requires the `[8,128]` ring rows whenever the committed positions leave an open compression group (`(position + 1) % 4 != 0`) and otherwise zeroes the slot's ring rows; `acquire` also zeroes them, so a reused slot never reads the previous request's indexer keys. Kernel loads compare the manifests' `constexprs` (`PAGE`, `RING`, `RATIO`, `BLOCK_TOPK`, `SEL_STRIDE`, `SNAPSHOT_TOKENS`, `CONV_STATE_STRIDE`, `QKVZ_STRIDE`, `QKV_STRIDE`, head counts, ...) with the executor's constants for both kernel sets. Selection gates (capture, replay, E1) allow at most 16 swaps per token, only inside the NumPy reference's exact cutoff-tie set at that position, counted as `tie_exceptions`; missing reference evidence fails. Replay envelopes and E1 NPZs carry those sets. `rank_output` is gated only when the range ends at the capture's last layer. (5) **Device budget.** Load computes the device footprint per component from the package and options and fails before allocating when it exceeds `cuMemGetInfo`'s free memory (1 GiB reserve for the context, modules and cuBLASLt). Evidence and window commands: `docs/execution.md` "PP rank 0 natively".

Revision 2026-11-01-REPLAY-CUTS: a real chained QSA-selection mismatch now sets `chained_reference_cut` just like a real router mismatch, and any nonfinite value at a measured chained position (including `rank_output`) fails `compare_range.py` instead of disappearing above the cut. Envelopes add `chunk_count`; Rust validates the cut against the declared layers and chunk/token bounds, and accepts empty chained tables above a chunk-0 cut. The two retained native isolated `pending_block` outliers were investigated on CPU against `rank0-20261102`. Layer 5's captured values have maximum magnitude 0.357421875 and layer 21's 0.515625, where one BF16 step is at most 0.001953125 and 0.00390625 respectively. Their native errors 0.005859375 and 0.0078125 are therefore multiple representable steps, not adjacent binade crossings; isolated NumPy replay also has zero real router mismatches at both layers. The BF16 allowance and native FAIL verdicts remain unchanged. CPU artifacts are `.local/replay/outlier-investigation.json` and the layer-specific worst-error NPZs.

Revision 2026-11-02-ROUNDING-SWAP: a router expert-set difference can also be rounding-explained, as a new `rounding_swap` class separate from `tie` and `near_tie`. The original one-step classes take precedence. Otherwise all three conditions must hold against the captured BF16 row: (a) the tenth/eleventh gap is at most two BF16 representable steps; (b) all 512 of the compared side's own logits are at most one BF16 representable step from their captured counterparts; and (c) every differing expert's captured logit is at most two steps from the captured tenth logit. “Compared side's own” means the native row in native gates, the NumPy row in `compare_layer0.py`/`compare_range.py`, and the Rust reference row in capture mode. The whole-row rule covers actual-only and captured-only experts and bounds every unselected logit too. Missing own-row evidence cannot create this exception. Count `rounding_swap_exceptions` per layer, exclude that token's `pending_block` and `router_weights` while still requiring finite values, and treat it as an exception for the chained sticky-skip rule. Any other difference remains a real mismatch. References teacher-force the captured set under the same classifier.

The motivating case is rank-1 isolated layer 36, `decode_000003` token 0: captured −5.0/−5.0625 (two steps), native −5.03125 for both differing experts (one step from each captured value). Each layer's existing router GEMM now writes to its own persistent BF16 buffer, adding no device-to-device copies or launches. Capture/replay/E1 download a 512-logit native row only when that token's expert sets differ; matching tokens cause no router-logit download, and CUDA graph topology and step timing are unchanged. `--dump-worst` retains its full diagnostic download and reports `rounding_swap` explicitly. Python reference statistics and CPU envelopes were not regenerated: the reference already matched vLLM on the real capture, and the numeric envelope definitions are unchanged.

Revision 2026-11-01-REF: `export_package.py --reference-weights` represents byte-preserving copies, joins and stacks as `device_tensor` summaries with ordered `device_range` records and an optional zero tail. Adjacent ranges in one checkpoint file are coalesced. Every range has its own SHA-256 and bounds check. The runtime `pread`s ranges in parallel into bounded groups in one reused pinned staging buffer, hashes the staged ranges in a separate parallel wall-clock-timed pass, then uploads each tensor from its byte offset with one H2D copy. Device ranges are never read through mmap, so post-validation truncation returns an I/O error rather than raising `SIGBUS`; `pinned_staging_fill_ms` records the `pread`/zero-fill phase. Only W8A16 outputs, the BF16-to-f32 `A_log` conversion and the PLE EOS config value remain embedded. PLE shards and `embed_tokens.weight` stay host-only and mapped. The GDN CPU reference also assembles referenced weights with `pread`. Real exports: layers 0-3 `layers0-3.ref.qep`, 129,786,816 bytes (10 embedded + 97 multi-range tensors, 14,424 ranges, 14,953 manifest records), sha256 `d09444556b767ea809cf37918c5e7d307646598e423e5eaac04badbc717261e5`; layers 0-23 `layers0-23.ref.qep`, 778,563,520 bytes (55 embedded + 537 multi-range tensors, 86,494 ranges, 88,076 manifest records), sha256 `086ee09cc29c339279f6a5a8aedb74824bed345bab833407af19f899ea4a4ab5`. Mock uploads and a CPU comparison of every tensor were byte-identical. The `pread` full 0-23 CPU upload passed in 90.27 s on the desktop (15.89 s host table, 89.83 s weight upload, 21.13 s `pread`/zero-fill, 68.57 s wall-clock range hashing, 648 H2D copies), improving on the 112.36 s pre-`pread` run; VM131 cost remains unmeasured.

## Package design choice

The choices below compare cold-weight loading from NVMe, not model execution. No load-time measurements have been taken on VM131.

| Design | NVMe load and upload | Validation | Kernel layouts and revisions |
| --- | --- | --- | --- |
| Safetensors files plus JSON manifest | Familiar exporter and selective tensor reads, but many header/data operations and no single sequential stream. mmap works per file; pinned upload still needs alignment and lifetime handling. | Strong dtype/shape metadata and per-file hashes, but cross-file completeness and offset rules are extra work. | Arbitrary layout tags are possible. Fused and newly quantized W8A16 copies become additional tensors. Model, tokenizer, and kernel versions need a separate manifest schema. |
| **One flat file with an aligned tensor table (chosen)** | One sequential read or one mmap, with no Python object materialization. Every tensor starts at a 256-byte file offset, suitable for staged pinned copies and later direct uploads. The mmap itself is page-aligned; individual device copies must still honor the CUDA API's alignment rules. | One validator checks identity, required counts, physical shapes, byte lengths, overlap, alignment, file size, and SHA-256 before execution. | Physical post-preparation shapes are explicit. Layout tags name the exact ModelOpt/W8A16 representation; kernel and exporter revisions are mandatory. |
| Original checkpoint shards by reference plus offset/layout manifest | Fastest preparation and no duplicate multi-gigabyte package. mmap can reuse shard pages, but reads remain split across large files and a package is not self-contained. | Weakest at the boundary: source paths can move, lazy loaders can change layout, and every source shard must remain available and hash-verified. | Good for unchanged checkpoint tensors, awkward for fused, padded, or newly quantized W8A16 tensors. Sidecar files reintroduce the first two designs. |

Choose the flat file. The first package is small enough to validate as a unit, and later layer packages can use the same streaming/mmap path. It trades a one-time export and duplicate storage for an immutable, relocatable execution artifact. A package is immutable after export; changing a weight, layout, tokenizer, or kernel requires a new package.

## File and manifest format

A `.qep` file is UTF-8/ASCII manifest lines, zero-byte padding, and binary tensor bytes. There is no JSON parser in the runtime library: the library is std-only, while `serde_json` is currently a crate-wide dependency used by the binary. Moving validation into that binary would make every other library consumer repeat the safety checks. The deliberately small line grammar below is sufficient and keeps validation next to the execution types.

The first line is exactly `sm80-exec/v2`. The last manifest line is exactly `end`; every line ends in `\n`. No comments, quoting, blank fields, or unknown record types are allowed. Fields are separated by one or more ASCII spaces. Names, transforms, and revisions are nonempty ASCII strings without whitespace. Dimensions are comma-separated positive decimal `u64` values. Offsets and byte counts are decimal `u64` values. SHA-256 values are 64 lowercase hexadecimal digits. All numeric tensor data is little-endian and densely packed in physical row-major order unless its layout tag says otherwise.

```text
sm80-exec/v2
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
device_tensor <name> <dtype> <physical-shape> <layout-tag> <range-count> <zero-tail-bytes>
device_range <tensor-name> <file> <absolute-offset> <byte-length> <sha256>
provenance <tensor-name> <transform> <comma-separated-original-checkpoint-names>
end
```

Singleton records are `model`, `config_sha256`, `tokenizer`, `exporter`, `shape`, `alignment`, `file_bytes`, and `tensor_count`; repeats are rejected. At least one `checkpoint` and `kernel` is required. `checkpoint` covers every source shard that contributes a tensor to this bounded package; the config and those shard hashes form the source fingerprint. Tokenizer records are optional because tokenization is outside this layer package. When present, `tokenizer_file` covers the tokenizer JSON/configuration, special-token map, and chat template. Logical names are identities, not paths that the executor may open.

`tensor` is repeated in any order and its count must equal `tensor_count`. Names must be unique. Every tensor has exactly one `provenance` record naming its transform and original checkpoint tensors in physical concatenation/stacking order; provenance tensor names must resolve to package tensors. `shape` is the **physical stored shape**, not a pre-quantization logical shape. Expected byte length is the checked product of dimensions times the dtype size; it must equal `byte-length`. Supported v2 dtypes are `u8`, `i8`, `i32`, `i64`, `bf16`, `f16`, `f32`, and `fp8e4m3`, with sizes 1, 1, 4, 8, 2, 2, 4, and 1 bytes respectively.

Each `device_tensor` names its exact range count and zero-tail length. Its following `device_range` records preserve upload order. Range lengths plus the zero tail must equal the shape-derived byte length. Every range requires a plain file name, bounds within that file and a SHA-256 of exactly its bytes. `device_tensor` records do not count toward `tensor_count`.

Every tensor offset is absolute from the start of the file, at least the byte after `end\n`, and divisible by 256. Tensor ranges must fit `file_bytes` and must not overlap. `file_bytes` must equal the actual mapped/read length. Padding is not interpreted as a tensor. SHA-256 covers exactly the tensor's byte range. Validation rejects unknown versions/dtypes/layouts, duplicate or missing records and tensors, missing or unresolved provenance, zero or overflowing shapes, invalid bounds/tolerances, dtype/layout inconsistencies, size mismatches, out-of-bounds ranges, overlap, misalignment, and hash mismatches. A validated package exposes tensor slices; unvalidated descriptors cannot be used to access payload bytes.

### Layout tags

- `row-major`: dense row-major physical elements.
- `dim-major`: GDN convolution state `[channels, history]`, matching vLLM's DS orientation.
- `head-value-key`: recurrent state `[state-slot, value-head, value-dim, key-dim]`.
- `hc-down-inject-v1`: rows are low-rank mix rows, HC injection rows, then zero padding to a multiple of 16 rows; for this package the counts are 320, 4, and 12, with 10,240 columns.
- `gdn-conv-v1`: `[Q,K,V] channels` by four convolution taps.
- `modelopt-nvfp4-weight-v1`: original checkpoint `u8` E2M1 weights, two values per byte with the low nibble first along the unpacked input dimension. W13 is `[expert, gate-then-up-output, packed-input]`; W2 is `[expert, down-output, packed-input]`. No Marlin permutation or rescaling is applied.
- `modelopt-nvfp4-block-scale-v1`: original checkpoint FP8 E4M3 block scales, one per 16 unpacked input values, in the same expert/gate-up/output order as the weights.
- `modelopt-nvfp4-global-scale-v1`: original checkpoint f32 `weight_scale_2` values. W13 retains `[expert,2]` gate and up columns exactly; W2 retains one value per expert.
- `w8a16-sm80-v1`: signed int8 row-major weights from `patches/vllm/w8a16/low_latency_gemm.py`, with round-to-nearest-even values clamped to `[-127,127]`.
- `w8a16-sm80-scale-v1`: one FP32 scale per output row, `max(abs(row))/127`, clamped below by `1e-8`.

ModelOpt weights, block scales, and global scales must be `u8`, `fp8e4m3`, and `f32` respectively; W8A16 weights/scales must be `i8`/`f32`. These tags version semantics independently of tensor names. No tag may silently change meaning within `sm80-exec/v2`. The native W4A16 path multiplies both W13 halves by the gate global-scale column (`[:,0]`), matching `ModelOptNvFp4FusedMoE.process_weights_after_loading`; the up column is retained for source fidelity and is not averaged or otherwise combined. Activation `input_scale` values are not needed by this W4A16 path and are not exported.

## First bounded execution shape

Implement **layer 0, one complete Gated DeltaNet decoder layer, TP1/PP1, decode batch 1..16, and 0..4 speculative tokens per request**. Thus each request presents `T = 1 + S` tokens, at most five. Prefill, PLE, QSA, embeddings, LM head, MTP, pipeline parallelism, and cross-GPU collectives are outside this package. Initial execution is eager; a later CUDA graph may capture only declared `(batch,S)` buckets.

This is the smallest useful boundary with both real state and the dominant MoE kernel. It exercises BF16 GEMMs, GDN convolution and recurrent updates, HC delayed combine/mix, top-10 routing over 512 experts, shared expert, and original-layout NVFP4 experts. Layer 0 avoids the layer-1 PLE table and every fourth layer's QSA caches. A GDN-only submodule would be smaller but would miss the dominant expert bottleneck; a full-attention layer would add QSA selection and three cache families before basic state ownership is proven.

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
| `linear_attn.in_proj_qkvz.weight` | BF16 `[16384,2560]` | `row-major` |
| `linear_attn.in_proj_qkvz.sm80_w8a16_q` | i8 `[16384,2560]` | `w8a16-sm80-v1` |
| `linear_attn.in_proj_qkvz.sm80_w8a16_scale` | f32 `[16384]` | `w8a16-sm80-scale-v1` |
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
| `mlp.experts.w13_weight` | u8 `[512,1280,1280]` | `modelopt-nvfp4-weight-v1` |
| `mlp.experts.w13_weight_scale` | fp8e4m3 `[512,1280,160]` | `modelopt-nvfp4-block-scale-v1` |
| `mlp.experts.w13_weight_scale_2` | f32 `[512,2]` | `modelopt-nvfp4-global-scale-v1` |
| `mlp.experts.w2_weight` | u8 `[512,2560,320]` | `modelopt-nvfp4-weight-v1` |
| `mlp.experts.w2_weight_scale` | fp8e4m3 `[512,2560,40]` | `modelopt-nvfp4-block-scale-v1` |
| `mlp.experts.w2_weight_scale_2` | f32 `[512]` | `modelopt-nvfp4-global-scale-v1` |

W13 stacks each expert's gate then up projection, exactly as in vLLM's FusedMoE loader. The packed and scale shapes are checkpoint-native: 1,280 packed bytes represent 2,560 E2M1 inputs, 160 scales cover those inputs in groups of 16, and 320 packed bytes represent W2's 640 inputs with 40 scales. Python only fuses and stacks contiguous source bytes. The package always preserves that original layout; when `--moe-backend marlin` is selected, Rust repacks on GPU at load, one projection at a time, and releases each original after a stream fence (Unit OO, `docs/kernels-moe.md`). The default Triton backend performs no repacking. `A_log` is converted from checkpoint BF16 to f32 by shifting its bits into the upper half of each f32, and QKVZ has 16,384 rows because TP1 concatenates 10,240 QKV rows with 6,144 Z rows.

### Executor-owned state

The following `state` records are mandatory for `gdn_decode`. Shapes are per request at the package's maximum `S=4`; smaller shapes use prefixes or declared logical lengths without changing allocation. These buffers are allocated and owned by Rust/CUDA, never pointed into the immutable package.

| State name | Dtype and maximum shape per request | Meaning |
| --- | --- | --- |
| `gdn_conv` | BF16 `[10240,7]`, `dim-major` | Three committed convolution history columns plus four speculative columns. |
| `gdn_recurrent` | f32 `[5,48,128,128]`, `head-value-key` | Initial state plus one recurrent state slot for each possible accepted-token count. |
| `hc_streams` | BF16 `[5,4,2560]`, `row-major` | Token-major, four-stream HC input/output state. |
| `position` | i64 `[1]`, `row-major` | Committed logical position used by request/state identity. |

Layer-entry pending block/injection are absent for layer 0. Each token's pending MoE block and injection are step outputs consumed by layer 1 for that same token, not inputs to the next token or persistent request state. Recovered vLLM applies one pending tensor over the token dimension in `models/qwen4_exp/nvidia/model.py:308-331` and passes each layer's result to the next layer at `:535-543`; no token-serial HC carry exists. Pending output snapshots therefore live in bounded step-output scratch, alongside streams and router outputs.

The executor also owns bounded metadata: request-to-state indices `[16] i32`, speculative state indices `[16,5] i32`, query starts `[17] i32`, accepted counts `[16] i32`, and token-to-request indices `[80] i32`. These are execution metadata rather than persistent model state, so they need no `state` record.

Later packages use the same state grammar. At maximum native context `L`, a QSA layer needs main K and V `[L,2,256] BF16` each, raw circular index keys `[R,1,128] BF16` where `R = 4 * ceil((4+S)/4)`, compressed keys `[ceil(L/4),1,128] BF16`, and packed top-k indices `[T,513] i32` for the 512-entry budget plus count column. PLE at one-based layer 2 needs short-convolution state `[10240,9+S] BF16` and n-gram context `[2] i32`. These are contractual state families, not allocations made by the layer-0 package.

## Numerical and rollback gates

Required tolerance records are `layer_output`, `gdn_recurrent`, `gdn_conv`, `hc_pending`, and `logits`. Values must be finite and nonnegative. Two profiles are reported per output with absolute-error p50, p99, and max. NaN or infinity fails both profiles.

The `fixed-tolerance` profile remains the elementwise gate for FP32-vs-FP32 reference comparisons, notably `layer0-compare` (Rust CPU reference vs NumPy). With `r` the reference and `a` the actual result, require `abs(a-r) <= atol + rtol*abs(r)` for every element.

| Comparison | atol | rtol | Additional gate |
| --- | ---: | ---: | --- |
| `layer_output` (`hc_streams`) | 0.02 | 0.02 | Same physical/logical shape and request order. |
| `gdn_recurrent` | 0.0001 | 0.0001 | Compare the selected accepted state for every acceptance count 0..S. |
| `gdn_conv` | 0.01 | 0.01 | Compare committed history; unaccepted trailing columns are excluded. |
| `hc_pending` | 0.02 | 0.02 | Applies to pending block and injection. |
| `logits` | 0.05 | 0.05 | Later reference-LM-head gate; top-1 must also match when the reference top-two gap exceeds 0.1. |

The `vllm-envelope` profile is the native E1 acceptance gate. For each output, native-vs-reference p99 and max must each be at most 1.5 times the corresponding NumPy-reference-vs-vLLM statistic. Baselines below are the greatest per-request values across the eight decode steps in capture 2026-11-01, measured after BF16 routing and tie teacher forcing (revision 2026-11-02-TIES) as reported in `vllm_envelope` by `tools/compare_layer0.py`; prefill is diagnostic only. The runtime constants are `VLLM_ENVELOPE_2026_11_02` in `runtime/src/executor/compare.rs`.

| Output | Decode p99 | Decode max | Native p99 limit | Native max limit | Prefill-inclusive (p99 / max) |
| --- | ---: | ---: | ---: | ---: | ---: |
| streams | 0.00012038839980959931 | 0.0008529499173164368 | 0.00018058259971439898 | 0.0012794248759746552 | 0.00022489780560135955 / 0.00160256028175354 |
| pending block | 0.0012209476530551913 | 0.007600605487823486 | 0.001831421479582787 | 0.01140090823173523 | 0.0012209476530551913 / 0.03428483009338379 |
| pending injection | 0.23182533264160152 | 0.23914718627929688 | 0.34773799896240226 | 0.3587207794189453 | 0.26145263671874985 / 0.27130889892578125 |
| GDN convolution | 0.014189720153808594 | 0.0804290771484375 | 0.02128458023071289 | 0.12064361572265625 | 0.018169517517089846 / 0.0804290771484375 |
| GDN recurrent | 0.00008088350296020508 | 0.0247652530670166 | 0.00012132525444030762 | 0.0371478796005249 | 0.00019275846891105139 / 0.028310775756835938 |
| router weights | 0.003458368480205536 | 0.0034599602222442627 | 0.005187552720308304 | 0.005189940333366394 | 0.003563010394573212 / 0.00392836332321167 |

Direct capture mode uses the same envelope: every native-vs-vLLM element must be within the native max limit (or the BF16 allowance below), and each output's p99 within the native p99 limit, after native router-exception tokens are excluded. The same-run teacher-forced reference-vs-vLLM statistics are still printed but do not set the limit.

**BF16 ulp allowance** (revisions 2026-11-01-BF16 and 2026-11-02-TIES). For the outputs vLLM stores in BF16 (streams, pending block, pending injection, conv history), an element also passes if its error is at most `min(ulp(captured), ulp(native))`, where `ulp(v) = 2^(floor(log2|v|) - 7)`. Taking the smaller spacing prevents a two-ulp error below a power of two from passing. Zero and subnormal `v` use the subnormal spacing `2^-133`. Nonfinite values always fail. Recurrent state and router weights are float32 and get no allowance. Both `layer0-run --capture` (`bf16_ulp_allowed=`) and `tools/compare_layer0.py` (`bf16_ulp_allowed`) report how many elements needed the allowance. `compare_layer0.py` applies it on top of the fixed atol/rtol profile, where it changes nothing whenever `rtol >= 2^-7`. `layer0-compare` (FP32 vs FP32) does not use it.

**Router near-ties.** Selected expert sets must match per token, except when the expected router logits (vLLM's captured BF16 logits in capture mode and `compare_layer0.py`; the reference logits in E1) have a tenth/eleventh gap of at most one BF16 ulp of the tenth and every differing expert's expected logit is within one ulp of the tenth; set sizes must also match. A zero gap is reported as an exact tie (`tie_exceptions`) and a nonzero gap as a near-tie (`near_tie_exceptions`). Revision 2026-11-02-ROUNDING-SWAP above adds the separately counted two-step rounding class; anything outside all three classes fails. A native exception token's pending block and router weights are excluded from the element gates and must only be finite. References instead teacher-force the captured set on these tokens so downstream state does not inherit a reference-only routing difference. Router weights are aligned by expert ID and compared only for experts both sides selected.

After speculative rollback, restored committed convolution/recurrent state, position, and state-index metadata must be byte-identical to a run that never emitted rejected tokens. HC pending outputs are not rollback state. Numerical tolerance does not apply to rollback identity.

## Source pins

The shape and layout contract follows the recovered `qwen4_exp` implementation, `qwen_gdn_linear_attn.py`, `mamba_utils.py`, `modelopt.py`, the original-layout prototype in `tools/nvfp4_moe_triton.py`, and the W8A16 transform in `patches/vllm/w8a16/low_latency_gemm.py`, plus the [pinned NVFP4 checkpoint configuration](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4/blob/fc694b54fb0174e0913e6adf86691ef85a4ead47/config.json). Important dimensions are 16 key heads, 48 value heads, 128-wide key/value heads, four convolution taps, hidden size 2560, four HC streams with low rank 320, 512 experts with top 10, and intermediate/shared-expert width 640. Source recovery identity remains the customized composition in `docs/source-provenance.md`, not merely upstream vLLM `a5a30471`.
