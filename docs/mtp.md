# MTP speculative decoding: vLLM semantics and the native design

What vLLM's MTP path computes for this checkpoint, and how the native
`sm80-generate --mtp N` path reproduces it greedily. Citations are to the
recovered retained source under
`.local/recovered/final-reconstruction/vllm/` (not in git; provenance in
[docs/source-provenance.md](source-provenance.md): upstream `a5a30471` plus
the PP2/MTP overlay and the W4A16 draft-head patch). Paths below are
relative to that `vllm/` root unless they start with `patches/` or
`runtime/`.

Served configuration: `--speculative-config {"method":"mtp",
"num_speculative_tokens":4}` (`experiments/vllm/capture-rank1.json:6`,
`profiles/vm131-observed.json:80`). One MTP layer drafts 4 tokens; the
target verifies 5 positions per step.

## The MTP layer

`Qwen4ExpMultiTokenPredictor` (`models/qwen4_exp/nvidia/mtp.py:236`):

- **One layer, full attention, with MoE.** `num_mtp_layers` comes from
  `mtp_num_hidden_layers` (= 1 in this checkpoint's `text_config`), each
  layer is a plain `Qwen4ExpDecoderLayer` with
  `layer_type="full_attention"` (mtp.py:282), i.e. the same QSA
  sparse-attention + HC + sparse-MoE block as target layers 3, 7, ..., 47
  (model.py:173). Checkpoint `mtp.layer_types=["full_attention"]` agrees.
  It is **not** GDN, and PLE is never constructed for it (module docstring,
  mtp.py:5). Its routed experts are the checkpoint tensors
  `mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}` — BF16, because
  `quantization_config.ignore` lists `mtp.*`, so vLLM runs them unquantized
  (shapes `[512,1280,2560]` / `[512,2560,640]`).
- **Inputs per draft step** (mtp.py:346): the embedding of the *next* token
  and a multi-stream hidden state `[T, hc_count*H]=[T,10240]`.
  - Embedding branch: `pre_fc_norm_embedding` (GemmaRMSNorm over 2560,
    mtp.py:296) then `fc_embedding` `[2560,2560]` (mtp.py:264).
  - Hidden branch: `pre_fc_norm_hidden` is one GemmaRMSNorm over the whole
    flattened 10240 vector (mtp.py:299, applied at mtp.py:375), then the
    shared `fc_hidden` `[2560,2560]` applied per HC stream (mtp.py:273,
    378). This `residual_linear_shared` fusion replaces the
    `Linear(2H,H)` of other MTP variants (mtp.py:8).
  - The embedding branch enters the decoder layer as the *pending block*
    with **no injection**: `prev_block_output = inputs_embeds`,
    `prev_injection=None` (mtp.py:380, 384). In `combine_and_mix` a
    missing injection applies the block to every stream with unit weight
    (hyperconnection.py:153 docstring: "A missing injection applies the
    block output to every stream with unit weight").
- **Which target hidden state?** The pre-final-mixer multi-stream
  `multi_hidden` `[T,10240]` — the `hc_combine_norm` output *before* the
  gated mix collapses it to the `[T,2560]` sample ("scheme A", mtp.py:11).
  The target copies it into `_mtp_hidden_buffer` in
  `Qwen4ExpModel.forward` (model.py:581; buffer allocated model.py:451,
  exposed by `get_mtp_target_hidden_states`, model.py:843). It is neither
  the final-mixer sample nor the raw streams.
- **Outputs per step** (mtp.py:397): its own final mixer
  (`mtp.hyper_connection_mixer`, `use_combine=False`, mtp.py:311) returns
  `(multi_hidden, sample)`; the sample goes to the LM head, the multi
  stream feeds the next draft step unchanged.
- **Head: the target's.** The drafter's placeholder `lm_head` is replaced
  by the target's BF16 `lm_head` after loading
  (`v1/worker/gpu/spec_decode/eagle/utils.py:125`), and the embedding
  table is likewise shared with the target (eagle/utils.py:38).
  Exception, off by default: with `VLLM_MTP_DRAFT_HEAD_PATH` set, the
  drafter keeps its own W4A16 Marlin head (mtp.py:458; retained local
  patch, see source-provenance.md). The served config does not set it.
- **Own KV/state.** The layer is QSA full attention, so its only state is
  its QSA K/V + indexer caches, addressed by position through the
  speculator's block tables (below). There is no GDN recurrent state and
  no PLE state to roll back.

## How 4 drafts are produced (`propose`)

`MTPSpeculator` is an `AutoRegressiveSpeculator`
(`v1/worker/gpu/spec_decode/mtp/speculator.py:12`); the loop is
`AutoRegressiveSpeculator.propose`
(`v1/worker/gpu/spec_decode/autoregressive/speculator.py:203`), run after
every target forward (prefill chunks included). Per round, for target
query positions `P` (the tokens the target just processed):

1. **Draft "prefill" over the whole target query** (speculator.py:320).
   Inputs are prepared by `prepare_prefill_inputs` (speculator.py:697):
   draft positions are copied from the target positions (line 753) and
   draft input ids are the target ids **shifted by one**, with the newly
   sampled token in the last row (lines 737-746). So draft row at position
   `P` embeds token `P+1` and consumes target `multi_hidden` at `P`
   (propose copies `last_hidden_states` in at speculator.py:281) — in the
   code's words, "The output hidden state at position P and the token id
   at P+1 are used to draft the token at P+2" (speculator.py:471). The
   query length is reduced by `num_rejected` first (line 727), so rows
   for already-rejected positions are not recomputed as draft history;
   the batch itself stays target-shaped to avoid a CPU-GPU sync
   (speculator.py:239). Only each request's last row is sampled
   (speculator.py:490) → draft token 1; that row's `multi_hidden` is kept
   as the next hidden input (speculator.py:503).
2. **N-1 single-token decode steps** (speculator.py:507): input id =
   previous draft, hidden = previous draft `multi_hidden`, position and
   seq_len advance by 1 each step (`prepare_decode_inputs`,
   speculator.py:819; `update_draft_inputs`, speculator.py:902;
   `advance_draft_positions` is True for standard MTP,
   speculator.py:75).
3. **Draft sampling is argmax under greedy serving**: `sample_draft`
   (speculator.py:400 in `v1/worker/gpu/spec_decode/speculator.py`) takes
   `logits.argmax(-1)` when no draft-logits cache is kept; with
   temperature the draw is Gumbel, which at temperature 0 is the same
   argmax. Draft choice never affects the output distribution — only
   acceptance (next section).

QSA indexer sharing: when the draft config sets
`index_share_for_mtp_iteration`, draft step 0 computes top-k selections
and steps 1+ reuse them (`set_skip_topk`/`compact_topk_indices`,
mtp.py:330; hooks in mtp/speculator.py:37). This checkpoint's `mtp`
config does not set that flag, so every draft step runs its own indexer
selection. (The target's `topk_indices_buffer` object is shared into the
draft modules at load, eagle/utils.py:156, but without the flag each
step overwrites it with its own selection.)

## Verification and acceptance (greedy)

The next target step processes `[last_sampled, d1, d2, d3, d4]` — 5
positions. `RejectionSampler` (`v1/worker/gpu/spec_decode/rejection_sampler.py:287`)
compares, per draft slot `i`, draft `d_{i+1}` against the target logits
row produced by the token before it. For temperature 0
(`v1/worker/gpu/spec_decode/rejection_sampler_utils.py:571`):

- accept iff `draft == target argmax` at that row; verification stops at
  the first mismatch (`verifying = accepted`, line 590);
- on the first rejection the emitted token is the target argmax itself
  (stored directly, line 594) — no resampling;
- if all N drafts accept, one **bonus** token is sampled from the last
  row (resample index == last logit row, `is_bonus`, line 949) — under
  greedy, that row's argmax.

Emitted per step: `accepted + 1` tokens (`_insert_resampled_kernel`
stores `num_sampled + 1`, line 940). `num_rejected = num_logits -
num_sampled` (`v1/worker/gpu/input_batch.py:532`) truncates the request:
sequence lengths and the next draft prefill are computed from the
accepted prefix only.

**Rollback is truncation, not state restore.** For the target, GDN/PLE
speculative state is handled by vLLM's per-step state indexing and the
accepted count (the native executor's `commit(accepted)` mirrors this);
QSA K/V rows are position-addressed, so rejected rows are simply
overwritten by later writes at the same positions and never read while
beyond the truncated seq_len. The MTP layer's own QSA rows follow the
same rule: next round's draft prefill rewrites rows for the newly
committed positions from target `multi_hidden` (its speculative
decode-step rows at rejected positions are overwritten or left beyond
the draft seq_len). No snapshot of draft state is ever restored.

Consequence used by the native path, stated precisely: **every emitted
token is the target's own argmax at its position as computed in that
verify step** — either a draft equal to it or the argmax itself (bonus /
first rejection). Draft-side numerics (quantized draft experts, a
quantized draft head) can only change acceptance length, never which
target argmax is emitted. The one caveat is the target's own
batch-shape-dependent numerics: a 5-token verify step and a 1-token step
run different kernel builds (MoE variant selected by M from the tuning
table, different cuBLASLt algorithms), so their logits can differ by
rounding noise and flip an argmax **only where the top-2 logit gap is
within that noise** — the same is true of vLLM's own MTP vs non-MTP
runs. So the guarantee is: greedy MTP output equals greedy non-MTP
output token for token, except possibly at a position where the
target's top-2 gap is a near-tie. That exception is measured, not
assumed: `sm80-generate --record-margins` records every emitted token's
top-2 values, runner-up id, and gap in representable BF16 steps, and
`tools/compare_generation.py` in native-vs-native mode accepts a first
divergence only as `PASS_NEAR_TIE` (with `matched_prefix_length`) when
**both** runs show `gap_steps <= 2` there (`NEAR_TIE_STEPS`) **and** the
runs swapped the same pair (each runner-up is the other's token). A
wider gap, a different pair, or a NaN row (reported as
`gap_steps = u32::MAX`, never a near-tie) at a divergence is a bug.
(GPU evidence: capture prompt exact; the 256-token steam-turbine prompt
diverges first at token 73 with top1 21.25 vs top2 21.125 — one BF16
step — accepted as a genuine near-tie.)

## Native design

- **Package** (`tools/export_package.py --mtp-package`): a `hybrid_decode
  48` package (layer index 48 = the MTP layer) in the executor's usual
  per-layer format: `layers.48.*` QSA + HC + MoE tensors from
  `mtp.layers.0.*`, the MTP final mixer under the executor's head names
  (`hyper_connection_mixer.*`, from `mtp.hyper_connection_mixer.*`) —
  mixer only, **no `lm_head.weight`**: by default the drafter installs
  rank 1's uploaded BF16 lm_head buffer
  (`ExecutorOptions::external_lm_head` + `install_shared_lm_head`), the
  same sharing vLLM does (eagle/utils.py:125); `--draft-head w8a16`
  instead installs a draft-only quantized copy as described below. The
  glue FCs are device
  tensors (`mtp.fc_embedding.weight`, `mtp.fc_hidden.weight`, uploaded
  only for `mtp_head`), and host tensors for the embedding table and
  glue norms (`embed_tokens.weight`,
  `mtp.pre_fc_norm_embedding.weight`, `mtp.pre_fc_norm_hidden.weight`).
  Since 2026-11-09 an `mtp_head` executor also uploads
  `mtp.pre_fc_norm_hidden.weight` (20 KB) for the device hidden norm
  below. The package format is unchanged.
  - **Deliberate deviation: NVFP4 draft experts.** vLLM runs the MTP
    experts in BF16 — the checkpoint quantization config's `ignore` list
    contains `mtp.*`, so they were never quantized. The native package
    **quantizes them to NVFP4 at export** (modelopt layout, group 16) so
    the existing NVFP4 MoE kernels run them. Per the acceptance argument
    above this can only lower acceptance length (and with it tok/s),
    never change greedy output; measured round-trip quality on the real
    weights is cosine >= 0.9937 per expert half, but acceptance is
    sensitive to exactly the tail errors FP4 makes. The quantizer is the
    inverse of `dequantize_nvfp4` (tools/reference_layer0.py:325) and is
    round-trip tested against it. `gate_up_proj[512,1280,2560]` is split
    as gate rows `0:640`, up rows `640:1280` (the fused checkpoint order
    the package's `stack0-gate-up` layout and the `silu_and_mul` kernel
    assume). Everything else is BF16 verbatim (by-reference with
    `--reference-weights`, like ranks 0/1).
  - **If GPU acceptance lands clearly below vLLM's ~3.1**, the follow-up
    is a BF16 MoE path for this one layer. What it takes: (a) a BF16
    grouped-MoE kernel pair (gate_up+SiLU, down) over the stacked
    `[512, ...]` experts — either new Triton builds reusing
    `moe_align_block_size` grouping with plain BF16 tiles (the NVFP4
    kernels' dequant step becomes a load), added to the layer-0 set via
    `tools/build_kernels.py` and AOT-built for sm_80 like the rest;
    (b) package support for BF16 expert tensors (by-reference, ~5.0 GB
    of checkpoint ranges instead of ~1.3 GB embedded NVFP4) with a
    per-layer expert-format marker the executor's `launch_moe`
    dispatches on; (c) re-gating on the existing MoE kernel tests plus
    an acceptance A/B. Nothing else in the round loop changes. Until
    acceptance is measured on GPU this stays unbuilt: the NVFP4 path
    may already be close enough that draft time, not acceptance, binds.
- **Executor** (`runtime/src/executor/`):
  - `ExecutorOptions::mtp_head`: like `final_head` (final mixer + BF16
    lm_head + device `lm_argmax`) but for the single-layer 48 package;
    mutually exclusive with `final_head`/`pipeline_payload`.
  - `ExecutorOptions::draft_head` / `--draft-head bf16|w8a16`: default
    `bf16` keeps the shared head above. `w8a16` applies only to the MTP
    executor: the target's `final_head` always runs its original BF16
    `lm_head.weight` through cuBLAS/BF16 Triton, so verification and
    greedy acceptance are unchanged. After the drafter's load-time
    memory check has reserved the copy, rank 1's uploaded BF16 head is
    downloaded once, quantized on the host per output row, and the
    resulting row-major int8 `[248320,2560]` weights and FP32
    `[248320]` scales are uploaded on the same context. The scale is
    `max(max(abs(row)), 1e-8) / 127`; values are clipped to +/-127 and
    rounded to nearest with ties to even (`np.rint`), exactly like the
    existing exporter. Draft steps launch the existing `w8a16_gemm`
    default build (not the QKVZ-specific tuning table) followed by the
    unchanged `lm_argmax`.
  - `ExecutorOptions::head_multi`: generation/head outputs also download
    the per-token `multi_hidden` rows (the `hc_combine` output in
    `launch_final_head`, mod.rs) and every token's argmax. Rank 1 needs
    it to feed the drafter; the drafter needs its own multi rows for the
    next draft step. Off unless MTP runs, so the non-MTP path downloads
    exactly what it did before. (Since 2026-11-09 batched decode leaves
    these rows on device with `step_generation_keep_multi`; see "Device
    hidden norm" below. Prefill and the serial drafter still download
    them.)
  - `Layer0Executor::rewind(request, position)`: moves a slot's
    committed position back. Restricted to executors with no GDN pools
    and no PLE (the drafter): QSA caches are position-indexed, so this
    is exactly vLLM's seq_len truncation — speculative rows are
    overwritten by the next draft prefill-equivalent step.
  - `mtp.rs::MtpDrafter`: owns the layer-48 executor on rank 1's device
    plus the host half of the glue: embedding gather and the two Gemma
    RMSNorms (f32, BF16 rounding at vLLM's storage points; elementwise,
    microseconds). The FCs run **on device**: `DecodeRequest::mtp_glue`
    carries the normed rows, staging uploads them into existing scratch
    (`normed` / `attn_input`, no new buffers), and `launch_step` opens
    with two executor GEMMs — `fc_embedding` into `pending_block`
    (zero staged injection = unit weight, vLLM's missing injection),
    `fc_hidden` over stream-rows into `inputs` — so CUDA graphs capture
    them (the graph key carries an `mtp_glue` flag). The first GPU run
    priced the original host-GEMV glue at ~225-245 ms of a ~315 ms
    round (desktop bench of the same loops: ~78 ms per 5-row absorb +
    ~15 ms per 1-row step, ~123 ms/round before VM131's slower vCPUs);
    the norms stayed on the host because a single-group 10240-wide
    Gemma norm kernel does not exist in the layer-0 set and the manifest
    is at its 20-kernel cap. Per-phase draft timing (host norms, stage,
    enqueue, GPU, download) is in every `spec` step of the report.
    (Superseded 2026-11-09 for batched decode: the manifest has no such
    cap any more and `mtp_hidden_norm` norms hidden rows on device; see
    "Device hidden norm" below.)
- **Round structure** (`generate.rs` + `mtp.rs::greedy_accept`), one
  request, committed target position `c`, last emitted token `g`:
  1. Verify: both ranks step `[g, d1..dN]` (1+N <= 5 tokens, the
     executor's `MAX_TOKENS`). Rank 1 returns argmax per row and
     `multi_hidden` per row.
  2. Accept: longest `a` with `d_i == argmax[i-1]` for `i<=a`; bonus =
     `argmax[a]`. Emitted: `d1..da, bonus`. Both ranks
     `commit(accepted=a)` (commit index `a` covers input tokens
     `g, d1..da`).
  3. Draft prefill-equivalent: `rewind` the drafter to its last
     target-hidden position, then one drafter step over the `a+1` newly
     committed positions — row `P` embeds the final token at `P+1` and
     consumes the verify step's `multi_hidden` at `P` — commit all.
     Its last-row argmax is the next `d1`.
  4. Draft decode: `N-1` one-token drafter steps (token = previous
     draft, hidden = previous draft multi), each `commit(0)`; the
     speculative position advance is undone by the next round's rewind.
  Prefill chunks run step 3 per chunk instead (row `P` embeds prompt
  token `P+1`, or the first generated token after the last chunk), so
  draft KV covers the prompt exactly as vLLM's per-chunk `propose` does.
  With `--prefill-chunk N` (up to 80) the absorb step processes all N target
  rows before returning to the same one-token draft chain and 5-token verify
  rounds; see [docs/long-prefill.md](long-prefill.md).
- **Round overhead cuts (Unit NN, CPU-side only, not yet GPU-run)**. The
  computation is unchanged — only data movement and scheduling — so
  generated ids must be bit-identical to the pre-NN binary for the same
  flags, greedy and MTP (GPU gate below).
  - **Peer PP payload** (`sm80-generate --pp-peer auto|on|off`, default
    `auto`): rank 0 keeps the `[T,10240]` payload on device
    (`step_generation_timed_keep_payload`), rank 1 pulls it with
    `cuMemcpyPeerAsync` into its input buffer
    (`Layer0Executor::copy_peer_payload_into_inputs`) and stages the step
    with `DecodeRequest::device_inputs` (every other staged byte is the
    host path's). Peer access is enabled once at setup, after all
    executors allocated, in both directions;
    `CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED` (704) counts as success.
    Selection (`generate::select_payload_mode`): `auto` = peer iff
    `cuDeviceCanAccessPeer` is true both ways and enabling succeeds, else
    the pinned-host path (unchanged) with the reason logged; `on` makes a
    false probe or failed enable an error; `off` is the A/B baseline.
    VM131 probes true both ways (Unit LL). Ordering needs no extra wait:
    generation steps synchronize before returning, and the copy plus
    rank 1's staging fence and kernels are all on rank 1's stream.
  - **No `save_snapshots` on generation steps**: the five per-layer D2D
    copies into the step-output arrays are read only by
    `collect_outputs` (E1/capture/replay), never by generation (payload
    and head outputs come straight from scratch). `step_generation_timed`
    skips them; the flag is in the CUDA-graph bucket key because the
    captured launch list changes. Full steps and `layer0-run
    --perf-step` (which uses `bench_step`) still pay them, so perf-step
    `unaccounted_gpu_ms` overstates generation by that bucket.
  - **Fewer syncs**: `commit` uploads the GDN position array once and
    fans it out device-to-device (one final stream sync per commit,
    replacing one event sync per GDN pool — 18 per rank), and a head
    step with per-row argmax no longer downloads the last row's argmax a
    second time. (Superseded 2026-11-09: commit keeps positions on the
    host, restores with one `gdn_restore_conv` launch per GDN pool and
    does not sync; see `docs/batched-serving.md`.) The staging fence at
    the end of `stage_inputs` stays:
    it is what releases the pinned staging buffers, and in peer mode it
    is also where the payload copy's completion is waited on.
    (Superseded by Unit PP below: the fence sync is gone; the step-end
    event sync releases the buffers.)
  - **Phase timing** (`--phase-timing`, off by default): every step gains
    a `phases` object (rank-0 stage/enqueue/GPU/wall, payload download or
    peer enqueue + peer-copy GPU, rank-1 stage/enqueue/GPU/wall, argmax
    download, greedy accept, both commits) and every spec round adds
    draft phases, `round_ms` and `host_glue_ms` (round wall minus the
    named phases) plus a `spec round_phase ...` log line; the report's
    `mtp.phases_median_ms` summarizes. Cost: `Instant`s around work that
    already synchronizes and one event pair around the peer copy read
    after rank 1's existing step sync — no extra synchronization. The
    report also records `payload_mode`, `pp_peer_request` and
    `payload_transfer` (`peer-device-copy` vs `pinned-host-staging`);
    `transfer_ms` in peer mode is the copy's GPU time when phase-timed,
    else its host enqueue time (the copy then waits inside rank-1
    staging). Draft steps additionally report `draft_commit_ms` /
    per-step `commit_ms`. The drafter's host glue cannot overlap GPU
    work and was left alone: each draft step's norms need the previous
    step's downloaded multi row and argmax. (The serial drafter still
    works this way. The batched drafter needs only the argmax since
    2026-11-09.)
  - Mock evidence (`runtime/src/executor/tests.rs`, `cuda/tests.rs`):
    peer mode enqueues exactly one `cuMemcpyPeerAsync` per step (rank-0
    `streams_a` -> rank-1 `inputs`, whole payload), downloads only
    argmax+multi, uploads no payload, and enqueues no snapshot copies;
    a one-way probe falls back to the host path under `auto` and errors
    under `on`; a generation step and a full step of the same shape
    return identical mock outputs with only the snapshot copies missing;
    a two-rank commit records no event or stream sync.
- **Capture-based drafter check (not done)**: the rank-1 capture records
  MTP *verify* steps (5 positions) but the overlay hooks decoder layers
  and the final head only — vLLM's draft tokens and MTP-layer tensors
  are not recorded. Recording them needs new hooks in the proposer's
  `_prefill`/`_generate_draft` (draft_tokens buffer) and in
  `Qwen4ExpMultiTokenPredictor.forward`; left as a follow-up. Until
  then the drafter's numerics are gated only by the end-to-end
  `--mtp 4` vs off comparison under the near-tie rule above
  (`tools/compare_generation.py` native-vs-native with
  `--record-margins` on both runs), which makes it a strict test of
  the verify/commit logic but only a smoke test of draft quality
  (acceptance length is reported per step).

## Device hidden norm (Unit DDDD, 2026-11-09, GPU-measured 2026-11-10)

The batched drafter moved hidden rows through the host on every round.
Rank 1's verify step downloaded every 10,240-wide multi row, the host
normed each row and uploaded it, and each chained draft step downloaded
one row per request, normed and uploaded it again. The last chained
step's rows were downloaded and never read. At 8 requests per group that
is about 2.6 MB per round over GPU 1's PCIe link plus the host norms
(measured 2026-11-09: multi download 0.51 ms and draft phase 6.1 ms in a
27.0 ms pipelined step).

Now hidden rows stay on device on the batched decode path:

- Rank 1 steps a verify with `step_generation_keep_multi`. It downloads
  the argmax rows only. `device_multi_rows(request)` names the request's
  rows in rank 1's `scratch.streams_a` (`DeviceMultiRows`: buffer address,
  context, first row, row count).
- A drafter step takes `MtpHidden::Device(rows)` in place of host-normed
  rows. Staging launches `mtp_hidden_norm` (grid `(M, 1)`), which reads
  the source rows, applies the Gemma RMS norm with
  `mtp.pre_fc_norm_hidden.weight` and writes BF16 into `scratch.normed`,
  where the `fc_hidden` GEMM reads it. The absorb reads rank 1's verify
  rows (each request's first `accepted + 1`). A chained step reads the
  last row of each request in the drafter's own previous step.
- The kernel finds its source row from the token and request maps the
  step already uploads, plus each request's first source row packed one
  byte per request into two 64-bit launch scalars. A step uploads no row
  indices, and the inputs staging is neither zeroed nor uploaded.
- The host keeps the argmax ids and the embedding gather with its
  2,560-wide norm. No batched drafter step downloads multi rows.
- The norm is launched in `stage_inputs`, outside the captured step.
  One CUDA graph therefore serves an absorb (rank 1's buffer) and a
  chained step (the drafter's buffer), and the graph key is unchanged.

**Which paths moved.** The batched decode round moved, pipelined
(`mtp_rank1_finish`) and unpipelined (`BatchedMtpBackend::mtp_round`),
and so did every chained draft step of the batched drafter, including
the chain after a prefill absorb. A prefill absorb still takes the rows
the target downloaded and norms them on the host. The serial drafter
(`MtpDrafter`, `--max-batch 1`, `sm80-generate`) keeps the host path: it
still downloads every multi row and norms it on the host. Its norm
arithmetic did change, to the shared definition below.

**Ordering.** Rank 1 and the drafter share one CUDA context and use
separate streams. The drafter reads rank 1's rows without a cross-stream
wait because both orderings are already fixed on the host. A generation
step returns only after `end.synchronize()` on its end event, so the rows
are complete before the drafter enqueues anything. The drafter's absorb
waits on its own end event before it returns, and rank 1 steps again only
after the drafter round returns, so the rows are not overwritten while
they are read. Chained steps read and write on the drafter's own stream.
A drafter step rejects rows from another CUDA context or from two buffers.

**The norm is bit-identical on host and device, and both changed.** The
old host norm summed 10,240 squares left to right, divided, took a square
root and a reciprocal. Triton's sm_80 build cannot reproduce that: it
emits `div.full.f32` and `sqrt.approx.ftz.f32` (neither correctly
rounded), and a `tl.sum` over 10,240 values has a backend-chosen order. A
strictly sequential sum would be a 10,240-step dependent chain per row.
The hidden norm is therefore defined so that both sides can compute it
exactly, in `hidden_norm_scale` (mtp.rs) and `mtp_hidden_norm_kernel`
(kernels/layer0/hc.py):

1. 1,024 running sums of squares (element `i` goes to lane `i % 1024`),
   then adjacent pairs added until one value is left.
2. `mean = sum * (1 / 10240) + eps`, one multiply and one add.
3. `scale = rsqrt(mean)` by three Newton steps `y = y * (1.5 - 0.5 *
   mean * y * y)` from the seed `0x5F3759DF - (bits(mean) >> 1)`.
4. `x * scale * (1 + w)`, rounded to BF16 with the integer
   round-to-nearest-even of `f32_to_bf16`.

Every step is one IEEE f32 multiply, add or subtract, or integer
arithmetic. The kernel is built with FP fusion off
(`KernelSpec.fp_fusion=False`): its PTX has only `mul.rn.f32`,
`add.rn.f32` and `sub.rn.f32`, which ptxas does not contract. The
contract covers rows whose sum of squares is finite. Compared with the
old host norm the scale differs by up to a few tens of f32 ulps (the sum
order), and some of a row's 10,240 BF16 values differ by one step,
never more. How many depends on the row. The review measured a mean of
2.5 and a maximum of 15 per row. A NumPy recount on 2026-11-10 found a
mean of 1.1 and a maximum of 5 over 80 captured layer-0 stream rows,
and a mean of 3.1 and a maximum of 10 over 64 normal rows scaled by 30.
That applies to every hidden norm, the serial drafter's and prefill
absorbs' included, so drafts change in near-ties. Output ids changed
too. Verification decides every id, but which drafts are accepted sets
the shape of later verify and commit steps, and the target's rounding
depends on that shape. On VM131 two of six solo prompts differ from main
in every mode, both at proven near-ties (results below).

CPU evidence. `tests/test_hc_elementwise_kernels.py` runs the kernel in
the Triton interpreter for M = 1 to 80 over 1 to 16 requests with source
rows that are not the identity, row magnitudes from 1e-30 to 1e17 and
mixed-magnitude rows, and compares bits as integers with a NumPy model of
the host norm. Controls: the output differs from the input, and a wrong
weight or a shifted source row must differ. 32 golden rows of ordinary
magnitude (2^-9 to 2^6) hash to the same SHA-256 in that test and in the
Rust test
`hidden_norm_matches_the_device_kernel_golden_rows`, which ties the
kernel, the model and the Rust host norm together. A second Rust test
checks the scale against the reciprocal root in f64. Mock-driver tests
assert the contract: no multi-row download in a batched decode round,
the norm launch's source buffer, row count and packed first rows for the
absorb and for each chained step, embedding rows as the only row upload,
unchanged acceptance bookkeeping, graph replay across both sources, and
rejection of foreign rows. The layer-0 set builds for sm_80 on CPU with
36 kernels, and the other 35 cubin hashes are unchanged.

`device_multi_rows` refuses a request that was not in the executor's
latest step, whose rows have been overwritten. A handle taken from the
latest step stays valid only until that executor steps again. Callers
take it right after a step and consume it before the next one.

Kernel directories. The layer-0 set has 36 kernels with this unit. A
binary from before it accepts at most 35 and refuses a rebuilt 36-kernel
directory at load ("expected 18..=35 kernels, found 36"). This unit's
binary loads a 35-kernel directory, but an MTP drafter then fails at load
with a rebuild message. Rebuild the directory and the binary together.

**GPU results (VM131, 2026-11-10, PCIe Gen2).** Outputs are not identical
to main. Two of six solo prompts differ in pipe, pipe16 and serial, both
at proven near-ties (`sm80-generate --record-margins`): "Explain how a
hash table handles collisions." diverges at token 43 (old id 3055, new
2583, top1 = top2 = 22.25, gap 0 BF16 steps) and the steam-turbine
prompt at token 71 (old 9664, new 21153, 19.25 vs 19.125, gap 1 step).
In both the runner-up is the old token. That is the near-tie class
accepted for Units RRR and SSS (at most 2 steps and a swapped pair). The
other four prompts are identical. Device tests pass:
`tests/test_hc_elementwise_kernels.py --gpu` 89 PASS (81 norm cases),
`tests/test_gdn_kernels.py --gpu` 89 PASS. Reset PASS. One 16-way window
at `--pp-split 26`: draft 4.48 -> 3.23 ms per round, `multi` download
0.30 -> 0.00 ms. Serving numbers are in `NEXT.md` (Unit DDDD) and
`docs/serving-best.md`. The device tests ran on the earlier three-row
golden set; the 32-row set (2026-11-10) passes in the interpreter and
needs one more `--gpu` run.

**Serial mode is about 1.6% slower, and this unit adds no cost there.**
Measured serial c1 (`--max-batch 1 --pp-overlap-prefill`, MTP 4): commit
binary 167.9 and 167.7, this unit 165.3 and 164.9 tok/s, while pipelined
c1 stayed at 170.0 vs 169.6. The serial round does the same device work
launch for launch: `MtpDrafter` steps with `step_generation_timed`,
downloads its multi rows and stages host-normed rows exactly as before,
and `TwoRankGenerator::verify_round` is untouched. No launch, sync or
download was added. The one change on that path is the host norm, and
the new one is cheaper: 1.5 µs per row against 4.7 µs for the old
sequential sum (desktop, release build, 10,240-wide row), because the
1,024 lane sums vectorize. That saves roughly 25 µs per round.

So the serial loss comes from the workload, not from cost. The changed
norm changes drafts in near-ties and with them the accepted lengths, and
the hash-table prompt, one of the five prompts `decode_c1` cycles
through, now generates a different reply after token 43. Pipelined c1 gets
the same workload change but also loses its multi-row downloads and host
norms (0.2 to 0.26 MB and up to eight host norms per one-request round), which
roughly cancels it. Serial keeps those downloads, so it shows the loss
alone. This explanation is inferred from the code and has not been
measured. Two checks need no code change. First, compare per-prompt
decode tok/s in the two binaries' `decode_c1` JSON: the four prompts with
unchanged replies should match. Second, compare `sm80-generate` serial
runs on the hash-table prompt for ms per round and accepted drafts per
round: ms per round should not rise, and accepted drafts should fall.
Moving the serial drafter onto the device norm would remove its downloads
too, but it is not a small change, so this unit leaves serial on the host
path.

```sh
# Device test, then rebuild the layer-0 set before serving.
python3 tests/test_hc_elementwise_kernels.py --gpu
python3 tools/build_kernels.py --set layer0
```

## Flattened prefill hidden rows (candidate on `2b11946`)

With `--max-batch` greater than 1, `--mtp 4` and `--batched-prefill`, the
target and drafter use the decode path's device row handles when they share
rank 1's CUDA context and the uploaded hidden-norm weight matches the
drafter's host weight. This includes serial flattened steps, the rank-1
overlap worker and the final drain. Rank 1 completes its step before the
drafter reads its scratch rows. A failed absorb tries to synchronize the
drafter stream. If synchronization also fails, rank 1 retains the scratch
allocation and requires a successful fence before a new peer payload is queued or the next step can write
to it. Stream teardown keeps the allocation alive if the read remains
unfenced. Rank 0's PP transfer still follows
`--pp-peer`. At 80 rows this removes 1,638,400 bytes in each direction on
rank 1. The target still runs its prefill head and reads its greedy ids.

Set `SM80_TRACE_MTP_PREFILL_HIDDEN=1` to log the row source and count after the
first successful flattened absorb. The trace runs once per process.

Set `SM80_MTP_PREFILL_HOST_HIDDEN=1` **in the server process environment**
to use the original download, CPU norm and upload on the same executable.
Unset the variable for the candidate. A different CUDA context, including
another context on the same device ordinal, takes the host path. A missing
or different uploaded hidden-norm weight also takes the host path. The public
host-row prefill APIs and prefill without flattening still return or use host
rows. The existing `mtp_hidden_norm` cubin and CPU norm use the same
arithmetic for finite sums of squares. The exact device gate below checks the
new use of that kernel in prefill.

### Local checks

From the candidate worktree root, use the shared toolchain and this
candidate's target directory.

```sh
repo=/home/charrison/Projects/SM80InferrenceEngine
export CARGO_HOME="$repo/.local/cargo" RUSTUP_HOME="$repo/.local/rustup"
export CARGO_TARGET_DIR="$repo/.local/cmp170-async-20261118/hidden-final-target"
export PATH="$CARGO_HOME/bin:$PATH"
unset SM80_MTP_PREFILL_HOST_HIDDEN
cargo test --offline --manifest-path runtime/Cargo.toml --lib batched_mtp_prefill
cargo test --offline --manifest-path runtime/Cargo.toml --lib overlap_prefill
cargo test --offline --manifest-path runtime/Cargo.toml
cargo fmt --manifest-path runtime/Cargo.toml --check
cargo clippy --offline --manifest-path runtime/Cargo.toml --all-targets -- -D warnings
cargo build --offline --release --manifest-path runtime/Cargo.toml --bin sm80-serve
```

The focused mock drives 17 and 63 rows in reverse slot order through both
serial and overlapped flattened serving. It checks transfers, the norm's
source and row maps, shifted embedding inputs, commits and first-round drafts
with a shared context, a second context on the same ordinal and a context
on the other ordinal. It also injects an end-event error after the norm was
queued and checks the stream drain and retry. The mock records CUDA calls
and transfers. The existing Triton interpreter and Rust golden-row tests
cover the arithmetic.

### Exact device comparison

In the operator's approved window, run `hidden-final-target/release/sm80-serve`
twice from a fresh process on the same GPUs. Use the saved serving launch
arguments with `--max-batch` greater than 1, `--mtp 4`, `--batched-prefill`,
`--prefill-chunk 80` and `--pp-overlap-prefill`. Keep all model, kernel,
sampling, prefix-cache and launch options fixed, and use separate logs.
For the host reference set `SM80_MTP_PREFILL_HOST_HIDDEN=1`; for the device
run unset it. A binary built at `2b11946` can also serve as the host reference
when the launcher cannot pass a per-process environment variable. Repeat the
exact checks with `--pp-overlap-prefill` omitted to cover serial flattened
steps. Keep `--pp-peer` the same within each pair.

From the comparison directory, run the same cases against each fresh
server in order. The first long input is `96k:1:greedy`. Keep it visible in
the timings. `--warm` repeats each prompt immediately at the same output cap.

```sh
python3 bench.py --port 18431 --log "$log" --out "$receipt" --tokens 256 --warm \
  8k:{1,2,3,4,5}:greedy 96k:{1,2,3,4,5}:greedy 8k:6:sample 96k:6:sample
```

Compare receipts with the device and host JSON paths as arguments.

```sh
python3 - "$host_receipt" "$device_receipt" <<'PY'
import json, sys

with open(sys.argv[1]) as f:
    host = json.load(f)
with open(sys.argv[2]) as f:
    device = json.load(f)
fields = ("case", "stage", "prompt_tokens", "prompt_ids_sha256", "cached_tokens",
          "completion_tokens", "finish_reason", "token_ids", "text_sha256")
for a, b in zip(host, device, strict=True):
    for field in fields:
        assert a[field] == b[field], (a["case"], a["stage"], field)
print(f"Exact match for {len(host)} requests")
PY
```

For group coverage, run these commands in order on each process. Keep the
two group requests' ranges in each server log so the completion lines can
be matched to their group.

```sh
python3 bench_branches.py --group --no-share --branches 2 --max-tokens 256 \
  --prefix-file ../tf/long-prefix.txt --prefix-chars 33000 --output "$group_no_share"
python3 bench_branches.py --group --branches 2 --max-tokens 256 \
  --prefix-file ../tf/long-prefix.txt --prefix-chars 33000 --output "$group_shared"
```

The two branches must have different prompt token counts so the server's
request completion lines can be matched by
`prompt_tokens` regardless of finish order. Compare each branch's text and
completion count in its receipt and the matching request log's status,
`generated_ids` and `cached_tokens`. Keep the MTP request-round and emitted
token counters from both logs. Compare cold first-content times by matched
case and depth only after the exact checks pass. A numerical difference at
any output position fails this candidate's gate, including a near-tie.

## Unit NN GPU gate (approved window, from `runtime/` on VM131)

Bit-identity first, speed second. The host path of this branch is the
pre-NN computation, so `--pp-peer off` here is the in-binary reference;
existing outputs (e.g. `.local/generation/jj3-*`, the LL/KK runs) are the
cross-binary reference where present. Use the same MoE tuning table as
the outputs being compared (LUT16: `.local/timing/moe-tuning-lut16b.json`
for the 63 ms/round baseline). Do not read timings from the
`--record-margins` runs; the timing pair at the end has no margins.

```sh
CHECKPOINT=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
LONG='Explain in detail how a steam turbine converts heat into electricity, step by step.'
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir $CHECKPOINT \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-tuning ../.local/timing/moe-tuning-lut16b.json --cuda-graph --max-context 4096 \
  --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"
ls ../.local/generation/   # note the pre-NN greedy/MTP4 long-prompt outputs to compare against
# 1. Greedy, long prompt, margins: host path (reference) vs peer path.
$GEN --max-tokens 256 --record-margins --pp-peer off --prompt "$LONG" \
  --output ../.local/generation/nn-greedy-long-host.json || exit
$GEN --max-tokens 256 --record-margins --pp-peer on --phase-timing --prompt "$LONG" \
  --output ../.local/generation/nn-greedy-long-peer.json || exit
# 2. MTP4, same prompt/flags: host vs peer.
$GEN --max-tokens 256 --record-margins --pp-peer off \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/nn-mtp4-long-host.json || exit
$GEN --max-tokens 256 --record-margins --pp-peer on --phase-timing \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/nn-mtp4-long-peer.json || exit
# 3. Peer must be BIT-identical to host for the same flags (stricter than
#    the near-tie rule: only data movement changed).
python3 - <<'EOF' || exit
import json, sys
def ids(p):
    d = json.load(open(p)); return d["prompt_ids"], d["generated_ids"]
for kind in ("greedy", "mtp4"):
    host = ids(f"../.local/generation/nn-{kind}-long-host.json")
    peer = ids(f"../.local/generation/nn-{kind}-long-peer.json")
    print(kind, "peer==host:", host == peer)
    sys.exit(1) if host != peer else None
EOF
# 4. Greedy-vs-MTP4 on the peer path, and against the pre-NN outputs
#    (substitute the existing file names from the ls above; margins runs
#    only, same tuning table).
python3 ../tools/compare_generation.py \
  ../.local/generation/nn-greedy-long-peer.json ../.local/generation/nn-mtp4-long-peer.json \
  --output ../.local/generation/nn-comparison-long-peer.json || exit
python3 ../tools/compare_generation.py \
  ../.local/generation/nn-greedy-long-host.json ../.local/generation/nn-mtp4-long-host.json \
  --output ../.local/generation/nn-comparison-long-host.json || exit
# e.g. python3 ../tools/compare_generation.py ../.local/generation/nn-mtp4-long-peer.json \
#        ../.local/generation/<pre-NN mtp4 long margins output> --output ../.local/generation/nn-comparison-pre-nn.json
# 5. Timing pair (no margins): peer + phase timing, greedy and MTP4.
$GEN --max-tokens 256 --pp-peer on --phase-timing --prompt "$LONG" \
  --output ../.local/generation/nn-greedy-long-timing.json || exit
$GEN --max-tokens 256 --pp-peer on --phase-timing \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/nn-mtp4-long-timing.json || exit
# 6. Host-mode timing control (same binary, snapshot-skip still applies):
$GEN --max-tokens 256 --pp-peer off --phase-timing \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/nn-mtp4-long-timing-host.json || exit
python3 -c "import json; d=json.load(open('../.local/generation/nn-mtp4-long-timing.json')); \
  print('payload', d['payload_mode'], d['payload_transfer']); \
  print('phases_median_ms', json.dumps(d['mtp']['phases_median_ms'], indent=1))"
```

Pass: step 3 prints `peer==host: True` for both kinds (any difference is
a staging bug, not numerics — the kernels and staged bytes are
identical); step 4 matches the pre-NN verdicts (exact, or the known
token-73 `PASS_NEAR_TIE` with the same swapped pair); the peer runs log
`pp peer access: ...=true ...=true` and `pp payload: peer`, and every
`spec` step's `payload_mode` is `peer` with `phases.peer_copy_gpu_ms`
present. Readout vs the 63 ms/round LUT16 baseline: `decode_steady_state`
and `mtp.phases_median_ms` of run 5 against the run-6 host control and
the pre-NN numbers — expected movement is `transfer_ms` ~2.7 ms ->
peer-copy GPU time (well under 1 ms), both ranks' `gpu_ms` down by the
snapshot-copy share of the old ~2.8-3.0 ms unaccounted bucket, and
`commit_*_ms` down from 36 event syncs per round to two stream syncs.
If `pp payload: host ... (fallback: ...)` appears with `--pp-peer on`
failing instead, the probe/enable result on this rig changed — record
it; do not work around it in the window.

## Unit PP: rank-0 staging breakdown and host-row prefetch (CPU-side, not yet GPU-run)

Measured before PP (SM80, long prompt, MTP4, `--cuda-graph
--moe-backend marlin --phase-timing`, round medians): round 49.7 ms,
**rank0_stage 16.9 ms** vs rank1_stage 0.23 ms — the largest single
cost in the round, and rank-0-specific. Rank 0 is the only rank with a
host PLE lookup (n-gram hashing, gather from the ~51 GB memory-mapped
FP8 table, LUT dequant, upload), a host token-embedding gather, and
(at equal shape) the same QSA tables and metadata uploads rank 1
stages in 0.23 ms. On the desktop with a warm page cache the whole PLE
host path is 0.045 ms at 48 tokens (docs/execution.md, Unit U), so the
suspects on VM131 were page faults on the mapped table (51 GB of PLE
shards compete with weight `pread` traffic for ~94 GB of page cache)
and the staging fence.

What PP changes — data movement and scheduling only; staged bytes and
generated ids must stay bit-identical for the same flags:

- **Breakdown.** `StepTiming.stage` (`StageTiming`) splits
  `stage_inputs_seconds` into `embed`, `ple_prefetch`, `qsa`,
  `uploads`, `fence` and residual `other`, next to the existing PLE
  four (`ids/gather/dequant/upload` in `PleTiming`). Host `Instant`s
  only — no extra syncs, collected whether or not `--phase-timing` is
  on. With `--phase-timing`, every step's `phases` gains
  `rank0_stage_detail` / `rank1_stage_detail` (same keys with `_ms`
  suffixes), `mtp.phases_median_ms` carries their medians nested under
  the same names, and each spec round logs a `spec round_stage ...`
  line. The parts sum to `rank*_stage_ms` up to timer resolution.
- **Early ids + non-blocking prefetch.** `stage_inputs` now hashes the
  PLE n-gram ids first and issues `madvise(MADV_WILLNEED)` for every
  PLE table row and embedding row the step will gather, before the
  embedding/embed loop, QSA staging and uploads run — the kernel pages
  the rows in while that host work proceeds. `PleHost::prefetch` is a
  pure hint (out-of-table ids skipped; the gather still reports them).
- **Prefetch during drafting.** `Layer0Executor::prefetch_token_inputs`
  (state-free, stream-free) plus
  `TwoRankGenerator::prefetch_rank0_verify`: `sm80-generate` pages in
  the bonus token's rows right after acceptance, then each draft
  prefix's rows as the drafter produces it (`draft_next_round_with_hook`
  / `draft_after_target_with_hook` in `mtp.rs`). A prefix's n-gram ids
  are exactly the full verify step's ids for those positions, so this
  is exact, not speculative; commit/rollback semantics are untouched
  (a rejected draft only wasted a page-in). Rank 0's gather then runs
  after the ~6 ms draft chain instead of faulting cold.
- **`MADV_RANDOM` for host-tensor files.** After the sequential hash
  pass, mappings of files holding host tensors (PLE shards, the
  embedding shard) now get `MADV_RANDOM` even when the package also
  has device ranges (before, they stayed `MADV_SEQUENTIAL`, so each
  scattered row fault triggered speculative readahead that evicted
  other rows). Device ranges are read with `pread`, not the mappings.
- **No staging fence sync.** `stage_inputs` no longer ends with
  `record_event().synchronize()`. Every upload is on the executor's
  stream ahead of the kernels that read it, so stream ordering makes
  the bytes visible; the pinned staging buffers stay in flight until
  the step-end event sync (which every step path already performs)
  releases them, and nothing host-side reads or rewrites them in
  between. The old fence made the host wait out the uploads — and
  anything else still queued on the stream — before enqueueing any
  kernel. `fence_ms` is reported as null (no fence). Mock evidence: an
  untimed step now records 2 events (start/end) and 179 driver calls
  for layers 0-3 (was 3 and 181); `stage_breakdown_*` asserts no
  `EventSynchronize` between the first upload and the first kernel
  and bit-identical staged PLE rows with and without prefetch.

Expected readout on the next run (medians under
`mtp.phases_median_ms.rank0_stage_detail`): `ple_ids_ms`,
`ple_dequant_ms` and `ple_upload_ms` are microseconds on the desktop
and should stay small; whatever remains large names the culprit —
`ple_gather_ms` still in the milliseconds after prefetch points at
fault latency exceeding the draft-chain cover (next levers: threaded
gather, a bounded pinned host hot-row cache; not the GPU — the table
does not fit), `embed_ms` large is the same story for the embedding
shard, `qsa_ms`/`uploads_ms` large would contradict rank 1's 0.23 ms
and point at driver/PCIe queueing, and `other_ms` large means the
breakdown is missing a part. If `rank0_stage_ms` itself drops by
roughly the whole 16.9 − (remaining parts), the fence wait was the
bill (it was charged inside staging, so pre-PP runs cannot separate
it retroactively).

## Unit PP GPU gate (approved window, from `runtime/` on VM131)

Bit-identity first (against the existing marlin MTP4 output whose
round measured 49.7 ms), then the breakdown. No `--record-margins`
on the timing run.

```sh
CHECKPOINT=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
LONG='Explain in detail how a steam turbine converts heat into electricity, step by step.'
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir $CHECKPOINT \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe \
  --cuda-graph --max-context 4096 \
  --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"
ls ../.local/generation/   # note the existing marlin MTP4 long-prompt output (49.7 ms/round run)
# 1. PP timing run: same flags as the measured baseline plus --phase-timing.
$GEN --max-tokens 256 --phase-timing \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/pp-mtp4-long-timing.json || exit
# 2. Ids must be BIT-identical to the pre-PP output (substitute its name
#    from the ls above): only staging data movement changed.
python3 - <<'EOF' || exit
import json, sys
def ids(p):
    d = json.load(open(p)); return d["prompt_ids"], d["generated_ids"]
new = ids("../.local/generation/pp-mtp4-long-timing.json")
old = ids("../.local/generation/<existing marlin mtp4 long output>.json")
print("pp == pre-pp:", new == old)
sys.exit(0 if new == old else 1)
EOF
# 3. Breakdown readout: which named part of rank0_stage remains?
python3 -c "import json; d=json.load(open('../.local/generation/pp-mtp4-long-timing.json')); \
  m=d['mtp']['phases_median_ms']; print('round_ms', m['round_ms'], 'rank0_stage_ms', m['rank0_stage_ms']); \
  print('rank0_stage_detail', json.dumps(m['rank0_stage_detail'], indent=1)); \
  print('rank1_stage_detail', json.dumps(m['rank1_stage_detail'], indent=1))"
# (stdout of run 1 also has one `spec round_stage ...` line per round.)
# 4. Greedy-vs-MTP4 sanity on the PP binary (margins pair; near-tie rule
#    as in the NN gate, step 4 there).
$GEN --max-tokens 256 --record-margins --prompt "$LONG" \
  --output ../.local/generation/pp-greedy-long.json || exit
$GEN --max-tokens 256 --record-margins \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/pp-mtp4-long.json || exit
python3 ../tools/compare_generation.py \
  ../.local/generation/pp-greedy-long.json ../.local/generation/pp-mtp4-long.json \
  --output ../.local/generation/pp-comparison-long.json || exit
```

Pass: step 2 prints `pp == pre-pp: True` (any id difference is a
staging bug, not numerics — kernels and staged bytes are unchanged);
step 4 matches the known verdicts (exact, or the token-73
`PASS_NEAR_TIE`); step 3 shows `fence_ms` null and the detail parts
summing to `rank0_stage_ms`. Readout vs the 49.7 ms round /
16.9 ms rank0_stage baseline: report `round_ms`, `rank0_stage_ms`
and every `rank0_stage_detail` median, then pick the next lever from
the expected-readout list above. If `ple_gather_ms` is still
multi-millisecond, also record `grep -c . /proc/vmstat` deltas or
`ps -o majflt` for the process around the run if cheap — major faults
confirm the page-cache story before building a hot-row cache.


## Unit SS: draft-only W8A16 lm_head (CPU-side, not yet GPU-run)

The draft head is the only lm_head that changes. Rank 1's verify head,
its BF16 buffer and all target-side GEMMs are untouched; the acceptance
argument above therefore still applies. The MTP JSON records
`draft_head`, `verify_head: "bf16"` and `draft_head_additional_device_bytes` next
to the existing `mean_emitted_per_round`, `decode_tokens_per_second`,
per-step `draft_gpu_ms` and `phases_median_ms.draft_gpu_ms` fields.

The additional device allocation is **636,692,480 bytes** (0.637 GB,
0.593 GiB): 635,699,200 bytes of int8 weights plus 993,280 bytes of
FP32 scales. It replaces no target allocation: the 1,271,398,400-byte
(1.184 GiB) BF16 head remains for verification. The drafter's
`DeviceFootprint.weights` includes the quantized copy before any
quantized buffer is allocated, so the existing free-memory check
covers it. Startup also does one BF16 D2H and one quantized H2D pass;
this is load-time work, not steady-state host traffic.

At four draft steps per round, BF16 rereads 5,085,593,600 bytes of head
weights; W8A16 plus scales reads 2,546,769,920 bytes, saving
2,538,823,680 bytes (2.539 GB, 2.364 GiB) per round. If the head read
dominates as expected, its time should roughly halve. Against the 5.1
ms drafter-GPU baseline, a reasonable unmeasured estimate is **3.0-3.6
ms**, not the 2.55 ms bandwidth-only floor, because the layer, glue
GEMMs, QSA and argmax remain. Acceptance can move either way and must
be measured. The existing argmax scans only 0.497 MB per draft row
(2.483 MB even at five rows), below 0.4% of the int8 head read, so a
fused GEMM/argmax epilogue is not justified yet.

CPU evidence: the Rust quantizer is checked against the NumPy
`np.rint` reference (per-row scales, +/-127 clipping, ties to even and
zero-row scale floor); the Triton interpreter runs `w8a16_gemm`
against NumPy exactly; mock-driver tests check that the target still
launches BF16 with its original head pointer while MTP launches W8A16
with the quantized weight/scale pointers and budgets the additional
bytes. No GPU timing or acceptance result is claimed.

### Unit SS GPU gate (approved window, from `runtime/` on VM131)

Run the same long-prompt MTP4 case with Marlin MoE, CUDA graphs and
phase timing. These are timing runs, so do not add `--record-margins`.
The two generated-id arrays must be **identical**, not merely
`PASS_NEAR_TIE`: only the draft head changes.

```sh
CHECKPOINT=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
LONG='Explain in detail how a steam turbine converts heat into electricity, step by step.'
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir $CHECKPOINT \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe \
  --cuda-graph --max-context 4096 --pp-peer on \
  --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"
$GEN --max-tokens 256 --phase-timing --draft-head bf16 \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/ss-mtp4-long-bf16.json || exit
$GEN --max-tokens 256 --phase-timing --draft-head w8a16 \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/ss-mtp4-long-w8a16.json || exit
python3 - <<'EOF' || exit
import json, sys
runs = {}
for mode in ("bf16", "w8a16"):
    with open(f"../.local/generation/ss-mtp4-long-{mode}.json") as source:
        d = json.load(source)
    runs[mode] = d
    mtp = d["mtp"]
    phases = mtp["phases_median_ms"]
    print(mode, {
        "tok/s": mtp["decode_tokens_per_second"],
        "mean_emitted_per_round": mtp["mean_emitted_per_round"],
        "draft_gpu_ms": phases["draft_gpu_ms"],
        "round_ms": phases["round_ms"],
        "draft_head_additional_device_bytes": mtp["draft_head_additional_device_bytes"],
    })
ids_equal = all(
    runs["bf16"][key] == runs["w8a16"][key]
    for key in ("prompt_ids", "generated_ids")
)
print("w8a16 ids == bf16 ids:", ids_equal)
sys.exit(0 if ids_equal else 1)
EOF
```

Report both tok/s values, mean emitted tokens per round, median drafter
GPU milliseconds and median round milliseconds. Keep the default BF16
unless the W8A16 run passes the exact-id gate and improves end-to-end
tok/s after any acceptance change; a faster drafter alone is not enough
if acceptance falls enough to erase the gain.

## Unit XX: pruned draft vocabulary (CPU-side, not yet GPU-run)

`sm80-generate --draft-vocab FILE.json [--draft-vocab-size N]` builds
the drafter's W8A16 head from only the listed lm_head rows. It
requires `--draft-head w8a16`; there is no BF16 pruned variant (the
BF16 head is rank 1's shared buffer and stays full-size). The file is
a JSON list of token ids, **most frequent first**
(`tools/draft_vocab.py`); `--draft-vocab-size` keeps the first N.
Note: `draft_vocab.py rank` currently writes its ids sorted
ascending, so files produced by it must be re-ranked into frequency
order before `--draft-vocab-size` means "the N most frequent" —
using a whole file (the 32k and 64k runs below) is unaffected by
order except for argmax tie order among kept rows.

Mechanics (`runtime/src/executor/mod.rs`, `kernels/layer0/hc.py`):

- At load, rank 1's BF16 head is downloaded once (as in SS), the
  kept rows are gathered and quantized with the same per-row
  `quantize_w8a16_rows`, and the int8 rows, FP32 scales and an i32
  id map (pruned row -> full token id) are uploaded. The full int8
  draft head is not built when pruned.
- **Row fill.** The `gemv_n32_k128_w4` build loads weight rows
  unmasked in blocks of 32 and dense Marlin's N tile is 128, so the
  pruned row count is a multiple of 128. The rows past the file's ids
  hold the lowest token ids the file lacks (Unit YYYY; the fill rule
  of `tools/draft_vocab.py rank`), so every row is a distinct
  token id that can win the argmax or be drawn as a draft. 32768 and
  65536 need no fill; the 65,545-id serving file gets 119 filled
  rows. (Before Unit YYYY these rows repeated row 0 and could never
  win the argmax, but took `lm_topk` candidate slots after row 0.)
- `lm_argmax` now takes the row count and an optional id map at run
  time (`map_ptr`, `V`, `mapped` arguments; `V` was a 248320
  constexpr). A pruned drafter scans its rows with
  `mapped=1` and the kernel returns `map[argmax]` — the
  full-vocabulary id — so the next draft step's full-vocabulary
  embedding and the verify step only ever see full ids, exactly as
  with the full head. The verify (final) head and the BF16 draft
  head pass `mapped=0` at `V=248320`. **The layer-0 kernels must be
  rebuilt for this unit** (the `lm_argmax` signature changed; see
  the GPU gate). The checked-in `docs/kernels-layer0.manifest.json`
  carries the new arguments but its `lm_argmax` SHA-256 is the old
  build's until the rebuild refreshes it.
- Logits scratch stays full-vocabulary sized; pruned rows pack at
  the pruned stride from its start. `--record-margins` on the
  drafter is rejected with a pruned vocabulary (margins download
  full-width rows; rank 1's margins are unaffected).

Memory (device, replacing the 636,692,480-byte full int8 head; the
1,271,398,400-byte BF16 verify head is untouched in every mode):

| draft head | rows | device bytes | GiB |
|---|---:|---:|---:|
| W8A16 full | 248320 | 636,692,480 | 0.593 |
| pruned 64k | 65536 | 168,296,448 | 0.157 |
| pruned 32k | 32768 | 84,148,224 | 0.078 |

(Pruned bytes are rows x (2560 int8 + 4 scale + 4 id map), rows
filled up to a multiple of 128.) The drafter's
`DeviceFootprint.weights` budgets exactly the pruned bytes.

Expected effect, unmeasured: each draft launch reads the head once
— 0.636 GB full, 0.168 GB at 64k, 0.084 GB at 32k — over 4 head
launches per round (one absorb step plus three decode steps at
MTP4), saving ~1.87 GB/round at 64k and ~2.21 GB/round at 32k. If
the head GEMV time scaled purely with bytes, the 4.17 ms SS drafter
would shed up to ~1 ms; in practice the MTP layer, glue GEMMs, QSA
and launches remain, so expect **drafter GPU ~3.2-3.7 ms at 64k**
(round ~26.9 -> ~26.0-26.4 ms) and a little less at 32k, *if*
acceptance holds. Acceptance is the real variable: held-out coverage
of the model's own outputs measured 98.9 % at 64k and 97.1 % at 32k
(docs/hillclimb-decisions.tsv, E10-draftvocab); a target token
outside the kept set cannot be drafted, truncating acceptance at
that slot. Emitted ids cannot change beyond the near-tie rule: the
verify head is untouched, and a pruned drafter only changes which
drafts are proposed (round splits can still shift near-ties in the
target's own batch-shape numerics, as with any draft change).

CPU evidence: `DraftVocab` validation/fill and the
gather+quantize helper against exact expected values
(`runtime/src/executor/tests.rs`); mock-driver tests that a pruned
drafter budgets `device_bytes`, launches the GEMV at the pruned N
with the gathered buffers and the argmax with the id map on every
draft step, rejects full/pruned head mismatches, and that the final
head still launches BF16 at the full vocabulary with an unmapped
argmax; Triton-interpreter checks of gathered-row W8A16 GEMM vs
NumPy and of mapped `lm_argmax` (including a tie with row 0 and the
NaN rule) in `tests/test_head_kernels.py`; CLI parsing tests for
the vocab file. No GPU timing or acceptance result is claimed.

### Unit XX GPU gate (approved window, from `runtime/` on VM131)

Paired MTP4 long-prompt runs, full vs 64k vs 32k, same binary and
flags. The layer-0 kernels must be rebuilt first (`lm_argmax`
changed signature); without the rebuild the executor rejects the
stale manifest at load. Draft-id files: the ranked
`../.local/draft-ids-*.json` on VM131 — substitute the actual 32k
and 64k file names (`ls` first). Timing runs carry no
`--record-margins`; the id comparison runs add it, so read ids from
the margins pair and timings only from the timed runs. Emitted ids
must pass `tools/compare_generation.py` native-vs-native: exact, or
`PASS_NEAR_TIE` under the both-runs-gap/same-pair rule at the first
divergence (a pruned drafter changes drafts, so round splits — and
with them near-ties — can move; an exact-id failure with a wide gap
is a bug).

```sh
cd .. && python3 tools/build_kernels.py --set layer0 --out build/kernels/layer0 || exit
cp build/kernels/layer0/manifest.json docs/kernels-layer0.manifest.json
ls .local/draft-ids-*.json   # note the 32k and 64k ranked files
cd runtime
CHECKPOINT=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
LONG='Explain in detail how a steam turbine converts heat into electricity, step by step.'
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir $CHECKPOINT \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe \
  --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json \
  --cuda-graph --max-context 4096 --pp-peer on \
  --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"
IDS64=../.local/draft-ids-<64k>.json   # substitute from the ls above
IDS32=../.local/draft-ids-<32k>.json
# 1. Timing triplet (phase timing, no margins), interleaved order.
$GEN --max-tokens 256 --phase-timing --draft-head w8a16 \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/xx-mtp4-long-full.json || exit
$GEN --max-tokens 256 --phase-timing --draft-head w8a16 --draft-vocab $IDS64 \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/xx-mtp4-long-vocab64k.json || exit
$GEN --max-tokens 256 --phase-timing --draft-head w8a16 --draft-vocab $IDS32 \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/xx-mtp4-long-vocab32k.json || exit
$GEN --max-tokens 256 --phase-timing --draft-head w8a16 \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/xx-mtp4-long-full2.json || exit
# 2. Margins pair for the id gate (full vs 64k; repeat for 32k if wanted).
$GEN --max-tokens 256 --record-margins --draft-head w8a16 \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/xx-mtp4-long-full-margins.json || exit
$GEN --max-tokens 256 --record-margins --draft-head w8a16 --draft-vocab $IDS64 \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/xx-mtp4-long-vocab64k-margins.json || exit
python3 ../tools/compare_generation.py \
  ../.local/generation/xx-mtp4-long-full-margins.json \
  ../.local/generation/xx-mtp4-long-vocab64k-margins.json \
  --output ../.local/generation/xx-comparison-64k.json || exit
# 3. Readout: tok/s, acceptance, drafter GPU ms, round ms per variant.
python3 - <<'EOF' || exit
import json
for name in ("full", "vocab64k", "vocab32k", "full2"):
    d = json.load(open(f"../.local/generation/xx-mtp4-long-{name}.json"))
    m, p = d["mtp"], d["mtp"]["phases_median_ms"]
    print(name, {
        "tok/s": m["decode_tokens_per_second"],
        "mean_emitted_per_round": m["mean_emitted_per_round"],
        "mean_accepted_drafts": m["mean_accepted_drafts"],
        "draft_gpu_ms": p["draft_gpu_ms"],
        "mean_draft_gpu_ms_per_round": m["mean_draft_gpu_ms_per_round"],
        "round_ms": p["round_ms"],
        "median_round_ms": m["median_round_ms"],
        "draft_vocab": m["draft_vocab"],
        "draft_head_bytes": m["draft_head_additional_device_bytes"],
        "verify_head": m["verify_head"],
    })
EOF
```

Pass: step 2 is exact or `PASS_NEAR_TIE` with the known swapped-pair
shape; every run reports `verify_head: "bf16"` and the pruned runs
report `draft_vocab.ids`/`rows` matching the files (`rows` a
multiple of 128; the key was `padded_rows` before Unit YYYY). Readout vs the full runs (two controls,
SS-era reference: round ~26.9 ms, drafter GPU ~4.2 ms at the WW
merge): adopt a pruned size only if its tok/s beats both full
controls — i.e. the drafter saving survives its acceptance change
(`mean_emitted_per_round`); report all four numbers per variant.
If the 32k file's order is sorted rather than frequency-ranked,
also try `--draft-vocab $IDS64 --draft-vocab-size 32768` only after
confirming the 64k file is most-frequent-first; otherwise that run
measures the wrong 32k subset.
