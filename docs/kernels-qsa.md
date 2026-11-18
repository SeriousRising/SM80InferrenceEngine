# QSA layer (layer 3, 7, ...): reference, package, kernels and launch plan

Status 2026-11-01: NumPy and Rust references match the vLLM capture and each other. The sm_80 kernels compile AOT, match the reference under Triton's CPU interpreter, and passed the JIT `--gpu` check on SM80. Unit T wires the launch plan into the range executor (layers 0-3 in one step, mock-tested); the native step has not run on a GPU yet.

## Algorithm (recovered vLLM `models/qwen4_exp/nvidia/`)

Per token, after the usual HC combine and attention mix (`x` = block input, BF16):

1. `qsa.py:516-534`, `fused_qk_norm_rope.py`: `qkv_proj(x)` gives, per head of 24, Q (256) then the output gate (256), then K and V (2 KV heads × 256). Q and K get a Gemma RMSNorm (rounded to BF16) and NeoX RoPE on lanes 0..63 (θ = 1e7, BF16 cos/sin table). K and V go to the paged main cache.
2. `indexer_qsa.py:258-345`, `ops/qsa_pre_indexer.py`: `index_qk_proj(x)` gives 4 indexer Q heads and one raw key (128 each). Each Q head gets a Gemma RMSNorm and RoPE. The raw key goes to an 8-row ring at `position % 8`. When `position % 4 == 3`, the four raw keys of the group are averaged (float32, stored as BF16), RMSNormed, roped at the group's first position, and written as compressed block `position / 4`.
3. `ops/qsa_indexer.py`: score each visible block (`(position+1)/4` of them) as `Σ_heads relu(q_h · k_block)`. Take the top 512 blocks (2048 tokens), expand each to its 4 tokens, and append the open group's causal tail. When at most 512 blocks are visible this selects every position `0..=position`.
4. `ops/qsa.py:31-235`: online-softmax GQA (12 query heads per KV head, scale 1/16) over the selected positions. The result is rounded to BF16, multiplied by `sigmoid(gate)` in float32, then `o_proj`. HC combine and MoE follow as in layer 0.

Rollback needs no QSA state: rows written for rejected tokens are rewritten when those positions recur, and nothing reads beyond a token's own position. The ring holds 8 = 4·ceil((4+S)/4) rows, which covers one speculative step.

## References and vLLM agreement

- `tools/reference_qsa.py`: float32 NumPy reference. It reuses the layer-0 HC/MoE code, stores caches BF16-rounded, and uses BF16 cos/sin like vLLM.
- `tools/compare_qsa.py CAPTURE_DIR`: teacher-forced replay of `layers0-3-20261101`. Each step's caches are rebuilt from the rows earlier steps wrote; the capture records only each step's written rows. Before each step the tool checks that every needed position, open-group ring row and compressed block is present. All 9 steps are complete because every MTP draft was accepted: positions and slots are contiguous (27 prefill + 8×5). The report is in `.local/captures/compare-qsa.json`.

Reference vs vLLM, capture-wide over prefill and the 8 decode steps:

| Output | p99 | max | max \|vLLM\| |
|---|---:|---:|---:|
| indexer input `projected_qk` | 0.0087 | 0.024 | 5.2 |
| query (normed, roped) | 0.012 | 0.066 | 11.8 |
| key / value | 0.013 / 0.0038 | 0.025 / 0.011 | 5.6 / 4.0 |
| output gate | 0.0079 | 0.019 | 4.6 |
| KV cache rows written | 0.016 | 0.031 | 5.6 |
| indexer ring rows / compressed rows | 0.016 / 0.016 | 0.031 / 0.016 | 4.8 / 3.4 |
| gated attention (before o_proj) | 0.0012 | 0.0093 | 1.3 |
| same, on vLLM's own Q/gate/KV | 0.0008 | 0.0053 | 1.3 |
| attention output (o_proj) | 0.0016 | 0.0053 | 0.95 |
| layer output streams | 0.00035 | 0.0084 | 5.1 |
| pending block (MoE) | 0.00033 | 0.00076 | 0.11 |
| pending injection | 0.090 | 0.097 | 27.5 |
| router weights (shared experts) | 0.0022 | 0.0025 | 0.36 |

Errors stay within one or two BF16 ulps of the stored values. Selected indices match vLLM exactly on all 67 tokens. The capture never exceeds 67 positions, so the over-budget top-k path (more than 2,048 positions) is untested against vLLM; only synthetic tests cover it. Router sets: 57 of 67 tokens match, and the other 10 are exact ties in vLLM's BF16 logits. There are no non-tie mismatches.

- `runtime/src/reference/qsa.rs`: the Rust CPU reference from a `qsa_decode` package. `cargo run --release --bin qsa-compare -- --package layer3.qep --cases qsa-cases.npz` replays the same nine steps from `compare_qsa.py --export-cases`. Rust vs NumPy max abs error: gated attention 3.5e-4, o_proj 3.8e-5, pending injection 1.2e-4, streams 1.4e-6. Selection and router sets are identical on every step.

## Package (`shape qsa_decode <layer> 1 16 4`)

`tools/export_package.py --layer 3` writes 22 tensors (1.56 GB). The HC and MLP tensors are the same as layer 0's (no W8A16 copy). The attention tensors are:

| Tensor | Shape | Notes |
|---|---|---|
| `self_attn.qkv_index_proj.weight` | BF16 `[13952,2560]` | `concat0` of `q_proj` (per head Q then gate), `k_proj`, `v_proj`, `indexer.index_qk_proj`: one GEMM |
| `self_attn.q_norm.weight`, `k_norm.weight` | BF16 `[256]` | Gemma (1 + w) |
| `self_attn.indexer.q_layernorm.weight`, `k_layernorm.weight` | BF16 `[128]` | Gemma |
| `self_attn.o_proj.weight` | BF16 `[2560,6144]` | |

Required states are `qsa_key`/`qsa_value` BF16 `[262144,2,256]`, `qsa_index_ring` BF16 `[8,128]`, `qsa_index_compressed` BF16 `[65536,128]`, `hc_streams` and `position`. The paged states use layout tag `qsa-paged-v1`: positions grouped into 64-position pages through the request's page table; compressed block `b` sits in page `b/16`, row `b%16`. Required tolerances are `layer_output`, `qsa_attention`, `hc_pending` and `logits`. RoPE θ, rotary width (64) and the 2,048-token budget are not stored in the package; `config_sha256` pins them (`ROPE_THETA`, `ROTARY_DIM`, `INDEX_TOPK` in `runtime/src/reference/qsa.rs`). The packed selection buffer is `[T, 2052] i32` scratch, not a state.

## Kernels (`tools/build_kernels.py --set qsa`, `kernels/qsa/qsa.py`, manifest `docs/kernels-qsa.manifest.json`)

| Kernel | Grid | What | Regs / smem |
|---|---|---|---|
| `qsa_qk_norm_rope_cache` | `(M, 28)` | Q norm+RoPE → `Query`; K norm+RoPE and V → paged KV cache | 25 / 16 B |
| `qsa_index_prep` | `(M, 5)` | 4 indexer Q heads norm+RoPE; per token: ring write, and the compressed key when it closes a group | 32 / 8 B |
| `qsa_index_ring_write` | `(M)` | long-prefill-only deferred raw-key ring write after every index-prep program completes | 25 / 0 |
| `qsa_index_scores` | `(M, cdiv(maxvisible, 64))` | block scores; launched only when some row sees more than 512 blocks | 80 / 20 KiB |
| `qsa_select` | `(M)` | packed selection; dense fast path, else the 512th-largest key (a radix search over the row, or over a few candidates at depth, see below), then compaction in block order (ties go to the lower block). `BLOCK` 4096, 32 warps | 58 / 2 KiB |
| `qsa_attention` | `(M, 2)` | split-free GQA, writes the gated BF16 output | 255 / 40 KiB |
| `qsa_attention_split` + `qsa_attention_merge` | `(M, 2, splits)`, `(M, 24)` | split-K partials (float32 + log2-sum-exp), then merge + gate | 255 / 40 KiB, 64 / 0 |

Rounding follows vLLM: BF16 after RMSNorm, per-op BF16 rounding in the indexer RoPE, a BF16 pooled mean, BF16 P for the PV MMA, and BF16 attention output before the float32 gate. The index-prep program for a group-closing token reads group members inside the step from `qkv` and older members from the ring. With at most 5 tokens per request, a ring row written this step never aliases one being read. Long prefill uses the `prefill` index-prep build with ring writes disabled and launches `qsa_index_ring_write` afterward, so older groups finish before any ring row is replaced. All builds have zero Triton scratch and ≤ 48 KiB shared memory, and pass the PTX parameter-count check. The attention kernels sit at 255 registers with no spills.

### `qsa_select` at depth (Unit QQQQ)

The row's 512 best blocks are the blocks with a key above a cutoff key `T`, plus the lowest-numbered ties at `T`. A key is the score's bits reordered so integer order equals float order, with -0.0 equal to 0.0. Three regimes, by the row's visible blocks:

| Visible blocks | How `T` is found | Passes over the score row |
|---|---|---|
| at most 512 | not needed: every position is selected | 0 |
| 513 to `PREFILTER_MIN` - 1 | direct: a radix search over the row, one key bit per pass, then one pass counting keys above `T` | 34 (32 + count + compaction) |
| `PREFILTER_MIN` and more | prefilter, below | 3, plus 32 passes over `visible / SELECT_GROUP` maxima and 33 over the candidates |

The prefilter, for one row:

1. **Pass A** writes the largest key of every group of `SELECT_GROUP` consecutive blocks to the row's scratch.
2. **Lower bound.** `floor` is the 512th largest group maximum (the same radix search, over the maxima). At least 512 blocks have a key of `floor` or more, so `T >= floor`.
3. **Pass B** counts the blocks with a key of `floor` or more and copies their scores, in block order, into the row's candidate area.
4. **Cutoff.** `T` is the 512th largest candidate, and the count of keys above `T` is taken over the candidates. Every block at or above `T` is a candidate, so both equal what the direct search finds on the whole row.
5. **Pass C** is the compaction the direct path uses, unchanged.

If pass B counts more blocks than `SELECT_CANDIDATES` (many blocks tie at `floor`), the row uses the direct search instead. The output is the same for every input and every choice of the three constants; only the time changes. With fewer than 512 groups `floor` is the lowest key and every block is a candidate.

| Build constant | Value | Meaning |
|---|---:|---|
| `BLOCK` | 4096 | scores per loop iteration, with 32 warps (it was 1024 and 4 warps) |
| `SELECT_GROUP` | 16 | blocks per group maximum; must divide `BLOCK` |
| `PREFILTER_MIN` | 16384 | visible blocks (65,536 positions) from which the prefilter runs |
| `SELECT_CANDIDATES` | 8192 | candidate capacity; 512 groups of 16 fit exactly when no group maxima tie |

At 185,000 positions (46,250 blocks, 12 iterations a pass) the direct search runs 408 loop iterations and the prefilter 101: 12 each for passes A, B and C, 32 for the 2,891 group maxima and 33 for the candidates (66, so 134 in all, when more than 4,096 blocks are candidates).

**Scratch.** `scratch_ptr` and `scratch_stride` address one float32 row per program: `SELECT_CANDIDATES` candidate scores, then one maximum per group (`ceil(max_context / 4 / SELECT_GROUP)`). The executor owns one buffer of 80 rows (`QsaScratch::select_scratch`, 3.75 MiB at 262,144 positions, counted in `qsa_scratch`), shared by its QSA layers because each select finishes before the next starts. It is allocated at load, so CUDA graphs capture a fixed pointer. `SELECT_GROUP` and `SELECT_CANDIDATES` size it, so the executor refuses a build whose manifest has other values (`KERNEL_CONSTANTS`), and refuses a set built before this unit by its argument list. A program reads only entries it wrote in the same launch.

**Barriers.** Passes A and B store to the scratch and the next loop loads those entries from other warps. Triton orders nothing between a store and a later load, so each pass is followed by `tl.debug_barrier()` (two more `bar.sync` in the PTX than without them). The CPU interpreter runs a program as one thread and cannot show this; `tests/test_qsa_kernels.py --gpu` does.

`tests/test_qsa_kernels.py` runs these specializations under `TRITON_INTERPRET=1` with a numpy-backed tensor shim. It patches the 3.7.1 interpreter's BF16 `tl.dot`, which multiplies raw bits. The test uses two requests, shuffled physical pages and uneven steps (5/3, 5/5, 2/5, …). It checks K/V cache rows, the ring (exact), compressed rows, Q, the selection (exact) and the gated attention against the reference (max 0.03, about 2 BF16 ulps). It also checks split+merge against direct (identical), and `qsa_select` against `select_blocks` (exact) on 32 rows of different depth in one launch, then again in reverse order on the used scratch: every regime, depths at and around 512 blocks, `PREFILTER_MIN`, group and `BLOCK` boundaries and 262,144 positions, with random, all-equal, tied-at-the-cutoff, negative, signed-zero and infinite scores, and rows whose candidates overflow. The scratch contents show which path each row took and that nothing else was written. The T=80 prefill case checks that index prep leaves the ring unchanged and the deferred write matches sequential 5-token chunks exactly. It needs Triton; run it with `.local/triton-venv/bin/python -m unittest tests.test_qsa_kernels` (Triton 3.7.1, matching the image).

## Launch plan (`runtime/src/executor/qsa.rs`)

`plan(&QsaStep)` returns the ordered ops for one layer step. Short contexts get 28 launches; contexts over 2,048 positions add `qsa_index_scores`; a step without splits drops the merge.

1. HC combine, then the attention mix (norm, down/inject GEMM, 2 copies per token, low-rank SiLU, up GEMM, gated mix).
2. `qkv_index_proj` GEMM (N=13952), then `qsa_qk_norm_rope_cache`, `qsa_index_prep`, `qsa_index_ring_write` (long prefill only), optionally `qsa_index_scores`, then `qsa_select` (scores, selection and the select scratch).
3. `qsa_attention`, or `qsa_attention_split` + `qsa_attention_merge`, then the `o_proj` GEMM.
4. HC combine, the MLP mix, and the layer-0 MoE sequence.

The layer-0 kernels are reused unchanged. `default_splits` sizes split-K so a small batch still issues about 128 programs; this is an untuned heuristic. `plan` stays pure for tests; `attention_ops` is its attention section (qkv/indexer GEMM through o_proj). The range executor (`runtime/src/executor/mod.rs`, Unit T) runs its own HC/MoE launches for a QSA layer and interprets `attention_ops`, resolving each buffer to its scratch, step metadata and per-slot caches, and routing both GEMMs through `--gemm`. It hash- and ABI-checks the QSA kernels from their own directory (`--qsa-kernels`), uploads the BF16 cos/sin table from the Rust reference's `rope_cos_sin`, and stages positions, request slots and an identity page table per step (slot `s` owns pages `s*P..(s+1)*P`). Mock tests cover the plan's golden launch lists, the executor's 0-3 launch list (`hybrid_step_runs_layers_0_to_3_with_the_qsa_attention_section`), operand/ABI/dtype agreement for every launch, shape rejection, cubin tamper detection, and commit without cache copies. See docs/execution.md "Unit T" for the window commands.

### Grid-stride score experiment

At a 262,144-position capacity, the decode graph launches 1,024 score CTAs per row as soon as any row needs top-k. Around 8k, 96k and 185k positions, only about 32, 375 and 723 of those CTAs score a tile. The [November 16 eager profile](../baselines/2026-11-16-depth-kernels.json) measures score growth from 0.069 to 0.406 ms per rank per verify step on rank 0. It uses the visible grid, so measuring that grid inside a graph provides a control for the additional cost of the fixed launch.

Each tile goes to the CTA whose index is the tile number modulo the grid width. A working CTA reads the query once and visits its tiles in increasing order. The candidate uses the same 64-block BF16 MMA tile, FP32 ReLU and head sum, page addressing, and live-lane stores as the reference. The selector consumes the same FP32 scratch layout and packs ties in lower-block order. A smaller grid reduces empty CTAs at short depth. At depth, it trades tile parallelism for query reuse and loop overhead. In the offline SM80 build, the reference uses 80 registers per thread and the candidate uses 110. Both use 20 KiB of shared memory per CTA and have zero local memory. Measure device score-bit parity and speed on each card.

Run each card separately with the serving image. If the container exposes only one card, pass `--device 0` inside it.

```sh
docker run --rm --gpus '"device=0"' --entrypoint /opt/v/bin/python -v "$REPO:/repo" -w /repo "$IMAGE" \
  tools/bench_qsa_score_grid.py --device 0 --depths 8000 96000 185000 \
  --shapes 1x1 1x5 3x5 --caps 64 128 256
```

The JSONL reports microseconds per score launch, score plus select pair, and standalone select. `fixed` uses 1,024 tiles per row. `visible` uses the eager grid for that depth under the same CUDA graph timing. `capN` uses the candidate with N CTAs per row. `1x5` is single-request MTP4 verification and `3x5` fills the production three-request MTP4 bucket. All arms share the BF16 query, compressed cache, positions and page table. The harness uses Triton JIT and checks score bits, packed indices, and untouched masked locations before timing. Each sample uses CUDA events around one graph replay, with 50 phase repetitions in the graph by default. Arm order reverses over eight rounds. The results represent repeated access to one layer's inputs in isolation. Use native graph timing to measure the whole decode step.

The default fixtures are synthetic. To replay a captured single-request decode step, pass `--capture-dir DIR --checkpoint CHECKPOINT --capture-step decode_000007`. The loader replays recorded compressed-key writes by logical block and reconstructs index Q from the captured projection and checkpoint norm. It requires complete visible compressed history. The CPU interpreter matched the packed output at positions 62–66 for layer 3 in `layers0-3-20261101` and layer 27 in `rank1-20261102/rank24` (`--capture-layer 27`). Both captures are below the serving score threshold and produce correctness reports only. The local longer capture lacks 200 of the first long decode step's 605 visible compressed blocks. For a complete over-budget capture the harness times the score and select arms and reports captured token-set agreement separately, since vLLM's score arithmetic and cutoff ties can differ.

To attach a chosen cap to a native experiment, build a separate QSA directory in the same image.

```sh
docker run --rm --entrypoint /opt/v/bin/python -v "$REPO:/repo" -w /repo "$IMAGE" \
  tools/build_kernels.py --set qsa --qsa-score-cap 128 --out .local/qsa-cap128
```

In the native benchmark command, replace `--qsa-kernels build/kernels/qsa` with `--qsa-kernels .local/qsa-cap128`. Keep the other serving flags, including `--cuda-graph` and `--max-context 262144`. The manifest keeps the eight runtime arguments and supplies the new grid and cubin under `qsa_index_scores`. This directory uses the fixed cap for every score launch, including eager decode and prefill. Measure prefill separately from graph replay. To roll back, launch the original command with `--qsa-kernels build/kernels/qsa` or the exact prior QSA directory.

## GPU window steps (not run)

```sh
# CPU, before the window: build the QSA cubins in the serving image. Its cubin bytes and hashes differ
# from the local build recorded in docs/kernels-qsa.manifest.json; the executor checks each cubin
# against the manifest.json written beside it by this build, and the argument lists and constants
# against its own. Rebuild after any change to kernels/qsa/qsa.py or the qsa_select build constants.
docker run --rm --entrypoint /opt/v/bin/python -v "$REPO:/repo" -w /repo IMAGE \
  tools/build_kernels.py --set qsa --out build/kernels/qsa
# In the window (one GPU, seconds): the kernel checks on real sm_80 MMA numerics.
docker run --rm --gpus '"device=0"' --entrypoint /opt/v/bin/python -v "$REPO:/repo" -w /repo IMAGE \
  tests/test_qsa_kernels.py --gpu
```

## Unverified and known limits

- The QSA kernels passed `tests/test_qsa_kernels.py --gpu` on SM80 (JIT builds; selections and cache writes exact, worst abs errors q 0.022, attention 0.014, k_cache 0.031). The AOT cubins and the native layer step have not been compared with the capture yet. The `--gpu` check uses JIT builds of the same source and constexprs, not the AOT cubins.
- The over-budget path is unverified against vLLM: no capture reaches 2,049 positions. vLLM's `persistent_topk` order is not reproduced (it does not change the attention), and at fp32 near-ties native and vLLM can pick different blocks.
- `qsa_select` on the GPU (`baselines/2026-11-15-decode-depth.json`): the direct search with `BLOCK` 1024 and 4 warps took 1.705 ms per 5-row launch at 185,000 positions; with `BLOCK` 4096 and 32 warps 0.659 ms. The direct search reads the score row 34 times. The prefilter (group 16, 8192 candidates) takes 0.138 / 0.124 / 0.239 / 0.223 ms at 65,536 / 96,000 / 185,000 / 262,000 positions on random scores (`tools/bench_qsa_select.py`, GPU 0 beside the live server); below about 65,000 positions the direct search is faster, which is where `PREFILTER_MIN` sits. Rows whose candidates overflow cost the prefilter plus the direct search (0.61 ms at 185,000). `tests/test_qsa_kernels.py --gpu` passed three times on the two cards with these constants (and four times with the first ones); the numbers are in `baselines/2026-11-15-decode-depth.json`. Real score rows are not random: if the best blocks cluster in few groups the candidates grow, up to the capacity; the end-to-end run is the check. Scores containing NaN are ordered by their bits in every regime; one NaN pattern (all ones, the lowest key) is in the test because the first version of the prefilter lost it in the group maxima and then wrote past the selection row (found in review). The device scores are sums of ReLU outputs, so they are never negative.
- Attention uses 255 registers per thread with 4 warps, and `default_splits` is untuned.
- The cos/sin table is computed in f32 by Rust and NumPy (`powf`/`cos`). vLLM computes it in torch; BF16 rounding can differ in rare lanes.
