# HY4 MLA and IndexPool on SM80

These single-sequence CUDA Driver primitives implement the attention equations in Transformers PR 50903 at commit `0522432a32b2e89b0020fe28e8ffed350992b561`. The target has 32 indexed heads, 64 sliding heads, 512 latent channels, 192 unrotated query channels, 64 rotary channels and 256 value channels. IndexPool has 16 query heads of width 128. Its original FP32 value/gate projections, positional bias and output normalization gain are preserved. [Pinned model source](https://github.com/huggingface/transformers/blob/0522432a32b2e89b0020fe28e8ffed350992b561/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py).

## Build and run

From the repository root, use an offline CUDA toolkit with `nvcc` on the path or pass `--nvcc /path/to/nvcc`. Building needs Python and the toolkit. Numerical tests additionally need NumPy. The explicit device command needs an SM80 and the CUDA driver. The runner defaults to a dry run.

```sh
python3 tools/test_hy4_mla.py --build --pack .local/hillclimb-hy4/mla
python3 -m unittest discover -s tests -p test_hy4_mla_contract.py -v
python3 tools/test_hy4_mla.py --cpu --json .local/hillclimb-hy4/mla/cpu.json
python3 tools/test_hy4_mla.py --execute --device 0 --json .local/hillclimb-hy4/mla/device-seeded.json
```

Add `--checkpoint /path/to/checkpoint` to use genuine attention weights from layers 0 and 2 with deterministic projected activations. The fixture reads the model config, tensor index and the shard containing these layers. A complete PyTorch capture can also supply every input and the expected outputs to a device host running a different NumPy version.

```sh
# Use the Python environment with the pinned Transformers revision installed.
python -I tools/test_hy4_mla_pinned.py --cpu --checkpoint /path/to/checkpoint \
  --capture .local/hillclimb-hy4/mla/checkpoint-v3.npz \
  --json .local/hillclimb-hy4/mla/checkpoint-pytorch.json
python3 tools/test_hy4_mla.py --execute --pinned-capture .local/hillclimb-hy4/mla/checkpoint-v3.npz \
  --json .local/hillclimb-hy4/mla/checkpoint-device.json
```

The pinned runner checks the installed modeling file SHA-256, forces CPU tensors, and calls the upstream RMSNorm, rotary, pooling, selection, K/V expansion and eager attention functions. `-I` isolates the installed Transformers dependencies from this repository's `kernels` Python package. Generate a seeded capture by omitting `--checkpoint`.

The v3 NPZ contains the exact activation/weight bits, token positions and upstream FP32 inverse frequencies. It also stores every independent NumPy stage and the direct PyTorch phase, query, prepared/expanded K/V, index keys and eager output. Replay verifies array layouts, input/output hashes and each stored stage digest. Passing `--checkpoint` additionally verifies the captured weights against the local shards. The JSON records the archive digest, per-model input digests and NumPy version. The auxiliary page/ring and boundary tests construct their own inputs.

To stage the standalone runner on another host, copy the built pack, the NPZ and the files in this archive. Extract the archive and run its `tools/test_hy4_mla.py` with `--pack /path/to/pack --pinned-capture /path/to/fixture.npz`. The optional `tools/export_package.py` listed here enables runs that also open checkpoint shards.

```sh
tar -cf .local/hillclimb-hy4/mla/device-source.tar \
  kernels/__init__.py kernels/hy4_mla_cuda/pack.py tools/_cuda_test_common.py \
  tools/test_hy4_mla.py tools/test_hy4_mla_reference.py tools/test_hy4_mla_device.py \
  tools/export_package.py
```

The JSON reports absolute/relative checks and strict ordered-BF16 ULP checks separately. Every BF16 stage includes its maximum ULP distance, count above one, bit mismatch count and worst pair. Sign changes through zero use the same ordering as other pairs. A failed gate returns status 1 **after** writing the receipt. The eager-versus-absorbed fixture exceeds the one-ULP envelope. A complete receipt with `passed=false` records a numerical failure. A Python exception before a receipt is a harness failure.

The production gain contract is `checkpoint_fp32`. Transformers' BF16 loading convention can truncate the trained `compressed_indexer.key_norm.weight`. The pinned CPU runner also evaluates the HF-cast contract on 2,056 projected token keys and records its paired ULP counts and its difference from native FP32 gain. The CUDA runner checks an analytic non-unit gain whose low FP32 bits change 64 of 128 BF16 channels. Captures used for target comparisons retain the checkpoint gain.

## Ordered resident fidelity

The optional `mla_fidelity` pack uses the same bounded cache, selection and scratch as the eager resident path. It uses FP32 phases with high-precision sine and cosine, ordered normalization, a native FP32 four-slot IndexPool softmax, and the measured oneDNN BF16 dot-product order for K/V expansion. Single-position expansion uses 16 paired lanes. Multi-position expansion accumulates the odd and even members of each pair in that order. The four-slot exponential follows the pinned ATen SLEEF 3.8 u10 implementation. [License](LICENSE-SLEEF.txt).

```sh
pack=.local/hillclimb-hy4/native-packs-12.9
data=.local/hillclimb-hy4/mla
targets=.local/hillclimb-hy4/mla-fidelity
python3 tools/test_hy4_mla_fidelity.py --build --pack "$pack/mla_fidelity"
python -I tools/test_hy4_mla_pinned.py --cpu --fidelity-boundaries "$data/checkpoint-v3.npz" \
  --capture "$targets/checkpoint-boundaries.npz"
OMP_NUM_THREADS=4 python3 tools/test_hy4_mla_fidelity.py --cpu \
  --pinned-capture "$data/checkpoint-v3.npz" --boundaries "$targets/checkpoint-boundaries.npz" \
  --json "$targets/cpu-checkpoint.json"
python3 tools/test_hy4_mla_fidelity.py --execute --device 0 --base-pack "$pack/mla" --pack "$pack/mla_fidelity" \
  --pinned-capture "$data/checkpoint-v3.npz" --boundaries "$targets/checkpoint-boundaries.npz" \
  --json "$targets/device-checkpoint.json"
```

Repeat with the seeded v3 capture and its matching boundary file. The host replay compiles the same arithmetic with a C++17 compiler and OpenMP. The device replay needs the source bundle above plus `tools/test_hy4_mla_fidelity.py`, the base and ordered cubins, and the captures. For an offline rebuild also copy `fidelity.cu`, `fidelity.cuh` and the accompanying license from this directory.

The compact gate compares 18 stages against hashes from the pinned upstream run. The boundary file covers one and three positions, single-row decode over a prefix, and a 2,047-token committed prefix plus nine staged keys. Its 514 complete index groups span nonconsecutive 64-token pages, interleaved layer storage and a partially filled quartet at the committed cut. FP32 group logits use absolute and relative tolerances of `2e-5`. Every integer selection must agree with the pinned mask. BF16 stages retain the strict one-ULP gate for each gain contract. These tests measure the MLA and IndexPool primitives independently of full-model token parity and throughput.

The December 1 SM80 boundary runs passed on checkpoint and seeded fixtures with ordered cubin SHA-256 `ece36336ef8e9aa64d251ac3408a02bf6a1665f917b2f47c2cfec36cdd4dc03f`. Each receipt contains 37 stages. All 3,875,712 matched BF16 comparisons agreed bitwise, including the separately evaluated HF-cast gain. Across the nine queries, all 4,608 selected group IDs and all 4,626 causal-mask entries matched. Maximum absolute error over 4,611 finite FP32 scores was `3.58e-7` on checkpoint weights and `4.77e-7` on seeded weights. CPU replay under NumPy 1.26.4 and 2.4.6 reproduced every per-stage metric.

The long scoring case uses identity rotary tables to isolate the indexer. The compact cases exercise model RoPE and gated attention. The checkpoint-native FP32 gain and the HF-cast diagnostic produced different BF16 bits on 17,850 of 65,792 pooled elements. Long-context end-to-end attention, generation and serving throughput require separate device measurements.

## Driver ABI

[pack.py](pack.py) lists every C entry point, argument name/type and logical grid. The two cubins and `manifest.json` share the repository's `sm80-cuda-kernels/v1` format. The manifest contains SHA-256 digests and compiler resource counts. Bind its `M,B,N` variables to the three dimensions of `logical_grid`. All blocks use exactly 128 threads and zero dynamic shared memory. Device pointers address contiguous row-major arrays. Scalars are signed 32-bit integers or FP32. Output buffers, validated dimensions, stream order and lifetimes belong to the caller.

| Buffer | Shape and dtype |
|---|---|
| Query, gate and per-head output | `[Q,H,256]` BF16 |
| Raw or prepared KV | `[Q,576]` BF16, latent first, shared rotary key last |
| KV expansion weight | `[H,448,512]` BF16, 192 key rows then 256 value rows per head |
| Sink | `[H]` FP32, one logit with zero value per softmax denominator |
| Cosine and sine | Two `[Q,32]` FP32 tables, one entry per adjacent pair |
| Index queries, raw head weights, token keys | `[Q,16,128]`, `[Q,16]`, `[Q,128]` BF16 |
| Index projections, positional bias, gain | Two `[128,128]`, `[4,128]`, `[128]` FP32 |
| Group keys, scores, selections | `[G,128]` BF16, `[Q,G]` FP32, `[Q,512]` signed i32 |
| Absorbed queries and latent context | `[Q,H,512]` FP32 |
| Expanded reference K/V | `[visible_rows,H,448]` BF16 |

**Cache and RoPE.** `hy4_rope_frequencies` consumes i32 `[Q,3]` temporal/height/width positions and 32 inverse frequencies. It uses the checkpoint's interleaved sections `[12,10,10]`. `hy4_text_frequencies` uses an absolute text origin with step 1 for queries or 4 for group starts. Indexed theta is 10,000,000 and sliding theta is 10,000. `hy4_apply_rope` rotates the trailing 64 channels in FP32 into BF16 and supports in-place operation. `hy4_mla_prepare_kv` writes a separate chunk, preserving the target's BF16 normalization rounding before its BF16 gain.

For a contiguous cache, keep old rows immutable while processing `Q` new rows. All queries address the same prefix length `past`. A query at row `q` sees logical slots up to `past+q`. SWA retains at most the last 512 in a physical ring. Indexed attention retains the prefix. After all readers finish, `hy4_mla_commit` writes the accepted chunk prefix. Pass its accepted length and use grid `min(accepted,capacity)`. A zero acceptance launches nothing. This also handles a chunk longer than the ring.

**IndexPool.** Append normalized token keys after the 0–3 pending keys from the preceding chunk. Pool each completed quartet in FP32 with per-channel gated softmax, FP32 RMSNorm/gain, BF16 cast and rotary encoding at the quartet's first token position. Preserve unfinished keys for the next chunk. The group index comes from the logical token slot, independent of rotary position. Each query scores only groups strictly before its own using a signed sum of per-head ReLU dot products scaled by `1/sqrt(16*128)`. Select up to 511 previous groups and append the query's own group. Emit IDs in chronological order with `-1` padding. Equal cutoff scores choose the lowest group ID. Upstream PyTorch leaves tied top-k order unspecified. The query's own group contributes only through its current slot, including on the last slot of a newly completed group. Group zero competes normally after the dense prefix. For prefixes through 2,048, `hy4_index_select` writes all visible groups without reading scores. The cache still needs pooled keys for subsequent tokens.

**Attention.** Eager expansion rounds expanded K/V, QK products and normalized probabilities at the pinned BF16 boundaries. The sink joins the softmax in FP32. Native absorbed mode forms `q_nope @ W_k` in FP32, mixes latents including the sink denominator, then applies `W_v`. Both paths use scale `1/16` and can apply the gate before the output projection. Pass a null gate to obtain the ungated per-head result. The two evaluation orders have different roundoff. The resident target uses eager attention while absorption fails the strict numerical gate. FA2 speed and equivalence remain unqualified.

**Paged resident execution.** The resident layer reads each physical page through the cache owner’s logical-to-physical IDs. `hy4_index_scores_paged` reads committed 16-group pages and the complete staged groups from the ticket. Its explicit query offset preserves causality across CUDA grid subdivisions. `hy4_mla_gather` compacts just the visible tokens from 64-row DSA pages or the SWA ring plus staged rows. Pass physical owner stride in **group rows** to the scorer and in **KV rows** to the gather. The per-query gathered prefix contains at most 2,048 rows. Eager attention can consume that prefix with its last row as the current query's KV and an empty group table. The rank owns 61,079,808 fixed device bytes plus 67,840 bytes per configured chunk row for this correctness path. Workspace is reused across layers. Its expanded per-query projection is a performance cost.

The Rust worker writes staged target K/V, normalized/pending keys, completed pooled keys and group IDs for every query before cache-store acceptance. Streaming prefill and speculative verification use the same ticket interface. Committing only the accepted input prefix leaves rejected rows unreachable. The current implementation addresses one unpadded text sequence per plan. The raw rotary primitive additionally accepts externally supplied multimodal positions. [Resident implementation](../../runtime/src/executor/hy4_resident/attention.rs).

The resident option `--hy4-tiled-prefill` loads the separate `packs/prefill` candidate. On tickets containing at least two rows it routes group scoring and attention to the tiled kernels. Single-row tickets use eager attention. The optional route takes the same staged spans and uses the existing score workspace. It requires its own device qualification. [Tiled launch contract](../../runtime/src/executor/hy4_resident/prefill.rs).

## Independent Q1 verification

`--hy4-verify independent-q1` stages the anchor and up to five proposals together on the ordered target. For row `q` the attention predictor uses query width one and context length `past + q + 1`. The physical gather reads committed slots below the ticket's original `past` and staged slots from `past` through `past + q`. Each SWA query reads at most 512 slots. Each indexed query reads its own selected-group row, including its partially visible quartet. The score row uses the ticket's full group stride and masks all groups at or beyond the query's own group.

With `--hy4-strict-q1`, ordinary single-row decode and each independent verification row use the same two kernels from `packs/direct_q1`. The signed IndexPool reduction runs once per query. Attention reads the gathered rows and their absolute positions after ordered KV expansion. Ordinary multirow execution under `--hy4-ordered-prefill` keeps its tiled kernels. The scalar ordered predictor remains available as a control. [Resident dispatch](../../runtime/src/executor/hy4_resident/attention.rs) and [direct Q1 ABI](../../runtime/src/executor/hy4_resident/direct_q1.rs).

The standalone replay compares each staged row to a separately committed one-row call on the same frozen Q, KV, gate, sink and index-projection operands. Five cases cover trained DSA and SWA, trained sparse DSA, wraparound and the 2,048-token cutoff on permuted pages. The cutoff case preserves the archived rotary-encoded words after dropping 2,048 prefix slots and checks logical positions 2047 through 2055. Each receipt records BF16 ordered-ULP maxima and counts over one, exact FP32 live scores, integer IDs and causal masks. The staged-to-serial gate requires identical bits. The optional direct-upstream reference supplies separate final-row comparisons for trained sparse DSA and wrapped SWA. Full-model and output-projection equivalence run through the resident executor gate.

```sh
w=.local/hillclimb-hy4
fixture="$w/prefill-faithful/fixture.npz"
reference="$w/prefill-faithful/w8-review/direct-q1.npz"
packs="$w/prefill-faithful/w8-review/installed-packs"
python3 -I tools/test_hy4_mla_q1.py --cpu --strict-q1 --fixture "$fixture" \
  --direct-reference "$reference" --json "$w/mla-q1/cpu-strict.json"

# Execute on an SM80 device in an approved window.
python3 -I tools/test_hy4_mla_q1.py --execute --device 0 --packs "$packs" \
  --fixture "$fixture" --direct-reference "$reference" --json "$w/mla-q1/device-scalar.json"
python3 -I tools/test_hy4_mla_q1.py --execute --device 0 --strict-q1 --packs "$packs" \
  --fixture "$fixture" --direct-reference "$reference" --json "$w/mla-q1/device-strict.json"
```

The CPU replay produced identical staged and serial outputs on all 26 rows in both modes, covering 278,528 gated BF16 words. The strict predictor also matched both archived final rows bit for bit. The scalar predictor exceeded one BF16 ULP on one trained sparse output (maximum two) and 27 wrapped SWA outputs (maximum 56). The standalone runner verifies the fixture, reference, manifest and cubin hashes before evaluating the corresponding device paths.

The resident launch tests use a mock CUDA driver and an authenticated rank-zero package containing layers 0 through 2. They validate sparse page and score addresses, immutable ticket spans, row offsets, predictor selection and ordinary multirow dispatch for both head counts. The command below uses the local checkpoint slice and installed packs.

```sh
export HY4_RESIDENT_SLICE="$PWD/.local/hy4-forward/l0-2.qep"
export HY4_RESIDENT_SLICE_SHA256="$(cat "$HY4_RESIDENT_SLICE.manifest.sha256")"
export HY4_RESIDENT_CHECKPOINT="$PWD/.local/hy4-forward/checkpoint"
export HY4_RESIDENT_PACKS="$PWD/.local/hillclimb-hy4/prefill-faithful/w8-review/installed-packs"
cargo test --release --offline --locked --manifest-path runtime/Cargo.toml --lib \
  executor::hy4_resident::attention::q1_tests:: -- --ignored --test-threads=1
```

## Trained chat and cold-prefill attention

The dense comparison uses projected, rotary-encoded inputs from the 36-token chat at layers 0 and 1 and the 32-token cold prefill at layer 0. Each source includes the genuine causal mask, FP32 sinks, expanded BF16 KV and the complete upstream gated output. The fixture authenticates the checkpoint shard containing both expansion weights. Its separate direct-Q1 references run the pinned eager attention operator once per position on the corresponding prefix, including the shape-sensitive KV expansion.

The CPU gate checks scaled QK, normalized BF16 probabilities, ungated PV, sigmoid and gated BF16 output. It also records the FP32 value entering each probability cast and the sink probability. The instrumented host entries must reproduce all observable BF16 words from their original entries. The reusable-KV path is checked on its actual compact maps, including the 32+4 query split for the chat inputs.

| Full-prefill capture | Scalar FP32 probability words changed, including sink | Scalar BF16 gated words changed | Scalar gated words over one ULP | Maximum gated ULP |
|---|---:|---:|---:|---:|
| Chat, layer 0, 36 tokens | 11,273 | 0 | 0 | 0 |
| Chat, layer 1, 36 tokens | 10,434 | 0 | 0 | 0 |
| Cold, layer 0, 32 tokens | 8,157 | 4 | 2 | 3 |

The existing W8 and reusable-KV host implementations matched every checked stage on all three full-prefill captures. Their 119,040 FP32 probability slots include the sink and masked positions. The strict direct-Q1 host implementation matched its separate reference for all 104 queries. On cold32 the scalar control first changed one BF16 probability at query 26, head 18, key 15. Supplying pinned BF16 probabilities to that same scalar value and gate calculation restored every output word.

The CPU command returns success when W8, reusable-KV and strict direct Q1 all match their corresponding references bit for bit. The receipt separately reports the original scalar result and the differences between independently evaluated Q1 and full-prefill references.

Use `--hy4-ordered-prefill` to select W8 or `--hy4-reuse-kv-prefill` for the reusable-KV candidate. `--hy4-strict-q1` selects the direct arithmetic at logical query width one. The outcome measures the attention operator on matched inputs. The full layer and device release gates retain their own receipts.

```sh
w=.local/hillclimb-hy4
fixture="$w/mla-dense/fixture.npz"
pin=9d5379ed4824f72abf356ea642744e48e8f6d464ad8b130d6f49b80d7e981a18
# Re-create the portable fixture from the pinned captures and local checkpoint.
.local/hy4-reference/venv/bin/python -I tools/test_hy4_mla_dense.py --freeze \
  --captures "$w/w9-native-chat" --checkpoint .local/hy4-reference/verified-local --fixture "$fixture"
# This replay uses NumPy and a C++ compiler with OpenMP.
OMP_NUM_THREADS=3 python3 -I tools/test_hy4_mla_dense.py --cpu \
  --fixture "$fixture" --fixture-sha256 "$pin" --json "$w/mla-dense/cpu-observed.json"
# Compare the existing W8 and reusable-KV images in an approved SM80 window.
python3 -I tools/test_hy4_reuse_prefill.py --execute --device 0 --dense "$fixture" \
  --case chat_l0_m36 --case chat_l1_m36 --case cold_l0_m32 --json "$w/mla-dense/device-reuse.json"
```
