# Hy4 tiled prefill on SM80

The resident offers two default-off multirow attention experiments. `--hy4-tiled-prefill` selects the original two-pass implementation on the native backbone. `--hy4-ordered-prefill` selects the W8 release on the ordered backbone. W8 matched every pinned upstream stage on ten physical SM80 cases. The aggregate W8 gate failed because the retained scalar comparisons diverge. The default serving path uses native eager attention.

## Kernel contract

| Entry | Grid | Operands and output |
|---|---|---|
| `hy4_prefill_index_scores` | `(ceil(Q/4), ceil(G/16), 1)` | BF16 queries `[Q,16,128]`, signed BF16 weights `[Q,16]`, committed and newly completed BF16 pooled keys. Writes FP32 scores `[Q,G]`. |
| `hy4_prefill_swa` | `(ceil(Q/16), 64, 1)` | Reads the 512-row ring and staged MLA rows. Each query sees slots `[max(0,position-511),position]`. |
| `hy4_prefill_dsa` | `(ceil(Q/16), 32, 1)` | Reads 64-row logical pages through the physical page table, staged MLA rows and sorted group IDs `[Q,512]`. |

`Q` is the ticket length and `G=floor((past+Q)/4)`. Each kernel uses 128 threads. Each old pooled page holds 16 complete groups. The stride arguments count physical group rows or KV rows. The resident scorer obtains rank-local scratch from `TargetPlan::index_scores(layer)`. Scoring and selection run in order on the same rank stream. The scorer writes negative infinity for every group at or after the query's own group. It applies ReLU before the signed head sum and scales the weights by `1/sqrt(16*128)`. The existing selector takes at most 511 prior groups, breaks exact cutoff ties by lower group ID and appends the own group. Incomplete groups contribute only through the query's current slot.

The FlashAttention-2 query tile assigns one head and 16 queries to a block. Warp zero merges the sorted group lists and associates each group with its 16-bit query mask. SWA traverses the union of the sliding windows. Both paths load 16 MLA rows at a time, from either the immutable prefix or the staged ticket. Each row contains a BF16 latent of width 512 and a shared rotary key of width 64. The BF16 expansion weights have shape `[H,448,512]`.

The original two-pass implementation uses Tensor Cores in its first pass for KV key expansion and QK. It rounds the expanded keys and the QK dot to BF16, applies the native scale of 1/16 and includes each learned FP32 sink once in the online softmax. The second pass expands keys and values, recomputes QK and rounds each globally normalized probability to BF16 before Tensor Core PV. The sink carries zero value. The output rounds to BF16 before multiplication by the BF16 sigmoid gate. Q and output may alias. All scratch is CTA-local. The ordered kernel signatures are in [pack.py](pack.py), and the ticket validation and launch arguments are in [prefill.rs](../../runtime/src/executor/hy4_resident/prefill.rs).

## Reproduce the evidence

Run from the repository root. The build needs nvcc, cuobjdump and nvdisasm. Set `NVCC` to the compiler path if it is outside `PATH`. The CPU command needs the pinned reference environment, local checkpoint and traced production BF16 snapshot. The defaults use the files under `.local/hy4-reference/`.

```sh
python3 tools/test_hy4_prefill.py --build \
  --pack .local/hillclimb-hy4/native-packs-12.9/prefill \
  --json .local/hillclimb-hy4/prefill/audit.json
.local/hy4-reference/venv/bin/python -I tools/test_hy4_prefill.py --cpu \
  --fixture .local/hillclimb-hy4/prefill/fixture.npz \
  --json .local/hillclimb-hy4/prefill/cpu.json
```

On an approved SM80, use the frozen CPU fixture and its matching receipt. The device runner compares native scores, selected IDs, per-query token masks and gated attention to the references. It runs the existing scalar cubins on the same inputs. Both numerical commands write the full receipt before returning status 1 for a failed gate.

```sh
python3 tools/test_hy4_prefill.py --execute --device 0 \
  --pack .local/hillclimb-hy4/native-packs-12.9/prefill \
  --mla-pack .local/hillclimb-hy4/native-packs-12.9/mla \
  --fixture .local/hillclimb-hy4/prefill/fixture.npz \
  --fixture-sha256 "$(python3 -c 'import json; print(json.load(open(".local/hillclimb-hy4/prefill/cpu.json"))["fixture_sha256"])')" \
  --json .local/hillclimb-hy4/prefill/device.json
```

## CPU results and work per layer

Both trained BOS rows reproduce their archived gated `o_proj` inputs bit-for-bit. The sparse trained-index case uses layer 25's checkpoint projections, FP32 pooling weights and FP32 group-key gain. One query uses the archived pre-projection operands at a new rotary position. Its history and the other queries use seeded activations. The remaining multi-query cases use seeded inputs.

| Case | Past + Q | Heads | Visible query/key pairs | Key tiles per head per pass | Scored query/group pairs | Attention GFLOPs issued | Gated outputs above 1 ULP | Worst BF16 ULP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DSA layer 25 BOS | 0 + 1 | 32 | 1 | 1 | 0 | 0.348 | 0 / 8,192 | 0 |
| SWA layer 2 BOS | 0 + 1 | 64 | 1 | 1 | 0 | 0.696 | 0 / 16,384 | 0 |
| DSA dense | 3 + 17 | 32 | 204 | 4 | 0 | 1.393 | 0 / 139,264 | 0 |
| DSA sparse threshold | 2,045 + 9 | 32 | 18,418 | 129 | 4,607 | 44.908 | 32 / 73,728 | 12 |
| DSA permuted pages | 4,093 + 19 | 32 | 38,885 | 478 | 19,477 | 166.405 | 101 / 155,648 | 132 |
| SWA wrapped ring | 574 + 19 | 64 | 9,728 | 66 | 0 | 45.953 | 70 / 311,296 | 8 |
| DSA trained index | 2,111 + 7 | 32 | 14,325 | 133 | 3,697 | 46.301 | 29 / 57,344 | 36 |

GFLOPs count the scheduled padded Tensor Core multiply-adds for both QK passes, both key projections, one value projection and one PV pass. IndexPool work is separate. Each active query/group tile issues `2*16*16*128` FLOPs. The CPU receipt reports each component, per-tile union lengths and score output sizes. Divergent DSA selections increase work with the union of selected groups. Timing requires a device run.

The CPU tile traversal reproduced every pinned token mask. The visible scaled QK scores matched bit-for-bit. Rounding the normalized probabilities and accumulating PV in tiles led to 232 gated outputs above one BF16 ULP. Of these, 182 had reference magnitude at most `2^-10`. The receipt compares the tiled PV step separately using the pinned probabilities. It also reports strict ordered FP32 score distances. Exact recalled groups can coincide even when different FP32 reduction orders exceed one FP32 ULP. Signed zeros have the same ordinal, and sign crossings and nonfinite discrepancies count in the gate.

The checked dispatch supports at most 1,048,576 logical slots. The longest numerical fixture uses 4,112. The BOS microgates call the one-row kernels directly. Resident opt-in dispatch starts at two query rows.

## Physical v1 results and the faithful alternative

The first physical SM80 receipt used the seven v1 fixtures above. DSA group IDs and every per-query token mask matched. The trained layer 25 BOS output was bit-exact. At the worst trained layer 2 SWA BOS channel (query 0, head 9, value 207), the device wrote `0x34fb` and the archived input to `o_proj` contains `0x34fd`. Eleven of 16,384 outputs differed and three exceeded one ordered BF16 ULP.

The same-operand host reconstruction localizes this BOS witness to the value projection. The modeled expansion yields `0x37a0`, while the pinned single-row projection gives `0x37a1`. Both paths have scaled QK `0xbf8e` and normalized probability `0x3e09`. The difference survives the BF16 PV and gate. At the worst outputs of dense DSA, threshold DSA, paged DSA and wrapped SWA, the reconstructed key and value projections agree with the pinned operands. A visible BF16 QK score is the first differing intermediate, and the reconstructed final word equals the original physical word in all four cases. The modeled trained-index-only attention result is four BF16 ordinals from the physical result. Each host witness in `cpu.json` is labeled as a model. The original device receipt contains final outputs and integer comparisons. The paired trace cubins in the W8 bundle capture actual intermediate arrays on SM80.

The two seeded sparse index cases have integer operands with exactly representable dot products. Replaying the original signed head FMA reproduces the original GPU FP32 mismatch count, maximum distance, and both worst words on each. On trained inputs the dot contraction can differ before head weighting. The v2 CPU replay verifies both the raw dots and final masked scores.

The separate `--faithful` pack exports the same three entry names, arguments, grid, 128 threads per CTA and zero dynamic shared memory. It computes rank-one BF16 Tensor Core products and adds each result in the pinned FP32 contraction order. Single-token expansion uses the pinned 16-lane GEMV tree. Attention finds the global peak, accumulates the denominator in 16 lanes by absolute token slot with the sink last, then replays normalized BF16 probabilities and values. PV follows absolute high/low pairs and the pinned 512- or 1,024-token K blocks, including across gaps in selected groups and a wrapped SWA ring. The signed IndexPool head product rounds before addition, including the leading columns peeled by the pinned FP32 GEMV. Rank-one MMA leaves 15 inner coordinates zero. W8 exercised this release as a numerical control on device 0. Its receipt contains no CUDA event durations.

The CPU replay compared 166,584,320 expanded BF16 entries, 4,773,440 scaled scores and probabilities each, 504,880 raw FP32 index dots, 31,555 masked final index scores, and 892,928 gated outputs. Every bit matched the pinned tensors, including 146,601 near-zero final outputs. Both three-token cases use the original instrumented attention module and match the archived final query. The longer trained DSA case runs a deterministic 2,118-token vocabulary sequence through the actual layer 0 embeddings, attention iHC, norms, backbone and index projections, pooling, rotary operations, sink and gate. The pinned module captures each of the seven query rows before `o_proj` on the same committed prefix. This exercises that attention layer with trained operands. The synthetic v1 fixtures and their original metrics remain in the suite.

| Case | Past + Q | Visible Q/K pairs | Key tiles/head/pass | W8 issued tensor GFLOPs | Dense-calibration equivalent ms | Useful staged GFLOPs |
|---|---:|---:|---:|---:|---:|---:|
| Trained DSA L25 BOS | 0 + 1 | 1 | 1 | 0.210 | 0.0013 | 0.015 |
| Trained SWA L2 BOS | 0 + 1 | 1 | 1 | 0.419 | 0.0025 | 0.029 |
| Dense DSA | 3 + 17 | 204 | 4 | 28.890 | 0.1736 | 0.579 |
| Threshold DSA | 2,045 + 9 | 18,418 | 129 | 935.223 | 5.6191 | 30.775 |
| Permuted-page DSA | 4,093 + 19 | 38,885 | 478 | 3,465.707 | 20.8229 | 113.583 |
| Wrapped SWA | 574 + 19 | 9,728 | 68 | 985.326 | 5.9201 | 31.201 |
| Trained index, seeded attention | 2,111 + 7 | 14,325 | 133 | 964.154 | 5.7929 | 31.577 |
| Trained DSA L0 | 0 + 3 | 6 | 1 | 7.197 | 0.0432 | 0.044 |
| Trained SWA L2 | 0 + 3 | 6 | 1 | 14.395 | 0.0865 | 0.088 |
| Trained DSA L0 with history | 2,111 + 7 | 14,325 | 132 | 956.923 | 5.7495 | 31.401 |

W8 issued work counts the padded `m16n8k16` instructions across three attention passes and the causal index tiles. The two BOS shapes also issue 13,631,488 and 27,262,976 scalar projection FMAs respectively. The equivalent time divides issued tensor work by the separately measured GPU 0 median of 166.437 TFLOP/s for a dense 8192³ BF16 cuBLASLt GEMM at 175 W. This calculation excludes scalar additions, instruction dependencies, memory transfers and launch overhead. W8 measured numerical outputs only.

### Numerical coverage on SM80

The release and instrumented images agreed bit-for-bit. The original v1 release repeated every original metric on all seven original cases, including the failures. On trained SWA BOS the original device trace first diverged in KV expansion, with 15 different BF16 words and one above one ULP. Scaled scores and probabilities matched. The nonzero gated error persisted through PV. On trained sparse L0 the original raw FP32 index dots already differed before rectification and head weighting. The W8 traces and the CPU receipts retain the first different word, its location, all ordered ULP distances and near-zero counts.

| W8 stage | Full comparisons | Computed or causally visible values |
|---|---:|---:|
| BF16 KV expansion, per 16-query tile | 242,823,168 | 230,178,816 |
| BF16 scaled QK | 4,773,440 | 3,380,288 |
| BF16 normalized probability | 4,773,440 | 3,380,288 |
| BF16 ungated PV, sigmoid and gated output, each | 892,928 | 892,928 |
| FP32 raw index dots | 504,880 | 503,648 |
| FP32 signed index scores | 31,555 | 31,478 |
| Integer selected group IDs | 32,256 | 21,565 |
| DSA per-query token mask | 126,616 | 86,164 |

Trace buffers include unwritten zero padding, masked FP32 scores include negative infinity, and ID lists reserve 512 entries per query. The numerical and integer comparisons above all matched exactly, including 146,601 gated reference values of magnitude at most `2^-10`. The two BOS and three additional trained cases comprise 155,648 gated words, including 131,072 in multirow runs. There are four actual raw-score cases. Two use seeded operand sets, one uses a trained index with seeded attention, and one uses the seven trained sparse L0 queries. The latter has 3,697 live group scores and 59,152 live raw dot products. The short trained references cover every query row of L0 DSA and L2 SWA. The independent archived final row also matched on both short cases. The long sparse reference covers all seven rows from a full single-layer module hook over 2,118 checkpoint-derived embeddings.

The table below counts values above the original one-ULP threshold. Raw scalar results are physical. Ordinary ordered results use the unmodified resident C++ helpers and the identical frozen operands on CPU. In both controls the selected IDs and causal mask agree with upstream on every indexed case.

| Case | Raw scalar gated / indexed scores above 1 ULP | Ordinary ordered gated / indexed scores above 1 ULP |
|---|---:|---:|
| Trained DSA L25 BOS | 0 / — | 0 / — |
| Trained SWA L2 BOS | 0 / — | 0 / — |
| Dense DSA | 0 / — | 0 / — |
| Threshold DSA | 39 / 748 | 181 / 748 |
| Permuted-page DSA | 93 / 3,689 | 238 / 3,689 |
| Wrapped SWA | 55 / — | 142 / — |
| Trained index, seeded attention | 30 / 1,310 | 112 / 470 |
| Trained DSA L0 | 1 / — | 0 / — |
| Trained SWA L2 | 0 / — | 0 / — |
| Trained DSA L0 with history | 3 / 205 | 0 / 21 |

The physical raw scalar comparator failed on six of eight multirow cases. Its largest gated distance was 803 BF16 ULPs on permuted pages. Ordinary ordered gated distance reached 26,557 ULPs on threshold DSA. In the genuine seven-row sparse case, ordinary ordered differs on two gated words by one ULP each and 21 FP32 scores by more than one ULP. The top-level W8 receipt reports `complete=true`, `candidate_vs_pinned_passed=true` and `passed=false`.

### Resident dispatch and work reduction

`--hy4-ordered-prefill` alone selects ordered projections, Engram, MoE, head and single-row execution. It also accepts `--hy4-fidelity` and conflicts with the original `--hy4-tiled-prefill`. For a normal cache ticket with two or more rows it invokes the W8 attention pack. Above 2,048 context rows the same pack computes all per-query index scores before the resident selector. At or below 2,048 the selector generates the dense causal group list directly. The ordinary ordered path handles single-row decode. These conditions apply to the total ticket length and each row’s own causal group, including a partially completed last group. The four geometry plans use the existing allocation budgets. Q36, threshold-crossing tickets and Q1 have also exercised the production launch selectors using real rank-slice weights and a CUDA driver mock.

Install the release manifest and its addressed cubin from `hy4-prefill-w8/packs/candidate` into a separate `packs/prefill_faithful/` beside the ordered target packs. The loader verifies the exact manifest bytes it parses and verifies the addressed image before loading. Diagnostics record manifest `47afb7a6eaf8cb9b4c72a85e3042271fc1056ba32374b11860109ed5e2161771` and image `d315dbef2bc46385ad65000f26b45296dc2b7e8f35dcdad0afc309cbc3df4d1f`. CUDA 12.9.86 produced zero stack, local memory, spill loads and spill stores for all three entries. `tools/build_hy4_kernels.py --ordered-prefill --build` rebuilds the ordered dependencies and rejects a different release manifest. The integrated physical qualification switch is `HY4_RESIDENT_ORDERED_PREFILL=1`.

KV expansion accounts for 96.3% of the W8 kernel’s issued MMA work on the long shapes. Each query tile projects 192 key channels twice and all 448 key/value channels once. Each rank-one MMA uses one of the 16 inner coordinates to preserve FP32 rounding after each product. The staged-work column counts useful multiply-adds for one 448-channel expansion per union key, one QK and one PV per causally visible pair, and the active index dots. Arithmetic includes two FLOPs per product. It excludes softmax, gate, integer traversal and all padding. For the trained sparse block this is 31.401 GFLOPs across 2,106 distinct union keys and 14,325 visible pairs. Both arithmetic order and reduction placement matter when estimating performance.

The separately selectable KV-reuse pack below implements bounded projection. The W9 event record times the complete W8 attention launch. Its internal projection share is an operation count. A separate physical comparison will measure the new producer and consumer.

### Reproduce W8

The following commands build the separate pack, freeze the references and package the physical gate. The pinned Torch environment and local checkpoint are required for freezing. The physical runner needs Python, NumPy and the CUDA driver.

```sh
python3 tools/test_hy4_prefill.py --build --faithful --nvcc "$NVCC" \
  --json .local/hillclimb-hy4/prefill-faithful/audit.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5 USE_HUB_KERNELS=NO \
  .local/hy4-reference/venv/bin/python -I tools/test_hy4_prefill.py --cpu --faithful \
  --json .local/hillclimb-hy4/prefill-faithful/cpu.json
python3 kernels/hy4_prefill_cuda/bundle.py
```

Extract the tar into an empty directory for the exclusive physical window.

```sh
tar -xf hy4-prefill-w8.tar
cd hy4-prefill-w8
sha256sum --quiet -c SHA256SUMS
timeout 600 ./run-device.sh 0 "$PWD/device.json"
```

The runner has a 600-second external timeout. The runner writes `device.json.partial` after each shape and a final `device.json` with `complete: true`. Each original case checks every original physical metric against the saved receipt. Both production images are compared against their instrumented copies. The release and trace images keep the original driver ABI separate from the extra output buffers needed for diagnosis.

The final `passed` field retains every original gate, including scalar-versus-pinned and candidate-versus-scalar. The original scalar differs from pinned by up to 803 ordered BF16 ULP on paged DSA. A single value cannot lie within one ULP of both endpoints at that coordinate. The separate `candidate_vs_pinned_passed` field reports candidate numerical parity with the pinned arrays. A completed failing gate exits 1. A timeout exits 124. The archive includes an independent CPU rebuild script, both pinned model captures, both fixtures, the original receipt, the cubins and their SHA-256 manifest.

## W9 measured multirow and direct-Q1 controls

W9 timed the W8 release with one warmup and three repetitions on SM80. Each entry below is a CUDA event median around one attention kernel. The Q1 input is the independently frozen last query with its own upstream single-query reference. The work columns include the issued padded attention and score MMAs. Neither measurement includes tensor uploads, restoration of the aliased query, projection of the initial operands, or a complete model forward.

| Case | Multirow past + Q | Issued GFLOPs | Attention ms | Direct-Q1 past + Q | Issued GFLOPs | Attention ms | Direct gated words differing / above 1 ULP / worst ULP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trained L0 sparse | 2,111 + 7 | 956.9 | 209.734 | 2,117 + 1 | 927.7 | 203.124 | 1 / 1 / 2 |
| DSA threshold | 2,045 + 9 | 935.2 | 204.885 | 2,053 + 1 | 927.7 | 203.155 | 22 / 6 / 18 |
| DSA permuted pages | 4,093 + 19 | 3,465.7 | 409.087 | 4,111 + 1 | 927.8 | 203.217 | 0 / 0 / 0 |
| SWA wrapped ring | 574 + 19 | 985.3 | 66.807 | 592 + 1 | 478.2 | 54.742 | 1 / 0 / 1 |

All four multirow outputs, their last rows, sparse scores, selected groups and masks matched the pinned oracle bit-for-bit. The separate Q1 gate failed on the trained sparse, threshold and wrapped cases. In the indexed cases, the W8 scores and selected groups remained exact. For the three multirow DSA blocks the scorer took 0.045, 0.049 and 0.102 ms, and selection took 0.085, 0.068 and 0.103 ms in table order. Attention dominates every measured shape.

The same-operand CPU replay finds the first difference at scaled QK in all three sparse Q1 cases, including seven differing logits on the permuted pages where the final gated words agree. Wrapped SWA first differs at ungated PV. In the ordinary ordered Q1 control, wrapped SWA first differs at probability normalization, and the indexed control's first changed score is the signed sum over 16 heads after the raw dots. The old physical outputs and all old control comparisons retain their original status. Per-stage coordinates, raw words and near-zero distances are in the W9 receipts generated by [w9.py](w9.py).

### Genuine Q36 chat, layer 0

The W9 physical ordinary ordered run exceeded one BF16 ULP on 1,623 of 442,368 layer-0 stream values and 4,050,912 of 4,349,952 final logits. Its first recorded layer-0 failure was row 0, channel 2,308. A CPU replay used the same audited 36-token chat, all 32 heads, the actual dense causal mask and the checkpoint's complete layer-0 weight shard. The capture hash is `c48a11ee150f4383439229fc5069a53dfdd36290e32b1858f712b02b5a76f727`. Replaying the original module supplied all 36 rows of pre- and post-RoPE Q, KV, gate and the input to `o_proj`. Its published layer-0 stream tensor and all six independent final-row projection inputs and outputs reproduced the archived words.

The W9 scalar and W8 multirow host implementations both matched all 516,096 expanded key/value words, 41,472 scaled scores and 41,472 probabilities. These arrays contain 21,312 active head/query/key triples over 666 causal pairs. All 294,912 words of ungated PV, sigmoid and gated output matched, including 15,818 near-zero gated channels. Selection matched the full 36-by-36 mask on every query. The 36-token dense branch runs zero IndexPool score kernels. Substituting the pinned expanded keys, scaled scores or normalized probabilities at their respective stage inputs also yielded exact scalar QK, probabilities and PV.

The resident host phase routine differs from the upstream phase routine on 64 of 1,152 FP32 cosines and 16 of 1,152 FP32 sines, each by one FP32 ULP. Those differences round away in all 294,912 BF16 Q components and 2,304 rotated BF16 key components. The 18,432 normalized latent components matched. Feeding the resulting resident-prepared Q/KV through both implementations still matched every attention stage. Independently observed native CPU Q, KV, gate, expanded keys, scores, probabilities, ungated and gated values also matched. The W9 receipt records the first physical mismatch at the layer boundary. Identifying the earlier operation that changed the streams requires device intermediate arrays. The separate native CPU replay located an earlier FP32 iHC post-gate difference and 56 stream values above one BF16 ULP.

The following command regenerates the strict, per-row ordered-ULP report with cancellation witnesses, optional native CPU stages and both frozen arithmetic implementations.

```sh
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 USE_HUB_KERNELS=NO \
  .local/hy4-reference/venv/bin/python -I kernels/hy4_prefill_cuda/chat_q36.py \
  --capture .local/hy4-reference/r2/verified-chat-prefill-desktop.safetensors \
  --checkpoint .local/hy4-reference/verified-local \
  --stages .local/hy4-resident/w9-first/layer-0.json \
  --stages-sha256 ced54bccd3a27dbb3399d06404ac787653c0f12981f6e307ca4606c3ea3fdcf5 \
  --native-cpu-dir .local/hillclimb-hy4/w9-native-chat/cpu-chat \
  --json .local/hillclimb-hy4/direct-q1/chat-q36.json
```

## Separate strict direct-Q1 option

`--hy4-strict-q1` selects the ordered backbone and the `direct_q1` pack for normal one-row calls. It can be combined with `--hy4-ordered-prefill` to keep W8 for ordinary multirow tickets. With `--hy4-verify independent-q1`, each verification row sees its own causal context and uses the same Q1 scorer and attention. Without the strict flag, independent verification uses the ordinary ordered scalar path. `--hy4-tiled-prefill` conflicts with the strict flag. The default has all three experimental flags off.

The strict scorer reads the physical ticket's page table and freshly pooled groups, writes the full ticket stride, and fills each row's own and future groups with negative infinity. The existing chronological gather and ordered expansion feed one block per attention head. The 16-lane QK dot visits each pair high member first and folds by 8, 4, 1, 2. The denominator assigns visible keys and the final sink to lanes by absolute logical slot. PV adds the rounded probabilities times the values in increasing logical slot order before the BF16 sigmoid gate. The Q and output pointers alias. Release score and attention use 128 threads, 21 and 56 registers, and 0 and 8,280 bytes of static shared memory. Both have zero stack, local memory or spills. The stage-trace image adds four attention outputs and the raw signed index dots. Its two entries also have zero stack, local memory or spills. The caller uses the existing ordered workspace.

The 15-case CPU fixture covers genuine trained BOS for both head counts, SWA context lengths 511, 512, 513 and 593, DSA lengths 2,047, 2,048, 2,049, 2,054, 2,055 and 2,056, and a permuted 4,112-token page table. It includes two 2,118-token trained cases. One uses the W8 block's projected last query. The other runs the actual pinned layer-0 module with an independent one-token projection and committed 2,117-token history from checkpoint embeddings. Both packed and fresh inputs are exercised, including a threshold-crossing ticket with future filler rows. The host replay uses upstream expansion as input and matched 797,376 scaled QK values and probabilities each, 163,840 gated outputs including 27,034 near zero, 82,576 raw index dots, and 5,161 scores. The device gate independently checks resident gather and expansion and compares the traced and released attention outputs on the same inputs.

The strict Q1 schedule expands each selected key once. The table counts two useful FLOPs per projection, QK, PV and active IndexPool multiply-add. It excludes padding, exponentials, sigmoid, traversal and traffic. The largest shape writes 58,720,256 bytes of expanded KV. The 2,118-token trained case performs 30.035 GFLOPs in expansion out of 30.105 GFLOPs total. The ordered expansion is the primary arithmetic cost even though the query length is one.

| Direct-Q1 context | Heads | Visible keys | Scored prior groups | Useful GFLOPs |
|---|---:|---:|---:|---:|
| Trained DSA BOS | 32 | 1 | 0 | 0.0147 |
| Trained SWA BOS | 64 | 1 | 0 | 0.0294 |
| SWA 511 | 64 | 511 | 0 | 15.037 |
| SWA 512, 513 and wrapped 593 | 64 | 512 | 0 | 15.066 |
| DSA 2,047 | 32 | 2,047 | 0 | 30.117 |
| DSA 2,048 within a longer ticket | 32 | 2,048 | 511 | 30.134 |
| DSA 2,049 | 32 | 2,045 | 512 | 30.090 |
| DSA 2,054 | 32 | 2,046 | 513 | 30.105 |
| DSA 2,055 within a longer ticket | 32 | 2,047 | 513 | 30.119 |
| DSA 2,056 | 32 | 2,048 | 513 | 30.134 |
| DSA 4,112 permuted pages | 32 | 2,048 | 1,027 | 30.136 |
| Trained DSA 2,118 with each query projection | 32 | 2,046 | 529 | 30.105 |

The release manifest is `ba437643fad95e6630e56db6be961e503792f6ea82c911cf1512caedbc71a3f3` and its cubin is `11fe50d2e78b7f6762870d4d35c6319cd473141010eea92c57b668d04e6e6301`. Install the pair in a separate `packs/direct_q1/` directory. The strict trace has different arguments and its own manifest and image. `tools/build_hy4_kernels.py --strict-q1 --build` verifies the installed release digest. The component bundle can be rebuilt offline with the pinned Torch environment, checkpoint and extracted W8 operand archive.

```sh
python3 -I tools/test_hy4_direct_q1.py --build --nvcc "$NVCC" \
  --json .local/hillclimb-hy4/direct-q1/audit.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 USE_HUB_KERNELS=NO \
  .local/hy4-reference/venv/bin/python -I tools/test_hy4_direct_q1.py --cpu \
  --json .local/hillclimb-hy4/direct-q1/cpu.json
python3 kernels/hy4_prefill_cuda/direct_bundle.py
```

The 25,948,160-byte `hy4-direct-q1.tar` has SHA-256 `46c14c5d3cb80e8eff3539eb9d952ddc29ffd87bda2f1fa76ce34d5034f95f66`. Its CPU freeze reproduced the fixture SHA-256 `3bcab4f74faddab73cf9b035657aae779a1457e55359fb51811bfc7f5b670461` from a relocated extraction. In the physical window, the following commands use the existing W8 archive as the shared operand source and write a separate report. The script applies a 300-second timeout. Every strict stage, integer mask and release/trace comparison must be bit-exact. The retained ordinary control has separate comparisons and CUDA event samples.

```sh
tar -xf hy4-direct-q1.tar
cd hy4-direct-q1
sha256sum --quiet -c SHA256SUMS
GPU_ORDINAL=0 ./run-device.sh /absolute/path/to/hy4-prefill-w8 /absolute/path/to/direct-q1.json
```

The independent full-model gate is `executor::hy4_resident::tests::checkpoint_gate::direct_entry::times_terminal_q1_full_model_entry`. It restores the same seven-token prefix for one warmup and three synchronized ordinary forwards on the eighth token. The timer spans both ranks, the last-row head and the return of the logits. Prefix construction, publication and all numerical checks run outside it. The gate checks the seven-row prefix's terminal hidden/logits, the staged last-row output, identical repeated forwards and the published terminal cache. It uses the existing one-BF16-ULP and greedy output criteria. Both configs use the same executable, checkpoint, two rank manifests, ordered dependencies, and the genuine audited all-Q1 capture `forced_all_accept_next_q1.safetensors` (`380d88521396d3893ec9dc2c73b15879b6e0ccf541e7fb1d0c4cb236358a12f6`). Set `HY4_RESIDENT_FIDELITY=1`, `HY4_RESIDENT_ORDERED_PREFILL=0`, and run once each with `HY4_RESIDENT_STRICT_Q1=0` and `1`. The capture-only check accepts this eight-call schedule and rejects the audited multirow substitute before opening CUDA. The long sparse measurements above cover a single attention layer.

### Bounded multirow KV projection

`--hy4-reuse-kv-prefill` selects a separate experimental pack for prefill tickets with at least two rows. It implies ordered target arithmetic and uses the W8 scorer above 2,048 tokens. The existing selector produces each query's causal group list, including its partial final group. Batch verification uses W8. Single-row decode and independent verification use their configured single-query arithmetic. The original experimental tiled mode conflicts with reuse. Dry admission authenticates both `prefill_faithful` and `prefill_reuse_kv`. The resident gate switch is `HY4_RESIDENT_REUSE_KV_PREFILL=1`.

For each tile of up to 32 queries, the first kernel constructs the sorted union of visible token positions and maps each query's chronological token sequence into that union. The second kernel expands 16 positions by 64 output channels for one head, using the paged 576-word latent rows or the 512-slot sliding ring and the staged suffix. Each visible position/head is projected once per query tile. The independent consumer reads the 448 BF16 channels for ordered QK and PV. It evaluates the sink at the full ticket width and accumulates the 16 softmax lanes and ordered PV pairs at their original logical token positions. Blocks on opposite sides of a query-tile boundary can share history and each project their own union.

The rank reuses its existing 56 MiB expansion workspace. A stripe contains at most 65,536 position/head pairs, and the map occupies at most 524,292 bytes of existing gathered scratch. The host-only million-token test used 32 disjoint sets of 511 earlier groups plus the partial current groups. It visited 65,440 distinct positions in 32 one-head stripes. For SWA at that length, 543 positions and all 64 heads fit in a single stripe. The producer grid uses the geometric capacity and checks the actual union size on device. Highly overlapping sparse queries can therefore dispatch idle producer blocks at maximum context.

The CPU replay matched all 13 input sets bit-for-bit, including 167,014,400 projected BF16 words, 4,889,152 scaled scores and probabilities each, 1,744,896 gated outputs and 243,997 near-zero gated values. Indexed cases also checked 504,880 raw dot products, 31,555 FP32 scores and 85,504 group IDs, including masked suffixes. The first ten sets use the frozen W8 operands, including seeded long-history tests, trained BOS, trained three-row calls, and a 2,118-token case with trained projections around a prepared history. Three additional genuine captures cover Q36 chat layers 0 and 1 and cold32 layer 0. Both Q36 runs use consecutive 32-row and four-row tiles. An independent observation of the actual compact CPU softmax reproduced all 119,040 FP32 probabilities including the sink on these three captures. The matched ordinary scalar's first FP32 differences occur in softmax in all three. On cold32 it changed one BF16 probability and four final BF16 words. The final gated BF16 words of both chat layers matched. The original tiled physical gate and the W8 aggregate with its raw scalar controls retain their recorded failures.

The table counts projection FLOPs issued by the source schedule. The W8 count includes the 15 zero inner coordinates in each rank-one MMA. The reuse count includes the padded rows of the 16-position FP32 producer. Each multiply and add counts as one FLOP. Weight bytes count the BF16 weights requested once per projected key tile for every scheduled channel. L2 and DRAM transactions require a physical counter capture. The written MiB are cumulative across head stripes. The W9 column contains the measured median of three W8 attention launches on SM80. Candidate event times are pending.

| Case | Past / rows / heads | Union positions per tile | W8 → reuse projection GFLOPs | W8 → reuse weight MiB | Reuse projected writes MiB | W9 W8 ms |
|---|---:|---:|---:|---:|---:|---:|
| Dense DSA | 3 / 17 / 32 | 20 | 27.917 → 0.470 | 104 → 28 | 0.547 | — |
| Permuted DSA pages | 4093 / 19 / 32 | 4112 | 3336.116 → 60.364 | 12428 → 3598 | 112.438 | 409.087 |
| DSA threshold | 2045 / 9 / 32 | 2054 | 900.333 → 30.300 | 3354 → 1806 | 56.164 | 204.885 |
| DSA with trained index | 2111 / 7 / 32 | 2118 | 928.250 → 31.239 | 3458 → 1862 | 57.914 | — |
| Layer 25 BOS control | 0 / 1 / 32 | 1 | 0.027 → 0.015 | 26 → 14 | 0.027 | — |
| Layer 2 BOS control | 0 / 1 / 64 | 1 | 0.055 → 0.029 | 52 → 28 | 0.055 | — |
| Wrapped SWA | 574 / 19 / 64 | 530 | 949.188 → 15.972 | 3536 → 952 | 28.984 | 66.807 |
| Trained DSA L0 | 0 / 3 / 32 | 3 | 6.979 → 0.235 | 26 → 14 | 0.082 | — |
| Trained sparse DSA L0 | 2111 / 7 / 32 | 2106 | 921.270 → 31.004 | 3432 → 1848 | 57.586 | 209.734 |
| Trained SWA L2 | 0 / 3 / 64 | 3 | 13.959 → 0.470 | 52 → 28 | 0.164 | — |
| Genuine chat L0 and L1, each | 0 / 36 / 32 | 32 + 36 | 41.876 → 1.174 | 156 → 70 | 1.859 | — |
| Genuine cold32 L0 | 0 / 32 / 32 | 32 | 20.938 → 0.470 | 78 → 28 | 0.875 | — |

On the four physically timed W8 shapes, reuse removes 46.15–73.08% of scheduled projection channels and 96.63–98.32% of issued projection FLOPs. The separate producer adds global writes and the consumer reads its output. Timings of the new pack and full-model serving measurements will determine the latency impact.

### Reproduce the KV-reuse gate

The release manifest SHA-256 is `1ace654eaab63b93b853e44ec9e7e39cb1ac87e709f47fc3958e7b137f530ff6`. The image is `reuse-kv-ec13198315983a67.cubin`, SHA-256 `ec13198315983a671b939939a1d4371bab30db42ffb9627e47956eeddf75db4d`. The diagnostic trace uses a separate manifest `6feaeb5e34d49dc06991f43ca0ffe1a98689ee3913f94acdf8ad2e8a8c558c3d` and image `a13cfbe40de2c759463c1a39d026eefd5e4b6ccfb6daaf2c54ca5f8ad4e751e2`. CUDA 12.9.86 and `cuobjdump` report zero stack, local and spill bytes at every entry of both binaries. All launches use 128 threads and zero dynamic shared memory. The union, projection and consumer use 32/40/32 registers and 0/24,832/29,272 bytes of static shared memory. Only the release belongs in the resident pack root.

The 51,066,880-byte `hy4-reuse-kv.tar` has SHA-256 `4007a1b7b2e3e27e8a2af19565e044477e1e2dfb497a58020aeb6f0da1bd4a32`. It includes both new cubins, the three dense fixtures, CPU and assembler receipts, the original physical control reports, and the runners. It reads the ten other fixtures and original W8 release from the extracted `hy4-prefill-w8` directory. The CPU replay needs NumPy and a C++17 compiler with OpenMP. The device runner needs NumPy and the CUDA driver. In a qualified exclusive SM80 window, it alternates W8 and reuse with one warmup and three measured repeats. It restores the aliased Q input before the start event, checks every timed result after the stop event, and times the common scorer/selector plus attention and attention alone separately. A separate trace compares the actual compact map, projected stripes, scaled QK, probability, ungated PV, sigmoid and release output. The scalar controls are archived in `controls/`. The run writes a partial JSON receipt after each case, uses a 900-second limit and fails on any strict word mismatch.

```sh
tar -xf hy4-reuse-kv.tar
cd hy4-reuse-kv
sha256sum --quiet -c SHA256SUMS
./run-cpu.sh /absolute/path/to/hy4-prefill-w8 /absolute/output/reuse-cpu.json
GPU_ORDINAL=0 ./run-device.sh /absolute/path/to/hy4-prefill-w8 /absolute/output/reuse-events.json
```

`python3 -I tools/test_hy4_reuse_prefill.py` defaults to a dry run. From the project, `--build --nvcc "$NVCC"` rebuilds and audits both images. `tools/build_hy4_kernels.py --build --reuse-kv-prefill` builds the resident release and its ordered dependencies. The isolated physical replay and any full-model serving comparison require separate measurements.
