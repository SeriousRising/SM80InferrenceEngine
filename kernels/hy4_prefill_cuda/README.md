# Hy4 tiled prefill on SM80

The optional prefill pack scores IndexPool groups for four queries per block and runs tiled attention for 16 queries per block. The resident flag is `--hy4-tiled-prefill`. The scalar eager path remains the default. CPU replay matched both archived BOS layers and exceeded the one-BF16-ULP gate on four longer cases. SM80 numerical parity and timing are unmeasured.

## Kernel contract

| Entry | Grid | Operands and output |
|---|---|---|
| `hy4_prefill_index_scores` | `(ceil(Q/4), ceil(G/16), 1)` | BF16 queries `[Q,16,128]`, signed BF16 weights `[Q,16]`, committed and newly completed BF16 pooled keys. Writes FP32 scores `[Q,G]`. |
| `hy4_prefill_swa` | `(ceil(Q/16), 64, 1)` | Reads the 512-row ring and staged MLA rows. Each query sees slots `[max(0,position-511),position]`. |
| `hy4_prefill_dsa` | `(ceil(Q/16), 32, 1)` | Reads 64-row logical pages through the physical page table, staged MLA rows and sorted group IDs `[Q,512]`. |

`Q` is the ticket length and `G=floor((past+Q)/4)`. Each kernel uses 128 threads. Each old pooled page holds 16 complete groups. The stride arguments count physical group rows or KV rows. The resident scorer obtains rank-local scratch from `TargetPlan::index_scores(layer)`. Scoring and selection run in order on the same rank stream. The scorer writes negative infinity for every group at or after the query's own group. It applies ReLU before the signed head sum and scales the weights by `1/sqrt(16*128)`. The existing selector takes at most 511 prior groups, breaks exact cutoff ties by lower group ID and appends the own group. Incomplete groups contribute only through the query's current slot.

The FlashAttention-2 query tile assigns one head and 16 queries to a block. Warp zero merges the sorted group lists and associates each group with its 16-bit query mask. SWA traverses the union of the sliding windows. Both paths load 16 MLA rows at a time, from either the immutable prefix or the staged ticket. Each row contains a BF16 latent of width 512 and a shared rotary key of width 64. The BF16 expansion weights have shape `[H,448,512]`.

The first pass uses Tensor Cores for KV key expansion and QK. It rounds the expanded keys and the QK dot to BF16, applies the native scale of 1/16 and includes each learned FP32 sink once in the online softmax. The second pass expands keys and values, recomputes QK and rounds each globally normalized probability to BF16 before Tensor Core PV. The sink carries zero value. The output rounds to BF16 before multiplication by the BF16 sigmoid gate. Q and output may alias. All scratch is CTA-local. The ordered kernel signatures are in [pack.py](pack.py), and the ticket validation and launch arguments are in [prefill.rs](../../runtime/src/executor/hy4_resident/prefill.rs).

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
