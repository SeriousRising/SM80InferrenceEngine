# Packed chronological consumer on SM80

The standalone candidate replaced only `hy4_reuse_consume` in the completed two-card W22 replay. Normal prefill uses the sealed W12 pack by default. The [native trial](../../experiments/hy4/packed-consumer-serving.md) enables the released packed consumer for two exact ticket geometries.

## Measured target

The original trained-KV-owned 14K run sampled five normal prefill ticket geometries. The pinned raw trace and the existing stage audit agree on these disjoint CUDA event sums. Each recorded slab contains the sum of its stripe events. The capture retains slab times, visible counts and union sizes.

| Past tokens | New rows | DSA calls | DSA consume | SWA calls | SWA consume | Total consume |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 64 | 24 | 3.732 ms | 60 | 16.422 ms | 20.154 ms |
| 960 | 64 | 24 | 114.184 ms | 60 | 247.957 ms | 362.142 ms |
| 4,032 | 64 | 48 | 274.115 ms | 60 | 254.520 ms | 528.635 ms |
| 8,128 | 64 | 96 | 295.150 ms | 60 | 257.775 ms | 552.924 ms |
| 13,952 | 48 | 192 | 236.040 ms | 60 | 196.000 ms | 432.040 ms |

At 8,128 past tokens, the sampled ticket took 3,318.802 ms. The matching normal ticket took 3,316.604 ms. Consume was 16.66% of sampled wall time. KV projection accounted for another 812.273 ms. One matched ticket contributes each wall time. The capture does not attribute the remaining wall interval to individual kernels.

| Rank and type | Layers | Calls | Consume | Visible keys per query | Union per slab | Head-key pairs |
|---|---:|---:|---:|---|---|---:|
| Rank 0 DSA | 7 | 56 | 171.786 ms | 2,045–2,048 | 4,524–7,260 | 29,338,624 |
| Rank 1 DSA | 5 | 40 | 123.363 ms | 2,045–2,048 | 5,776–7,320 | 20,956,160 |
| Rank 0 SWA | 15 | 30 | 130.728 ms | 512 | 543 | 31,457,280 |
| Rank 1 SWA | 15 | 30 | 127.047 ms | 512 | 543 | 31,457,280 |

Each DSA layer uses two 32-query slabs with output capacities of 8,160 and 8,192 positions. Each slab issues four eight-head consume calls. Each SWA layer uses two 32-query slabs with all 64 heads in each call. For every head-key pair the consumer performs 256 FP32 FMAs for QK, 256 FP32 multiplications for PV and 256 FP32 additions to the current PV block. This accounts for 51.502 billion DSA and 64.425 billion SWA FP32 operations, counting each FMA as two. It excludes peak, exponential, normalization, PV block merges and the output gate. The corresponding logical K, rotary and V reads total 51.502 and 64.425 decimal GB. The reads overlap across queries and heads. Physical traffic and the device bottleneck require measurement.

W22's synthetic 14K P48 receipt gives a separate physical baseline. Across the two cards, consume medians were 15.126–15.166 ms for DSA common, 19.031–19.118 ms for DSA spread and 5.931–6.082 ms for SWA. The full map-through-consume medians were 31.207–31.218, 97.610–97.733 and 13.496–13.558 ms. The archived timed scopes used separate Q and output buffers and checked serving alias separately. The new comparison times the serving alias on both arms.

## Arithmetic and launch

The candidate keeps the original grid, compact map, 128-thread CTA, projection layout, and aliased Q and output. Each thread loads eight BF16 key words together, then follows the original 256-term FP32 FMA chain in high-then-low order. It rounds the dot to BF16, scales by 1/16, and rounds to BF16 again. The reads are 16-byte aligned because both row strides and the rotary offset are multiples of 16 bytes.

The maximum tree and exponential are shared with W12. Each DSA softmax lane advances by four compact positions and visits only its absolute lane. Complete selected groups start on multiples of four and the last group can end at the causal query. SWA advances by 16 compact positions from the first matching absolute lane. Each lane sees the same ordered addends and appends the sink in the original lane before the same final fold.

The PV step uses the original high-then-low pairs and 512- or 1,024-position block boundaries. A 32-bit load supplies adjacent value channels to two independent FP32 accumulators. Each channel preserves separate multiplication and addition, the block merge, BF16 ungated value, gate sigmoid and final BF16 output. The released source contains one arithmetic implementation. The separate diagnostic image appends four W12 trace pointers.

Both images assemble for SM80 with CUDA 12.8.93. The release uses 30 registers per thread and 29,784 bytes of static shared memory. The diagnostic uses 32 registers and the same shared memory. Both have zero stack, local memory and spills. Disassembly confirms packed global loads, QK FMA, separate PV multiply and add instructions, and no local-memory access. The driver records active blocks per SM during the physical comparison.

## Reproduce

Build the sealed job on the desktop.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B tools/package_hy4_packed_consumer.py \
  --controller "$controller_worktree" --nvcc "$cuda_12_8/bin/nvcc" \
  --out .local/consume/physical
```

The package includes the original W12 release and diagnostic cubins, the two candidate cubins, sealed fixtures, a CPU oracle receipt and the W22 guard. The build writes the per-slab trained capture reconstruction, compiler output and disassemblies alongside the package. Private data stays under `.local/`.

Extract the tar and run its launcher with `--series packed-consumer --python /absolute/path/to/python`. The default mode verifies the staged payload and reconstructs all 25 cases without creating a CUDA context. For a physical window, the controller uses that same launcher and series with the approved W22 pause, the pinned Qwen launcher and `--execute`. The guard checks both cards and authenticates the restored service. Its per-job cap is 600 seconds. The launcher lists a 1,365-second window with the full job cap and restoration allowance.

Each card runs 13 frozen attention fixture cases, six finite and exceptional trace cases and six timing controls at P48 or P64. The archive retains trained layer 0 DSA with 2,111 past tokens, short trained DSA and SWA, and trained chat and cold rows. The original 14K archive retains telemetry and token IDs. It has no Q, K, V, gate, sink or selected-index tensors. The 8,128-past controls reproduce the P64 slab and head geometry with synthetic common, spread and SWA data. They do not reproduce the trained DSA selections.

Each numerical arm saves its raw outputs before scratch can be reused. The exceptional controls also save and compare the scaled scores, probabilities, ungated values and sigmoids, with signed zero, subnormal, NaN, infinity and overflow inputs. The finite traces check the sealed host oracle. For each timed stripe the runner alternates six measured W12 and candidate pairs after two warmup pairs. The single-consumer CUDA events exclude projection, Q restoration and readback. The whole-path graph includes every W12 map and projection as well as the chosen consumer. Each sample checks the output after the event and before the next arm. A separate verifier binds the raw files and both device logs after restoration.

A release decision needs zero raw differences and a gain on both cards beyond the observed spread, including the whole map-through-consume path at the intended shape. The component timings do not measure serving latency.
