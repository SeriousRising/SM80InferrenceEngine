# Cyclic 32-position Hy4 KV projection

The standalone SM80 candidate projects 32 union positions per tile and stages 32 latent terms at a time. Its grid is capped at 192 CTAs per head and channel tile. Each CTA advances through the live tiles by the grid width. The guarded replay checked raw parity and six measured orders against W12 and W18 K-slab32 on both physical cards. The [native prefill trial](../../experiments/hy4/cyclic32-serving.md) records the indexed 14K geometries and the remaining HTTP comparison.

## Frozen path

W12 splits P64 into two 32-query slabs. The indexed path takes the selected 511 prior groups and the current group, clips the current group at each query, and merges the visible positions chronologically. Each slab has up to 65,536 positions and a compact map of up to 32 × 2,048 query/key pairs. At deep P64 the position capacity is 65,536 regardless of the actual union. The expansion allocation therefore fits one of the 32 heads per stripe. Each stripe uses seven 64-channel tiles and is immediately consumed. SWA uses 64 heads, a wrapped 512-position ring and up to 543 union positions per slab.

The projection reads the first 512 BF16 words of each 576-word packed position. Global head and channel choose a 512-word weight row. For every output, the FP32 sum starts at positive zero and visits latent terms in the order 1, 0, 3, 2, through 511, 510. Each product rounds to FP32 before the FP32 addition. The final sum rounds to BF16 once. Physical modes include staged and reversed-page inputs, the C++ CUDA `size_t` physical row offset, and modulo-512 SWA reads. The consumer interprets channels 0–191 as K and channels 192–447 as V. Its rotary K uses the final 64 words of the original packed row. The BOS path uses the sealed W12 FMA and shuffle reduction. The experiment also uses W12 at capacities below 64.

Cyclic32 holds a 32 × 32 FP32 latent slab and a 64 × 33 FP32 weight slab. Four warps each carry eight positions and two channels per thread. Converting the latent to FP32 on the coalesced load shares that conversion across all 64 output channels. A warp broadcasts the latent word and reads its lane's weights from padded shared memory. The wider tile halves weight requests on the frozen deep P64 cases. The cyclic grid reduces scheduled empty CTAs when there are far fewer live positions than capacity, and distributes 2,045 live spread tiles across 192 blocks per head and tile. It preserves the number of separate FP32 operations for these two deep P64 patterns. Timing must show whether the higher accumulator count and persistent work offset the staging gains.

## Measured and modeled cost

All payloads below count logical operand requests from both slabs, in decimal GB. Cache lines, coalescing, cache hits, repeated sectors and HBM transfers were unmeasured. The expanded write payload is temporary across head stripes. The allocation span is at most 58,720,256 B and the map span is at most 524,292 B. Cyclic32 adds zero global workspace bytes. Guarded replay adds 256-byte guards before and after each of the three writable buffers. The deepest synthetic ordered page allocation is 8,454,758,400 B on card 0 and 6,039,134,208 B on card 1.

| W22 deep P64 | Live positions per slab | W12 / cyclic32 launched CTAs | W12 / cyclic32 weight GB | Latent GB | Expanded GB | Physical W12 project |
|---|---:|---:|---:|---:|---:|---:|
| Common | 2,076 | 1,835,008 / 86,016 | 3.817 / 1.908 | 0.952 | 0.119 | 18.50–18.61 ms |
| Spread | 65,440 | 1,835,008 / 86,016 | 120.083 / 60.041 | 30.021 | 3.753 | 463.29–466.16 ms |

The spread case issues 1.921 trillion FP32 multiplications and additions and sustains about 4.12–4.15 trillion operations per second using the published W12 events. Each channel follows a 512-add dependency chain. Independent outputs, warps and CTAs hide that latency. At the architectural limit of 64 FP32 operations per SM cycle on 74 SMs, the issued work requires at least 405.7 million cycles per SM, or about 290 ms at an assumed sustained 1.4 GHz. The common case issues 61.07 billion operations including padding, with 58,240 W12 CTAs reaching a live tile. It also pays for 1.78 million empty CTA launches. The most plausible spread limits are FP32 issue, the dependent adds and feeding them with shared loads. The common case offers more room to save scheduling cost. Cycle counters and DRAM data are required to attribute the difference.

The W22 P64 deep slabs share 2,044 of 2,076 common positions and 65,408 of 65,440 spread positions. The synthetic selector repeats its 32 query dimensions in the second slab. The trained deep overlap and union distributions are pending. Retaining both expanded slabs at deep spread would require about 117 MB at head stripe one. Reusing the overlap in the existing workspace would need a different expansion lifetime and index mapping. This candidate keeps each W12 map, allocation and consumer call intact.

The W16 and W18 receipts are physical results from card 0. Their paged and trained sparse unions are 4,112 and 2,106, far below W22 spread. The W16 full-latent 32-position CTA had a driver-calculated limit of three resident blocks per SM and raised projection from 14.25 to 16.03 ms and from 7.32 to 8.40 ms. The W18 16-position/32-K CTA had a driver-calculated limit of ten resident blocks per SM, matched the archived raw words, and lowered projection from 14.28 to 13.65 ms and from 7.46 to 7.11 ms. Its paged and trained sparse map-to-consumer medians were 20.83 and 10.31 ms, against 21.53 and 10.64 ms for W12 in that run. W22 used W12 on both cards for 42 synthetic component cases. It measured no candidate and provides no trained deep or HTTP latency for these variants.

## Run the sealed comparison

Build with CUDA 12.8.93 on the desktop. The package tool reads the retained archives from the controller worktree and writes a new output directory and a deterministic tar.

```bash
python3 -B tools/package_hy4_project_cyclic32.py \
  --controller "$controller_worktree" --nvcc "$cuda_12_8/bin/nvcc" \
  --out .local/hy4-project-cyclic32/replay/cyclic32
```

After extracting the tar and entering its `cyclic32` directory, pass the inventory SHA-256 from the build receipt to the dry replay.

```bash
python3 -B -m kernels.hy4_prefill_cuda.reuse_project_cyclic32 --bundle . --seal "$inventory_sha"
```

The controller can use the same command with `--execute` in an authorized exclusive window under its W22 service guard. Pin the output directory and interpreter, set `CUDA_DEVICE_ORDER=PCI_BUS_ID`, retain stdout and stderr, and use a bounded job timeout. A starting timeout of 900 seconds covers the fixed 70 device cases and is a planning estimate. The runner independently checks both GPU UUIDs, PCI addresses, SM80, the 175 W rig and idle ownership. It writes one JSON line per completed case and a completion line only after both cards. Use the controller guard's usual authenticated restoration check.

Each card runs 21 W22 geometries and 13 frozen short cases plus W18's finite and nonfinite probe. The W22 selection and operands are reproduced from the pinned source. The short cases use the frozen upstream selected IDs, causal masks, expansion words and gated output. The raw pass checks all 448 binary words per live position/head plus every unused workspace slot and buffer guard before another stripe overwrites it. The strict consumer uses the serving Q/output alias. Two warmup orders precede six measured orders for per-slab projection and the full map-through-consumer sequence. Every stripe uses the serving expansion buffer. Before each projection, the graph poisons its first eight live BF16 words. It saves those words before the next stripe can overwrite them. Each sample checks every saved slice, the final expansion stripe or the complete strict output, and the buffer guards. The reported work time sums the per-stripe CUDA intervals. The first stripe in each slab includes map construction in the full-path scope. The separate graph elapsed time includes the diagnostic writes, copies and inner events. Neither interval includes host readback. Archived W22 stage medians are included beside the new samples and use the original timing scopes.

The assembled candidate uses 64 registers per thread, 12,544 static shared bytes and zero stack, local or spill bytes. The binary has six pointers and five 32-bit integers matching W12. Its inner SASS contains separate FMUL and FADD, BF16 conversion and zero FFMA or local-memory instructions. The SM80 limit is eight blocks per SM by registers; the device runner queries the driver for the theoretical maximum active blocks per SM. Both cards' exact results and per-order samples are required before selecting any serving shape.
