# Hy4 latent MoE on SM80

Build on a machine with CUDA 12.x nvcc and a C++17 compiler. The build and both default entry points run on CPU. The executable links the CUDA runtime statically. The device run requires an SM80 driver and about 3 GiB free on one card.

```sh
python3 tools/test_hy4_moe.py --build --nvcc /path/to/nvcc
.local/hy4-moe/hy4_moe_calibrate --gpu 0 7 > .local/hy4-moe/device0.jsonl
```

Arguments after `--gpu` select the CUDA device ordinal and the number of event samples. The pack in `.local/hy4-moe/manifest.json` names the exact cubins embedded in the executable. The build saves nvcc's per-entry register, stack and spill counts in `audit.json` and requires zero stack and spills for every production entry.

## Weight and execution contract

Gate, up and down are three independent square projections of width 1,536. Each takes its own source-order packed E2M1 bytes, nonnegative E4M3FN scales per 16 input columns and FP32 global scale per expert. Repack each projection's codes with `marlin_repack_nvfp4`. Reorder the block-scale bytes with `hy4_repack_scales`, and duplicate its own global scale to both lanes of the Marlin `float2` per expert. The raw-scale tile decodes normal and subnormal E4M3 values in registers. The Qwen scale preprocessor would drop some valid small values. [Pinned checkpoint layout](https://huggingface.co/Avifenesh/Hy4-flash-NVFP4/blob/f9eac06cf022cfd3dc2e8ed423922466b2adcd87/LAYOUT.md)

The input projection launch computes the latent, shared gate/up and router products from the same 3,072-wide BF16 input. It writes FP32 router logits. There is one router group. The router ranks sigmoid scores plus correction bias, gathers the original scores, divides by their sum plus `1e-20` and multiplies by 3.998. An exact selection tie favors the lower expert ID. PyTorch leaves its tie choice unspecified. The kernel emits the selected IDs in ascending order so BF16 expert accumulation follows the eager implementation's expert loop.

For `M = 1..96`, `hy4_align8` groups the `M × 16` routes stably, in blocks of eight, with sentinel `M × 16`. Its single CTA uses 256 threads and `ceil(M × 16 / 32) × 512` dynamic shared bytes. The manifest reserves the maximum for this range. Gate and up launch with `prob_m=M, top_k=16`. Down uses the same alignment with `prob_m=M*16, top_k=1`. All three use FP32 split-K reduction, with bias, atomics and router-weight multiplication disabled. Allocate one zero-initialized i32 lock and 2,048 FP32 temporary elements per resident CTA. The harness chooses up to two simultaneously resident CTAs per SM using CUDA occupancy.

Routed SwiGLU clips the gate only above 10 and the up input to [-10, 10]. Shared SwiGLU is uncapped. Both round SiLU to BF16 before multiplying. The down result rounds to BF16 before applying the FP32 routing weight. The two dense output products also round separately to BF16 before addition. The final RMSNorm uses FP32 variance, epsilon `1e-5`, then BF16 casts before multiplication by the norm gain.

## Device receipt

The executable checks all 16 E2M1 codes against all 127 nonnegative finite E4M3 encodings through an actual one-hot Marlin GEMM. It also checks selection ties, bias-driven membership, sigmoid underflow and both SwiGLU branches. The full synthetic chain uses dense, nonzero packed expert matrices with eight distinct output-row patterns and separate per-expert scales. Each BF16 dense test matrix has a single nonzero coefficient per output row. This lets the CPU compute expected values for every element.

Each stage reports maximum absolute error, RMSE, differing elements, maximum ordered BF16 ULP distance and elements above one ULP. The distance counts adjacent representable BF16 values across the entire finite range, including subnormals, with both signed zeros at the same point. The harness rejects any element above one ULP or outside its stage's absolute and relative tolerance, and rejects nonfinite values. FP32 routing results are also compared in their original precision. The four batch sizes are 1, 6, 48 and 96. Their CPU fixture predicts 16, 77, 212 and 236 distinct experts. `E_eff` in the device receipt is measured from the kernel's output IDs after checking them against the oracle.

Timings use CUDA events around warm resident graph replays. The executable reports the median and range for each 1,536-square projection and for the entire chain. Projection effective GB/s uses each distinct expert's checkpoint bytes once, including its original four-byte global scale. Repeated weights may hit cache. Device traffic counters, real-checkpoint routing frequencies and serving throughput require separate measurements.

```sh
python3 -m unittest discover -s tests -p test_hy4_moe_primitives.py -v
HY4_UPSTREAM_TEST=1 NVCC=/path/to/nvcc /path/to/pinned-cpu-python -m unittest discover -s tests -p test_hy4_moe_primitives.py -v
```

The optional upstream test uses the CPU PyTorch/Transformers environment for PR 50903 and verifies the modeling source hash. It materializes the 16 selected experts of a full-width synthetic row and compares the C++ oracle with the pinned eager MoE.

## Resident Rust dispatch

`runtime/src/executor/hy4_resident/moe.rs` loads these same cubins from `root/moe`. It validates their digests and launch ABI and reads all 17 `mlp` tensors per routed layer from the authenticated package. It repacks eight experts at a time, checks the streamed source digest, and retains 2,088,783,872 device bytes per layer. Prepack staging uses 10,616,832 device bytes and the same size pinned host buffer. The 74-SM workspace uses 11,766,868 device bytes at 96 rows. Larger batches reuse this workspace and apply device-pointer offsets to input and output.

To check the built pack and capture a 97-row Rust dispatch on the mock driver, run from the repository root after the offline build.

```sh
HY4_MOE_PACK="$PWD/.local/hy4-moe" cargo test --manifest-path runtime/Cargo.toml --lib executor::hy4_resident::moe::tests -- --include-ignored
```

The optional per-ticket routing trace reads exactly `M × 16` i32 IDs in each microbatch and returns the sorted union for that layer. Tracing is off by default. Enabling it adds a host synchronization per microbatch. A failed dispatch discards the partial union.

### Fidelity arithmetic

`MoeKernels::load_for_math(ctx, path, fidelity)` takes the same `root/moe` directory in both modes. The default fast mode loads ten kernel entries and uses WMMA for the dense products and Marlin for routed experts. Fidelity loads five additional entries from `fidelity.cu`. It uses the same packed arrays, dequantizes the two-scale expert weights to BF16 in registers and reuses the Marlin workspace. Its parameter and workspace buffers require zero additional bytes. The driver also loads the fidelity cubin. All serving arithmetic runs on the GPU.

Fidelity follows the BF16 dot order of the pinned single-threaded AVX512-BF16 oneDNN reference. For a one-row linear, 16 lanes accumulate odd/even BF16 product pairs in FP32 and combine at distances 8, 4, 1 and 2. For a multirow linear, each row accumulates consecutive odd/even pairs in 1,024-column blocks and adds the partial sums in order. Each expert uses the number of input rows that selected it. A batch above 96 rows counts all selections on device before executing its microbatches. Its dense projections use the logical batch size.
The fidelity router uses the logical ticket row count for the 3,072-by-512 FP32 MKL projection. One row starts the first four products in lane zero. Two or three rows accumulate four independent lanes. Both use `(lane0 + lane2) + (lane1 + lane3)`. Four or more rows add successive 192-column panel sums in increasing order. All three paths evaluate the pinned ATen vector sigmoid on the resulting FP32 logits, select the unsorted top 16 over sigmoid plus correction bias and normalize the original probabilities. The denominator adds the first eight selected probabilities to the second eight pairwise, then sums those eight FP32 values in order. The final weights are sorted by expert ID for the BF16 expert accumulation. The earlier fourteen-entry fidelity pack uses an FP64 router dot and rank-order shuffle reduction. Its original executable and pack serve as the physical control.

`MoeLayer::forward_independent_q1` executes the same graph on each row as an independent one-token call. Every row uses the singleton input, shared and post projections, computes its own router logits and resets expert hit counts before expert dispatch. The input and output use checked row offsets. Tracing collects the union across the entire ticket and clears it on failure. This mode uses the corrected pack and the existing workspace. Ordinary prefill continues to use the full ticket's logical row count.

### Trained checkpoint gate

The pinned CPU environment records the normalized input, router logits, IDs and weights, each selected expert's gate, up, SwiGLU and down, both shared and routed branches, their sum and the normalized output. The optional `--verify-dot-order` flag independently replays the eight BF16 matrix products on their captured inputs. These commands read the local snapshot or its pinned range cache. The capture records its CPU backend and observed range digests. Add `--verify-checkpoint` on a complete local snapshot to authenticate every shard against the release pins before capture.

```sh
/path/to/pinned-cpu-python -I kernels/hy4_moe_cuda/checkpoint_case.py \
  --checkpoint /path/to/checkpoint --layer 1 --tokens 120000 --verify-dot-order \
  --out .local/hy4-moe/layer1-stages.json
/path/to/pinned-cpu-python -I kernels/hy4_moe_cuda/checkpoint_case.py \
  --checkpoint /path/to/checkpoint --layer 1 --tokens 120000 42 42 --verify-dot-order \
  --out .local/hy4-moe/layer1-m3.json
```

The SM80 test opens the authenticated package once per invocation, checks every resident code, scale byte and duplicated global scale for the selected expert union against the source, then exercises production Rust dispatch. Set `HY4_MOE_PACKAGE` to a package containing the selected layer, `HY4_MOE_MANIFEST_SHA256` to its detached manifest digest, `HY4_MOE_CHECKPOINT` to its checkpoint root, and `HY4_MOE_PACK` to the built kernel directory. A run accepts several layers inside the authenticated package span. The test opens only their external ranges and packs one complete routed layer at a time. `HY4_MOE_CASE_SHA256` optionally pins the colon-separated case files in order.

```sh
HY4_MOE_DEVICE=0 HY4_MOE_MATH=fidelity \
  HY4_MOE_CASE="$PWD/.local/hy4-moe/layer1-stages.json:$PWD/.local/hy4-moe/layer1-m3.json" \
  cargo test --release --manifest-path runtime/Cargo.toml --lib matches_eager_routed_layer_on_device -- --ignored --nocapture
```

`HY4_MOE_MATH` accepts `fidelity` (the test default), `marlin` and `both`. Every selected mode must pass for the process to succeed. The JSONL summary for each case contains `math`, `M` and `passed`. Stage records distinguish the complete serving forward (`chain`) from individual operators replayed with their recorded `eager_operands`. The gate requires exact expert IDs and at most one ordered BF16 ULP at every coordinate including near zero. The corrected fidelity gate also requires bitwise FP32 logits and weights. The Marlin gate requires routing weights within `5e-7` absolute error. It also reports value-bit and signed-zero differences separately.

In the December 1 layer-1 SM80 control, the earlier fourteen-entry fidelity pack matched all BF16 values in both cases above and selected every expected expert. Its FP32 router weights differed by up to `5.96e-8` and `7.45e-8` respectively. Fast mode exceeded one BF16 ULP at 43 of 3,072 final elements for one row and 658 of 9,216 for three rows. All packed weights and scales matched the checkpoint for the 43 distinct experts checked. The trained gate receipt is `.local/hillclimb-hy4/parity-20261201T221938Z/moe-both.jsonl`. The separate synthetic event timing and observed expert counts are in `.local/hillclimb-hy4/calibration-20261201T213855Z/moe.jsonl`.


The corrected SM80 pack passed six trained cases at layers 4 and 8, covering logical row counts 1, 2, 3 and 4 plus two cached-query fillers. All 1,900,800 reported chain values were bitwise identical to eager, including 8,192 FP32 logits, 256 FP32 weights and 49,152 BF16 combined outputs. All 256 selected IDs matched. Source checks covered 445,906,944 E2M1 codes and 27,869,184 E4M3 scales. The device receipts are `.local/hillclimb-hy4/parity-20261201T232949Z/moe-corrected.jsonl` and `moe-control.jsonl`. The previous pack's FP32 router dot changed 50 of 36,864 layer-4 residual words and 18 of 12,288 layer-8 residual words by more than one ordered BF16 ULP. Injecting measured MoE outputs into the frozen residual operands reproduces both results. On the two authenticated full desktop archives, the host twin also matched all 41 layers' trained routing and residuals for one and three rows. These measurements cover the MoE and recorded layer boundaries.

### Whole-prefix and cached-query router checks

In the pinned CPU Python environment, the following command captures all 41 routed-layer inputs during eager replay and checks each layer boundary and the positional router IDs against the archive. A host build of the device router arithmetic independently recomputes FP32 logits, top-k selection and weights. It then replays the weighted BF16 reduction, routed post-projection, shared addition, combine norm and residual using the captured expert-down and shared outputs. `--control` also evaluates the earlier FP64/rank-reduction policy. The check rejects any changed word in the corrected replay.

```sh
python -I kernels/hy4_moe_cuda/router_parity.py \
  --checkpoint "$checkpoint" --archive "$archive" --archive-sha256 "$archive_sha" > router.jsonl
```

For a captured trained case, `router_parity.py --checkpoint "$checkpoint" --case "$case" --logical-rows 1 2 3 4 6 48 96 97 129` checks the actual FP32 ATen matrix projection, unsorted top-k normalization and expert IDs after rebatching the case's input rows. This exercises the projection policy on both sides of the 96-row device microchunk boundary.

`checkpoint_case.py --archive "$archive" --archive-sha256 "$archive_sha"` freezes a trained single layer with its residual operands. For cached-query archives, add `--past-tokens 120000 --tokens 42 42 71 --retain 2`. Set the other filler token to match its independently pinned archive. These commands accept `--verify-checkpoint` to verify the full checkpoint release on the local filesystem.

```sh
python -I kernels/hy4_moe_cuda/filler_parity.py --checkpoint "$checkpoint" --independent-q1 "$case71" "$case89" > counts.jsonl
python -I kernels/hy4_moe_cuda/router_parity.py --checkpoint "$checkpoint" \
  --case "$layer4" "$layer8" --control --device-receipt "$physical_jsonl" > first-divergences.jsonl
```

The filler check swaps only the singleton/batched reduction order at the retained experts whose query-wide hit counts cross one. It evaluates both directions on their own frozen operands and checks that the original counts reproduce the trained stages exactly. The optional independent-Q1 check exercises the trained HF MoE on the retained prefix, both filler groups and a reversed group, qualifies the singleton dots and router against each unique input and checks every stage for bit equality. The device-receipt replay carries observed FP32 weights through the frozen residual operands. It also applies each sparse BF16 output patch from the physical gate to reconstruct the layer residual directly from measured MoE outputs.
