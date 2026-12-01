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

`MoeKernels::load_for_math(ctx, path, fidelity)` takes the same `root/moe` directory in both modes. The default fast mode loads ten kernel entries and uses WMMA for the dense products and Marlin for routed experts. Fidelity loads four additional entries from `fidelity.cu`. It uses the same packed arrays, dequantizes the two-scale expert weights to BF16 in registers and reuses the Marlin workspace. Its parameter and workspace buffers require zero additional bytes. The driver also loads the fidelity cubin. All serving arithmetic runs on the GPU.

Fidelity follows the BF16 dot order of the pinned single-threaded AVX512-BF16 oneDNN reference. For a one-row linear, 16 lanes accumulate odd/even BF16 product pairs in FP32 and combine at distances 8, 4, 1 and 2. For a multirow linear, each row accumulates consecutive odd/even pairs in 1,024-column blocks and adds the partial sums in order. Each expert uses the number of input rows that selected it. A batch above 96 rows counts all selections on device before executing its microbatches. Its dense projections use the logical batch size. Fidelity computes the router dot in FP64 and rounds once to FP32. The checkpoint test checks the resulting FP32 weights independently.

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

The SM80 test opens the authenticated package once per invocation, checks every resident code, scale byte and duplicated global scale for the selected expert union against the source, then exercises production Rust dispatch. Set `HY4_MOE_PACKAGE` to a package containing the selected layer, `HY4_MOE_MANIFEST_SHA256` to its detached manifest digest, `HY4_MOE_CHECKPOINT` to its checkpoint root, and `HY4_MOE_PACK` to the built kernel directory. All case files in one run must use the same layer.

```sh
HY4_MOE_DEVICE=0 HY4_MOE_MATH=fidelity \
  HY4_MOE_CASE="$PWD/.local/hy4-moe/layer1-stages.json:$PWD/.local/hy4-moe/layer1-m3.json" \
  cargo test --release --manifest-path runtime/Cargo.toml --lib matches_eager_routed_layer_on_device -- --ignored --nocapture
```

`HY4_MOE_MATH` accepts `fidelity` (the test default), `marlin` and `both`. Every selected mode must pass for the process to succeed. The JSONL summary for each case contains `math`, `M` and `passed`. Stage records distinguish the complete serving forward (`chain`) from individual operators replayed with their recorded `eager_operands`. The gate requires exact expert IDs, at most one ordered BF16 ULP at every coordinate including near zero, and at most `5e-7` absolute error on FP32 routing weights. It also reports value-bit and signed-zero differences separately.

In the December 1 SM80 trained-layer run, fidelity matched all BF16 values in both cases above and selected every expected expert. Its FP32 router weights differed by up to `5.96e-8` and `7.45e-8` respectively. Fast mode exceeded one BF16 ULP at 43 of 3,072 final elements for one row and 658 of 9,216 for three rows. All packed weights and scales matched the checkpoint for the 43 distinct experts checked. The trained gate receipt is `.local/hillclimb-hy4/parity-20261201T221938Z/moe-both.jsonl`. The separate synthetic event timing and observed expert counts are in `.local/hillclimb-hy4/calibration-20261201T213855Z/moe.jsonl`.
