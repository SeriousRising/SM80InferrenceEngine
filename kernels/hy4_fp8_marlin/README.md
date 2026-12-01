# Hy4 block-FP8 projections on SM80

The kernels consume the checkpoint's contiguous E4M3FN bytes `q[N,K]` and F32
`weight_scale_inv[ceil(N/128),ceil(K/128)]`. Each reconstructed weight is
`BF16_RNE(F32(q[n,k]) * scale_inv[n//128,k//128])`. The multiply is in F32
with gradual underflow. Both GEMM operands are BF16, accumulation is FP32 and
the output rounds once to BF16. This is the projection weight policy of the
pinned Hy4 replay's `--dtype bf16` mode. Its `--dtype fp32` diagnostic keeps the
F32 product as the weight. The harness measures that projection difference on
the same BF16 activation.

| Entry | Arguments in launch order | CUDA grid |
| --- | --- | --- |
| `hy4_fp8_gemv` | BF16 `x[1,K]`, U8 `q`, F32 `scale_inv`, BF16 `y[1,N]`, i32 `N,K` | `(ceil(N/4),1,1)` |
| `hy4_fp8_gemm` | BF16 `x[M,K]`, U8 `q`, F32 `scale_inv`, BF16 `y[M,N]`, i32 `M,N,K` | `(ceil(N/32),ceil(M/16),1)` |
| `hy4_fp8_gemm_ordered` | Same arguments as `hy4_fp8_gemm` | `(ceil(N/8),M,1)` |
| `hy4_fp8_dequant_bf16` | U8 `q`, F32 `scale_inv`, BF16 `w[N,K]`, i32 `N,K` | `(ceil(K/128),ceil(N/32),1)` |

All blocks have 128 threads and zero dynamic shared memory. The native manifest
binds grid variable `B` to `K` for dequant. Supply positive dimensions and
distinct, contiguous row-major buffers aligned for their element types.
Partial scale, MMA and warp tiles are supported. A prefilling executor can pass
the dequantized row-major matrix to its BF16 cuBLASLt path. The GEMM uses the
SM80 BF16 `m16n8k16` instruction. GEMV uses one warp per output feature.
The ordered fallback uses 16 lanes per dot. Each lane accumulates the odd
then even product in each successive pair, then the lanes fold at offsets
8, 4, 1 and 2. This reproduces the AVX512_BF16 oneDNN kernel used to
generate the pinned last-token capture. Its FMAs flush denormals according to
the CPU dot instruction. The weight reconstruction still uses gradual underflow.
Other BLAS implementations and matrix shapes can choose a different reduction.

## Build and check on a CPU workstation

Run these commands from the checkout root. The cubin build needs CUDA 12 or
13 nvcc. The CPU parity command needs a C++17 compiler, NumPy and CPU or CUDA
Torch with `float8_e4m3fn` support. Building and CPU parity work without CUDA
device access.

```sh
NVCC=/usr/local/cuda/bin/nvcc python3 kernels/hy4_fp8_marlin/build.py --out .local/hy4-fp8/pack
python3 -m unittest discover -s tests -p 'test_hy4_fp8*.py' -v
python3 tools/test_hy4_fp8.py --cpu --json .local/hy4-fp8/host.json
```

Add `--checkpoint DIR` to the CPU check for real layer-1 and layer-2 operands.
With the two pinned metadata files in DIR, `--fetch-missing` can cache just the
needed ranges there. The report records the tensor name and both content hashes.
The CPU check compares the portable C++ decoder against Torch's E4M3FN cast,
F32 scale multiply and BF16 cast. Its synthetic matrix contains every encoding
in each of 18 scale tiles, including both partial edges. Materialized weights
match the pinned Torch cast's canonical BF16 NaN (`0xffff`). The host and device
dequant gates check every bit, including signed zeros and NaNs.

For actual last-token inputs and expected outputs, add `--capture FILE` to
either parity command. The harness checks the trace's arithmetic, model and
snapshot metadata. Without a trace it uses a reproducible seeded BF16 input.
To produce a compatible trace in the pinned CPU reference environment, run

```sh
python3 tools/reference_hy4.py --execute --dtype bf16 --trace --tokens 120000,42 \
  --stop-layer 3 --checkpoint "$CHECKPOINT" --output .local/hy4-fp8/bf16-0-3.safetensors
```

## Parity and timing on VM131

Use an approved exclusive window and the VM's Torch environment. Build the pack
there with the command above or transfer the pack built for the installed CUDA
driver. Select each GPU independently with `--device`.

```sh
python3 tools/test_hy4_fp8.py --execute --device 0 --kernels .local/hy4-fp8/pack \
  --checkpoint /mnt/cmpmodel/hy4-flash-data/models/Hy4-flash-NVFP4 \
  --capture .local/hy4-fp8/bf16-0-3.safetensors \
  --bench --samples 9 --json .local/hy4-fp8/device0.json
```

The device check compares direct dequantization, single-product dots, one-hot
probes, integral dots, and seeded dense dots. It checks guard words and repeats
each result with aligned and offset output storage. Dense dots use deterministic
Torch BF16 linear on the same device with full FP32 reductions. A different
reduction order can change a BF16 result. The harness records those mismatches
and the CLI exits nonzero when an independent fidelity gate fails. With a
trace, `stage_gate` requires zero differing BF16 bits at every requested
projection for the selected entry, including its timed outputs. The default
entry is `hy4_fp8_gemm_ordered`; use `--stage-kernel hy4_fp8_gemv` or
`--stage-kernel hy4_fp8_gemm` to gate another entry. The host Torch comparison
and all three device comparisons with CUDA Torch each have a separate
zero-bit-mismatch gate. Missing projection results also fail the check.
At most 64 differing indices and their exact bit patterns are saved for each
comparison, including any NaN payload differences.

For a consumer targeting CUDA Torch's arithmetic, `native_dequant_then_cuda_linear`
materializes the weights with the native dequantizer and calls CUDA BF16 linear.
The report gates this result separately against the same library call using
independently reconstructed Torch weights and against the supplied desktop
trace. Every independent gate contributes to the CLI exit code. CPU FP32
replay comparisons are diagnostic.

For each actual projection, CUDA events time one captured graph containing
the whole ring of distinct weight allocations. Packed weight bytes alone total
at least four times the device-reported L2. Each slot also has its own scales
and output. The harness warms the graph for four traversals, times nine by
default and checks every slot after timing. The JSON includes per-launch event
times, their median and range, and logical GB/s counting each input and output
once. A hardware bandwidth ceiling and native executor throughput require
separate measurements.
