# SM80 ordered BF16 backbone projection

The W15 path launches one CTA per output scalar. For a batched projection, one lane executes the serial high-half then low-half BF16 FMA chain within each K segment. The kernel rounds each FMA to FP32, adds segment sums in ascending order from +0, and casts once to BF16 when requested. Segment width is 512 when K is at most 1024 and 1024 otherwise. A final short segment executes only its valid pairs.

The candidate assigns a 32-channel by 2-, 3- or 4-token tile to a CTA. Four warps compute independent segments. Each warp loads aligned contiguous weight vectors into shared memory for reuse across its token rows. Warp zero adds the completed segment sums in production order. The 32-thread entry for N up to 128 maps one CTA per channel and up to four token rows, with eight segment lanes per row. The M=1 entry packs two 16-lane reductions per warp and retains the 8, 4, 1, 2 butterfly. The head keeps its separate W15 FP32 PTX, including its logical M when only one output row is requested. The W12 reusable KV kernel and MoE kernels have separate ABIs.

## Freeze a desktop build

Run from the repository root. Use the locally installed CUDA 12.9 toolchain. These commands require no CUDA device.

```sh
work=.local/hillclimb-hy4/ordered-bf16-v1
src=kernels/hy4_ordered_bf16_cuda
w15=.local/window/gates-15
cuda_bin=/home/charrison/Projects/SM80InferrenceEngine/.local/overnight-sm80-20261119/moe-sparse80/toolchain/bin
nvdisasm=/home/charrison/Projects/SM80InferrenceEngine/.local/triton-venv/lib/python3.12/site-packages/triton/backends/nvidia/bin/nvdisasm
mkdir -p "$work"
g++ -std=c++20 -O3 -march=x86-64-v3 -fPIC -shared -fopenmp \
  -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror "$src/oracle.cpp" -o "$work/oracle.so"
OMP_NUM_THREADS=8 python3 "$src/fixtures.py" \
  --checkpoint .local/hy4-reference/verified-local --w15 "$w15" \
  --calibration .local/hillclimb-hy4/calibration-20261201T213855Z/gpu.jsonl \
  --oracle "$work/oracle.so" --output "$work/portable"
cp "$work/oracle.so" "$work/portable/"
python3 "$src/freeze.py" --cuda-bin "$cuda_bin" --nvdisasm "$nvdisasm" --w15 "$w15" --bundle "$work/portable"
python3 "$work/portable/selftest.py"
python3 "$work/portable/gate.py"
```

The reference C++ ELF transcribes W15 PTX using explicit FMA and round-to-nearest-even operations. Frozen inputs come from the authenticated W15 stage cases and captures except where explicitly marked synthetic or replayed. The archive hashes the raw operands, expected outputs, C++ ELF, CUDA source, cubin, W15 FP8 cubin, offline ptxas resource and SASS output, and both production PTX payloads. The freeze script verifies that the production PTX bytes occur in the W15 release ELF and records their offsets. The physical gate loads those PTX payloads as the release did. It checks the candidate ELF's driver-reported resources against the offline audit.

The case set covers every distinct N and K pair in the 67-shape calibration, including its 8192-square control. It also covers the actual dense, KV input and indexer projections absent from the calibration list. The KV expansion and MoE cases use trained inputs as geometry controls. The Q36 42-layer sweep uses two copies of the captured final row to select the reference batched arithmetic. Full Q36, cold32 and cached Q1 stage cases keep the original row counts.

## Run the direct physical gate

In an approved exclusive SM80 window, unpack the artifact and use the authenticated Hy4 checkpoint directory that contains `model.safetensors.index.json`. Tensor bytes are verified against the desktop run, so an alternative shard layout is valid only when the named tensor payloads match.

```sh
python3 portable/gate.py
python3 portable/gate.py --execute --device 0 --checkpoint "$checkpoint" \
  --parity-only --output "$results/ordered-bf16-parity.json"
python3 portable/gate.py --execute --device 0 --checkpoint "$checkpoint" \
  --timed-only --warmup 3 --repeat 8 --output "$results/ordered-bf16-events.json"
```

Require a passed result and zero raw-word mismatches for original PTX, candidate, CPU transcription and the W15 captures where available. Output canaries check writes around every full logical matrix. FP8 cases additionally check the entire dequantized weight against the CPU-generated BF16 payload.

The timed cases use alternating original/candidate and candidate/original pairs on the same selected device and stream. The graph captures CUDA events around one real submission. The gate checks the complete BF16 output after each warmup and measured sample. `project` times the ordered product using a resident BF16 matrix. `fp8_linear` includes W15 dequantization immediately before the product using the same frozen FP8 codes and scales. Allocation, upload and readback sit outside the events. The timings describe isolated repeated-weight workloads. Layer and HTTP latency require a separate resident test.

## Route a passing candidate through the resident path

After physical parity and a repeatable gain, load the candidate module only in the ordered resident backend and select its entry at the current ordered product enqueue. Keep the existing chunk rule and choose the entry from the caller's logical M before walking chunks. Independent Q1 projection calls select M=1; the FP32 head stays on its own dispatch. Both the normal BF16 buffer and the BF16 buffer produced by FP8 dequantization use the same ABI. Preserve the original launch as the fallback for shape bands that fail the timing gate.

The candidate adds CTA-local shared memory and a module image. It requires no new persistent buffer, per-request workspace, prepacked weight or intermediate output. Model allocation estimates can retain the same tensor and scratch bytes. Live module residency belongs in the CUDA driver overhead already outside that estimate. Instrumentation should identify the kernel symbol and retain its parent projection range so the original projection and any preceding dequantization remain separately attributable. A normal-resident adoption also needs the W15 Profile A qualification suite and a matched serving run on the new ELF.
