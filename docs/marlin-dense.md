# Dense Marlin W8A16 (Unit ZZ)

Status: implemented CPU-side, **not yet built or run on a GPU**. Nothing
below has been measured; the GPU commands are the acceptance gates.

## What and why

At M=5 the GDN `in_proj_qkvz` W8A16 GEMM ([16384 x 2560] int8,
per-output-channel scales, 18 GDN layers per rank) costs ~100 µs/layer
(1.80 ms/rank) with the tuned tiled Triton build `w8a16_gemm/n32_k512_w4`
— ~420 GB/s against a ~35 µs/layer bandwidth floor. Unit UU's Triton
GEMV wins at M<=4 but not at M=5. Unit OO showed Marlin (tensor-core
mma, dequant in registers, offline repack) runs ~2.3x faster than our
Triton kernels on this card for NVFP4 MoE, so Unit ZZ ports vLLM's
dense `gptq_marlin` kernel the same way.

Expected per-layer time, by reasoning only: the qkvz weight is 42 MB.
Marlin's MoE port sustains close to read bandwidth at small M (its
weights stream once, dequant overlaps mma). At a conservative
800 GB/s-1.2 TB/s effective read rate the GEMM lands at **35-55
µs/layer**, i.e. ~0.6-1.0 ms saved per rank at M=5 versus 1.80 ms.
The `gdn_projection` family in `--perf-step` timing JSON is the
measurement to check.

## Port layout

- `kernels/marlin_dense/` — raw CUDA, no Torch, pinned at vLLM
  a5a30471ff2bb7f0824f2da10e358af98d304472 (Apache-2.0). The dense
  `marlin_template.h` is upstream verbatim except includes and
  `Marlin` -> `__device__ MarlinDevice`; shared headers are the same
  copies Unit OO ported. `kernel.h` defines the driver ABI
  (booleans cross as i32). `marlin_dense.cu` instantiates BF16
  activations / `kU8B128` weights / BF16 per-channel scales
  (`group_blocks = -1`) for upstream's three small-batch thread
  configs in both M tiles: `m8` (`m_block_size_8`, M<=8) and `m16`
  (M=9..16). `repack.cu` holds the load-time conversion.
- `tools/marlin_dense.py`, `tools/build_kernels.py --set marlin_dense`
  — manifest identical in shape to the `marlin_moe` set.
- `runtime/src/executor/marlin_dense.rs` — manifest/ABI validation,
  upstream's config selection, workspace (locks: all `sms*4` i32
  entries zeroed at load; `c_tmp`: `sms*16*256` FP32), GPU repack.
- Selection: `--w8a16-backend marlin` (default `triton`, unchanged),
  kernels from `--marlin-dense-kernels` (default: sibling
  `marlin_dense` of `--kernels`). Marlin serves the qkvz projection
  and the W8A16 draft head in calls of at most 16 rows; above M=16
  the executor splits into <=16-row calls with offset pointers
  (Unit EEE, `marlin_dense::split_m`; at M<=16 the launch list is
  exactly the previous single call). `--marlin-dense-tiles wide`
  (Unit SSS, default `narrow`) instead uses upstream `marlin_mm`'s
  split onto m32/m48/m64 tiles (`thread_m_blocks` 2..4, large-batch
  thread configs; docs/batched-serving.md §Stage 9). Everything else
  is unchanged.

## Weight mapping and memory

Our W8A16 weights are signed int8 row-major `[N, K]`, symmetric per
row (`scale = max|row|/127`, values in [-127, 127]), one FP32 scale
per row. The GPU repack at load, per tensor:

1. `marlin_dense_pack_u8`: transpose + pack to uint32 `[K/4, N_pad]`,
   four consecutive K values per word (lowest byte = lowest K), each
   byte biased by +128 — exactly Marlin's `uint8b128` (value 128
   dequantizes to 0; our -127..127 maps to 1..255). Columns past N
   are filled with byte 128.
2. `marlin_dense_repack_u8`: upstream's `gptq_marlin_repack` kernel
   (num_bits 8) unchanged.
3. `marlin_dense_permute_scales`: FP32 -> BF16 scales permuted by
   upstream's `scale_perm_single` (the group_size -1 permutation);
   padded columns get scale 0.

N is padded to a multiple of 128 (Marlin's largest thread_n tile;
repack itself needs 64, K needs 16). qkvz (16384) and both draft
heads (248320 full vocab; pruned heads are filled to a multiple of 128 rows) need no extra padding.

**What stays resident:** the originals. The Triton W8A16 path still
serves the tuner, so repacked copies live next to them
under a `.marlin` tensor suffix. Extra resident memory per rank:
18 qkvz layers x 16384x2562 B ≈ **756 MB**, plus Marlin workspace
(~1.3 MB at 74 SMs, ~1.9 MB at 108 SMs). The W8A16 draft head adds
248320x2562 B ≈ 636 MB (full) or 65536x2562 B ≈ 168 MB (pruned)
when its rows are a multiple of 128; otherwise the head stays on
the Triton GEMV and nothing is repacked. The transient packed
buffer (another 42 MB) exists only during each tensor's load-time
repack. The executor footprint budgets all of the resident part.

**Draft-head restriction:** the head is repacked only when its
rows are already a multiple of 128. Padding inside the
executor would change the logit stride the argmax scans and read
past the pruned id map. Pruned draft heads fill to a multiple of 128 rows with real tokens, so the 65,545-id file (65,664 rows) is served by Marlin; the load log names the backend. The
device test still covers a padded shape at kernel level.

**Numerics:** Marlin accumulates in FP32 in a different order and
its scales are BF16: each FP32 per-row scale is rounded once, a fixed
per-output-channel gain error of up to 2^-8 (0.39 %; Opus review measured max
3.89e-3, mean 1.4e-3 over 1M random scales). Upstream has no FP32-scale path for
8-bit per-channel weights with BF16 activations. Accepted for qkvz (int8 noise is
~1 % and q/k are L2-normalised); on the draft head it can only change acceptance,
so record acceptance in the MTP A/B. Outputs are within the existing W8A16 tolerance,
not bit-identical. The layers0-3 capture gates run with
`SM80_QKVZ_BF16=1`, which bypasses int8 qkvz entirely, so they do
not cover this backend; the device test's W8A16-vs-W8A16 comparison
against the Triton kernel at M=1..5,16 is the numerics gate, plus a
near-tie generation comparison.

## Build and device test

Run `python3 tools/test_marlin_dense.py` to check the manifest on CPU.
From the repository root on VM131, in an approved execution window:

```sh
# No GPU or network is needed for the cubin build. CUDA 13.0 nvcc is in the image.
docker run --rm --network none --env NVCC=/usr/local/cuda/bin/nvcc --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set marlin_dense --out build/kernels/marlin_dense

# BF16 row quantization vs the CPU reference across Qwen projection shapes.
# Byte-exact pack/repack/scales vs upstream prep (when vLLM is importable),
# then Marlin vs Triton W8A16 vs float reference at M=1..5,16 for the qkvz
# shape and a padded draft-head shape (N=1000 -> 1024).
docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/test_marlin_dense.py --execute --kernels build/kernels/marlin_dense --device 0
```

## Both-rank performance A/B

From `runtime/` on VM131 after building all kernel sets and the
release binaries. The `gdn_projection` family is the comparison;
run each shape with and without `--w8a16-backend marlin`:

```sh
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact"
for t in 1 5; do
  for backend in triton marlin; do
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-23.ref.qep $COMMON \
      --w8a16-backend $backend --marlin-dense-kernels ../build/kernels/marlin_dense \
      --layers 0-23 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/marlin-dense-rank0-t$t-$backend.json || exit
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers24-47.ref.qep $COMMON \
      --w8a16-backend $backend --marlin-dense-kernels ../build/kernels/marlin_dense \
      --layers 24-47 --final-head --device 1 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/marlin-dense-rank1-t$t-$backend.json || exit
  done
done
```

## Capture gates and generation comparison

The layers0-3 gates (unchanged; they bypass int8 qkvz) must still
pass, then a long-prompt greedy + MTP4 generation with margins
recorded, compared near-tie against an existing Triton-backend run:

```sh
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-3.ref.qep $COMMON \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --bench 10 --kernel-timing --timing-json "../.local/timing/marlin-dense-gate-$step.json" || exit
done

# Long-prompt greedy + MTP4 with margins (the docs/mtp.md recipe),
# once per backend; then the near-tie comparison of the two outputs.
LONG='Explain in detail how a steam turbine converts heat into electricity, step by step.'
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir $PLE \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe \
  --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact \
  --marlin-dense-kernels ../build/kernels/marlin_dense \
  --cuda-graph --max-context 4096 \
  --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"
for backend in triton marlin; do
  $GEN --w8a16-backend $backend --max-tokens 256 --record-margins --prompt "$LONG" \
    --output ../.local/generation/marlin-dense-greedy-long-$backend.json || exit
  $GEN --w8a16-backend $backend --max-tokens 256 --record-margins \
    --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
    --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json \
    --prompt "$LONG" \
    --output ../.local/generation/marlin-dense-mtp4-long-$backend.json || exit
done
# Near-tie comparison: PASS (identical) or PASS_NEAR_TIE only.
python3 ../tools/compare_generation.py \
  ../.local/generation/marlin-dense-greedy-long-marlin.json \
  ../.local/generation/marlin-dense-greedy-long-triton.json || exit
python3 ../tools/compare_generation.py \
  ../.local/generation/marlin-dense-mtp4-long-marlin.json \
  ../.local/generation/marlin-dense-mtp4-long-triton.json || exit
```

A successful CPU build test or mock launch is not a substitute for
these gates.
