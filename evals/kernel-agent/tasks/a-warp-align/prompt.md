# Unit: a faster stable MoE align kernel

## Context

Before each Marlin NVFP4 MoE GEMM, `marlin_moe_align8` in `kernels/marlin_moe/repack.cu` turns the
router's top-10 expert ids (`tokens * 10` pairs, pair id = `token * 10 + rank`) into the sorted
block layout the GEMM reads. It runs as one 256-thread block. Its last step gives each pair a
stable rank by scanning every earlier pair, which is `P(P-1)/2` comparisons: 1,225 at 5 tokens,
79,800 at 40 and 319,600 at 80. With realistic routing at 16 requests (80 rows per rank step) the
align launches cost about 1.0 ms per rank-0 step, 32.5 us per layer.

Expert order must stay ascending and pairs must stay in ascending pair order within an expert, so
an unordered atomic scatter is not an option: the GEMM output must remain bit-identical.

## What to build

Add a second kernel to `kernels/marlin_moe/repack.cu`, with the same seven-argument ABI:

```c
extern "C" __global__ void marlin_moe_align8_warp(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks);
```

- Same output contract as `marlin_moe_align8` (read its comment): for 512 experts, top-k 10 and
  block size 8, every element the GEMM reads is identical, and nothing at or past `total`
  (sorted ids) or `total / 8` (expert ids) is written. Ids outside `0..511` are skipped.
- One block of exactly 256 threads; up to 80 tokens (800 pairs).
- The stable rank must not scan earlier pairs one by one. Bound the work per thread by warps, not
  by pairs.
- Leave `marlin_moe_align8` as it is; the new kernel is opt-in.
- Register it in the `marlin_moe` build set (`tools/marlin_moe.py`) with the same launch arguments
  as `marlin_moe_align8`, and keep `tests/test_build_kernels.py` in step.

Put the new kernel last in the file and keep it self-contained (constants inside the function):
the CPU check compiles the file text from the `extern "C"` line of `marlin_moe_align8_warp` to the
end of the file.

## How it is checked without a GPU

`.kae/align_shim.hpp` provides CPU stand-ins for the CUDA intrinsics (`__syncthreads`,
`__match_any_sync`, `__shfl_*_sync`, `__ballot_sync`, `atomicAdd`, `__popc`, `__ffs`, ...) with one
`std::thread` per GPU thread. Read the contract at its top: every thread must reach every barrier.
Compile with `g++ -std=c++20 -O2 -pthread`. Use only intrinsics the shim provides.

## Evidence that proves done

- A test under `tests/` that runs the kernel body through the shim and compares it with a layout
  computed independently in the test, including token counts where pairs exceed one 256-thread
  pass, invalid ids, and poison values past the written range.
- `python3 -m unittest discover -s tests` passes.

No GPU and no Rust wiring in this unit; the device comparison and timing happen later.
