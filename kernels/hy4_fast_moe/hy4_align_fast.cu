// SPDX-License-Identifier: Apache-2.0
// Uncapped 1-CTA SM80 MoE alignment supporting rows in [1, 2048] (pairs <= 32768)
// and configurable block_size in {8, 16, 32, 64} with zero dynamic shared memory.
//
// Wave N15-C optimizations (both 256-thread drop-in `hy4_align_m_blocks` and
// 1024-thread `hy4_align_m_blocks_v2`):
//   - Vectorized 16B `int4` global loads (`__ldg`) with single-branch power-of-2
//     bounds validation across all 4 expert IDs per vector.
//   - 8-bank shared-memory per-group histograms/cursors (`hist[8][512]`, 16 KiB):
//     eliminates slow `MATCH.ANY` warp aggregation (512 experts => <1 collision/warp)
//     and cuts shared-atomic contention 8x in both histogram and scatter passes.
//   - Register-only warp-shuffle exclusive scan across 512 experts (zero CUB overhead).
//   - 100% coalesced `int4` sentinel fill of `sorted[0..total)` replacing uncoalesced
//     per-expert scalar padding loops.
#include <cuda_runtime.h>
#include <cstdint>
#include "../hy4_moe_cuda/shape.hpp"

namespace {

template <int THREADS>
__device__ __forceinline__ void align_m_blocks_impl(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ sorted,
    int32_t* __restrict__ blocks,
    int32_t* __restrict__ total,
    int32_t rows,
    int32_t block_size) {
  static_assert(THREADS == 256 || THREADS == 1024, "THREADS must be 256 or 1024");
  constexpr int kHistBanks = 8;
  constexpr int kScanWarps = (THREADS == 1024) ? 16 : 8;

  __shared__ alignas(16) int32_t hist[kHistBanks][hy4::experts];
  __shared__ int32_t warp_sums[kScanWarps];
  __shared__ int32_t sh_total;

  if (rows < 1 || rows > 2048 || blockDim.x != THREADS) __trap();
  if (block_size != 8 && block_size != 16 && block_size != 32 && block_size != 64) __trap();

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = warp & (kHistBanks - 1);
  const int pairs = rows * hy4::top_k;  // always a multiple of 16
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(ids) & 15u) == 0u);

  // Zero hist[8][512] (1024 int4s) with coalesced 16B stores.
  int4* hist_v = reinterpret_cast<int4*>(hist);
  constexpr int kHistInt4s = (kHistBanks * hy4::experts) / 4;
#pragma unroll
  for (int i = tid; i < kHistInt4s; i += THREADS) {
    hist_v[i] = make_int4(0, 0, 0, 0);
  }
  __syncthreads();

  // Pass 1: vectorized 16B loads into 8-bank shared histograms (zero MATCH.ANY).
  if (aligned16) {
    const int vec_pairs = pairs >> 2;
    const int4* ids_v = reinterpret_cast<const int4*>(ids);
    for (int v = tid; v < vec_pairs; v += THREADS) {
      const int4 q = __ldg(ids_v + v);
      if ((static_cast<unsigned>(q.x) | static_cast<unsigned>(q.y) |
           static_cast<unsigned>(q.z) | static_cast<unsigned>(q.w)) >=
          static_cast<unsigned>(hy4::experts)) {
        __trap();
      }
      atomicAdd(&hist[grp][q.x], 1);
      atomicAdd(&hist[grp][q.y], 1);
      atomicAdd(&hist[grp][q.z], 1);
      atomicAdd(&hist[grp][q.w], 1);
    }
  } else {
    for (int p = tid; p < pairs; p += THREADS) {
      const int e = __ldg(ids + p);
      if (static_cast<unsigned>(e) >= static_cast<unsigned>(hy4::experts)) {
        __trap();
      }
      atomicAdd(&hist[grp][e], 1);
    }
  }
  __syncthreads();

  // Exclusive scan of block_size-padded counts across 512 experts and per-group cursor setup.
  const int mask = block_size - 1;
  const int shift = (block_size == 8) ? 3 : ((block_size == 16) ? 4 : ((block_size == 32) ? 5 : 6));

  if constexpr (THREADS == 1024) {
    int padded = 0;
    int incl = 0;
    if (tid < hy4::experts) {
      int c = 0;
#pragma unroll
      for (int g = 0; g < kHistBanks; ++g) {
        const int v = hist[g][tid];
        hist[g][tid] = c;
        c += v;
      }
      padded = (c + mask) & ~mask;
      incl = padded;
#pragma unroll
      for (int delta = 1; delta < 32; delta <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, incl, delta);
        if (lane >= delta) incl += prev;
      }
      if (lane == 31) warp_sums[warp] = incl;
    }
    __syncthreads();

    if (tid < hy4::experts) {
      int blk_off = 0;
      for (int w = 0; w < warp; ++w) {
        blk_off += warp_sums[w];
      }
      const int start = blk_off + incl - padded;
#pragma unroll
      for (int g = 0; g < kHistBanks; ++g) {
        hist[g][tid] += start;
      }
      if (tid == hy4::experts - 1) {
        const int total_val = start + padded;
        *total = total_val;
        sh_total = total_val;
      }
      const int b_start = start >> shift;
      const int b_end = (start + padded) >> shift;
      for (int b = b_start; b < b_end; ++b) {
        blocks[b] = tid;
      }
    }
  } else {
    const int e0 = 2 * tid;
    const int e1 = e0 + 1;
    int c0 = 0;
    int c1 = 0;
#pragma unroll
    for (int g = 0; g < kHistBanks; ++g) {
      const int v0 = hist[g][e0];
      hist[g][e0] = c0;
      c0 += v0;
      const int v1 = hist[g][e1];
      hist[g][e1] = c1;
      c1 += v1;
    }
    const int padded0 = (c0 + mask) & ~mask;
    const int padded1 = (c1 + mask) & ~mask;
    int incl = padded0 + padded1;
#pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
      const int prev = __shfl_up_sync(0xffffffffu, incl, delta);
      if (lane >= delta) incl += prev;
    }
    if (lane == 31) warp_sums[warp] = incl;
    __syncthreads();

    int blk_off = 0;
    for (int w = 0; w < warp; ++w) {
      blk_off += warp_sums[w];
    }
    const int start0 = blk_off + incl - (padded0 + padded1);
    const int start1 = start0 + padded0;
#pragma unroll
    for (int g = 0; g < kHistBanks; ++g) {
      hist[g][e0] += start0;
      hist[g][e1] += start1;
    }
    if (tid == 255) {
      const int total_val = start1 + padded1;
      *total = total_val;
      sh_total = total_val;
    }
    const int b0_start = start0 >> shift;
    const int b0_end = (start0 + padded0) >> shift;
    for (int b = b0_start; b < b0_end; ++b) {
      blocks[b] = e0;
    }
    const int b1_start = start1 >> shift;
    const int b1_end = (start1 + padded1) >> shift;
    for (int b = b1_start; b < b1_end; ++b) {
      blocks[b] = e1;
    }
  }
  __syncthreads();

  // Coalesced 16B sentinel fill of sorted[0..total) with `pairs`.
  const int total_val = sh_total;
  const int misalignment = (reinterpret_cast<uintptr_t>(sorted) / sizeof(int32_t)) & 3u;
  const int to_align = (4 - misalignment) & 3;
  const int head = (total_val < to_align) ? total_val : to_align;
  if (tid < head) {
    sorted[tid] = pairs;
  }
  const int vecs = (total_val - head) >> 2;
  int4* sorted_v = reinterpret_cast<int4*>(sorted + head);
  const int4 sentinel4 = make_int4(pairs, pairs, pairs, pairs);
  for (int i = tid; i < vecs; i += THREADS) {
    sorted_v[i] = sentinel4;
  }
  const int tail = head + (vecs << 2) + tid;
  if (tail < total_val) {
    sorted[tail] = pairs;
  }
  __syncthreads();

  // Pass 2: vectorized 16B scatter into each group's exclusive expert slice.
  if (aligned16) {
    const int vec_pairs = pairs >> 2;
    const int4* ids_v = reinterpret_cast<const int4*>(ids);
    for (int v = tid; v < vec_pairs; v += THREADS) {
      const int4 q = __ldg(ids_v + v);
      const int p_base = v << 2;
      sorted[atomicAdd(&hist[grp][q.x], 1)] = p_base + 0;
      sorted[atomicAdd(&hist[grp][q.y], 1)] = p_base + 1;
      sorted[atomicAdd(&hist[grp][q.z], 1)] = p_base + 2;
      sorted[atomicAdd(&hist[grp][q.w], 1)] = p_base + 3;
    }
  } else {
    for (int p = tid; p < pairs; p += THREADS) {
      const int e = __ldg(ids + p);
      sorted[atomicAdd(&hist[grp][e], 1)] = p;
    }
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(256, 1) void hy4_align_m_blocks(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ sorted,
    int32_t* __restrict__ blocks,
    int32_t* __restrict__ total,
    int32_t rows,
    int32_t block_size) {
  align_m_blocks_impl<256>(ids, sorted, blocks, total, rows, block_size);
}

extern "C" __global__ __launch_bounds__(1024, 1) void hy4_align_m_blocks_v2(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ sorted,
    int32_t* __restrict__ blocks,
    int32_t* __restrict__ total,
    int32_t rows,
    int32_t block_size) {
  align_m_blocks_impl<1024>(ids, sorted, blocks, total, rows, block_size);
}
