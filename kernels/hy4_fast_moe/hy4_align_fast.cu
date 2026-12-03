// SPDX-License-Identifier: Apache-2.0
// Uncapped 1-CTA SM80 MoE alignment supporting rows in [1, 2048] (pairs <= 32768)
// and configurable block_size in {8, 16, 32} with zero dynamic shared memory.
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <cstdint>
#include "../hy4_moe_cuda/shape.hpp"

extern "C" __global__ void hy4_align_m_blocks(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ sorted,
    int32_t* __restrict__ blocks,
    int32_t* __restrict__ total,
    int32_t rows,
    int32_t block_size) {
  using Scan = cub::BlockScan<int32_t, 256>;
  __shared__ Scan::TempStorage scan;
  __shared__ int32_t counts[hy4::experts];
  __shared__ int32_t cursor[hy4::experts];

  if (rows < 1 || rows > 2048 || blockDim.x != 256) __trap();
  if (block_size != 8 && block_size != 16 && block_size != 32) __trap();

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int pairs = rows * hy4::top_k;

  counts[tid] = 0;
  counts[tid + 256] = 0;
  __syncthreads();

  // Pass 1: warp-aggregated shared-memory expert histogram.
  for (int base = 0; base < pairs; base += 256) {
    const int p = base + tid;
    const int e = p < pairs ? ids[p] : -1;
    if (p < pairs && static_cast<unsigned>(e) >= static_cast<unsigned>(hy4::experts)) {
      __trap();
    }
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (p < pairs && lane == __ffs(peers) - 1) {
      atomicAdd(&counts[e], __popc(peers));
    }
  }
  __syncthreads();

  // Exclusive scan of block_size-padded counts across all 512 experts (2 per thread).
  const int first = 2 * tid;
  const int c0 = counts[first];
  const int c1 = counts[first + 1];
  const int mask = block_size - 1;
  const int padded0 = (c0 + mask) & ~mask;
  const int padded1 = (c1 + mask) & ~mask;

  int start = 0;
  Scan(scan).ExclusiveSum(padded0 + padded1, start);

  const int start1 = start + padded0;
  cursor[first] = start;
  cursor[first + 1] = start1;
  if (tid == 255) {
    *total = start1 + padded1;
  }

  // Emit expert_ids (blocks[]) and trailing sentinel padding (pairs) per active expert.
  const int shift = (block_size == 8) ? 3 : ((block_size == 16) ? 4 : 5);
  for (int i = 0; i < padded0; i += block_size) {
    blocks[(start + i) >> shift] = first;
  }
  for (int i = c0; i < padded0; ++i) {
    sorted[start + i] = pairs;
  }
  for (int i = 0; i < padded1; i += block_size) {
    blocks[(start1 + i) >> shift] = first + 1;
  }
  for (int i = c1; i < padded1; ++i) {
    sorted[start1 + i] = pairs;
  }
  __syncthreads();

  // Pass 2: warp-aggregated scatter of pair indices into each expert's aligned slice.
  for (int base = 0; base < pairs; base += 256) {
    const int p = base + tid;
    const int e = p < pairs ? ids[p] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (p < pairs) {
      const int leader = __ffs(peers) - 1;
      int group_base = 0;
      if (lane == leader) {
        group_base = atomicAdd(&cursor[e], __popc(peers));
      }
      group_base = __shfl_sync(peers, group_base, leader);
      const int rank = __popc(peers & ((1u << lane) - 1));
      sorted[group_base + rank] = p;
    }
  }
}
