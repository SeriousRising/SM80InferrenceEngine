// SPDX-License-Identifier: Apache-2.0
// Token-to-expert alignment shared by kernels/marlin_moe/repack.cu and
// kernels/router_cuda/router_top10.cu. One CTA of 256 threads.
#pragma once

#include <cstdint>

// Turn the padded pair counts of this thread's experts into offsets, then fill
// every slot with the sentinel `pairs` and name the expert of every block. With
// 512 experts a thread owns two: `local` counts both, `padded0` the first.
template <int experts>
__device__ __forceinline__ void marlin_moe_align8_offsets(
    int local, int padded0, int pairs, int* offsets, int* warp_sums,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad) {
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  int inclusive = local;
#pragma unroll
  for (int delta = 1; delta < 32; delta *= 2) {
    const int previous = __shfl_up_sync(0xffffffff, inclusive, delta);
    if (lane >= delta) inclusive += previous;
  }
  if (lane == 31) warp_sums[tid / 32] = inclusive;
  __syncthreads();
  int offset = inclusive - local;
  for (int w = 0; w < tid / 32; ++w) offset += warp_sums[w];
  if constexpr (experts == 512) {
    offsets[2 * tid] = offset;
    offsets[2 * tid + 1] = offset + padded0;
  } else {
    offsets[tid] = offset;
  }
  if (tid == 255) {
    offsets[experts] = offset + local;
    *total_tokens_post_pad = offset + local;
  }
  __syncthreads();
  const int total = offsets[experts];
  for (int index = tid; index < total; index += 256)
    sorted_token_ids[index] = pairs;
  for (int expert = tid; expert < experts; expert += 256)
    for (int index = offsets[expert]; index < offsets[expert + 1]; index += 8)
      expert_ids[index / 8] = expert;
  __syncthreads();
}

// Byte-packed per-warp histograms for large prefill chunks (Unit P22):
// supports up to 256 tokens (2,560 pairs = 80 warps) in one CTA within the
// 48 KB default SM80 shared-memory limit. Each warp has 32 lanes, so every
// per-(warp, expert) count is <= 32 < 256 and fits in a uint8_t lane packed
// 4 per uint32_t without any risk of carry across byte lanes during atomicAdd.
template <int experts, int topk>
__device__ __forceinline__ void marlin_moe_align8_chunk256_body(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens) {
  constexpr int max_warps = (256 * topk + 31) / 32;  // 80 (k=10) or 64 (k=8)
  static_assert(experts == 512 || experts == 256,
                "MARLIN_ALIGN_EXPERTS must be 512 or 256");
  __shared__ uint32_t counts[max_warps][experts / 4];
  __shared__ int offsets[experts + 1];
  __shared__ int warp_sums[8];
  const int pairs = tokens * topk;
  if (tokens < 0 || pairs > max_warps * 32 || blockDim.x != 256) __trap();
  const int warps = (pairs + 31) / 32;
  const int tid = threadIdx.x;
  const int lane = tid % 32;

  uint32_t* const flat_counts = &counts[0][0];
  const int count_words = warps * (experts / 4);
  for (int i = tid; i < count_words; i += 256) flat_counts[i] = 0;
  __syncthreads();
  for (int base = 0; base < pairs; base += 256) {
    const int pair = base + tid;
    const int expert = pair < pairs ? topk_ids[pair] : -1;
    const unsigned peers = __match_any_sync(0xffffffff, expert);
    if (expert >= 0 && expert < experts && lane == __ffs(peers) - 1) {
      // Each byte holds <= 32. Atomic additions cannot carry into the
      // adjacent expert's byte lane, even when four experts share a word.
      atomicAdd(&counts[pair / 32][expert / 4],
                static_cast<unsigned>(__popc(peers)) << ((expert & 3) * 8));
    }
  }
  __syncthreads();
  int padded0 = 0;
  int local = 0;
  if constexpr (experts == 512) {
    int padded[2] = {0, 0};
    const int word_col = tid / 2;
    const int byte_base = (tid & 1) * 16;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      int count = 0;
      const int shift = byte_base + half * 8;
      for (int w = 0; w < warps; ++w)
        count += (counts[w][word_col] >> shift) & 0xff;
      padded[half] = (count + 7) / 8 * 8;
    }
    padded0 = padded[0];
    local = padded[0] + padded[1];
  } else {
    const int word_col = tid / 4;
    const int shift = (tid & 3) * 8;
    int count = 0;
    for (int w = 0; w < warps; ++w)
      count += (counts[w][word_col] >> shift) & 0xff;
    local = (count + 7) / 8 * 8;
  }
  marlin_moe_align8_offsets<experts>(local, padded0, pairs, offsets, warp_sums,
                                     sorted_token_ids, expert_ids,
                                     total_tokens_post_pad);
  for (int base = 0; base < pairs; base += 256) {
    const int pair = base + tid;
    const int expert = pair < pairs ? topk_ids[pair] : -1;
    const unsigned peers = __match_any_sync(0xffffffff, expert);
    if (expert >= 0 && expert < experts) {
      int rank = __popc(peers & ((1u << lane) - 1));
      const int col = expert / 4;
      const int shift = (expert & 3) * 8;
      for (int w = 0; w < pair / 32; ++w)
        rank += (counts[w][col] >> shift) & 0xff;
      sorted_token_ids[offsets[expert] + rank] = pair;
    }
  }
}
