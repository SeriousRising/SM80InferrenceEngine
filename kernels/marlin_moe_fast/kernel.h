// SPDX-License-Identifier: Apache-2.0
// Raw-pointer ABI for the SM80 Marlin NVFP4 MoE fast kernel set; no Torch types.
// Keeps exact 22-argument ABI parity with kernels/marlin_moe/kernel.h so
// MarlinFastBackend shares MarlinBackend's repacked tensors, locks, and scratch.
#pragma once

#include <cstdint>
#include <math.h>

#define MARLIN_KERNEL_PARAMS                                                 \
  const int4 *__restrict__ A, const int4 *__restrict__ B,                    \
      int4 *__restrict__ C, int4 *__restrict__ C_tmp,                        \
      const int4 *__restrict__ b_bias_ptr,                                   \
      const float *__restrict__ a_scales_ptr,                                \
      const int4 *__restrict__ scales_ptr,                                   \
      const float *__restrict__ global_scale_ptr,                            \
      const int4 *__restrict__ zp_ptr,                                       \
      const int32_t *__restrict__ sorted_token_ids_ptr,                      \
      const int32_t *__restrict__ expert_ids_ptr,                            \
      const int32_t *__restrict__ num_tokens_past_padded_ptr,                \
      const float *__restrict__ topk_weights_ptr, int32_t top_k,             \
      int32_t mul_topk_weights, int32_t prob_m, int32_t prob_n, int32_t prob_k, \
      int32_t *locks, int32_t has_bias, int32_t use_atomic_add,              \
      int32_t use_fp32_reduce

#define MARLIN_KERNEL_ARGS                                                    \
  A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr, global_scale_ptr,     \
      zp_ptr, sorted_token_ids_ptr, expert_ids_ptr,                          \
      num_tokens_past_padded_ptr, topk_weights_ptr, top_k, mul_topk_weights, \
      prob_m, prob_n, prob_k, locks, has_bias, use_atomic_add,               \
      use_fp32_reduce

// The smallest pre-fusion m8 entry used 119 registers with the offline SM80
// toolchain. Keep that ceiling while eliminating its 32-byte local bias array.
// At 128 registers, a fused 128-thread tile fits four CTAs in an SM80 register file.
// An m32 tile (m_blocks == 2) holds twice the FragC accumulators of m16. Unfused
// it needs 207 registers. Fused, NVFP4 fits the 168 that keeps three CTAs per
// SM, while MXFP8 spills there, so each format passes its own fused m32 cap.
#define MARLIN_GEMM_ENTRY_M(symbol, m_blocks, m8, fuse, m32_fuse_maxnreg)      \
  extern "C" __global__ void __maxnreg__(                                      \
      (m_blocks) == 2 ? (fuse ? m32_fuse_maxnreg : 255)                        \
                      : (fuse ? 128 : (m8 ? 119 : 255))) symbol

#define MARLIN_GEMM_ENTRY(symbol, m8, fuse)                                    \
  MARLIN_GEMM_ENTRY_M(symbol, 1, m8, fuse, 128)

#define MARLIN_NVFP4_TILE_M(symbol, threads, m_blocks, n_blocks, k_blocks, m8, \
                            stages, fuse)                                      \
  MARLIN_GEMM_ENTRY_M(symbol, m_blocks, m8, fuse, 168)(MARLIN_KERNEL_PARAMS) { \
    marlin_moe_fast_wna16::MarlinDevice<                                       \
        vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(),        \
        vllm::kFE4M3fn.id(), threads, m_blocks, n_blocks, k_blocks, m8,        \
        stages, 1, false, fuse>(MARLIN_KERNEL_ARGS);                           \
  }

#define MARLIN_NVFP4_TILE(symbol, threads, n_blocks, k_blocks, m8, stages, fuse) \
  MARLIN_NVFP4_TILE_M(symbol, threads, 1, n_blocks, k_blocks, m8, stages, fuse)

#define MARLIN_NVFP4_FAST_ENTRY(symbol, threads, n_blocks, k_blocks, stages) \
  MARLIN_NVFP4_TILE(symbol, threads, n_blocks, k_blocks, true, stages, false)

#define MARLIN_NVFP4_FAST_M16_ENTRY(symbol, threads, n_blocks, k_blocks, stages) \
  MARLIN_NVFP4_TILE(symbol, threads, n_blocks, k_blocks, false, stages, false)

// Device routines shared by the Marlin and Inkling SM80 translation units.
namespace sm80_moe {

__device__ inline float softcapped_swiglu_scalar(
    float gate, float up, float gate_cap, float up_cap) {
  const float g_cap = tanhf(gate / gate_cap) * gate_cap;
  const float sig = 1.0f / (1.0f + expf(-gate));
  const float u_cap = tanhf(up / up_cap) * up_cap;
  return (g_cap * sig) * u_cap;
}

// One warp leader owns each (warp, expert) count. The per-expert scan replaces
// it with the exclusive prefix for the final stable scatter.
template <int moe_block_size, int max_warps>
__device__ __forceinline__ void marlin_moe_align_e128_k8_impl(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  constexpr int experts = 128;
  constexpr int topk = 8;
  __shared__ uint16_t warp_counts[max_warps][experts];
  __shared__ int offsets[experts + 1];
  __shared__ int warp_sums[4];
  if (tokens < 0 || tokens > (max_warps * 32) / topk || blockDim.x != 256) __trap();
  const int pairs = tokens * topk;
  const int warps = (pairs + 31) / 32;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  (void)max_num_tokens_padded;
  (void)max_num_m_blocks;

  for (int i = tid; i < warps * experts; i += 256) {
    warp_counts[i / experts][i % experts] = 0;
  }
  __syncthreads();

  for (int base = 0; base < pairs; base += 256) {
    const int pair = base + tid;
    const int expert = pair < pairs ? topk_ids[pair] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, expert);
    if (expert >= 0 && expert < experts && lane == __ffs(peers) - 1) {
      warp_counts[pair / 32][expert] = __popc(peers);
    }
  }
  __syncthreads();

  int padded = 0;
  int inclusive = 0;
  if (tid < experts) {
    int count = 0;
    for (int w = 0; w < warps; ++w) {
      const int next = count + warp_counts[w][tid];
      warp_counts[w][tid] = count;
      count = next;
    }
    padded = (count + moe_block_size - 1) / moe_block_size * moe_block_size;
    inclusive = padded;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
      const int previous = __shfl_up_sync(0xffffffffu, inclusive, delta);
      if (lane >= delta) inclusive += previous;
    }
    if (lane == 31) warp_sums[tid / 32] = inclusive;
  }
  __syncthreads();

  if (tid < experts) {
    int offset = inclusive - padded;
    for (int w = 0; w < tid / 32; ++w) offset += warp_sums[w];
    offsets[tid] = offset;
    if (tid == experts - 1) {
      offsets[experts] = offset + padded;
      *total_tokens_post_pad = offset + padded;
    }
  }
  __syncthreads();

  const int total = offsets[experts];
  for (int index = tid; index < total; index += 256) {
    sorted_token_ids[index] = pairs;
  }
  if (tid < experts) {
    for (int index = offsets[tid]; index < offsets[tid + 1]; index += moe_block_size) {
      expert_ids[index / moe_block_size] = tid;
    }
  }
  __syncthreads();

  for (int base = 0; base < pairs; base += 256) {
    const int pair = base + tid;
    const int expert = pair < pairs ? topk_ids[pair] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, expert);
    if (expert >= 0 && expert < experts) {
      const int rank = __popc(peers & ((1u << lane) - 1));
      sorted_token_ids[offsets[expert] + warp_counts[pair / 32][expert] + rank] = pair;
    }
  }
}

}  // namespace sm80_moe
