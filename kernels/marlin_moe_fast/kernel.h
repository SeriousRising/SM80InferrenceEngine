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
// An m32 tile (m_blocks == 2) holds twice the FragC accumulators of m16.
// Fused NVFP4 fits within 168 registers, which allows three CTAs per SM.
// MXFP8 needs a higher cap to avoid spilling.
#define MARLIN_GEMM_ENTRY_M(symbol, m_blocks, m8, fuse, m32_fuse_maxnreg,      \
                            m64_maxnreg)                                      \
  extern "C" __global__ void __maxnreg__(                                      \
      (m_blocks) == 4 ? m64_maxnreg                                           \
      : (m_blocks) == 2 ? (fuse ? m32_fuse_maxnreg : 255)                      \
                        : (fuse ? 128 : (m8 ? 119 : 255))) symbol

#define MARLIN_GEMM_ENTRY(symbol, m8, fuse)                                    \
  MARLIN_GEMM_ENTRY_M(symbol, 1, m8, fuse, 128, 255)

// The wide m64 tile spills at 128 registers even with the split across M.
#define MARLIN_NVFP4_TILE_M(symbol, threads, m_blocks, n_blocks, k_blocks, m8, \
                            stages, fuse)                                      \
  MARLIN_GEMM_ENTRY_M(symbol, m_blocks, m8, fuse, 168,                           \
                      (fuse) ? 168 : ((threads) == 128 ? 174 : 176))            \
  (MARLIN_KERNEL_PARAMS) {                                                     \
    marlin_moe_fast_wna16::MARLIN_MOE_DEVICE<                                   \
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

// Wave D1 (Q41): Persistent zero-lock data-parallel m8 Tensor-Core entries.
// At 128 registers, t64 (2 warps) fits 8 CTAs/SM and t32 (1 warp) fits 16 CTAs/SM
// in an SM80 register file with 0 B spills.
#define MARLIN_NVFP4_DP_TILE(symbol, threads, n_blocks, k_blocks, m8, stages, \
                             fuse)                                            \
  extern "C" __global__ void __maxnreg__(128) symbol(MARLIN_KERNEL_PARAMS) {  \
    marlin_moe_fast_wna16::MARLIN_MOE_DEVICE<                                 \
        vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(),       \
        vllm::kFE4M3fn.id(), threads, 1, n_blocks, k_blocks, m8, stages, 1,   \
        false, fuse, true>(MARLIN_KERNEL_ARGS);                               \
  }

// Device routines shared by the Marlin and Inkling SM80 translation units.
namespace sm80_moe {

__device__ inline float softcapped_swiglu_scalar(
    float gate, float up, float gate_cap, float up_cap) {
  const float g_cap = tanhf(gate / gate_cap) * gate_cap;
  const float sig = 1.0f / (1.0f + expf(-gate));
  const float u_cap = tanhf(up / up_cap) * up_cap;
  return (g_cap * sig) * u_cap;
}

template <int moe_block_size, int max_tokens>
__device__ __forceinline__ void marlin_moe_align_e128_k8_impl(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  constexpr int experts = 128;
  constexpr int topk = 8;
  constexpr int threads = 256;
  // The fused router fits in one pass and can retain each warp's counts.
  constexpr bool use_passes = max_tokens * topk > threads;
  constexpr int partition_size = use_passes ? threads : 32;
  constexpr int max_partitions = (max_tokens * topk + partition_size - 1) / partition_size;
  __shared__ uint16_t partition_counts[max_partitions][experts];
  __shared__ uint8_t pair_local_rank[max_tokens * topk];
  __shared__ int offsets[experts + 1];
  __shared__ int warp_sums[4];
  if (tokens < 0 || tokens > max_tokens || blockDim.x != threads) __trap();
  const int pairs = tokens * topk;
  const int partitions = (pairs + partition_size - 1) / partition_size;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  (void)max_num_tokens_padded;
  (void)max_num_m_blocks;

  if constexpr (use_passes) {
    __shared__ uint16_t warp_counts[threads / 32][experts];
    for (int pass = 0; pass < partitions; ++pass) {
      for (int i = tid; i < (threads / 32) * experts; i += threads) {
        warp_counts[i / experts][i % experts] = 0;
      }
      __syncthreads();

      const int pair = pass * threads + tid;
      const int expert = pair < pairs ? topk_ids[pair] : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, expert);
      const bool valid = expert >= 0 && expert < experts;
      if (valid && lane == __ffs(peers) - 1) warp_counts[warp][expert] = __popc(peers);
      __syncthreads();

      if (tid < experts) {
        int count = 0;
#pragma unroll
        for (int w = 0; w < threads / 32; ++w) count += warp_counts[w][tid];
        partition_counts[pass][tid] = count;
      }
      if (valid) {
        // A pass can contain 256 matches, but its last pair has rank 255.
        int rank = __popc(peers & ((1u << lane) - 1));
        for (int w = 0; w < warp; ++w) rank += warp_counts[w][expert];
        pair_local_rank[pair] = rank;
      }
      __syncthreads();
    }
  } else {
    for (int i = tid; i < partitions * experts; i += threads) {
      partition_counts[i / experts][i % experts] = 0;
    }
    __syncthreads();

    const int expert = tid < pairs ? topk_ids[tid] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, expert);
    if (expert >= 0 && expert < experts && lane == __ffs(peers) - 1) {
      partition_counts[warp][expert] = __popc(peers);
    }
    __syncthreads();
  }

  int padded = 0;
  int inclusive = 0;
  if (tid < experts) {
    // Turn partition counts into exclusive prefixes for stable scatter.
    int count = 0;
    for (int part = 0; part < partitions; ++part) {
      const int next = count + partition_counts[part][tid];
      partition_counts[part][tid] = count;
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
  for (int index = tid; index < total; index += threads) {
    sorted_token_ids[index] = pairs;
  }
  if (tid < experts) {
    for (int index = offsets[tid]; index < offsets[tid + 1]; index += moe_block_size) {
      expert_ids[index / moe_block_size] = tid;
    }
  }
  __syncthreads();

  for (int base = 0; base < pairs; base += threads) {
    const int pair = base + tid;
    const int expert = pair < pairs ? topk_ids[pair] : -1;
    int rank = 0;
    if constexpr (!use_passes) {
      const unsigned peers = __match_any_sync(0xffffffffu, expert);
      rank = __popc(peers & ((1u << lane) - 1));
    }
    if (expert >= 0 && expert < experts) {
      if constexpr (use_passes) rank = pair_local_rank[pair];
      sorted_token_ids[offsets[expert] + partition_counts[pair / partition_size][expert] + rank] = pair;
    }
  }
}

#ifdef __CUDACC__
template <int moe_block_size, int pairs_per_lane, bool validate_capacity_and_fill_unused = false>
__device__ __forceinline__ void marlin_moe_align_fast_e128_k8_impl(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded = 0, int max_num_m_blocks = 0) {
  constexpr int experts = 128;
  constexpr int threads = 1024;
  constexpr int warp_pairs = 32 * pairs_per_lane;
  __shared__ uint16_t warp_counts[32][132];
  __shared__ int offsets[experts + 1];
  __shared__ int warp_sums[4];

  const int tid = threadIdx.x;
  if constexpr (!validate_capacity_and_fill_unused) {
    if (tokens == 0) {
      if (tid == 0) *total_tokens_post_pad = 0;
      return;
    }
  }
  const int pairs = tokens * 8;
  const int active_warps = (pairs + warp_pairs - 1) / warp_pairs;
  const int lane = tid & 31;
  const int warp = tid / 32;
  const int warp_base = warp * warp_pairs;
  int e_reg[pairs_per_lane];
  uint8_t r_reg[pairs_per_lane];

  if (warp < active_warps) {
    if constexpr (pairs_per_lane == 1) {
      e_reg[0] = tid < pairs ? topk_ids[tid] : -1;
    } else {
#pragma unroll
      for (int base_step = 0; base_step < pairs_per_lane; base_step += 4) {
        const int base = warp_base + base_step * 32;
        if ((reinterpret_cast<uintptr_t>(topk_ids) & 15u) == 0 && base + 128 <= pairs) {
          const int4 ids = reinterpret_cast<const int4*>(topk_ids + base)[lane];
          // Redistribute the vector loads into consecutive 32-pair steps.
#pragma unroll
          for (int step = 0; step < 4; ++step) {
            const int src = step * 8 + lane / 4;
            const int x = __shfl_sync(0xffffffffu, ids.x, src);
            const int y = __shfl_sync(0xffffffffu, ids.y, src);
            const int z = __shfl_sync(0xffffffffu, ids.z, src);
            const int w = __shfl_sync(0xffffffffu, ids.w, src);
            const int component = lane & 3;
            e_reg[base_step + step] = component < 2
                ? (component == 0 ? x : y) : (component == 2 ? z : w);
          }
        } else {
#pragma unroll
          for (int step = 0; step < 4; ++step) {
            const int pair = base + step * 32 + lane;
            e_reg[base_step + step] = pair < pairs ? topk_ids[pair] : -1;
          }
        }
      }
    }

    // Each warp owns its row until the CTA barrier below.
#pragma unroll
    for (int e = lane; e < experts; e += 32) warp_counts[warp][e] = 0;
    __syncwarp();
#pragma unroll
    for (int step = 0; step < pairs_per_lane; ++step) {
      const int expert = e_reg[step];
      const unsigned peers = __match_any_sync(0xffffffffu, expert);
      const bool valid = static_cast<unsigned>(expert) < experts;
      const int prior = pairs_per_lane > 1 && valid ? warp_counts[warp][expert] : 0;
      // The last pair's warp-local rank is at most 255, while its count can reach 256.
      r_reg[step] = prior + __popc(peers & ((1u << lane) - 1));
      // Every lane reads the old count before its peer leader updates it.
      if constexpr (pairs_per_lane > 1) __syncwarp();
      if (valid && lane == __ffs(peers) - 1) {
        warp_counts[warp][expert] = prior + __popc(peers);
      }
      if (step + 1 < pairs_per_lane) __syncwarp();
    }
  }
  __syncthreads();

  int padded = 0;
  int inclusive = 0;
  if (tid < experts) {
    int count = 0;
    for (int w = 0; w < active_warps; ++w) {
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
    if (lane == 31) warp_sums[warp] = inclusive;
  }
  __syncthreads();

  if (tid < experts) {
    int offset = inclusive - padded;
    for (int w = 0; w < warp; ++w) offset += warp_sums[w];
    offsets[tid] = offset;
    if (tid == experts - 1) {
      offsets[experts] = offset + padded;
      if constexpr (!validate_capacity_and_fill_unused) {
        *total_tokens_post_pad = offset + padded;
      }
    }
  }
  __syncthreads();

  const int total = offsets[experts];
  if constexpr (validate_capacity_and_fill_unused) {
    const int total_m_blocks = total / moe_block_size;
    if (total > max_num_tokens_padded || total_m_blocks > max_num_m_blocks) __trap();
    if (tid == 0) *total_tokens_post_pad = total;
    for (unsigned b = total_m_blocks + tid; b < static_cast<unsigned>(max_num_m_blocks); b += threads) {
      expert_ids[b] = -1;
    }
  }
  const int misalignment = (reinterpret_cast<uintptr_t>(sorted_token_ids) / sizeof(int32_t)) & 3u;
  const int to_alignment = (4 - misalignment) & 3;
  const int head = total < to_alignment ? total : to_alignment;
  const int vectors = (total - head) / 4;
  if (tid < head) sorted_token_ids[tid] = pairs;
#pragma unroll 1
  for (int i = tid; i < vectors; i += threads) {
    reinterpret_cast<int4*>(sorted_token_ids + head)[i] = make_int4(pairs, pairs, pairs, pairs);
  }
  const int tail = head + vectors * 4 + tid;
  if (tail < total) sorted_token_ids[tail] = pairs;
  if (tid < experts) {
    for (int index = offsets[tid]; index < offsets[tid + 1]; index += moe_block_size) {
      expert_ids[index / moe_block_size] = tid;
    }
  }
  __syncthreads();

  if (warp < active_warps) {
    // The expert's order is lexicographic in (warp, step, lane), as is pair order.
#pragma unroll
    for (int step = 0; step < pairs_per_lane; ++step) {
      const int expert = e_reg[step];
      if (static_cast<unsigned>(expert) < experts) {
        const int index = offsets[expert] + warp_counts[warp][expert] + r_reg[step];
        sorted_token_ids[index] = warp_base + step * 32 + lane;
      }
    }
  }
}
#endif

}  // namespace sm80_moe
