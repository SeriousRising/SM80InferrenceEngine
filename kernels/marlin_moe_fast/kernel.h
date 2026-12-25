// SPDX-License-Identifier: Apache-2.0
// Raw-pointer ABI for the SM80 Marlin NVFP4 MoE fast kernel set; no Torch types.
#pragma once

#include "../marlin_common/marlin_moe_params.h"
#include <math.h>

#define MARLIN_KERNEL_ARGS                                                    \
  A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr, global_scale_ptr,     \
      sorted_token_ids_ptr, expert_ids_ptr,                                  \
      num_tokens_past_padded_ptr, topk_weights_ptr, top_k, mul_topk_weights, \
      prob_m, prob_n, prob_k, locks, has_bias, use_atomic_add,               \
      use_fp32_reduce

// The smallest pre-fusion m8 entry used 119 registers with the offline SM80
// toolchain. Keep that ceiling while eliminating its 32-byte local bias array.
// At 128 registers, a fused 128-thread tile fits four CTAs in an SM80 register file.
// An m32 tile (m_blocks == 2) holds twice the FragC accumulators of m16.
// Fused NVFP4 fits within 168 registers, which allows three CTAs per SM.
// The wide m64 tile spills at 128 registers even with the split across M.
#define MARLIN_NVFP4_TILE_M(symbol, threads, m_blocks, n_blocks, k_blocks, m8, \
                            stages, fuse)                                      \
  extern "C" __global__ void __maxnreg__(                                      \
      (m_blocks) == 4 ? ((fuse) ? 168 : ((threads) == 128 ? 174 : 176))        \
      : (m_blocks) == 2 ? (fuse ? 168 : 255)                                   \
                        : (fuse ? 128 : (m8 ? 119 : 255)))                     \
      symbol(MARLIN_KERNEL_PARAMS) {                                           \
    marlin_moe_fast_wna16::MARLIN_MOE_DEVICE<                                  \
        threads, m_blocks, n_blocks, k_blocks, m8, stages, fuse>(              \
        MARLIN_KERNEL_ARGS);                                                   \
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
        threads, 1, n_blocks, k_blocks, m8, stages, fuse, true>(              \
        MARLIN_KERNEL_ARGS);                                                  \
  }

namespace sm80_moe {

__device__ inline float softcapped_swiglu_scalar(
    float gate, float up, float gate_cap, float up_cap) {
  const float g_cap = tanhf(gate / gate_cap) * gate_cap;
  const float sig = 1.0f / (1.0f + expf(-gate));
  const float u_cap = tanhf(up / up_cap) * up_cap;
  return (g_cap * sig) * u_cap;
}

}  // namespace sm80_moe
