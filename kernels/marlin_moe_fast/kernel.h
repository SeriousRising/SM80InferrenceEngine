// SPDX-License-Identifier: Apache-2.0
// Raw-pointer ABI for the SM80 Marlin NVFP4 MoE fast kernel set; no Torch types.
// Keeps exact 22-argument ABI parity with kernels/marlin_moe/kernel.h so
// MarlinFastBackend shares MarlinBackend's repacked tensors, locks, and scratch.
#pragma once

#include <cstdint>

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

#define MARLIN_NVFP4_TILE(symbol, threads, n_blocks, k_blocks, m8, stages)     \
  extern "C" __global__ void symbol(MARLIN_KERNEL_PARAMS) {                    \
    marlin_moe_fast_wna16::MarlinDevice<                                       \
        vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(),        \
        vllm::kFE4M3fn.id(), threads, 1, n_blocks, k_blocks, m8, stages, 1,    \
        false>(MARLIN_KERNEL_ARGS);                                            \
  }

#define MARLIN_NVFP4_FAST_ENTRY(symbol, threads, n_blocks, k_blocks, stages) \
  MARLIN_NVFP4_TILE(symbol, threads, n_blocks, k_blocks, true, stages)

#define MARLIN_NVFP4_FAST_M16_ENTRY(symbol, threads, n_blocks, k_blocks, stages) \
  MARLIN_NVFP4_TILE(symbol, threads, n_blocks, k_blocks, false, stages)
