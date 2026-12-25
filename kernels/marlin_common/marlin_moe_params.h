// SPDX-License-Identifier: Apache-2.0
// Launch parameters of the stock and the fast Marlin MoE kernels. Both sets take
// the same 22, so MarlinFastBackend can share MarlinBackend's repacked tensors,
// locks and scratch.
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
