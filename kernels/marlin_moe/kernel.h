// SPDX-License-Identifier: Apache-2.0
// Raw-pointer ABI for the vLLM Marlin MoE compute body; no Torch types.
#pragma once

#include "../marlin_common/marlin_moe_params.h"

#define MARLIN_KERNEL_ARGS                                                    \
  A, B, C, C_tmp, b_bias_ptr, scales_ptr, global_scale_ptr,                   \
      sorted_token_ids_ptr, expert_ids_ptr,                                  \
      num_tokens_past_padded_ptr, topk_weights_ptr, top_k, mul_topk_weights, \
      prob_m, prob_n, prob_k, locks, has_bias, use_atomic_add,               \
      use_fp32_reduce

#define MARLIN_NVFP4_ENTRY(symbol, threads, n_blocks, k_blocks)                \
  extern "C" __global__ void symbol(MARLIN_KERNEL_PARAMS) {                    \
    marlin_moe_wna16::MarlinDevice<threads, n_blocks, k_blocks>(               \
        MARLIN_KERNEL_ARGS);                                                   \
  }
