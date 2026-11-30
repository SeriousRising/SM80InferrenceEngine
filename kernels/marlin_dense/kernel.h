// SPDX-License-Identifier: Apache-2.0
// Raw-pointer ABI for the vLLM dense Marlin (gptq_marlin) compute body;
// no Torch types. Boolean kernel parameters cross the driver ABI as
// int32 and are converted in the entry wrappers.
#pragma once

#include <cstdint>

#define MARLIN_DENSE_KERNEL_PARAMS                                             \
  const int4 *__restrict__ A, const int4 *__restrict__ B,                      \
      int4 *__restrict__ C, int4 *__restrict__ C_tmp,                          \
      const int4 *__restrict__ b_bias_ptr,                                     \
      const float *__restrict__ a_scales_ptr,                                  \
      const int4 *__restrict__ scales_ptr,                                     \
      const float *__restrict__ global_scale_ptr,                              \
      const int4 *__restrict__ zp_ptr, int32_t prob_m, int32_t prob_n,         \
      int32_t prob_k, int32_t lda, int32_t *locks, int32_t has_bias,           \
      int32_t use_atomic_add, int32_t use_fp32_reduce, int32_t max_shared_mem

// One SM80 BF16/U8B128 instantiation: per-output-channel scales
// (group_blocks = -1, i.e. group_size -1 upstream), 4 pipeline stages,
// `m_blocks` 16-row threadblock M tiles. `m8` selects upstream's
// m_block_size_8 variant (m_blocks 1 only), used when prob_m <= 8.
#define MARLIN_DENSE_U8_ENTRY(symbol, threads, m_blocks, n_blocks, k_blocks,   \
                              m8)                                              \
  extern "C" __global__ void symbol(MARLIN_DENSE_KERNEL_PARAMS) {              \
    marlin::MarlinDevice<vllm::kBFloat16.id(), vllm::kU8B128.id(),             \
                         vllm::kBFloat16.id(), vllm::kBFloat16.id(), threads,  \
                         m_blocks, n_blocks, k_blocks, m8, 4, -1, false>(      \
        A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr,                  \
        global_scale_ptr, zp_ptr, prob_m, prob_n, prob_k, lda, locks,          \
        has_bias != 0, use_atomic_add != 0, use_fp32_reduce != 0,              \
        max_shared_mem);                                                       \
  }

// Wave Q18: 3-stage SM80 BF16/U8B128 instantiation with explicit
// `__launch_bounds__(threads, min_blocks)` to sustain multi-CTA/SM occupancy
// and preserve L1 cache alongside resident CTAs on M <= 8 decode shapes.
#define MARLIN_DENSE_U8_S3_ENTRY(symbol, threads, m_blocks, n_blocks,          \
                                 k_blocks, m8, min_blocks)                     \
  extern "C" __global__ __launch_bounds__(threads, min_blocks) void            \
      symbol(MARLIN_DENSE_KERNEL_PARAMS) {                                     \
    marlin::MarlinDevice<vllm::kBFloat16.id(), vllm::kU8B128.id(),             \
                         vllm::kBFloat16.id(), vllm::kBFloat16.id(), threads,  \
                         m_blocks, n_blocks, k_blocks, m8, 3, -1, false>(      \
        A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr,                  \
        global_scale_ptr, zp_ptr, prob_m, prob_n, prob_k, lda, locks,          \
        has_bias != 0, use_atomic_add != 0, use_fp32_reduce != 0,              \
        max_shared_mem);                                                       \
  }

// Wave D5: Zero-lock SM80 3-stage N=32 BF16/U8B128 instantiation (`K=128`,
// `threads=128`) reading existing 16x64 Marlin-repacked weights with zero
// Stream-K locks and zero C_tmp traffic.
#define MARLIN_DENSE_U8_N32_S3_ENTRY(symbol, threads, m_blocks, m8,            \
                                     min_blocks)                               \
  extern "C" __global__ __launch_bounds__(threads, min_blocks) void            \
      symbol(MARLIN_DENSE_KERNEL_PARAMS) {                                     \
    marlin::MarlinDeviceU8N32<threads, m_blocks, m8, 3>(                       \
        A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr,                  \
        global_scale_ptr, zp_ptr, prob_m, prob_n, prob_k, lda, locks,          \
        has_bias != 0, use_atomic_add != 0, use_fp32_reduce != 0,              \
        max_shared_mem);                                                       \
  }

// Wave D8: Coalesced N=64 parallel self-cleaning Split-K=4 3-stage SM80 m8
// BF16/U8B128 decode instantiation (`K=128`, `N=64`, `threads=128`, `SPLIT_K=4`).
#define MARLIN_DENSE_U8_N64_SK4_S3_ENTRY(symbol, threads, m_blocks, m8,        \
                                         split_k, min_blocks)                  \
  extern "C" __global__ __launch_bounds__(threads, min_blocks) void            \
      symbol(MARLIN_DENSE_KERNEL_PARAMS) {                                     \
    marlin::MarlinDeviceU8N64SplitK<threads, m_blocks, m8, 3, split_k>(        \
        A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr,                  \
        global_scale_ptr, zp_ptr, prob_m, prob_n, prob_k, lda, locks,          \
        has_bias != 0, use_atomic_add != 0, use_fp32_reduce != 0,              \
        max_shared_mem);                                                       \
  }

// Symmetric INT4 weights, one BF16 scale per 128 K elements.
#define MARLIN_DENSE_U4_G128_ENTRY(symbol, threads, mb, nb, kb, m8, stages, ctas) \
  extern "C" __global__ __launch_bounds__(threads, ctas) void                  \
      symbol(MARLIN_DENSE_KERNEL_PARAMS) {                                     \
    marlin::MarlinDevice<vllm::kBFloat16.id(), vllm::kU4B8.id(),               \
                         vllm::kBFloat16.id(), vllm::kBFloat16.id(), threads,  \
                         mb, nb, kb, m8, stages, 8, false, true>(              \
        A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr,                  \
        global_scale_ptr, zp_ptr, prob_m, prob_n, prob_k, lda, locks,          \
        has_bias != 0, false, true, max_shared_mem);                                                       \
  }
