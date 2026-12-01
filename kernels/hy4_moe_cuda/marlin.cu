// SPDX-License-Identifier: Apache-2.0
#include "hy4.cuh"
#include "../marlin_moe/marlin_template.h"
#include <cuda_fp8.h>

namespace {
struct RawE4m3 {
  __device__ static __forceinline__ void decode(unsigned q, __nv_bfloat162* out) {
    // Two adjacent columns in each fragment are in bytes [0,2] and [1,3].
    unsigned ordered = __byte_perm(q, 0, 0x3120);
    __nv_fp8x2_e4m3 a, b;
    a.__x = static_cast<uint16_t>(ordered);
    b.__x = static_cast<uint16_t>(ordered >> 16);
    out[0] = __float22bfloat162_rn(static_cast<float2>(a));
    out[1] = __float22bfloat162_rn(static_cast<float2>(b));
  }
};
}

extern "C" __global__ void hy4_marlin(MARLIN_KERNEL_PARAMS) {
  // Three square projections. Each [E,2] global-scale entry repeats that
  // projection's original FP32 scale for the two column halves.
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  marlin_moe_wna16::MarlinDevice<
      vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(),
      vllm::kFE4M3fn.id(), 128, 1, 8, 4, true, 4, 1, false, RawE4m3>(
      A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr, global_scale_ptr,
      zp_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_past_padded_ptr,
      topk_weights_ptr, top_k, false, prob_m, prob_n, prob_k, locks,
      false, false, true);
}

extern "C" __global__ void hy4_repack_scales(
    const uint8_t* raw, uint8_t* packed, int n, int groups) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n * groups) return;
  const int group = idx / n, col = idx % n;
  const int interleaved = (col & ~3) | ((col & 1) << 1) | ((col & 2) >> 1);
  const int local = interleaved % 64;
  const int source_col = (col & ~63) + local / 8 + 8 * (local % 8);
  const size_t base = size_t(blockIdx.y) * n * groups;
  packed[base + idx] = raw[base + source_col * groups + group];
}
