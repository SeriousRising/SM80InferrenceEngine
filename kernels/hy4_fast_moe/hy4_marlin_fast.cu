// SPDX-License-Identifier: Apache-2.0
// Upgraded SM80 Hy4 NVFP4 Marlin MoE fast kernel set using RawE4m3 scales
// (exact Hy4 NVFP4 weight & raw E4M3 scale layout; zero weight repacking changes).
#define MARLIN_NAMESPACE_NAME hy4_marlin_fast_wna16
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "../marlin_moe_fast/kernel.h"
#include "marlin_template_raw.h"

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

}  // namespace

// 3-stage SM80 L1-preserving tile for M=1..16 decode/verify (fits in 48 KiB smem).
extern "C" __global__ void __maxnreg__(128) hy4_marlin_m8_s3(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_fast_wna16::MarlinDevice<
      vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(),
      vllm::kFE4M3fn.id(), 128, 1, 8, 4, true, 3, 1, false, false, false, RawE4m3>(
      A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr, global_scale_ptr,
      zp_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_past_padded_ptr,
      topk_weights_ptr, top_k, false, prob_m, prob_n, prob_k, locks,
      false, false, true);
}

// Persistent zero-lock data-parallel m8 N=64 tile (64 threads, 10 KiB smem, 8 CTAs/SM).
extern "C" __global__ void __maxnreg__(128) hy4_marlin_m8_n64_dp(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_fast_wna16::MarlinDevice<
      vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(),
      vllm::kFE4M3fn.id(), 64, 1, 4, 4, true, 3, 1, false, false, true, RawE4m3>(
      A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr, global_scale_ptr,
      zp_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_past_padded_ptr,
      topk_weights_ptr, top_k, false, prob_m, prob_n, prob_k, locks,
      false, false, true);
}

// Persistent zero-lock data-parallel m8 N=128 tile (64 threads, zero thread_block_reduce).
extern "C" __global__ void __maxnreg__(128) hy4_marlin_m8_n128_dp(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_fast_wna16::MarlinDevice<
      vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(),
      vllm::kFE4M3fn.id(), 64, 1, 8, 4, true, 3, 1, false, false, true, RawE4m3>(
      A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr, global_scale_ptr,
      zp_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_past_padded_ptr,
      topk_weights_ptr, top_k, false, prob_m, prob_n, prob_k, locks,
      false, false, true);
}

// Wide 3-stage m16 N=128 tile for medium prefill/batch (block_size=16, 128 threads, ~20 KiB smem).
extern "C" __global__ void hy4_marlin_m16_n128_s3(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_fast_wna16::MarlinDevice<
      vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(),
      vllm::kFE4M3fn.id(), 128, 1, 8, 4, false, 3, 1, false, false, false, RawE4m3>(
      A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr, global_scale_ptr,
      zp_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_past_padded_ptr,
      topk_weights_ptr, top_k, false, prob_m, prob_n, prob_k, locks,
      false, false, true);
}

// Wide 3-stage m16 N=256 tile for medium prefill/batch (block_size=16, 128 threads, ~33 KiB smem).
extern "C" __global__ void hy4_marlin_m16_n256_s3(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_fast_wna16::MarlinDevice<
      vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(),
      vllm::kFE4M3fn.id(), 128, 1, 16, 4, false, 3, 1, false, false, false, RawE4m3>(
      A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr, global_scale_ptr,
      zp_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_past_padded_ptr,
      topk_weights_ptr, top_k, false, prob_m, prob_n, prob_k, locks,
      false, false, true);
}

// Wide 3-stage m32 N=256 tile for M>=32 prefill/batch (128 threads, <=40 KiB smem).
extern "C" __global__ void hy4_marlin_m32_n256_s3(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_fast_wna16::MarlinDevice<
      vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(),
      vllm::kFE4M3fn.id(), 128, 2, 16, 4, false, 3, 1, false, false, false, RawE4m3>(
      A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr, global_scale_ptr,
      zp_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_past_padded_ptr,
      topk_weights_ptr, top_k, false, prob_m, prob_n, prob_k, locks,
      false, false, true);
}
