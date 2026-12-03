// SPDX-License-Identifier: Apache-2.0
// Upgraded SM80 Hy4 NVFP4 Marlin MoE fast kernel set using RawE4m3 scales
// (exact Hy4 NVFP4 weight & raw E4M3 scale layout; zero weight repacking changes).
#define MARLIN_NAMESPACE_NAME hy4_marlin_fast_wna16
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "../marlin_moe_fast/kernel.h"
#include "marlin_template_raw.h"
#include "marlin_dp_prefill.cuh"

namespace {

struct RawE4m3 {
  __device__ static __forceinline__ __nv_bfloat162 decode_hi_bytes(unsigned v) {
    // Low 16-bit lane holds byte1 in bits [15:8]; high 16-bit lane holds byte3 in bits [31:24].
    // Shift magnitude [e3..e0 | m2..m0] right by 4 into BF16 [0000 e3..e0 | m2..m0 0000]:
    // - Normals:    (-1)^s * (1 + m/8) * 2^(e - 127)
    // - Subnormals: (-1)^s * (m/8) * 2^-126 (exact BF16 subnormal)
    // - Zeroes:     +/-0.0 (exact signed zero)
    // - NaN (0x7F/0xFF => mag == 0x07F0): (mag + 0x0010) sets bit 11 (0x0800),
    //   and nan_bit * 15 sets BF16 exponent bits [14:11] -> 0x7FF0 / 0xFFF0 (NaN).
    // SM80 fma.rn.bf16x2 (without .ftz) multiplies by 2^120 (0x7B80) to restore the
    // E4M3 bias (127 - 7 = 120), normalizing subnormals exactly and canonicalizing NaNs.
    const unsigned mag = (v & 0x7F007F00u) >> 4;
    const unsigned nan_bit = (mag + 0x00100010u) & 0x08000800u;
    const unsigned body = mag + nan_bit * 15u;
    const unsigned raw = (v & 0x80008000u) | body;
    constexpr unsigned kBiasBits = 0x7B807B80u;  // bfloat162(2^120, 2^120)
    return __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw),
                   *reinterpret_cast<const __nv_bfloat162*>(&kBiasBits));
  }

  __device__ static __forceinline__ void decode(unsigned q, __nv_bfloat162* out) {
    // Two adjacent columns in each fragment are in bytes [0,2] and [1,3].
    // q already has bytes [1,3] in the high byte of each 16-bit lane;
    // (q << 8) places bytes [0,2] in the high byte of each 16-bit lane.
    out[1] = decode_hi_bytes(q);
    out[0] = decode_hi_bytes(q << 8);
  }
};

}  // namespace

// 3-stage SM80 L1-preserving tile for M=1..16 decode/verify (fits in 48 KiB smem).
// At <=96 regs/thread (128 threads), fits 5 CTAs/SM (20 warps/SM) with 0 spills.
extern "C" __global__ void __maxnreg__(96) hy4_marlin_m8_s3(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_fast_wna16::MarlinDevice<
      vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(),
      vllm::kFE4M3fn.id(), 128, 1, 8, 4, true, 3, 1, false, false, false, RawE4m3>(
      A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr, global_scale_ptr,
      zp_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_past_padded_ptr,
      topk_weights_ptr, top_k, false, prob_m, prob_n, prob_k, locks,
      false, false, true);
}

// Persistent zero-lock data-parallel m8 N=64 tile (64 threads, 10 KiB smem).
// At <=80 regs/thread, fits 12 CTAs/SM (24 warps/SM) with 0 spills.
extern "C" __global__ void __maxnreg__(80) hy4_marlin_m8_n64_dp(MARLIN_KERNEL_PARAMS) {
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
// At <=80 regs/thread, saturates the SM80 smem occupancy ceiling (9 CTAs/SM) with 0 spills.
extern "C" __global__ void __maxnreg__(80) hy4_marlin_m8_n128_dp(MARLIN_KERNEL_PARAMS) {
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
// At <=128 regs/thread, fits 4 CTAs/SM (16 warps/SM) with 0 spills.
extern "C" __global__ void __maxnreg__(128) hy4_marlin_m16_n128_s3(MARLIN_KERNEL_PARAMS) {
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
// At <=128 regs/thread, fits 4 CTAs/SM (16 warps/SM, smem ceiling) with 0 spills.
extern "C" __global__ void __maxnreg__(128) hy4_marlin_m16_n256_s3(MARLIN_KERNEL_PARAMS) {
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
// At <=160 regs/thread, fits 3 CTAs/SM (12 warps/SM, +50% occupancy vs 191 regs) with 0 spills.
extern "C" __global__ void __maxnreg__(160) hy4_marlin_m32_n256_s3(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_fast_wna16::MarlinDevice<
      vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(),
      vllm::kFE4M3fn.id(), 128, 2, 16, 4, false, 3, 1, false, false, false, RawE4m3>(
      A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr, global_scale_ptr,
      zp_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_past_padded_ptr,
      topk_weights_ptr, top_k, false, prob_m, prob_n, prob_k, locks,
      false, false, true);
}

#define MARLIN_MOE_M64
#include "marlin_template_raw.h"
#undef MARLIN_MOE_M64

// Wide 3-stage m64 N=256 tile for large prefill chunks (M=1024/2048, 256 threads, ~61 KiB smem).
// Two 4-warp groups share each staged B/scale tile across distinct 32-row halves of m64.
extern "C" __global__ void __maxnreg__(168) hy4_marlin_m64_n256_s3(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_fast_wna16::MarlinDeviceM64<
      vllm::kBFloat16.id(), vllm::kFE2M1f.id(), vllm::kBFloat16.id(),
      vllm::kFE4M3fn.id(), 256, 4, 16, 4, false, 3, 1, false, false, false, RawE4m3>(
      A, B, C, C_tmp, b_bias_ptr, a_scales_ptr, scales_ptr, global_scale_ptr,
      zp_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_past_padded_ptr,
      topk_weights_ptr, top_k, false, prob_m, prob_n, prob_k, locks,
      false, false, true);
}

// Wave N12-D: High-occupancy zero-lock DP 3-stage m32 N=256 prefill tile (128 threads, 40,192 B smem).
// At <=128 regs/thread, fits 4 CTAs/SM (16 warps/SM, 296 resident CTAs on 74 SMs) with 0 spills.
extern "C" __global__ void __maxnreg__(128) hy4_marlin_m32_n256_dp_s3(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_dp_prefill::marlin_dp_prefill_impl<2, 16, 3>(
      A, B, C, scales_ptr, global_scale_ptr, sorted_token_ids_ptr, expert_ids_ptr,
      num_tokens_past_padded_ptr, top_k, prob_m, prob_n, prob_k);
}

// Wave N12-D: High-occupancy zero-lock DP 3-stage m32 N=128 prefill tile (128 threads, 26,368 B smem).
// At <=128 regs/thread, fits 4 CTAs/SM (16 warps/SM, 296 resident CTAs on 74 SMs) with 0 spills.
extern "C" __global__ void __maxnreg__(128) hy4_marlin_m32_n128_dp_s3(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_dp_prefill::marlin_dp_prefill_impl<2, 8, 3>(
      A, B, C, scales_ptr, global_scale_ptr, sorted_token_ids_ptr, expert_ids_ptr,
      num_tokens_past_padded_ptr, top_k, prob_m, prob_n, prob_k);
}

// Wave N12-D: High-occupancy zero-lock DP 3-stage m16 N=256 prefill tile (128 threads, 33,920 B smem).
// At <=96 regs/thread, saturates the SM80 smem occupancy ceiling (4 CTAs/SM = 16 warps/SM) with 0 spills.
extern "C" __global__ void __maxnreg__(96) hy4_marlin_m16_n256_dp_s3(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_dp_prefill::marlin_dp_prefill_impl<1, 16, 3>(
      A, B, C, scales_ptr, global_scale_ptr, sorted_token_ids_ptr, expert_ids_ptr,
      num_tokens_past_padded_ptr, top_k, prob_m, prob_n, prob_k);
}

// Wave N13-D: High-occupancy zero-lock DP 3-stage m64 N=256 prefill tile (256 threads, 52,736 B smem).
// Two 4-warp groups share each staged B/scale tile across 32-row halves of m64.
// At <=128 regs/thread, fits 2 CTAs/SM (16 warps/SM, 148 resident CTAs on 74 SMs) with 0 spills.
extern "C" __global__ void __maxnreg__(128) hy4_marlin_m64_n256_dp_s3(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_dp_prefill::marlin_dp_prefill_impl<4, 16, 3>(
      A, B, C, scales_ptr, global_scale_ptr, sorted_token_ids_ptr, expert_ids_ptr,
      num_tokens_past_padded_ptr, top_k, prob_m, prob_n, prob_k);
}

// Wave N15-C: Quad-shuffle scale-decode + early k=0 branchless 3-stage DP m64 N=256 prefill
// (256 threads, 52,864 B smem -> 2 CTAs/SM + 60 KiB L1, <=128 regs/thread, 0 spills).
extern "C" __global__ void __maxnreg__(128) hy4_marlin_m64_n256_dp_s3_v2(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_dp_prefill::marlin_dp_prefill_v2_impl<4, 16, 3>(
      A, B, C, scales_ptr, global_scale_ptr, sorted_token_ids_ptr, expert_ids_ptr,
      num_tokens_past_padded_ptr, top_k, prob_m, prob_n, prob_k);
}

// Wave N15-C: Quad-shuffle scale-decode + early k=0 branchless 4-stage DP m64 N=256 prefill
// (256 threads, 70,272 B smem -> 2 CTAs/SM = 148 resident CTAs, 2.75 K-tiles HBM hiding, <=128 regs, 0 spills).
extern "C" __global__ void __maxnreg__(128) hy4_marlin_m64_n256_dp_s4(MARLIN_KERNEL_PARAMS) {
  if (mul_topk_weights || has_bias || use_atomic_add || !use_fp32_reduce) __trap();
  hy4_marlin_dp_prefill::marlin_dp_prefill_v2_impl<4, 16, 4>(
      A, B, C, scales_ptr, global_scale_ptr, sorted_token_ids_ptr, expert_ids_ptr,
      num_tokens_past_padded_ptr, top_k, prob_m, prob_n, prob_k);
}
