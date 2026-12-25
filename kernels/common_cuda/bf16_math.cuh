// SPDX-License-Identifier: Apache-2.0
// BF16 bit conversions, sums of squares, and warp reductions and shuffles that the raw CUDA kernel packs share.
#pragma once

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

// ============================================================================
// BF16 Bits
// ============================================================================

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
  const __nv_bfloat16 h = __float2bfloat16_rn(x);
  return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float bf16_lo_f32(uint32_t pair) {
  return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float bf16_hi_f32(uint32_t pair) {
  return __uint_as_float(pair & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// BF16 * BF16 has <= 16 mantissa bits, so both squares are exact in FP32.
__device__ __forceinline__ float pair_sum_sq(uint32_t pair) {
  const float a = bf16_lo_f32(pair);
  const float b = bf16_hi_f32(pair);
  return fmaf(b, b, a * a);
}

__device__ __forceinline__ float vec8_sum_sq(uint4 v) {
  return (pair_sum_sq(v.x) + pair_sum_sq(v.y)) +
         (pair_sum_sq(v.z) + pair_sum_sq(v.w));
}

// Hyper-connection mix s + inj_w * b. The separate mul + add avoids FMA divergence from eager
// PyTorch/Triton, which would turn 1-ULP combined differences into 2-ULP normalized ones.
__device__ __forceinline__ uint32_t combine_pair_bf16(uint32_t s_pair, uint32_t b_pair, float inj_w) {
  const float s0 = bf16_lo_f32(s_pair);
  const float s1 = bf16_hi_f32(s_pair);
  const float b0 = bf16_lo_f32(b_pair);
  const float b1 = bf16_hi_f32(b_pair);
  return pack_bf16x2_rn(__fadd_rn(s0, __fmul_rn(inj_w, b0)), __fadd_rn(s1, __fmul_rn(inj_w, b1)));
}

__device__ __forceinline__ uint4 combine_vec_bf16(uint4 s_vec, uint4 b_vec, float inj_w) {
  return make_uint4(
      combine_pair_bf16(s_vec.x, b_vec.x, inj_w),
      combine_pair_bf16(s_vec.y, b_vec.y, inj_w),
      combine_pair_bf16(s_vec.z, b_vec.z, inj_w),
      combine_pair_bf16(s_vec.w, b_vec.w, inj_w));
}

// ============================================================================
// Warp Reductions & Shuffles
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ uint32_t select_word(uint4 v, int i) {
  return (i & 2) ? ((i & 1) ? v.w : v.z) : ((i & 1) ? v.y : v.x);
}

// 4x4 lane-group word transpose across t = lane & 3 in 3 warp XOR shuffles.
// After transpose, lane (g, t)'s component s holds lane (g, s)'s original word t.
__device__ __forceinline__ uint4 transpose_words(uint4 values, int t) {
  const uint4 diagonal = {
      select_word(values, t),
      __shfl_xor_sync(0xffffffffu, select_word(values, t ^ 1), 1),
      __shfl_xor_sync(0xffffffffu, select_word(values, t ^ 2), 2),
      __shfl_xor_sync(0xffffffffu, select_word(values, t ^ 3), 3),
  };
  return {
      select_word(diagonal, t),
      select_word(diagonal, t ^ 1),
      select_word(diagonal, t ^ 2),
      select_word(diagonal, t ^ 3),
  };
}

// Vector `chunk` of a row, or zeros for a null row.
template <bool ReadOnly>
__device__ __forceinline__ uint4 load_vector(const uint4* row, int chunk) {
  if (row == nullptr) {
    return make_uint4(0u, 0u, 0u, 0u);
  }
  if constexpr (ReadOnly) {
    return __ldg(row + chunk);
  }
  return row[chunk];
}
