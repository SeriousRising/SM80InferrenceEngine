// SPDX-License-Identifier: Apache-2.0
// Fast SM80 W8A16 lm_head GEMV kernels outputting FP32 logits:
//   logits[m, v] = scale[v] * sum_{k=0..K-1} fp32(x[m, k]) * float(q[v, k])
// q: I8 [V, K] row-major signed int8; scale: F32 [V]; x: BF16 [M, K]; logits: F32 [M, V].
// 128 threads/CTA (4 warps, 1 warp per vocab row), coalesced int4 (16B/lane = 512B/warp)
// weight loads + uint4 BF16 activation loads, 0 B shared memory, 0 B spills.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

// Bit-exact conversion of 4 packed signed int8 bytes in `packed` to 4 FP32 values
// using XOR 0x80 + __byte_perm into 2^23 + (s + 128) - (2^23 + 128).
__device__ __forceinline__ void decode_i8x4_f32(uint32_t packed, float out[4]) {
  const uint32_t biased = packed ^ 0x80808080u;
  constexpr uint32_t fp32_base = 0x4B000000u;  // 8388608.0f
  constexpr float bias = 8388736.0f;           // 8388608.0f + 128.0f
  out[0] = __uint_as_float(__byte_perm(biased, fp32_base, 0x7650)) - bias;
  out[1] = __uint_as_float(__byte_perm(biased, fp32_base, 0x7651)) - bias;
  out[2] = __uint_as_float(__byte_perm(biased, fp32_base, 0x7652)) - bias;
  out[3] = __uint_as_float(__byte_perm(biased, fp32_base, 0x7653)) - bias;
}

__device__ __forceinline__ float dot_bf16x8_f32(float acc, uint4 xv, const float w[8]) {
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const float2 a0 = __bfloat1622float2(x2[0]);
  const float2 a1 = __bfloat1622float2(x2[1]);
  const float2 a2 = __bfloat1622float2(x2[2]);
  const float2 a3 = __bfloat1622float2(x2[3]);
  acc = fmaf(a0.x, w[0], acc);
  acc = fmaf(a0.y, w[1], acc);
  acc = fmaf(a1.x, w[2], acc);
  acc = fmaf(a1.y, w[3], acc);
  acc = fmaf(a2.x, w[4], acc);
  acc = fmaf(a2.y, w[5], acc);
  acc = fmaf(a3.x, w[6], acc);
  acc = fmaf(a3.y, w[7], acc);
  return acc;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

}  // namespace

// Grid: (cdiv(V, 4), M, 1), Block: (128, 1, 1) (4 warps, 1 warp per vocab row).
extern "C" __global__ void hy4_w8a16_head_gemv_f32(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ q,
    const float* __restrict__ scale,
    float* __restrict__ logits,
    int32_t m,
    int32_t v,
    int32_t k) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int v_idx = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row = static_cast<int>(blockIdx.y);
  if (v_idx >= v || row >= m) return;

  const int8_t* q_row = q + static_cast<int64_t>(v_idx) * k;
  const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * k;

  float acc = 0.0f;
  const bool vec_aligned =
      ((k & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(q_row) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0);

  if (vec_aligned) {
    for (int col = lane * 16; col < k; col += 512) {
      const int4 qv = __ldg(reinterpret_cast<const int4*>(q_row + col));
      const uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(x_row + col));
      const uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(x_row + col + 8));

      float w0[8];
      decode_i8x4_f32(static_cast<uint32_t>(qv.x), w0);
      decode_i8x4_f32(static_cast<uint32_t>(qv.y), w0 + 4);
      acc = dot_bf16x8_f32(acc, xv0, w0);

      float w1[8];
      decode_i8x4_f32(static_cast<uint32_t>(qv.z), w1);
      decode_i8x4_f32(static_cast<uint32_t>(qv.w), w1 + 4);
      acc = dot_bf16x8_f32(acc, xv1, w1);
    }
  } else {
    for (int col = lane; col < k; col += 32) {
      acc = fmaf(__bfloat162float(__ldg(x_row + col)),
                 static_cast<float>(__ldg(q_row + col)), acc);
    }
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    logits[static_cast<int64_t>(row) * v + v_idx] = acc * __ldg(scale + v_idx);
  }
}

// Multi-row W8A16 lm_head GEMV reading q ONCE per up to 6 token rows (M <= 6 single-pass).
// Grid: (cdiv(V, 4), cdiv(M, 6), 1), Block: (128, 1, 1).
extern "C" __global__ void hy4_w8a16_head_gemv_m6_f32(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ q,
    const float* __restrict__ scale,
    float* __restrict__ logits,
    int32_t m,
    int32_t v,
    int32_t k) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int v_idx = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row_base = static_cast<int>(blockIdx.y) * 6;
  if (v_idx >= v || row_base >= m) return;

  const int rows_here = (m - row_base < 6) ? (m - row_base) : 6;
  const int8_t* q_row = q + static_cast<int64_t>(v_idx) * k;
  const __nv_bfloat16* x_base = x + static_cast<int64_t>(row_base) * k;

  float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const bool vec_aligned =
      ((k & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(q_row) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(x_base) & 15u) == 0);

  if (vec_aligned) {
    if (rows_here == 6) {
      for (int col = lane * 16; col < k; col += 512) {
        const int4 qv = __ldg(reinterpret_cast<const int4*>(q_row + col));
        float w[8];

        decode_i8x4_f32(static_cast<uint32_t>(qv.x), w);
        decode_i8x4_f32(static_cast<uint32_t>(qv.y), w + 4);
#pragma unroll
        for (int r = 0; r < 6; ++r) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
              x_base + static_cast<int64_t>(r) * k + col));
          acc[r] = dot_bf16x8_f32(acc[r], xv, w);
        }

        decode_i8x4_f32(static_cast<uint32_t>(qv.z), w);
        decode_i8x4_f32(static_cast<uint32_t>(qv.w), w + 4);
#pragma unroll
        for (int r = 0; r < 6; ++r) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
              x_base + static_cast<int64_t>(r) * k + col + 8));
          acc[r] = dot_bf16x8_f32(acc[r], xv, w);
        }
      }
    } else {
      for (int col = lane * 16; col < k; col += 512) {
        const int4 qv = __ldg(reinterpret_cast<const int4*>(q_row + col));
        float w[8];

        decode_i8x4_f32(static_cast<uint32_t>(qv.x), w);
        decode_i8x4_f32(static_cast<uint32_t>(qv.y), w + 4);
#pragma unroll
        for (int r = 0; r < 6; ++r) {
          if (r < rows_here) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                x_base + static_cast<int64_t>(r) * k + col));
            acc[r] = dot_bf16x8_f32(acc[r], xv, w);
          }
        }

        decode_i8x4_f32(static_cast<uint32_t>(qv.z), w);
        decode_i8x4_f32(static_cast<uint32_t>(qv.w), w + 4);
#pragma unroll
        for (int r = 0; r < 6; ++r) {
          if (r < rows_here) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                x_base + static_cast<int64_t>(r) * k + col + 8));
            acc[r] = dot_bf16x8_f32(acc[r], xv, w);
          }
        }
      }
    }
  } else {
    for (int col = lane; col < k; col += 32) {
      const float wf = static_cast<float>(__ldg(q_row + col));
#pragma unroll
      for (int r = 0; r < 6; ++r) {
        if (r < rows_here) {
          acc[r] = fmaf(__bfloat162float(__ldg(x_base + static_cast<int64_t>(r) * k + col)),
                        wf, acc[r]);
        }
      }
    }
  }

  const float s = (lane == 0) ? __ldg(scale + v_idx) : 0.0f;
#pragma unroll
  for (int r = 0; r < 6; ++r) {
    const float sum = warp_reduce_sum(acc[r]);
    if (lane == 0 && r < rows_here) {
      logits[static_cast<int64_t>(row_base + r) * v + v_idx] = sum * s;
    }
  }
}
