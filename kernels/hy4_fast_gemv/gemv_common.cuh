// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>
#include <cuda_bf16.h>

namespace hy4_gemv {

constexpr int kWarps = 4;
constexpr int kThreads = 32 * kWarps;  // 128

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, delta);
    }
    return v;
}

__device__ __forceinline__ void dot2_bf16_fp32(
        uint32_t xp, uint32_t wp, float& s0, float& s1) {
    s0 = __fmaf_rn(__uint_as_float(xp << 16),         __uint_as_float(wp << 16),         s0);
    s1 = __fmaf_rn(__uint_as_float(xp & 0xffff0000u), __uint_as_float(wp & 0xffff0000u), s1);
}

__device__ __forceinline__ void dot8_bf16_fp32(
        uint4 xv, uint4 wv, float& s0, float& s1) {
    dot2_bf16_fp32(xv.x, wv.x, s0, s1);
    dot2_bf16_fp32(xv.y, wv.y, s0, s1);
    dot2_bf16_fp32(xv.z, wv.z, s0, s1);
    dot2_bf16_fp32(xv.w, wv.w, s0, s1);
}

__device__ __forceinline__ void unpack8_bf16_fp32(
        uint4 v,
        float& f0, float& f1, float& f2, float& f3,
        float& f4, float& f5, float& f6, float& f7) {
    f0 = __uint_as_float(v.x << 16);
    f1 = __uint_as_float(v.x & 0xffff0000u);
    f2 = __uint_as_float(v.y << 16);
    f3 = __uint_as_float(v.y & 0xffff0000u);
    f4 = __uint_as_float(v.z << 16);
    f5 = __uint_as_float(v.z & 0xffff0000u);
    f6 = __uint_as_float(v.w << 16);
    f7 = __uint_as_float(v.w & 0xffff0000u);
}

__device__ __forceinline__ float dot8_predecoded_bf16(
        float w0, float w1, float w2, float w3,
        float w4, float w5, float w6, float w7,
        uint4 xv) {
    float s0 = 0.0f;
    float s1 = 0.0f;
    s0 = __fmaf_rn(__uint_as_float(xv.x << 16),         w0, s0);
    s1 = __fmaf_rn(__uint_as_float(xv.x & 0xffff0000u), w1, s1);
    s0 = __fmaf_rn(__uint_as_float(xv.y << 16),         w2, s0);
    s1 = __fmaf_rn(__uint_as_float(xv.y & 0xffff0000u), w3, s1);
    s0 = __fmaf_rn(__uint_as_float(xv.z << 16),         w4, s0);
    s1 = __fmaf_rn(__uint_as_float(xv.z & 0xffff0000u), w5, s1);
    s0 = __fmaf_rn(__uint_as_float(xv.w << 16),         w6, s0);
    s1 = __fmaf_rn(__uint_as_float(xv.w & 0xffff0000u), w7, s1);
    return s0 + s1;
}

__device__ __forceinline__ uint32_t pack_bf16_pair(float lo, float hi) {
    const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(lo));
    const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(hi));
    return uint32_t(b0) | (uint32_t(b1) << 16);
}

}  // namespace hy4_gemv
