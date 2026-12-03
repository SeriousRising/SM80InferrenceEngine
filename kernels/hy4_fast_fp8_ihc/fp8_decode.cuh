// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace hy4_fast {

// Exact in-register IEEE FP8 E4M3FN -> FP32 (scaled by 2^-8) decoder.
//
// Mapping for each E4M3FN byte code = [s:1][e:4][m:3] into FP16 bits:
//   - bit 15     = s
//   - bit 14     = (mag == 127) ? 1 : 0  (turns 0x3f80 -> 0x7f80, FP16 qNaN)
//   - bits 13..7 = mag (= [e:4][m:3])
//   - bits 6..0  = 0
//
// Every finite E4M3FN code (normals, all 14 subnormals, +0, -0) maps to an
// exact FP16 value equal to (true_e4m3_value * 2^-8), because:
//   - Zero (e=0, m=0):       +-0.0 * 2^8 = +-0.0
//   - Subnormal (e=0, m!=0): FP16 subnormal (-1)^s * 2^-14 * (m/8) * 2^8
//                            = (-1)^s * m * 2^-9 (exact E4M3FN subnormal)
//   - Normal (e=1..15):      FP16 normal (-1)^s * 2^(e-15) * (1+m/8) * 2^8
//                            = (-1)^s * 2^(e-7) * (1+m/8) (exact E4M3FN normal)
//   - NaN (e=15, m=7):       0x7f80 / 0xff80 -> FP16 quiet NaN -> FP32 qNaN
//
// Converting FP16 -> FP32 turns all FP16 subnormals into normal FP32 values
// (exponent >= -17), avoiding FP32 subnormals completely. The factor 256.0f
// is applied once per 128-K scale group (exact exponent shift +8).
__device__ __forceinline__ void decode_fp8x4_scaled256(
        uint32_t w, float& f0, float& f1, float& f2, float& f3) {
    // Bit-exact 9-op pack of 4 E4M3FN bytes into 2 FP16x2 words (scaled by 2^-8):
    //   high byte of each FP16 = [s, nan, e3, e2, e1, e0, m2, m1]
    //   low  byte of each FP16 = [m0, 0,  0,  0,  0,  0,  0,  0]
    const uint32_t m = w & 0x7f7f7f7fu;
    const uint32_t t = m + 0x01010101u;
    uint32_t mt;
    // mt = m | (t & 0x80808080u) -> LOP3 imm 0xf8 = A | (B & C)
    asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(mt) : "r"(m), "r"(t), "r"(0x80808080u));
    uint32_t hi;
    // hi = (w & 0x80808080u) | ((mt >> 1) & ~0x80808080u) -> LOP3 imm 0xe4 = (A & C) | (B & ~C)
    asm("lop3.b32 %0, %1, %2, %3, 0xe4;" : "=r"(hi) : "r"(w), "r"(mt >> 1), "r"(0x80808080u));
    const uint32_t lo = (w << 7) & 0x80808080u;
    const uint32_t h01 = __byte_perm(lo, hi, 0x5140u);
    const uint32_t h23 = __byte_perm(lo, hi, 0x7362u);
    const float2 p01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 p23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    f0 = p01.x;
    f1 = p01.y;
    f2 = p23.x;
    f3 = p23.y;
}

// Exact in-register IEEE FP8 E4M3FN -> BF16x2 (scaled by 2^-8) decoder.
// Every finite E4M3FN value scaled by 2^-8 has at most 3 mantissa bits and
// FP32 exponent >= 110 (normal in both FP32 and BF16), so the low 16 bits of
// the decoded FP32 words are identically zero and qNaN 0x7fc00000 truncates
// cleanly to BF16 qNaN 0x7fc0. Thus BF16x2 packing is a single exact PRMT.
__device__ __forceinline__ void decode_fp8x4_to_bf16x2_scaled256(
        uint32_t w, uint32_t& bf01, uint32_t& bf23) {
    float f0, f1, f2, f3;
    decode_fp8x4_scaled256(w, f0, f1, f2, f3);
    bf01 = __byte_perm(__float_as_uint(f0), __float_as_uint(f1), 0x7632u);
    bf23 = __byte_perm(__float_as_uint(f2), __float_as_uint(f3), 0x7632u);
}

__device__ __forceinline__ void dot4_bf16_fp32(
        uint32_t a01, uint32_t a23,
        float w0, float w1, float w2, float w3,
        float& s0, float& s1) {
    s0 = __fmaf_rn(__uint_as_float(a01 << 16),         w0, s0);
    s1 = __fmaf_rn(__uint_as_float(a01 & 0xffff0000u), w1, s1);
    s0 = __fmaf_rn(__uint_as_float(a23 << 16),         w2, s0);
    s1 = __fmaf_rn(__uint_as_float(a23 & 0xffff0000u), w3, s1);
}

__device__ __forceinline__ float dot16_fp8_bf16_scaled256(
        uint4 qv, uint4 x0, uint4 x1) {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float w0, w1, w2, w3;

    decode_fp8x4_scaled256(qv.x, w0, w1, w2, w3);
    dot4_bf16_fp32(x0.x, x0.y, w0, w1, w2, w3, s0, s1);

    decode_fp8x4_scaled256(qv.y, w0, w1, w2, w3);
    dot4_bf16_fp32(x0.z, x0.w, w0, w1, w2, w3, s0, s1);

    decode_fp8x4_scaled256(qv.z, w0, w1, w2, w3);
    dot4_bf16_fp32(x1.x, x1.y, w0, w1, w2, w3, s0, s1);

    decode_fp8x4_scaled256(qv.w, w0, w1, w2, w3);
    dot4_bf16_fp32(x1.z, x1.w, w0, w1, w2, w3, s0, s1);

    return s0 + s1;
}

__device__ __forceinline__ float dot8_predecoded_bf16(
        const float w[8], uint4 xv) {
    float s0 = 0.0f;
    float s1 = 0.0f;
    dot4_bf16_fp32(xv.x, xv.y, w[0], w[1], w[2], w[3], s0, s1);
    dot4_bf16_fp32(xv.z, xv.w, w[4], w[5], w[6], w[7], s0, s1);
    return s0 + s1;
}

__device__ __forceinline__ void dot4_pair_fp8_bf16_scaled256(
        uint32_t qa, uint32_t qb,
        uint32_t a01, uint32_t a23,
        float& sa0, float& sa1,
        float& sb0, float& sb1) {
    const float x0 = __uint_as_float(a01 << 16);
    const float x1 = __uint_as_float(a01 & 0xffff0000u);
    const float x2 = __uint_as_float(a23 << 16);
    const float x3 = __uint_as_float(a23 & 0xffff0000u);
    float w0, w1, w2, w3;
    decode_fp8x4_scaled256(qa, w0, w1, w2, w3);
    sa0 = __fmaf_rn(x0, w0, sa0);
    sa1 = __fmaf_rn(x1, w1, sa1);
    sa0 = __fmaf_rn(x2, w2, sa0);
    sa1 = __fmaf_rn(x3, w3, sa1);
    decode_fp8x4_scaled256(qb, w0, w1, w2, w3);
    sb0 = __fmaf_rn(x0, w0, sb0);
    sb1 = __fmaf_rn(x1, w1, sb1);
    sb0 = __fmaf_rn(x2, w2, sb0);
    sb1 = __fmaf_rn(x3, w3, sb1);
}

__device__ __forceinline__ void dot16_pair_fp8_bf16_scaled256(
        uint4 qa, uint4 qb, uint4 x0, uint4 x1,
        float& out_a, float& out_b) {
    float sa0 = 0.0f, sa1 = 0.0f;
    float sb0 = 0.0f, sb1 = 0.0f;
    dot4_pair_fp8_bf16_scaled256(qa.x, qb.x, x0.x, x0.y, sa0, sa1, sb0, sb1);
    dot4_pair_fp8_bf16_scaled256(qa.y, qb.y, x0.z, x0.w, sa0, sa1, sb0, sb1);
    dot4_pair_fp8_bf16_scaled256(qa.z, qb.z, x1.x, x1.y, sa0, sa1, sb0, sb1);
    dot4_pair_fp8_bf16_scaled256(qa.w, qb.w, x1.z, x1.w, sa0, sa1, sb0, sb1);
    out_a = sa0 + sa1;
    out_b = sb0 + sb1;
}

}  // namespace hy4_fast
