// Copyright (c) 2017-2019, Arm Limited.
// SPDX-License-Identifier: MIT
// See LICENSE-ARM-EXP.txt.
// Arm Optimized Routines v23.01 (56e3bf05c19c4e28e1f5edd9093c712f16c5c32a),
// math/expf.c and math/exp2f_data.c, offer MIT or Apache-2.0 WITH LLVM-exception.
// The fused evaluation matches the GLIBC_2.27 expf FMA path used by pinned ATen.
#pragma once
#include <math.h>
#include <stdint.h>
#ifndef __CUDACC__
#include <string.h>
#endif

#ifdef __CUDACC__
#define HY4_SCALAR_INLINE static __device__ __forceinline__
#define HY4_SCALAR_TABLE static __device__ __constant__
#else
#define HY4_SCALAR_INLINE static inline
#define HY4_SCALAR_TABLE static
#endif

HY4_SCALAR_TABLE const uint64_t hy4_exp2_adjusted[32] = {
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
};

HY4_SCALAR_INLINE float hy4_scalar_sigmoid_v1(float logit) {
    const float x = -logit;
    if (isnan(x)) return x + x;
    if (x > 0x1.62e42ep6f) return 0.f;
    if (x < -0x1.9fe368p6f) return 1.f;

    // Round x * (32 / ln(2)) to an integer using the low bits of a biased double.
    const double inv_step = 0x1.71547652b82fep5;
    const double bias = 0x1.8p52;
    const double biased_index = fma((double)x, inv_step, bias);
    const double r = fma((double)x, inv_step, bias - biased_index);
    uint64_t index;
#ifdef __CUDACC__
    index = (uint64_t)__double_as_longlong(biased_index);
#else
    memcpy(&index, &biased_index, sizeof index);
#endif
    const uint64_t scale_bits = hy4_exp2_adjusted[index & 31] + (index << 47);
    double scale;
#ifdef __CUDACC__
    scale = __longlong_as_double((long long)scale_bits);
#else
    memcpy(&scale, &scale_bits, sizeof scale);
#endif
    const double cubic = fma(0x1.c6af84b912394p-20, r, 0x1.ebfce50fac4f3p-13);
    const double linear = fma(0x1.62e42ff0c52d6p-6, r, 1.);
    const float exponent = (float)(scale * fma(cubic, r * r, linear));
#ifdef __CUDACC__
    return __fdiv_rn(1.f, __fadd_rn(1.f, exponent));
#else
    return 1.f / (1.f + exponent);
#endif
}

#undef HY4_SCALAR_INLINE
#undef HY4_SCALAR_TABLE
