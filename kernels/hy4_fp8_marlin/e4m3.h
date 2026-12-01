#pragma once

#include <stdint.h>
#include <string.h>
#include <cmath>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#define HY4_INLINE __host__ __device__ __forceinline__
#else
#define HY4_INLINE inline
#endif

namespace hy4 {

// E4M3FN has two signed zeros, seven subnormal magnitudes and just one NaN
// magnitude. Exponent 15 still encodes finite values up to 448.
HY4_INLINE uint32_t fp32_bits(uint8_t code) {
    const uint32_t sign = uint32_t(code & 0x80) << 24;
    const uint32_t mag = code & 0x7f;
    if (mag == 127) return sign | 0x7fc00000u;
    if (mag >= 8) return sign | ((120u << 23) + (mag << 20));
    if (mag >= 4) return sign | (120u << 23) | ((mag - 4) << 21);
    if (mag >= 2) return sign | (119u << 23) | ((mag - 2) << 22);
    return sign | (mag == 1 ? 118u << 23 : 0u);
}

HY4_INLINE uint16_t round_bf16(float value) {
#ifdef __CUDA_ARCH__
    return __bfloat16_as_ushort(__float2bfloat16_rn(value));
#else
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
#endif
}

template<bool Materialize>
HY4_INLINE uint16_t scaled_bf16(uint8_t code, float scale_inv) {
    const uint32_t bits = fp32_bits(code);
#ifdef __CUDA_ARCH__
    const uint16_t rounded = round_bf16(__fmul_rn(__uint_as_float(bits), scale_inv));
#else
    float w;
    memcpy(&w, &bits, sizeof(w));
    const uint16_t rounded = round_bf16(w * scale_inv);
#endif
    // The pinned CPU Torch FP32-to-BF16 tensor cast writes this canonical NaN.
    // Tensor Core products consume a numeric NaN and canonicalize their own output.
    if constexpr (Materialize)
        if ((rounded & 0x7fffu) > 0x7f80u) return 0xffffu;
    return rounded;
}

HY4_INLINE float reference_fma(float a, float b, float c) {
#ifdef __CUDA_ARCH__
    float d;
    asm("fma.rn.ftz.f32 %0,%1,%2,%3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
#else
    auto flush = [](float x) {
        return std::fpclassify(x) == FP_SUBNORMAL ? std::copysign(0.f, x) : x;
    };
    return flush(std::fma(flush(a), flush(b), flush(c)));
#endif
}

}  // namespace hy4

#undef HY4_INLINE
