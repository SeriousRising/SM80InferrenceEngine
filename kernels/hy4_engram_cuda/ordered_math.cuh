// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
#include <math.h>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#define HY4_INLINE __device__ __forceinline__
#else
#include <cstring>
#define HY4_INLINE inline
#endif

namespace hy4_engram_ordered {

using Word = uint16_t; // The kernel ABI carries BF16 words.
constexpr int Heads = 16, HeadDim = 96, Width = Heads * HeadDim;
constexpr int Streams = 4, Hidden = 3072;

HY4_INLINE float widen(Word x) {
    uint32_t bits = uint32_t(x) << 16;
#ifdef __CUDACC__
    return __uint_as_float(bits);
#else
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
#endif
}

HY4_INLINE Word narrow(float x) {
#ifdef __CUDACC__
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
#else
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) return Word(bits >> 16) | 0x40u;
    return Word((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
#endif
}

HY4_INLINE float bf(float x) { return widen(narrow(x)); }

HY4_INLINE Word dequant(uint8_t code, float scale) {
#ifdef __CUDACC__
    float value = __half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3)));
#else
    int exponent = (code >> 3) & 15, fraction = code & 7;
    float magnitude = exponent ? ldexpf(float(8 + fraction), exponent - 10) : ldexpf(float(fraction), -9);
    if ((code & 127) == 127) magnitude = NAN;
    float value = (code & 128) ? -magnitude : magnitude;
#endif
    return narrow(value * scale);
}

// math.rs::squares_sum: 32 interleaved lanes, carried after 16 vectors.
// Our two trained widths contain at most six such groups (no higher carry).
template<int D>
HY4_INLINE float square_lane(const Word* row, int lane) {
    static_assert(D % 32 == 0 && D <= 32 * 16 * 16);
    float total = 0.0f;
    for (int tile = 0; tile < D; tile += 512) {
        float part = 0.0f;
        for (int i = tile + lane; i < D && i < tile + 512; i += 32) {
            float x = widen(row[i]);
            part += x * x;
        }
        total += part;
    }
    return total;
}

template<int D>
HY4_INLINE float inverse_rms(float squares) {
    // Preserve the separately rounded divide, sqrt and reciprocal.
#ifdef __CUDACC__
    float variance = __fadd_rn(__fdiv_rn(squares, float(D)), 0x1p-23f);
    return __fdiv_rn(1.0f, __fsqrt_rn(variance));
#else
    return 1.0f / sqrtf(squares / float(D) + 0x1p-23f);
#endif
}

HY4_INLINE Word affine(Word x, float inv, Word gain) {
    return narrow((widen(x) * inv) * widen(gain));
}

// Corresponds to the proven hy4/ordered_bf16.ptx before its FP32 store.
// In decode each logical lane accumulates high then low member of a BF16 pair.
HY4_INLINE float decode_projection_lane(const Word* x, const Word* w, int lane) {
    float sum = 0.0f;
    for (int k = 2 * lane; k < Width; k += 32) {
        sum += widen(x[k+1]) * widen(w[k+1]);
        sum += widen(x[k]) * widen(w[k]);
    }
    return sum;
}

HY4_INLINE float prefill_projection(const Word* x, const Word* w) {
    float total = 0.0f;
    for (int start = 0; start < Width; start += 1024) {
        float partial = 0.0f;
        for (int k = start; k < Width && k < start + 1024; k += 2) {
            partial += widen(x[k+1]) * widen(w[k+1]);
            partial += widen(x[k]) * widen(w[k]);
        }
        total += partial;
    }
    return total;
}

HY4_INLINE Word gate_from_sum(float sum) {
    float dot = bf(bf(sum) / sqrtf(float(Hidden)));
    if (dot == 0.0f) return narrow(0.5f);
    float root = bf(sqrtf(fmaxf(fabsf(dot), bf(1e-6f))));
    return narrow(1.0f / (1.0f + expf(-copysignf(root, dot))));
}

HY4_INLINE Word signal(Word x, float inv, Word gamma) {
    return narrow(bf(widen(x) * inv) * widen(gamma));
}

HY4_INLINE Word inject(Word residual, Word value, Word gate, Word branch) {
    float s = widen(value);
    float delta = bf(bf(widen(gate) * s) + bf(widen(branch) * s));
    return narrow(widen(residual) + delta);
}

} // namespace hy4_engram_ordered
#undef HY4_INLINE
