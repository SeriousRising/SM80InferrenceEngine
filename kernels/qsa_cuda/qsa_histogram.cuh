#pragma once

#include <stdint.h>

namespace {

constexpr int MAX_SPLIT_ROWS = 40;

__device__ __forceinline__ uint32_t ordered_key(float score) {
    // Matches kernels/qsa/qsa.py:_ordered_key bit-for-bit across all 2^32 f32 values.
    if (score == 0.0f) {
        score = 0.0f;
    }
    uint32_t bits = __float_as_uint(score);
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

}  // namespace
