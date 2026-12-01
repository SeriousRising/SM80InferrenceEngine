#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stddef.h>

namespace hy4 {
using bf16 = __nv_bfloat16;
constexpr int rank = 512, rope = 64, nope = 192, value = 256;
constexpr int packed = rank + rope, expanded = nope + value;
constexpr int pool = 4, index_dim = 128, index_heads = 16, max_keys = 2048;
constexpr int threads = 128;

__device__ inline float warp_sum(float x) {
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_down_sync(0xffffffff, x, offset);
    return x;
}

__device__ inline float block_sum(float x) {
    __shared__ float partial[threads / 32];
    int lane = threadIdx.x % 32;
    x = warp_sum(x);
    if (lane == 0) partial[threadIdx.x / 32] = x;
    __syncthreads();
    if (threadIdx.x < 32) {
        x = lane < threads / 32 ? partial[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) partial[0] = x;
    }
    __syncthreads();
    x = partial[0];
    // The next invocation can start writing partial before the last warp has read it.
    __syncthreads();
    return x;
}

__device__ inline bf16 rounded(float x) { return __float2bfloat16_rn(x); }
__device__ inline float fp(bf16 x) { return __bfloat162float(x); }

// GLM rotation of adjacent channels. Upstream materializes both fp32 products before adding.
__device__ inline bf16 rotated(const bf16* pair, int parity, float c, float s) {
    float other = fp(pair[1 - parity]);
    return rounded(__fadd_rn(__fmul_rn(fp(pair[parity]), c),
                             __fmul_rn(parity ? other : -other, s)));
}

__device__ inline const bf16* kv_row(const bf16* cache, const bf16* chunk,
                                     int past, int capacity, int slot) {
    return slot < past ? cache + size_t(slot % capacity) * packed
                       : chunk + size_t(slot - past) * packed;
}

// Unpadded single sequence. Caller supplies one row of unique group IDs per query
// or nullptr for dense/sliding attention. Even the final recalled group is causal.
struct Visible {
    const int* groups;
    int position, first, count;

    __device__ Visible(const int* table, int budget, int past, int window, int q)
        : groups(table ? table + size_t(q) * budget : nullptr), position(past + q),
          first(window ? max(0, position + 1 - window) : 0),
          count(table ? budget * pool : position - first + 1) {}

    __device__ int slot(int i) const {
        if (!groups) return first + i;
        int group = groups[i / pool];
        if (group < 0 || group > position / pool) return -1;
        int token = group * pool + i % pool;
        return token >= first && token <= position ? token : -1;
    }
};
} // namespace hy4
