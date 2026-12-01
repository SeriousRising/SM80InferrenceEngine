// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace hy4 {
using bf16 = __nv_bfloat16;
constexpr int Hidden = 3072;
constexpr int Streams = 4;
constexpr int Threads = 128;
constexpr float NormEps = 1e-5f;
constexpr float HcEps = 1e-6f;
constexpr float OpmathEps = 0x1p-23f; // nn.RMSNorm(eps=None) with BF16 inputs.

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_reduce(float x) {
    #pragma unroll
    for (int shift = 16; shift; shift >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, x, shift);
        x += other;
    }
    return x;
}

// All 128 threads participate, including lanes beyond a logical 96-element row.
__device__ __forceinline__ float block_reduce(float x) {
    __shared__ float partials[Threads / 32];
    int lane = threadIdx.x & 31;
    float partial = warp_reduce(x);
    if (lane == 0) partials[threadIdx.x / 32] = partial;
    __syncthreads();
    x = lane < Threads / 32 ? partials[lane] : 0.0f;
    __syncthreads();
    return warp_reduce(x);
}
} // namespace hy4
