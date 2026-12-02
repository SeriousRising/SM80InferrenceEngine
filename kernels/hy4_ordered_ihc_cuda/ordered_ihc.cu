// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include "../hy4_moe_cuda/fidelity_router.cuh"
#include "../../runtime/src/executor/hy4/aten_scalar_exp.h"

using bf16 = __nv_bfloat16;
constexpr int Hidden = 3072;
constexpr int Streams = 4;
constexpr int Width = Hidden * Streams;
constexpr int TermsThreads = 128;
constexpr int OutputThreads = 256;
constexpr int ScratchStride = 9;

// Compute the independent 16-block sums before replaying ATen's carry order.
template<int N>
__device__ __forceinline__ float row_inverse_rms(const bf16* x, float* groups) {
    constexpr int GroupCount = N / 512;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    for (int group = warp; group < GroupCount; group += TermsThreads / 32) {
        float first = 0.f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float value = __bfloat162float(x[group * 512 + k * 32 + lane]);
            first = __fadd_rn(first, __fmul_rn(value, value));
        }
        groups[group * 32 + lane] = first;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        float second = 0.f, third = 0.f;
        for (int group = 0; group < GroupCount; ++group) {
            second = __fadd_rn(second, groups[group * 32 + lane]);
            if ((group & 15) == 15) {
                third = __fadd_rn(third, second);
                second = 0.f;
            }
        }
        groups[lane] = __fadd_rn(__fadd_rn(0.f, second), third);
        __syncwarp();
        if (lane < 8) {
            float subtotal = groups[lane];
            #pragma unroll
            for (int col = 1; col < 4; ++col)
                subtotal = __fadd_rn(subtotal, groups[lane + col * 8]);
            groups[lane] = subtotal;
        }
        __syncwarp();
        if (lane == 0) {
            float sum = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                sum = __fadd_rn(sum, groups[i]);
            groups[0] = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(N)), 1e-5f)));
        }
    }
    __syncthreads();
    return groups[0];
}

extern "C" __global__ __launch_bounds__(TermsThreads) void hy4_ihc_terms(
        const bf16* streams, const float* weights, float* terms, int gates) {
    __shared__ float products[Width];
    const int row = blockIdx.x;
    const int gate = blockIdx.y;
    const int tid = threadIdx.x;
    const bf16* x = streams + size_t(row) * Width;
    float* dst = terms + size_t(row) * ScratchStride;

    if (gate == gates) {
        const float inv = row_inverse_rms<Width>(x, products);
        if (tid == 0) dst[8] = inv;
        return;
    }
    const float* w = weights + gate * Width;
    for (int k = tid; k < Width; k += TermsThreads)
        products[k] = __fmul_rn(__bfloat162float(x[k]), w[k]);
    __syncthreads();
    if (tid < 4) {
        const bool single = gridDim.x == 1;
        float acc = 0.f;
        if (single && tid == 0) {
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                acc = __fadd_rn(acc, products[k]);
        }
        const int start = (single ? 4 : 0) + tid;
        const int end = Width - 60;
        for (int k = start; k < end; k += 64) {
            #pragma unroll
            for (int j = 0; j < 64; j += 4)
                acc = __fadd_rn(acc, products[k + j]);
        }
        if (single) {
            #pragma unroll
            for (int k = Width - 60; k < Width; k += 4)
                acc = __fadd_rn(acc, products[k + tid]);
        }
        acc = __fadd_rn(acc, __shfl_xor_sync(0xf, acc, 2, 4));
        acc = __fadd_rn(acc, __shfl_xor_sync(0xf, acc, 1, 4));
        if (tid == 0) dst[gate] = acc;
    }
}

extern "C" __global__ __launch_bounds__(OutputThreads) void hy4_ihc_finish(
        const bf16* streams, const float* base, const float* scale, const float* terms,
        float* post, bf16* collapsed, int gates) {
    __shared__ float pre[Streams];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* values = terms + size_t(row) * ScratchStride;
    const bf16* x = streams + size_t(row) * Width;

    if (tid < Streams || (blockIdx.y == 0 && tid < gates)) {
        const float dot = __fmul_rn(values[tid], values[8]);
        const float logit = __fadd_rn(__fmul_rn(dot, scale[tid / Streams]), base[tid]);
        constexpr unsigned VectorRows = 32 / Streams;
        const bool vector_gate = row < gridDim.x - gridDim.x % VectorRows;
        const float p = vector_gate ? hy4_fidelity_router::sigmoid(logit)
                                    : hy4_scalar_sigmoid_v1(logit);
        if (tid < Streams) pre[tid] = __fadd_rn(p, 1e-6f);
        else post[size_t(row) * Streams + tid - Streams] = __fadd_rn(__fmul_rn(2.f, p), 1e-6f);
    }
    __syncthreads();
    const int i = blockIdx.y * OutputThreads + tid;
    float result = 0.f;
    #pragma unroll
    for (int h = 0; h < Streams; ++h)
        result = __fadd_rn(result, __fmul_rn(pre[h], __bfloat162float(x[h * Hidden + i])));
    collapsed[size_t(row) * Hidden + i] = __float2bfloat16_rn(result);
}

template<int N>
__device__ __forceinline__ void normalize(const bf16* x, const bf16* weight, bf16* out,
                                          float* groups) {
    const size_t offset = size_t(blockIdx.x) * N;
    const float inv = row_inverse_rms<N>(x + offset, groups);
    for (int i = threadIdx.x; i < N; i += TermsThreads) {
        const bf16 normalized = __float2bfloat16_rn(__fmul_rn(__bfloat162float(x[offset + i]), inv));
        out[offset + i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(normalized),
                                                       __bfloat162float(weight[i])));
    }
}

extern "C" __global__ __launch_bounds__(TermsThreads) void hy4_ihc_norm(
        const bf16* x, const bf16* weight, bf16* out, int width) {
    __shared__ float groups[Hidden / 16];
    switch (width) {
        case 512: normalize<512>(x, weight, out, groups); break;
        case 1024: normalize<1024>(x, weight, out, groups); break;
        case Hidden: normalize<Hidden>(x, weight, out, groups); break;
    }
}
