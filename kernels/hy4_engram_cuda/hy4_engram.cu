// SPDX-License-Identifier: Apache-2.0
#include "../hy4_ihc_cuda/hy4_math.cuh"
#include <cuda_fp8.h>
#include <stdint.h>

using namespace hy4;

namespace {
constexpr int Heads = 16;
constexpr int HeadDim = 96;
constexpr int Width = Heads * HeadDim;

__device__ __forceinline__ float decode(uint8_t bits) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3)));
}

__device__ __forceinline__ uint32_t pair(const bf16* values) {
    return *reinterpret_cast<const uint32_t*>(values);
}

// A is 16 checkpoint weight rows. B repeats the same input vector in the eight columns.
__device__ __forceinline__ void mma16(float (&acc)[4], const bf16* w, const bf16* x) {
    uint32_t a0 = pair(w), a1 = pair(w + 8 * Width);
    uint32_t a2 = pair(w + 8), a3 = pair(w + 8 * Width + 8);
    uint32_t b0 = pair(x), b1 = pair(x + 8);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
}

// Avifenesh already stores per-row FP8. The HF fake-quant operation is for BF16 source
// tables. Each CTA dequantizes the selected row once and normalizes its 96 BF16 values.
extern "C" __global__ void hy4_engram_lookup(const uint8_t* codes, const float* row_scales,
        const bf16* head_weights, bf16* out) {
    int col = threadIdx.x, head = blockIdx.y;
    size_t row = size_t(blockIdx.x) * Heads + head;
    float x = col < HeadDim ? bf(decode(codes[row * HeadDim + col]) * row_scales[row]) : 0.0f;
    float inv = rsqrtf(block_reduce(x * x) / HeadDim + OpmathEps);
    if (col < HeadDim) {
        float weight = __bfloat162float(head_weights[head * HeadDim + col]);
        out[row * HeadDim + col] = __float2bfloat16_rn((x * inv) * weight);
    }
}

// Four warps cover 64 output features. The y bound also accepts the previous larger grid.
// Packed keys use an out pointer at the branch's first element and a row_stride of 4*Hidden.
extern "C" __global__ void hy4_engram_project(const bf16* embeddings, const bf16* weight,
        const bf16* bias, bf16* out, int row_stride) {
    constexpr int FeaturesPerBlock = 16 * (Threads / 32);
    if (blockIdx.y >= Hidden / FeaturesPerBlock) return;
    size_t token = blockIdx.x;
    int lane = threadIdx.x & 31;
    int feature = blockIdx.y * FeaturesPerBlock + (threadIdx.x / 32) * 16 + lane / 4;
    int k_pair = 2 * (lane % 4);
    const bf16* w = weight + feature * Width + k_pair;
    const bf16* x = embeddings + token * Width + k_pair;
    float acc[4] = {};
    if (gridDim.x == 1) {
        // SM80 single-row addmm interleaves K=32 tiles into two FP32 MMA accumulators.
        float odd[4] = {};
        for (int k = 0; k < Width; k += 64) {
            mma16(acc, w+k, x+k);
            mma16(acc, w+k+16, x+k+16);
            mma16(odd, w+k+32, x+k+32);
            mma16(odd, w+k+48, x+k+48);
        }
        acc[0] += odd[0];
        acc[2] += odd[2];
    } else {
        for (int k = 0; k < Width; k += 16) mma16(acc, w+k, x+k);
    }
    if (lane % 4 == 0) {
        bf16* row = out + token * row_stride;
        row[feature] = __float2bfloat16_rn(acc[0] + __bfloat162float(bias[feature]));
        row[feature+8] = __float2bfloat16_rn(acc[2] + __bfloat162float(bias[feature+8]));
    }
}

extern "C" __global__ void hy4_engram_gates(const bf16* keys, const bf16* streams,
        const bf16* key_weights, const bf16* query_weights, bf16* gates) {
    int h = blockIdx.y;
    size_t row = size_t(blockIdx.x) * Streams + h;
    const bf16* key = keys + row * Hidden;
    const bf16* query = streams + row * Hidden;
    float key_ss = 0.0f, query_ss = 0.0f;
    for (int i = threadIdx.x; i < Hidden; i += Threads) {
        float k = __bfloat162float(key[i]), q = __bfloat162float(query[i]);
        key_ss = fmaf(k, k, key_ss);
        query_ss = fmaf(q, q, query_ss);
    }
    float key_inv = rsqrtf(block_reduce(key_ss) / Hidden + OpmathEps);
    float query_inv = rsqrtf(block_reduce(query_ss) / Hidden + OpmathEps);
    float dot = 0.0f;
    for (int i = threadIdx.x; i < Hidden; i += Threads) {
        float k = bf((__bfloat162float(key[i]) * key_inv) * __bfloat162float(key_weights[h * Hidden + i]));
        float q = bf((__bfloat162float(query[i]) * query_inv) * __bfloat162float(query_weights[h * Hidden + i]));
        dot += bf(k * q);
    }
    float sum = bf(block_reduce(dot));
    if (threadIdx.x == 0) {
        float g = bf(sum * rsqrtf(float(Hidden)));
        float root = bf(sqrtf(fmaxf(fabsf(g), bf(1e-6f))));
        gates[row] = __float2bfloat16_rn(sigmoid(g == 0.0f ? 0.0f : copysignf(root, g)));
    }
}

// One CTA per token. out may alias streams. Both arguments use [tokens, 4, 3072].
extern "C" __global__ void hy4_engram_apply(const bf16* value, const bf16* pre_gamma,
        const bf16* branch_scales, const bf16* gates, const uint8_t* mask,
        const bf16* streams, bf16* out) {
    size_t token = blockIdx.x;
    if (!mask[token]) {
        for (int i = threadIdx.x; i < Streams * Hidden; i += Threads) {
            size_t j = token * Streams * Hidden + i;
            out[j] = __float2bfloat16_rn(__bfloat162float(streams[j]) + 0.0f);
        }
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < Hidden; i += Threads) {
        float v = __bfloat162float(value[token * Hidden + i]);
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(block_reduce(ss) / Hidden + OpmathEps);
    for (int i = threadIdx.x; i < Hidden; i += Threads) {
        float normalized = bf(__bfloat162float(value[token * Hidden + i]) * inv);
        float signal = bf(normalized * __bfloat162float(pre_gamma[i]));
        #pragma unroll
        for (int h = 0; h < Streams; ++h) {
            size_t j = (token * Streams + h) * Hidden + i;
            float branch = bf(signal * __bfloat162float(branch_scales[h * Hidden + i]));
            float gated = bf(__bfloat162float(gates[token * Streams + h]) * signal);
            float delta = bf(gated + branch);
            out[j] = __float2bfloat16_rn(__bfloat162float(streams[j]) + delta);
        }
    }
}
