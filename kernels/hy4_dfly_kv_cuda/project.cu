#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr unsigned channels = 32;
constexpr unsigned tokens = 4;
constexpr unsigned pairs = 512 / 2;
constexpr unsigned tile_pairs = 32;
constexpr unsigned outputs = 32 * 448;

// The ordered BF16 projector's weight transpose keeps each bank distinct
// during both the aligned vector stores and the per-channel dot reads.
__device__ __forceinline__ unsigned bank(unsigned channel, unsigned pair) {
    return channel ^ ((pair / 4) * 4);
}

__device__ __forceinline__ float ordered_pair(float sum, uint32_t x, uint32_t w) {
    sum = __fadd_rn(sum, __fmul_rn(__uint_as_float(x & 0xffff0000u),
                                  __uint_as_float(w & 0xffff0000u)));
    return __fadd_rn(sum, __fmul_rn(__uint_as_float(x << 16), __uint_as_float(w << 16)));
}
}

// K=512 is one incumbent panel. A warp shares one weight tile across
// four gathered token rows while keeping the scalar order within each dot.
extern "C" __global__ __launch_bounds__(channels) void dfly_kv_b_ordered_v1(
    const uint32_t* x, const uint32_t* w, __nv_bfloat16* out, unsigned rows) {
    __shared__ uint32_t weight[tile_pairs][channels];
    __shared__ uint32_t input[tokens][tile_pairs];
    const unsigned lane = threadIdx.x;
    const unsigned channel = blockIdx.x * channels;
    const unsigned row = blockIdx.y * tokens;
    const unsigned valid = min(tokens, rows - row);
    const unsigned vector = (lane % 8) * 4;
    float sum[tokens] = {};

    for (unsigned base = 0; base < pairs; base += tile_pairs) {
        #pragma unroll
        for (unsigned i = lane / 8; i < channels; i += 4) {
            const uint4 v = *reinterpret_cast<const uint4*>(
                w + (channel + i) * pairs + base + vector);
            weight[vector + 0][bank(i, vector + 0)] = v.x;
            weight[vector + 1][bank(i, vector + 1)] = v.y;
            weight[vector + 2][bank(i, vector + 2)] = v.z;
            weight[vector + 3][bank(i, vector + 3)] = v.w;
        }
        #pragma unroll
        for (unsigned t = 0; t < tokens; ++t) {
            input[t][lane] = t < valid ? x[(row + t) * pairs + base + lane] : 0;
        }
        __syncwarp();
        for (unsigned p = 0; p < tile_pairs; p += 4) {
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned q = p + j;
                const uint32_t wq = weight[q][bank(lane, q)];
                #pragma unroll
                for (unsigned t = 0; t < tokens; ++t) {
                    sum[t] = ordered_pair(sum[t], input[t][q], wq);
                }
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for (unsigned t = 0; t < tokens; ++t) {
        if (t < valid) {
            out[(row + t) * outputs + channel + lane] =
                __float2bfloat16_rn(__fadd_rn(0.0f, sum[t]));
        }
    }
}
