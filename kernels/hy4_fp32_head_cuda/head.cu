#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr unsigned kWidth = 3072;
constexpr unsigned kThreads = 128;
constexpr unsigned kLanes = 4;

__device__ __forceinline__ float bf16_half(uint32_t pair, unsigned shift) {
    return __uint_as_float((pair << shift) & 0xffff0000u);
}

__device__ __forceinline__ float step(float sum, float x, float w) {
    return __fadd_rn(sum, __fmul_rn(x, w));
}

__device__ __forceinline__ float packet_step(float sum, const float* x,
                                             const uint16_t* w, unsigned lane) {
    const uint4 packet = __ldg(reinterpret_cast<const uint4*>(w));
    const unsigned shift = (lane & 1) ? 0 : 16;
    const uint32_t low = (lane & 2) ? packet.y : packet.x;
    const uint32_t high = (lane & 2) ? packet.w : packet.z;
    sum = step(sum, x[lane], bf16_half(low, shift));
    return step(sum, x[lane + 4], bf16_half(high, shift));
}
}  // namespace

extern "C" __global__ __launch_bounds__(kThreads)
void hy4_ordered_fp32_head_singleton_v1(const float* __restrict__ x,
                                       const uint16_t* __restrict__ weight,
                                       float* __restrict__ logits, unsigned rows) {
    const unsigned lane = threadIdx.x % kLanes;
    const unsigned row = (blockIdx.x * kThreads + threadIdx.x) / kLanes;
    if (row >= rows) return;

    const uint16_t* w = weight + row * kWidth;
    float sum = 0.0f;
    if (lane == 0) {
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            sum = step(sum, x[i], __uint_as_float(uint32_t(w[i]) << 16));
        }
    }

    sum = step(sum, x[4 + lane], __uint_as_float(uint32_t(w[4 + lane]) << 16));
    #pragma unroll
    for (unsigned i = 8; i < 32; i += 8) {
        sum = packet_step(sum, x + i, w + i, lane);
    }
    #pragma unroll 4
    for (unsigned i = 32; i < kWidth; i += 8) {
        sum = packet_step(sum, x + i, w + i, lane);
    }

    // Out-of-range rows exit in whole quads, and each shuffle stays within a quad.
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2, 4));
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1, 4));
    if (lane == 0) logits[row] = sum;
}
