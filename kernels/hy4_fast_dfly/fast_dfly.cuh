#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stddef.h>
#include <stdint.h>

namespace hy4_fast_dfly {

using bf16 = __nv_bfloat16;

constexpr int rank = 512;
constexpr int rope = 64;
constexpr int nope = 192;
constexpr int value = 256;
constexpr int expanded = nope + value;  // 448
constexpr int q_width = nope + rope;    // 256
constexpr int max_selected = 2048;
constexpr int block_rows = 6;
constexpr int heads = 32;
constexpr float attn_scale = 0.0625f;   // 1 / sqrt(192 + 64)
constexpr int threads = 128;
constexpr int warps = threads / 32;     // 4
constexpr int wide_threads = 512;
constexpr int wide_warps = wide_threads / 32;  // 16
constexpr int nvfp4_m_tile = 6;

__device__ __forceinline__ bf16 rounded(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float fp(bf16 x) {
    return __bfloat162float(x);
}

// Exact IEEE-754 BF16x2 -> FP32x2 widening (matches __bfloat162float for all bit patterns).
__device__ __forceinline__ float2 unpack_bf16x2(unsigned int packed_bf16x2) {
    return make_float2(
        __uint_as_float((packed_bf16x2 & 0xffffu) << 16),
        __uint_as_float(packed_bf16x2 & 0xffff0000u));
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(0xffffffffu, x, offset);
    }
    return x;
}

__device__ __forceinline__ double warp_sum_f64(double x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x = __dadd_rn(x, __shfl_down_sync(0xffffffffu, x, offset));
    }
    return x;
}

__device__ __forceinline__ int warp_min_i32(int x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x = min(x, __shfl_down_sync(0xffffffffu, x, offset));
    }
    return x;
}

__device__ __forceinline__ int block_min_512(int x, int* s_warp_min) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    x = warp_min_i32(x);
    if (lane == 0) s_warp_min[warp] = x;
    __syncthreads();
    int v = s_warp_min[lane & (wide_warps - 1)];
#pragma unroll
    for (int offset = wide_warps >> 1; offset > 0; offset >>= 1) {
        v = min(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    __syncthreads();
    return v;
}

__device__ __forceinline__ float block_sum_128(float x) {
    __shared__ float partial[warps];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    x = warp_sum(x);
    if (lane == 0) partial[warp] = x;
    __syncthreads();
    float sum = partial[0] + partial[1] + partial[2] + partial[3];
    __syncthreads();
    return sum;
}

// Exact DFly2 wide-sampler helpers (matches runtime/src/hy4_dfly/device.cu:322-331 & sampler_wide.cuh:39-41).
__device__ __forceinline__ int dfly_sorted_id(const uint64_t* sorted, int i) {
    return int(~uint32_t(sorted[i]));
}

__device__ __forceinline__ uint64_t dfly_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ double dfly_uniform(uint64_t seed, uint64_t position) {
    uint64_t state =
        dfly_mix(seed ^ 0xd1b54a32d192ed03ULL) + (position + 1ULL) * 0x9e3779b97f4a7c15ULL;
    return double(dfly_mix(state) >> 11) * 0x1p-53;
}

// Bit-exact NVFP4 E2M1 pair (nibbles at bits [15:12] and [31:28]) -> packed BF16x2 bits.
// Maps all 16 E2M1 codes to {+-0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6} identically to
// runtime/src/hy4_dfly/device.cu:dfly_nvfp4 via SM80 HMUL2.BF16 * 2^126 (no FTZ).
__device__ __forceinline__ uint32_t decode_e2m1x2_bf16_bits(uint32_t q) {
    const uint32_t raw = (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
    constexpr uint32_t kBias2p126 = 0x7e807e80u;  // 2^126 in BF16x2
    const __nv_bfloat162 v = __hmul2(
        *reinterpret_cast<const __nv_bfloat162*>(&raw),
        *reinterpret_cast<const __nv_bfloat162*>(&kBias2p126));
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Bit-exact FP8 E4M3FN -> FP32 (matches kernels/hy4_fp8_marlin/e4m3.h:fp32_bits & device.cu:dfly_nvfp4).
__device__ __forceinline__ float decode_e4m3fn(uint8_t code) {
    const uint32_t sign = uint32_t(code & 0x80u) << 24;
    const uint32_t mag = code & 0x7fu;
    uint32_t bits;
    if (mag == 127u) {
        bits = sign | 0x7fc00000u;
    } else if (mag >= 8u) {
        bits = sign | ((120u << 23) + (mag << 20));
    } else if (mag >= 4u) {
        bits = sign | (120u << 23) | ((mag - 4u) << 21);
    } else if (mag >= 2u) {
        bits = sign | (119u << 23) | ((mag - 2u) << 22);
    } else {
        bits = sign | (mag == 1u ? (118u << 23) : 0u);
    }
    return __uint_as_float(bits);
}

// 8-element BF16 activation x pre-decoded NVFP4 BF16x2 weights dot product in FP32.
__device__ __forceinline__ float dot8_nvfp4_bf16(
    const bf16* __restrict__ x_half,
    uint32_t w04, uint32_t w15, uint32_t w26, uint32_t w37) {
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_half));
    float d = 0.0f;
    d = fmaf(__uint_as_float((xv.x & 0xffffu) << 16), __uint_as_float((w04 & 0xffffu) << 16), d);
    d = fmaf(__uint_as_float(xv.x & 0xffff0000u), __uint_as_float((w15 & 0xffffu) << 16), d);
    d = fmaf(__uint_as_float((xv.y & 0xffffu) << 16), __uint_as_float((w26 & 0xffffu) << 16), d);
    d = fmaf(__uint_as_float(xv.y & 0xffff0000u), __uint_as_float((w37 & 0xffffu) << 16), d);
    d = fmaf(__uint_as_float((xv.z & 0xffffu) << 16), __uint_as_float(w04 & 0xffff0000u), d);
    d = fmaf(__uint_as_float(xv.z & 0xffff0000u), __uint_as_float(w15 & 0xffff0000u), d);
    d = fmaf(__uint_as_float((xv.w & 0xffffu) << 16), __uint_as_float(w26 & 0xffff0000u), d);
    d = fmaf(__uint_as_float(xv.w & 0xffff0000u), __uint_as_float(w37 & 0xffff0000u), d);
    return d;
}

// Matches runtime/src/hy4_dfly/device.cu (via kernels/hy4_mla_cuda/mla.cu:gate_value) bit-for-bit.
__device__ __forceinline__ bf16 gate_value(float v, const bf16* gate, size_t offset) {
    bf16 result = rounded(v);
    if (!gate) return result;
    bf16 sigmoid = rounded(1.0f / (1.0f + expf(-fp(gate[offset]))));
    return rounded(fp(result) * fp(sigmoid));
}

}  // namespace hy4_fast_dfly
