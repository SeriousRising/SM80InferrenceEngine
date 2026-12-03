#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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
constexpr int packed = rank + rope;     // 576
constexpr int expanded = nope + value;  // 448
constexpr int q_width = nope + rope;    // 256
constexpr int max_selected = 2048;
constexpr int block_rows = 6;
constexpr int heads = 32;
constexpr float attn_scale = 0.0625f;   // 1 / sqrt(192 + 64)
constexpr float log2e = 1.4426950408889634074f;
constexpr float ln2 = 0.6931471805599453094f;
constexpr float attn_scale_log2 = attn_scale * log2e;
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

// Identical BF16x2 -> FP32x2 widening via prmt.b32 (keeps packed uint4 KV in 8 regs across SHFL+MUFU.EX2).
__device__ __forceinline__ float2 unpack_bf16x2_prmt(unsigned int packed_bf16x2) {
    unsigned int lo, hi;
    asm("prmt.b32 %0, %1, 0, 0x1044;" : "=r"(lo) : "r"(packed_bf16x2));
    asm("prmt.b32 %0, %1, 0, 0x3244;" : "=r"(hi) : "r"(packed_bf16x2));
    return make_float2(__uint_as_float(lo), __uint_as_float(hi));
}

// Single-instruction SM80 MUFU.EX2 for base-2 online softmax weights exp2(x) with x <= 0.
__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Streaming evict-first (.cs) global loads for one-shot NVFP4 weights/scales so large weight
// streams pass through L2 without evicting activations (x) or shared KV cache.
__device__ __forceinline__ uint4 ld_global_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_global_cs_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t ld_global_cs_u16(const void* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_t ld_global_cs_u8(const void* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=h"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(0xffffffffu, x, offset);
    }
    return x;
}

__device__ __forceinline__ float warp_sum_all(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, offset);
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

// Bit-exact branchless IEEE FP8 E4M3FN x 2 (low 16 bits of pair16) -> 2 FP32 values.
// Handles normals, all 14 subnormals, +-0, and +-NaN via FP16 HMUL2 * 256.0 + half22float2.
__device__ __forceinline__ float2 decode_e4m3x2_f32(uint32_t pair16) {
    const uint32_t m = pair16 & 0x7f7fu;
    const uint32_t nan = ((m + 0x0101u) & 0x8080u) >> 1;
    const uint32_t sn = (pair16 & 0x8080u) | nan;
    const uint32_t h01 = __byte_perm(sn, 0u, 0x1404u) | (__byte_perm(m, 0u, 0x1404u) >> 1);
    constexpr uint32_t kScale256 = 0x5c005c00u;  // 256.0 in FP16x2
    const __half2 sc = *reinterpret_cast<const __half2*>(&kScale256);
    return __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h01), sc));
}

// 8-element BF16 activation (already in registers as uint4) x pre-decoded NVFP4 BF16x2 dot in FP32.
__device__ __forceinline__ float dot8_nvfp4_u4(
    uint4 xv, uint32_t w04, uint32_t w15, uint32_t w26, uint32_t w37) {
    float d = __fmul_rn(__uint_as_float(xv.x << 16), __uint_as_float(w04 << 16));
    d = __fmaf_rn(__uint_as_float(xv.x & 0xffff0000u), __uint_as_float(w15 << 16), d);
    d = __fmaf_rn(__uint_as_float(xv.y << 16), __uint_as_float(w26 << 16), d);
    d = __fmaf_rn(__uint_as_float(xv.y & 0xffff0000u), __uint_as_float(w37 << 16), d);
    d = __fmaf_rn(__uint_as_float(xv.z << 16), __uint_as_float(w04 & 0xffff0000u), d);
    d = __fmaf_rn(__uint_as_float(xv.z & 0xffff0000u), __uint_as_float(w15 & 0xffff0000u), d);
    d = __fmaf_rn(__uint_as_float(xv.w << 16), __uint_as_float(w26 & 0xffff0000u), d);
    d = __fmaf_rn(__uint_as_float(xv.w & 0xffff0000u), __uint_as_float(w37 & 0xffff0000u), d);
    return d;
}

// Accumulates 32 NVFP4 weights (uint4 = 2 scale groups of 16) against 4 uint4 BF16 activations.
__device__ __forceinline__ float accum32_nvfp4_m1(
    uint4 w_raw, uint16_t s_raw,
    uint4 x0, uint4 x1, uint4 x2, uint4 x3,
    float acc) {
    const float2 sc = decode_e4m3x2_f32(static_cast<uint32_t>(s_raw));

    uint32_t w04 = decode_e2m1x2_bf16_bits(w_raw.x << 12);
    uint32_t w15 = decode_e2m1x2_bf16_bits(w_raw.x << 8);
    uint32_t w26 = decode_e2m1x2_bf16_bits(w_raw.x << 4);
    uint32_t w37 = decode_e2m1x2_bf16_bits(w_raw.x);
    float d0 = dot8_nvfp4_u4(x0, w04, w15, w26, w37);

    w04 = decode_e2m1x2_bf16_bits(w_raw.y << 12);
    w15 = decode_e2m1x2_bf16_bits(w_raw.y << 8);
    w26 = decode_e2m1x2_bf16_bits(w_raw.y << 4);
    w37 = decode_e2m1x2_bf16_bits(w_raw.y);
    d0 += dot8_nvfp4_u4(x1, w04, w15, w26, w37);
    acc = __fmaf_rn(d0, sc.x, acc);

    w04 = decode_e2m1x2_bf16_bits(w_raw.z << 12);
    w15 = decode_e2m1x2_bf16_bits(w_raw.z << 8);
    w26 = decode_e2m1x2_bf16_bits(w_raw.z << 4);
    w37 = decode_e2m1x2_bf16_bits(w_raw.z);
    float d1 = dot8_nvfp4_u4(x2, w04, w15, w26, w37);

    w04 = decode_e2m1x2_bf16_bits(w_raw.w << 12);
    w15 = decode_e2m1x2_bf16_bits(w_raw.w << 8);
    w26 = decode_e2m1x2_bf16_bits(w_raw.w << 4);
    w37 = decode_e2m1x2_bf16_bits(w_raw.w);
    d1 += dot8_nvfp4_u4(x3, w04, w15, w26, w37);
    acc = __fmaf_rn(d1, sc.y, acc);
    return acc;
}

// SM80 BF16 Tensor Core MMA: D[16, 8] += A[16, 16] * B[16, 8] (FP32 accumulate).
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Decode 8 contiguous NVFP4 nibbles -> 4 contiguous BF16x2 words scaled by sc2.
// Note: bf16(E2M1 * E4M3FN) is 100% bit-exact (<= 5 fraction bits vs BF16's 7 fraction bits,
// product range [2^-10, 2688] well inside BF16 normal range [2^-126, 3.39e38]).
__device__ __forceinline__ void decode_nvfp4x8_scaled_bf16x2(
    uint32_t u,
    __nv_bfloat162 sc2,
    uint32_t& p01, uint32_t& p23, uint32_t& p45, uint32_t& p67) {
    const uint32_t w04 = decode_e2m1x2_bf16_bits(u << 12);
    const uint32_t w15 = decode_e2m1x2_bf16_bits(u << 8);
    const uint32_t w26 = decode_e2m1x2_bf16_bits(u << 4);
    const uint32_t w37 = decode_e2m1x2_bf16_bits(u);
    const uint32_t r01 = __byte_perm(w04, w15, 0x5410u);
    const uint32_t r45 = __byte_perm(w04, w15, 0x7632u);
    const uint32_t r23 = __byte_perm(w26, w37, 0x5410u);
    const uint32_t r67 = __byte_perm(w26, w37, 0x7632u);
    const __nv_bfloat162 m01 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r01), sc2);
    const __nv_bfloat162 m23 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r23), sc2);
    const __nv_bfloat162 m45 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r45), sc2);
    const __nv_bfloat162 m67 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&r67), sc2);
    p01 = *reinterpret_cast<const uint32_t*>(&m01);
    p23 = *reinterpret_cast<const uint32_t*>(&m23);
    p45 = *reinterpret_cast<const uint32_t*>(&m45);
    p67 = *reinterpret_cast<const uint32_t*>(&m67);
}

// Execute 4 Tensor Core MMAs covering 16 K-elements (8 nibbles in wx + 8 nibbles in wy)
// for up to 6 batch rows (A = X[0..5], a1 = a3 = 0) x 4 output rows (B = W[0..3]).
__device__ __forceinline__ void tc_mma_group16(
    float (&d)[4],
    uint4 bx0, uint4 bx1,
    uint32_t wx, uint32_t wy,
    __nv_bfloat162 sc2) {
    uint32_t wx01, wx23, wx45, wx67;
    uint32_t wy01, wy23, wy45, wy67;
    decode_nvfp4x8_scaled_bf16x2(wx, sc2, wx01, wx23, wx45, wx67);
    decode_nvfp4x8_scaled_bf16x2(wy, sc2, wy01, wy23, wy45, wy67);
    mma_m16n8k16_bf16(d, bx0.x, 0u, bx1.x, 0u, wx01, wy01);
    mma_m16n8k16_bf16(d, bx0.y, 0u, bx1.y, 0u, wx23, wy23);
    mma_m16n8k16_bf16(d, bx0.z, 0u, bx1.z, 0u, wx45, wy45);
    mma_m16n8k16_bf16(d, bx0.w, 0u, bx1.w, 0u, wx67, wy67);
}

// Alignment-safe streaming (.cs) loader for 32 NVFP4 weights (16B) + 2 FP8 scales (2B),
// handling K % 32 == 16 odd-group rows and partial tail tiles cleanly.
__device__ __forceinline__ void load_nvfp4_32_safe(
    const uint8_t* __restrict__ codes_row,
    const uint8_t* __restrict__ scales_row,
    int k_off,
    int k,
    bool k_aligned_32,
    uint4& w_out,
    uint16_t& s_out) {
    if (k_aligned_32 && k_off + 32 <= k) {
        w_out = ld_global_cs_u4(codes_row + (k_off >> 1));
        s_out = ld_global_cs_u16(scales_row + (k_off >> 4));
    } else if (k_off + 32 <= k) {
        const uint2 lo = ld_global_cs_u2(codes_row + (k_off >> 1));
        const uint2 hi = ld_global_cs_u2(codes_row + (k_off >> 1) + 8);
        w_out = make_uint4(lo.x, lo.y, hi.x, hi.y);
        const uint16_t s0 = static_cast<uint16_t>(ld_global_cs_u8(scales_row + (k_off >> 4)));
        const uint16_t s1 = static_cast<uint16_t>(ld_global_cs_u8(scales_row + (k_off >> 4) + 1));
        s_out = static_cast<uint16_t>(s0 | (s1 << 8));
    } else if (k_off + 16 <= k) {
        const uint2 lo = ld_global_cs_u2(codes_row + (k_off >> 1));
        w_out = make_uint4(lo.x, lo.y, 0u, 0u);
        s_out = static_cast<uint16_t>(ld_global_cs_u8(scales_row + (k_off >> 4)));
    } else {
        w_out = make_uint4(0u, 0u, 0u, 0u);
        s_out = 0u;
    }
}

// Exact DFly2 uncapped SwiGLU matching runtime/src/hy4_dfly/device.cu:161-166 & backbone.rs:166.
__device__ __forceinline__ bf16 dfly_swiglu_bf16(float g_f32, float u_f32) {
    const float g = fp(rounded(g_f32));
    const float u = fp(rounded(u_f32));
    return rounded(fp(rounded(g / (1.0f + expf(-g)))) * u);
}

__device__ __forceinline__ int warp_inclusive_scan_i32(int val, int lane) {
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, val, offset);
        if (lane >= offset) val += n;
    }
    return val;
}

// Matches runtime/src/hy4_dfly/device.cu (via kernels/hy4_mla_cuda/mla.cu:gate_value) bit-for-bit.
__device__ __forceinline__ bf16 gate_value(float v, const bf16* gate, size_t offset) {
    bf16 result = rounded(v);
    if (!gate) return result;
    bf16 sigmoid = rounded(1.0f / (1.0f + expf(-fp(gate[offset]))));
    return rounded(fp(result) * fp(sigmoid));
}

}  // namespace hy4_fast_dfly
