#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stddef.h>
#include <stdint.h>

namespace hy4_fast {

using bf16 = __nv_bfloat16;

constexpr int rank = 512;
constexpr int rope = 64;
constexpr int nope = 192;
constexpr int value = 256;
constexpr int packed = rank + rope;     // 576
constexpr int expanded = nope + value;  // 448
constexpr int q_width = nope + rope;    // 256
constexpr int page_rows = 64;
constexpr int pool = 4;
constexpr int groups_per_page = page_rows / pool;  // 16
constexpr int index_dim = 128;
constexpr int index_heads = 16;
constexpr int threads = 128;
constexpr int warps = threads / 32;     // 4
constexpr float log2e = 1.4426950408889634074f;
constexpr float ln2 = 0.6931471805599453094f;
constexpr float attn_scale = 0.0625f;   // 1 / sqrt(192 + 64)
constexpr float attn_scale_log2 = attn_scale * log2e;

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

// Identical BF16x2 -> FP32x2 widening via prmt.b32 (prevents ptxas from hoisting 16 unpacked
// floats across BAR.SYNC / MUFU.EX2, keeping packed uint2 KV loads in 8 regs instead of 16).
__device__ __forceinline__ float2 unpack_bf16x2_prmt(unsigned int packed_bf16x2) {
    unsigned int lo, hi;
    asm("prmt.b32 %0, %1, 0, 0x1044;" : "=r"(lo) : "r"(packed_bf16x2));
    asm("prmt.b32 %0, %1, 0, 0x3244;" : "=r"(hi) : "r"(packed_bf16x2));
    return make_float2(__uint_as_float(lo), __uint_as_float(hi));
}

// Single-instruction SM80 MUFU.EX2 for online softmax weights exp2(x) with x <= 0.
__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// 0-ULP FP64-reduced sincosf with zero stack frame and zero local memory (avoids nvcc's
// 32B Payne-Hanek stack frame in larger kernels while staying bit-exact up to |phase| <= 2^28).
__device__ __forceinline__ void sincosf_exact_nostack(float phase, float& s_out, float& c_out) {
    const double x = static_cast<double>(phase);
    const double inv_pio2 = 0.636619772367581343075535053490057448;
    const double pio2_hi  = 1.570796326794896557998981734272092581;
    const double pio2_lo  = 6.123233995736766035868820147291983023e-17;
    const double kf = rint(x * inv_pio2);
    const long long k = __double2ll_rn(kf);
    const double r = fma(kf, -pio2_lo, fma(kf, -pio2_hi, x));
    const double r2 = r * r;
    const double sr = r * fma(r2, fma(r2, fma(r2, fma(r2,
        2.7557319223985891e-6, -1.9841269841269841e-4), 8.3333333333333333e-3),
        -1.6666666666666667e-1), 1.0);
    const double cr = fma(r2, fma(r2, fma(r2, fma(r2, fma(r2,
        -2.7557319223985891e-7, 2.4801587301587302e-5), -1.3888888888888889e-3),
        4.1666666666666667e-2), -0.5), 1.0);
    const int q = int(k & 3LL);
    float s = static_cast<float>((q & 1) ? cr : sr);
    float c = static_cast<float>((q & 1) ? sr : cr);
    if (q & 2) s = -s;
    if ((q + 1) & 2) c = -c;
    s_out = s;
    c_out = c;
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
    __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&pair);
}

// GLM rotation of adjacent channels. Matches hy4.cuh:rotated bit-for-bit.
__device__ __forceinline__ bf16 rotated(const bf16* pair, int parity, float c, float s) {
    float other = fp(pair[1 - parity]);
    return rounded(__fadd_rn(__fmul_rn(fp(pair[parity]), c),
                             __fmul_rn(parity ? other : -other, s)));
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(
    uint32_t dst_smem,
    const void* src_gmem) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(dst_smem), "l"(src_gmem)
        : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_zfill(
    uint32_t dst_smem,
    const void* src_gmem,
    bool valid) {
    const int src_size = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst_smem), "l"(src_gmem), "r"(src_size)
        : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
        : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    uint32_t smem_addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
        : "memory");
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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

__device__ __forceinline__ float warp_reduce_max_16(float v) {
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum_16(float v) {
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void head_group_sync(int head_grp) {
    asm volatile("bar.sync %0, 128;\n" :: "r"(head_grp + 1) : "memory");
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

// Matches mla.cu:gate_value bit-for-bit.
__device__ __forceinline__ bf16 gate_value(float v, const bf16* gate, size_t offset) {
    bf16 result = rounded(v);
    if (!gate) return result;
    bf16 sigmoid = rounded(1.0f / (1.0f + expf(-fp(gate[offset]))));
    return rounded(fp(result) * fp(sigmoid));
}

// Direct paged DSA + circular SWA ring KV row lookup (matches hy4_mla_gather in mla.cu:86-88).
__device__ __forceinline__ const bf16* paged_kv_row(
    const bf16* old, const int* pages, const bf16* chunk,
    int past, int window, int page_stride_rows, int slot) {
    if (slot >= past) {
        return chunk + size_t(slot - past) * packed;
    }
    if (window > 0) {
        return old + size_t(slot % window) * packed;
    }
    int page = pages[slot >> 6];
    int in_page = slot & (page_rows - 1);
    return old + (size_t(page) * page_stride_rows + in_page) * packed;
}

}  // namespace hy4_fast
