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
