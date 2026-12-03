#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stddef.h>
#include <stdint.h>

namespace hy4_fast_prefill {

using bf16 = __nv_bfloat16;

constexpr int RANK = 512;
constexpr int ROPE = 64;
constexpr int NOPE = 192;
constexpr int VALUE = 256;
constexpr int PACKED = RANK + ROPE;       // 576
constexpr int EXPANDED = NOPE + VALUE;    // 448
constexpr int Q_WIDTH = NOPE + ROPE;      // 256
constexpr int PAGE_ROWS = 64;
constexpr int POOL = 4;
constexpr int GROUPS_PER_PAGE = PAGE_ROWS / POOL;  // 16
constexpr int INDEX_DIM = 128;
constexpr int INDEX_HEADS = 16;

constexpr float ATTN_SCALE = 0.0625f;              // 1 / sqrt(192 + 64)
constexpr float LOG2E = 1.44269504088896340736f;   // log2(e)
constexpr float ATTN_SCALE_LOG2E = ATTN_SCALE * LOG2E;
constexpr float INDEX_SCALE = 0.02209708691207961f; // 1 / sqrt(16 * 128)

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ bf16 rounded(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float fp(bf16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ float2 unpack_bf16x2(uint32_t packed_bf16x2) {
    return make_float2(
        __uint_as_float((packed_bf16x2 & 0xffffu) << 16),
        __uint_as_float(packed_bf16x2 & 0xffff0000u));
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
    __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&pair);
}

// Bit-identical to mla.cu:gate_value and fast_mla.cuh:gate_value.
__device__ __forceinline__ bf16 gate_bf16_exact(bf16 x, bf16 g) {
    bf16 sig = rounded(1.0f / (1.0f + expf(-fp(g))));
    return rounded(fp(x) * fp(sig));
}

__device__ __forceinline__ uint32_t gate_bf16x2_exact(uint32_t x_raw, uint32_t g_raw) {
    float2 xv = unpack_bf16x2(x_raw);
    float2 gv = unpack_bf16x2(g_raw);
    float s0 = fp(rounded(1.0f / (1.0f + expf(-gv.x))));
    float s1 = fp(rounded(1.0f / (1.0f + expf(-gv.y))));
    return pack_bf16x2_rn(xv.x * s0, xv.y * s1);
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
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

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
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

// Direct paged DSA + circular SWA ring KV row lookup (matches fast_mla.cuh:72-84 & mla.cu:86-88).
__device__ __forceinline__ const bf16* paged_kv_row(
    const bf16* old,
    const int* pages,
    const bf16* chunk,
    int past,
    int window,
    int page_stride_rows,
    int slot) {
    if (slot >= past) {
        return chunk + size_t(slot - past) * PACKED;
    }
    if (window > 0) {
        return old + size_t(slot % window) * PACKED;
    }
    int page = pages[slot >> 6];
    int in_page = slot & (PAGE_ROWS - 1);
    return old + (size_t(page) * page_stride_rows + in_page) * PACKED;
}

}  // namespace hy4_fast_prefill
