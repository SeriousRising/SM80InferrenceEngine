// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef HEADS
#define HEADS 24
#endif

namespace {

using bf16 = __nv_bfloat16;
constexpr int KV_HEADS = 2, D = 256, DI = 128, INDEX_HEADS = 4;
constexpr int PAGE = 64, RATIO = 4, RING = 8;
constexpr int INDEX_Q = (2 * HEADS + 2 * KV_HEADS) * D;
constexpr int INDEX_K = INDEX_Q + INDEX_HEADS * DI;
constexpr int STRIDE = INDEX_K + DI;

template <int DIM>
__device__ __forceinline__ void norm_rope(
    const float (&x)[DIM / 32], const bf16* weights, const bf16* angles, float eps, bf16* dst
) {
    // Reproduce the AOT reduction: each Triton thread owns two values DIM/2
    // apart. Reduce each virtual warp by xor 16..1, then its four (or two)
    // warp sums by xor 2,1 (or 1). One CUDA warp holds all virtual warps.
    constexpr int WARPS = DIM / 64;
    const int lane = threadIdx.x;
    float sums[WARPS];
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        const float hi = x[w + WARPS];
        float sq = __fmaf_rn(x[w], x[w], __fmul_rn(hi, hi));
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, offset);
        }
        sums[w] = sq;
    }
    #pragma unroll
    for (int stride = WARPS / 2; stride > 0; stride >>= 1) {
        #pragma unroll
        for (int w = 0; w < stride; ++w) sums[w] += sums[w + stride];
    }
    float inv;
    const float mean_eps = __fadd_rn(__fmul_rn(sums[0], 1.0f / DIM), eps);
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(mean_eps));
    bf16 y[DIM / 32];
    #pragma unroll
    for (int i = 0; i < DIM / 32; ++i) {
        const float weight = __bfloat162float(weights[i * 32 + lane]) + 1.0f;
        y[i] = __float2bfloat16_rn(x[i] * inv * weight);
    }
    const bf16 c = angles[lane], s = angles[32 + lane];
    const bf16 lo = y[0], hi = y[1];
    if constexpr (DIM == DI) {
        // The AOT indexer emits fma.rn.bf16 with -0 for each product.
        y[0] = __float2bfloat16_rn(__bfloat162float(__hmul_rn(lo, c))
                                 - __bfloat162float(__hmul_rn(hi, s)));
        y[1] = __float2bfloat16_rn(__bfloat162float(__hmul_rn(hi, c))
                                 + __bfloat162float(__hmul_rn(lo, s)));
    } else {
        const float lo_f = __bfloat162float(lo), hi_f = __bfloat162float(hi);
        const float c_f = __bfloat162float(c), s_f = __bfloat162float(s);
        y[0] = __float2bfloat16_rn(__fmaf_rn(lo_f, c_f, __fmul_rn(-hi_f, s_f)));
        y[1] = __float2bfloat16_rn(__fmaf_rn(hi_f, c_f, __fmul_rn(lo_f, s_f)));
    }
    #pragma unroll
    for (int i = 0; i < DIM / 32; ++i) dst[i * 32 + lane] = y[i];
}

template <int DIM>
__device__ __forceinline__ void prep_head(
    const bf16* row, const bf16* weights, const bf16* angles, float eps, bf16* dst
) {
    float x[DIM / 32];
    #pragma unroll
    for (int i = 0; i < DIM / 32; ++i) x[i] = __bfloat162float(row[i * 32 + threadIdx.x]);
    norm_rope<DIM>(x, weights, angles, eps, dst);
}

__device__ __forceinline__ void copy_raw_key(const bf16* src, bf16* dst) {
    #pragma unroll
    for (int i = threadIdx.x; i < DI; i += 32) dst[i] = src[i];
}

}  // namespace

extern "C" __global__ __launch_bounds__(32) void qsa_prep_fused_cuda(
    const bf16* __restrict__ qkv_ptr,
    const bf16* __restrict__ q_norm_ptr, const bf16* __restrict__ k_norm_ptr,
    const bf16* __restrict__ index_q_norm_ptr, const bf16* __restrict__ index_k_norm_ptr,
    const bf16* __restrict__ cos_sin_ptr, const int32_t* __restrict__ positions_ptr,
    const int32_t* __restrict__ token_request_ptr, const int32_t* __restrict__ query_start_ptr,
    const int32_t* __restrict__ request_slot_ptr, const int32_t* __restrict__ page_table_ptr,
    int32_t page_table_stride, bf16* __restrict__ q_out_ptr,
    bf16* __restrict__ k_cache_ptr, bf16* __restrict__ v_cache_ptr,
    bf16* __restrict__ index_q_ptr, bf16* __restrict__ ring_ptr,
    bf16* __restrict__ compressed_ptr, bf16* __restrict__ ring_snapshots_ptr,
    float eps, int32_t ring_mode
) {
    const int token = blockIdx.x, work = blockIdx.y;
    const int pos = positions_ptr[token], req = token_request_ptr[token];
    const bf16* row = qkv_ptr + int64_t(token) * STRIDE;
    const bf16* angles = cos_sin_ptr + int64_t(pos) * 64;
    if (work < HEADS) {
        prep_head<D>(row + work * 2 * D, q_norm_ptr, angles, eps,
                     q_out_ptr + (int64_t(token) * HEADS + work) * D);
        return;
    }
    const int32_t* pages = page_table_ptr + int64_t(req) * page_table_stride;
    if (work < HEADS + 2 * KV_HEADS) {
        const int head = work - HEADS;
        const int64_t physical = int64_t(pages[pos / PAGE]) * PAGE + pos % PAGE;
        const bf16* src = row + (2 * HEADS + head) * D;
        const int64_t off = (physical * KV_HEADS + head % KV_HEADS) * D;
        if (head < KV_HEADS) {
            prep_head<D>(src, k_norm_ptr, angles, eps, k_cache_ptr + off);
        } else {
            #pragma unroll
            for (int i = threadIdx.x; i < D; i += 32) v_cache_ptr[off + i] = src[i];
        }
        return;
    }
    const int index_head = work - (HEADS + 2 * KV_HEADS);
    if (index_head < INDEX_HEADS) {
        prep_head<DI>(row + INDEX_Q + index_head * DI, index_q_norm_ptr, angles, eps,
                      index_q_ptr + (int64_t(token) * INDEX_HEADS + index_head) * DI);
        return;
    }

    const int start = query_start_ptr[req], first = positions_ptr[start];
    const int local = token - start;
    const int64_t slot = request_slot_ptr[req];
    bf16* ring = ring_ptr + slot * RING * DI;
    if (pos % RATIO == RATIO - 1) {
        float total[DI / 32] = {};
        #pragma unroll
        for (int member = pos - (RATIO - 1); member <= pos; ++member) {
            const bf16* src = member < first
                ? ring + (member % RING) * DI
                : qkv_ptr + (int64_t(start) + member - first) * STRIDE + INDEX_K;
            #pragma unroll
            for (int i = 0; i < DI / 32; ++i) total[i] += __bfloat162float(src[i * 32 + threadIdx.x]);
        }
        #pragma unroll
        for (int i = 0; i < DI / 32; ++i) {
            total[i] = __bfloat162float(__float2bfloat16_rn(total[i] * 0.25f));
        }
        const int64_t physical = int64_t(pages[pos / PAGE]) * (PAGE / RATIO) + (pos % PAGE) / RATIO;
        norm_rope<DI>(total, index_k_norm_ptr, angles - (RATIO - 1) * 64, eps,
                      compressed_ptr + physical * DI);
    }
    if (ring_mode == 1) {
        copy_raw_key(row + INDEX_K, ring + (pos % RING) * DI);
    } else if (ring_mode == 2) {
        copy_raw_key(row + INDEX_K, ring_snapshots_ptr + (slot * RING + local) * DI);
    } else if (ring_mode == 3) {
        const int end = query_start_ptr[req + 1];
        // Only the first straddling group can read committed ring keys. Its CTA
        // owns all final writes. Short requests may finish before closing a group.
        const int owner = first % RATIO ? min(RATIO - 1 - first % RATIO, end - start - 1) : 0;
        if (local == owner) {
            for (int t = max(start, end - RING); t < end; ++t) {
                copy_raw_key(qkv_ptr + int64_t(t) * STRIDE + INDEX_K,
                             ring + ((first + t - start) % RING) * DI);
            }
        }
    }
}
