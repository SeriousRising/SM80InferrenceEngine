// SPDX-License-Identifier: Apache-2.0
#include "gemv_common.cuh"
#include <math.h>

namespace {

constexpr int kIhcThreads = 128;
constexpr int kIhcHidden = 3072;
constexpr int kIhcHiddenVecs = kIhcHidden / 8;  // 384 uint4s per stream
constexpr int kIhcStreams = 4;

constexpr int kArgmaxThreads = 256;
constexpr int kArgmaxWarps = kArgmaxThreads / 32;  // 8
constexpr int kSentinelIdx = 0x7fffffff;

constexpr int kRouterThreads = 128;
constexpr int kRouterWarps = kRouterThreads / 32;  // 4
constexpr int kRouterExperts = 512;
constexpr int kRouterTopK = 16;
constexpr float kRouterRouteScale = 3.998f;

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
    const uint32_t bits = __float_as_uint(f);
    const uint32_t mask = uint32_t(-int32_t(bits >> 31)) | 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ uint64_t pack_router_key(float key, int expert_id) {
    return (uint64_t(f32_to_ordered_u32(key)) << 32) | uint64_t(kRouterExperts - expert_id);
}

__device__ __forceinline__ uint64_t shfl_xor_u64(
        uint32_t mask, uint64_t v, int lane_mask, int width = 32) {
    const uint32_t lo = __shfl_xor_sync(mask, uint32_t(v), lane_mask, width);
    const uint32_t hi = __shfl_xor_sync(mask, uint32_t(v >> 32), lane_mask, width);
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

__device__ __forceinline__ uint32_t ihc_post_pair(
        uint32_t res_pair, float p, float b0, float b1) {
    const float r0 = __uint_as_float(res_pair << 16);
    const float r1 = __uint_as_float(res_pair & 0xffff0000u);
    // Match hy4_ihc_post bit-for-bit: separate __fmul_rn + __fadd_rn before BF16 RN cast.
    const float o0 = __fadd_rn(__fmul_rn(p, b0), r0);
    const float o1 = __fadd_rn(__fmul_rn(p, b1), r1);
    return hy4_gemv::pack_bf16_pair(o0, o1);
}

__device__ __forceinline__ bool argmax_better(
        float v, int idx, float best_v, int best_idx) {
    return (v > best_v) || (v == best_v && idx < best_idx);
}

__device__ __forceinline__ void argmax_warp_reduce(
        float& val, int& idx, int& all_finite) {
    all_finite = __all_sync(0xffffffffu, all_finite);
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        const float other_v = __shfl_down_sync(0xffffffffu, val, delta);
        const int other_i = __shfl_down_sync(0xffffffffu, idx, delta);
        if (argmax_better(other_v, other_i, val, idx)) {
            val = other_v;
            idx = other_i;
        }
    }
}

}  // namespace

// 8. Vectorized single-pass 4-stream iHC post-residual update.
//    out[row, s, d] = bf16(streams_in[row, s, d] + post[row, s] * block[row, d])
//    Supports in-place execution (streams_in == streams_out).
// Grid: (3, rows, 1), Block: 128
extern "C" __global__ __launch_bounds__(kIhcThreads, 8) void hy4_ihc_post_fast(
        const float* __restrict__ post,
        const uint16_t* __restrict__ block,
        const uint16_t* streams_in,
        uint16_t* streams_out,
        int rows) {
    const int row = blockIdx.y;
    const int vec = blockIdx.x * kIhcThreads + threadIdx.x;
    if (row >= rows || vec >= kIhcHiddenVecs) return;

    const float4 pv = __ldg(reinterpret_cast<const float4*>(post + size_t(row) * kIhcStreams));
    const uint4 bv = __ldg(
            reinterpret_cast<const uint4*>(block + size_t(row) * kIhcHidden) + vec);

    float b0, b1, b2, b3, b4, b5, b6, b7;
    hy4_gemv::unpack8_bf16_fp32(bv, b0, b1, b2, b3, b4, b5, b6, b7);

    const uint4* in_vecs = reinterpret_cast<const uint4*>(streams_in);
    uint4* out_vecs = reinterpret_cast<uint4*>(streams_out);
    const size_t row_stream_base = size_t(row) * kIhcStreams;

    #pragma unroll
    for (int s = 0; s < kIhcStreams; ++s) {
        const float p = (s == 0) ? pv.x : (s == 1) ? pv.y : (s == 2) ? pv.z : pv.w;
        const size_t off = (row_stream_base + s) * kIhcHiddenVecs + vec;
        const uint4 rv = in_vecs[off];
        uint4 ov;
        ov.x = ihc_post_pair(rv.x, p, b0, b1);
        ov.y = ihc_post_pair(rv.y, p, b2, b3);
        ov.z = ihc_post_pair(rv.z, p, b4, b5);
        ov.w = ihc_post_pair(rv.w, p, b6, b7);
        out_vecs[off] = ov;
    }
}

// 9a. Two-pass GPU greedy FP32 argmax — Stage 1 (parallel multi-CTA tile scan).
//     Exact tie-break: strictly greater `>` keeps the lowest token ID.
//     Tracks per-tile finiteness (`partial_finite == 1` iff every element in tile is finite).
// Grid: (tiles, rows, 1), Block: 256
extern "C" __global__ __launch_bounds__(kArgmaxThreads, 4) void hy4_argmax_f32_stage1(
        const float* __restrict__ logits,
        float* __restrict__ partial_val,
        int* __restrict__ partial_idx,
        int* __restrict__ partial_finite,
        int rows,
        int vocab,
        int tiles) {
    __shared__ float s_val[kArgmaxWarps];
    __shared__ int s_idx[kArgmaxWarps];
    __shared__ int s_fin[kArgmaxWarps];

    const int tile = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= rows || tile >= tiles) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* row_logits = logits + size_t(row) * size_t(vocab);
    float best_v = -INFINITY;
    int best_i = kSentinelIdx;
    int local_finite = 1;

    auto update = [&](float v, int idx) __attribute__((always_inline)) {
        if (!isfinite(v)) {
            local_finite = 0;
        }
        if (argmax_better(v, idx, best_v, best_i)) {
            best_v = v;
            best_i = idx;
        }
    };

    const bool aligned_vec4 = (((uintptr_t)row_logits & 15u) == 0u) && ((vocab & 3) == 0);
    if (aligned_vec4) {
        const int vec_vocab = vocab >> 2;
        const int vecs_per_tile = (vec_vocab + tiles - 1) / tiles;
        const int v_begin = tile * vecs_per_tile;
        const int v_end = min(vec_vocab, v_begin + vecs_per_tile);
        const float4* row_f4 = reinterpret_cast<const float4*>(row_logits);
        for (int v = v_begin + tid; v < v_end; v += kArgmaxThreads) {
            const float4 x = __ldg(row_f4 + v);
            const int base = v << 2;
            update(x.x, base + 0);
            update(x.y, base + 1);
            update(x.z, base + 2);
            update(x.w, base + 3);
        }
    } else {
        const int elems_per_tile = (vocab + tiles - 1) / tiles;
        const int e_begin = tile * elems_per_tile;
        const int e_end = min(vocab, e_begin + elems_per_tile);
        for (int idx = e_begin + tid; idx < e_end; idx += kArgmaxThreads) {
            update(__ldg(row_logits + idx), idx);
        }
    }

    argmax_warp_reduce(best_v, best_i, local_finite);
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
        s_fin[warp] = local_finite;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kArgmaxWarps) ? s_val[lane] : -INFINITY;
        int wi = (lane < kArgmaxWarps) ? s_idx[lane] : kSentinelIdx;
        int wf = (lane < kArgmaxWarps) ? s_fin[lane] : 1;
        argmax_warp_reduce(wv, wi, wf);
        if (lane == 0) {
            const size_t out_off = size_t(row) * size_t(tiles) + tile;
            partial_val[out_off] = wv;
            partial_idx[out_off] = wi;
            partial_finite[out_off] = wf;
        }
    }
}

// 9b. Two-pass GPU greedy FP32 argmax — Stage 2 (reduces partial tiles -> out_ids + out_finite).
//     `out_finite[row] == 1` iff ALL elements of row were finite (no NaN, no +/-Inf).
//     Exact tie-break: strictly greater `>` keeps lowest token ID.
// Grid: (rows, 1, 1), Block: 256
extern "C" __global__ __launch_bounds__(kArgmaxThreads, 4) void hy4_argmax_f32_stage2(
        const float* __restrict__ partial_val,
        const int* __restrict__ partial_idx,
        const int* __restrict__ partial_finite,
        int* __restrict__ out_ids,
        int* __restrict__ out_finite,
        int rows,
        int tiles) {
    __shared__ float s_val[kArgmaxWarps];
    __shared__ int s_idx[kArgmaxWarps];
    __shared__ int s_fin[kArgmaxWarps];

    const int row = blockIdx.x;
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t row_off = size_t(row) * size_t(tiles);
    float best_v = -INFINITY;
    int best_i = kSentinelIdx;
    int local_finite = 1;

    for (int t = tid; t < tiles; t += kArgmaxThreads) {
        const float v = __ldg(partial_val + row_off + t);
        const int idx = __ldg(partial_idx + row_off + t);
        const int fin = __ldg(partial_finite + row_off + t);
        if (!fin) {
            local_finite = 0;
        }
        if (idx != kSentinelIdx && argmax_better(v, idx, best_v, best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    argmax_warp_reduce(best_v, best_i, local_finite);
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
        s_fin[warp] = local_finite;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kArgmaxWarps) ? s_val[lane] : -INFINITY;
        int wi = (lane < kArgmaxWarps) ? s_idx[lane] : kSentinelIdx;
        int wf = (lane < kArgmaxWarps) ? s_fin[lane] : 1;
        argmax_warp_reduce(wv, wi, wf);
        if (lane == 0) {
            out_ids[row] = (wi == kSentinelIdx) ? 0 : wi;
            out_finite[row] = wf;
        }
    }
}

// 10. Fast warp-shuffle Top-16 MoE router (bit-exact match to hy4_router_top16).
//     512 experts, 128 threads/CTA (4 warps, 4 experts/thread), 1 single __syncthreads().
//     Preserves exact CUB radix-sort order (ties select lower expert id), ascending id output
//     order, and exact 16-lane XOR reduction order for unbiased sigmoid normalization.
// Grid: (rows, 1, 1), Block: 128
extern "C" __global__ __launch_bounds__(kRouterThreads, 16) void hy4_router_top16_fast(
        const float* __restrict__ logits,
        const float* __restrict__ bias,
        int* __restrict__ ids,
        float* __restrict__ weights) {
    __shared__ float sh_scores[kRouterExperts];             // 2048 B
    __shared__ uint64_t sh_cand[kRouterWarps][kRouterTopK + 1];  // 544 B (padded: 0 bank conflicts)
    __shared__ int sh_sel[kRouterTopK];                     // 64 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e0 = tid << 2;

    const float4 lv = __ldg(
            reinterpret_cast<const float4*>(logits + size_t(blockIdx.x) * kRouterExperts) + tid);
    const float4 bv = __ldg(reinterpret_cast<const float4*>(bias) + tid);

    const float s0 = 1.f / (1.f + expf(-lv.x));
    const float s1 = 1.f / (1.f + expf(-lv.y));
    const float s2 = 1.f / (1.f + expf(-lv.z));
    const float s3 = 1.f / (1.f + expf(-lv.w));

    reinterpret_cast<float4*>(sh_scores)[tid] = make_float4(s0, s1, s2, s3);

    uint64_t k0 = pack_router_key(s0 + bv.x, e0 + 0);
    uint64_t k1 = pack_router_key(s1 + bv.y, e0 + 1);
    uint64_t k2 = pack_router_key(s2 + bv.z, e0 + 2);
    uint64_t k3 = pack_router_key(s3 + bv.w, e0 + 3);

    // Stage 1: Each warp independently extracts its own Top-16 in descending key order (0 barriers).
    #pragma unroll 1
    for (int r = 0; r < kRouterTopK; ++r) {
        uint64_t m = (k0 > k1) ? k0 : k1;
        const uint64_t m2 = (k2 > k3) ? k2 : k3;
        if (m2 > m) m = m2;

        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
            const uint64_t other = shfl_xor_u64(0xffffffffu, m, delta);
            if (other > m) m = other;
        }
        if (lane == 0) {
            sh_cand[warp][r] = m;
        }
        if (k0 == m) k0 = 0ULL;
        else if (k1 == m) k1 = 0ULL;
        else if (k2 == m) k2 = 0ULL;
        else if (k3 == m) k3 = 0ULL;
    }

    __syncthreads();

    // Stage 2: Warp 0 merges the 4 sorted 16-entry lists (4-lane width-4 shuffle, 0 barriers)
    // and emits ascending expert ids + exact normalized weights.
    if (warp == 0) {
        if (lane < kRouterWarps) {
            int idx = 0;
            uint64_t head = sh_cand[lane][0];
            #pragma unroll
            for (int r = 0; r < kRouterTopK; ++r) {
                uint64_t best = head;
                const uint64_t o2 = shfl_xor_u64(0xfu, best, 2, 4);
                if (o2 > best) best = o2;
                const uint64_t o1 = shfl_xor_u64(0xfu, best, 1, 4);
                if (o1 > best) best = o1;
                if (lane == 0) {
                    sh_sel[r] = kRouterExperts - int(uint32_t(best));
                }
                if (r + 1 < kRouterTopK && head == best) {
                    ++idx;
                    head = sh_cand[lane][idx];
                }
            }
        }
        __syncwarp(0xffffffffu);

        if (lane < kRouterTopK) {
            const int e = sh_sel[lane];
            int slot = 0;
            #pragma unroll
            for (int i = 0; i < kRouterTopK; ++i) {
                slot += (sh_sel[i] < e);
            }
            const float s = sh_scores[e];
            float sum = s;
            #pragma unroll
            for (int step = 8; step > 0; step >>= 1) {
                sum += __shfl_xor_sync(0xffffu, sum, step, 16);
            }
            const int pos = blockIdx.x * kRouterTopK + slot;
            ids[pos] = e;
            weights[pos] = (s / (sum + 1.e-20f)) * kRouterRouteScale;
        }
    }
}
