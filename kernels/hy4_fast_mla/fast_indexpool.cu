#include "fast_mla.cuh"

using namespace hy4_fast;

namespace {

__device__ __forceinline__ unsigned score_order(float value) {
    // Finite scores only. Equal signed zeros use the same tie breaker (matches indexpool.cu).
    unsigned u = value == 0.0f ? 0u : __float_as_uint(value);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void run_index_scores_paged(
    const bf16* __restrict__ query,
    const bf16* __restrict__ head_weights,
    const bf16* __restrict__ pooled,
    const int* __restrict__ pages,
    const bf16* __restrict__ newly_pooled,
    float* __restrict__ scores,
    int past,
    int n_groups,
    int page_stride_groups,
    int query_offset,
    int g_start,
    int g_end) {
    const int q = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int own = (past + query_offset + q) / pool;
    float* score_row = scores + size_t(q) * n_groups;

    // Fast early exit when the entire tile of groups is causally masked.
    if (g_start >= own) {
        for (int g = g_start + tid; g < g_end; g += threads) {
            score_row[g] = -CUDART_INF_F;
        }
        return;
    }

    __shared__ alignas(16) uint2 q_s[index_heads][32];  // 16 * 32 * 8B = 4096B (16 heads x 128 BF16s)
    __shared__ float hw_s[index_heads];

    // Cooperative vectorized load of query[q, 0..15, 0..127] (256 uint4s -> 2 uint4s/thread).
    const uint4* q_src = reinterpret_cast<const uint4*>(query + size_t(q) * index_heads * index_dim);
    uint4* q_dst = reinterpret_cast<uint4*>(&q_s[0][0]);
    q_dst[tid] = q_src[tid];
    q_dst[tid + threads] = q_src[tid + threads];

    if (tid < index_heads) {
        hw_s[tid] = fp(head_weights[size_t(q) * index_heads + tid]) * 0.02209708691207961f;
    }
    __syncthreads();

    const int old_groups = past / pool;

    for (int g = g_start + warp; g < g_end; g += warps) {
        if (g >= own) {
            if (lane == 0) score_row[g] = -CUDART_INF_F;
            continue;
        }

        const bf16* group_key = (g >= old_groups)
            ? newly_pooled + size_t(g - old_groups) * index_dim
            : pooled + (size_t(pages[g >> 4]) * page_stride_groups + (g & 15)) * index_dim;

        // 1 single coalesced warp load (32 lanes x 8B = 256B = full 128-dim BF16 key).
        uint2 k_raw = *reinterpret_cast<const uint2*>(group_key + lane * 4);
        float2 k01 = unpack_bf16x2(k_raw.x);
        float2 k23 = unpack_bf16x2(k_raw.y);

        float sum = 0.0f;
#pragma unroll
        for (int h = 0; h < index_heads; ++h) {
            uint2 q_raw = q_s[h][lane];
            float2 q01 = unpack_bf16x2(q_raw.x);
            float2 q23 = unpack_bf16x2(q_raw.y);
            float dot = fmaf(q01.x, k01.x, 0.0f);
            dot = fmaf(q01.y, k01.y, dot);
            dot = fmaf(q23.x, k23.x, dot);
            dot = fmaf(q23.y, k23.y, dot);
            dot = warp_sum(dot);
            if (lane == 0) {
                sum = fmaf(fmaxf(0.0f, dot), hw_s[h], sum);
            }
        }

        if (lane == 0) {
            score_row[g] = sum;
        }
    }
}

__device__ __forceinline__ void run_index_select(
    const float* __restrict__ scores,
    int* __restrict__ selected,
    int past,
    int n_groups,
    int budget) {
    const int q = blockIdx.x;
    const int d = threadIdx.x;
    if (budget <= 0) return;

    const int own = (past + q) / pool;
    const int top = min(budget - 1, own);
    int* out = selected + size_t(q) * budget;

    for (int i = d; i < budget; i += threads) out[i] = -1;
    __syncthreads();

    if (top == own || top == 0) {
        for (int i = d; i < top; i += threads) out[i] = i;
        if (d == 0) out[top] = own;
        return;
    }

    const float* row = scores + size_t(q) * n_groups;
    __shared__ unsigned histogram[256];
    __shared__ unsigned cutoff;
    __shared__ int remaining;
    __shared__ int s_out_count;
    __shared__ int s_tie_count;
    __shared__ int s_warp_eq[warps];
    __shared__ int s_warp_take[warps];

    if (d == 0) {
        cutoff = 0u;
        remaining = top;
        s_out_count = 0;
        s_tie_count = 0;
    }
    __syncthreads();

    // 4-pass radix histogram to find the exact top-th largest score_order key.
    unsigned mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = d; b < 256; b += threads) histogram[b] = 0u;
        __syncthreads();

        const unsigned cur_cutoff = cutoff;
        for (int g = d; g < own; g += threads) {
            unsigned key = score_order(row[g]);
            if ((key & mask) == cur_cutoff) {
                atomicAdd(&histogram[(key >> shift) & 255u], 1u);
            }
        }
        __syncthreads();

        if (d == 0) {
            int rank_left = remaining;
            for (int b = 255; b >= 0; --b) {
                if (rank_left <= int(histogram[b])) {
                    cutoff |= unsigned(b) << shift;
                    remaining = rank_left;
                    break;
                }
                rank_left -= int(histogram[b]);
            }
        }
        mask |= 255u << shift;
        __syncthreads();
    }

    const unsigned final_cutoff = cutoff;
    const int ties_needed = remaining;
    const int warp = d >> 5;
    const int lane = d & 31;
    const unsigned lower_lanes = (1u << lane) - 1u;

    // Parallel 128-thread compaction with deterministic lowest-g tie selection.
    for (int base = 0; base < own; base += threads) {
        const int g = base + d;
        const bool valid = (g < own);
        const unsigned key = valid ? score_order(row[g]) : 0u;
        const int prior_ties = s_tie_count;
        const int prior_out = s_out_count;
        const bool is_gt = valid && (key > final_cutoff);
        const bool is_eq_cand = valid && (prior_ties < ties_needed) && (key == final_cutoff);

        if (__syncthreads_or(is_gt || is_eq_cand)) {
            unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq_cand);
            if (lane == 0) s_warp_eq[warp] = __popc(eq_mask);
            __syncthreads();

            int e0 = s_warp_eq[0];
            int e1 = s_warp_eq[1];
            int e2 = s_warp_eq[2];
            int e3 = s_warp_eq[3];
            int tile_eq = e0 + e1 + e2 + e3;
            int eq_warp_prefix = (warp == 0) ? 0
                : (warp == 1 ? e0 : (warp == 2 ? e0 + e1 : e0 + e1 + e2));

            bool take = is_gt;
            if (is_eq_cand) {
                int tie_idx = prior_ties + eq_warp_prefix + __popc(eq_mask & lower_lanes);
                take = (tie_idx < ties_needed);
            }

            unsigned take_mask = __ballot_sync(0xffffffffu, take);
            if (lane == 0) s_warp_take[warp] = __popc(take_mask);
            __syncthreads();

            int t0 = s_warp_take[0];
            int t1 = s_warp_take[1];
            int t2 = s_warp_take[2];
            int t3 = s_warp_take[3];
            int tile_take = t0 + t1 + t2 + t3;
            int take_warp_prefix = (warp == 0) ? 0
                : (warp == 1 ? t0 : (warp == 2 ? t0 + t1 : t0 + t1 + t2));

            if (take) {
                int out_idx = prior_out + take_warp_prefix + __popc(take_mask & lower_lanes);
                out[out_idx] = g;
            }
            if (d == 0) {
                s_out_count = prior_out + tile_take;
                s_tie_count = prior_ties + tile_eq;
            }
            __syncthreads();
        }
    }

    if (d == 0) {
        out[top] = own;
    }
}

}  // namespace

// 5. hy4_index_scores_paged_fast
// Same ABI as hy4_index_scores_paged.
// Grid: (ceil(G/16), Q, 1) (also works identically with legacy (ceil(G/4), Q, 1) or any gridDim.x >= 1),
// Block: 128 threads (4 warps).
// Caches all 16 query heads [16, 128] BF16 (4 KB) + pre-scaled head weights in __shared__ once per CTA
// and loads each 128-dim BF16 group key in a single coalesced uint2 warp transaction (4 BF16s/lane).
extern "C" __global__ __launch_bounds__(threads) void hy4_index_scores_paged_fast(
    const bf16* __restrict__ query,
    const bf16* __restrict__ head_weights,
    const bf16* __restrict__ pooled,
    const int* __restrict__ pages,
    const bf16* __restrict__ newly_pooled,
    float* __restrict__ scores,
    int past,
    int n_groups,
    int page_stride_groups,
    int query_offset) {
    if (n_groups <= 0) return;

    const int groups_per_cta = (n_groups + int(gridDim.x) - 1) / int(gridDim.x);
    const int g_start = int(blockIdx.x) * groups_per_cta;
    const int g_end = min(n_groups, g_start + groups_per_cta);
    if (g_start >= g_end) return;

    run_index_scores_paged(
        query, head_weights, pooled, pages, newly_pooled, scores,
        past, n_groups, page_stride_groups, query_offset, g_start, g_end);
}

// 5b. hy4_index_scores_paged_meta_fast
// Zero-recapture CUDA-Graph variant of hy4_index_scores_paged_fast: reads past = past_ptr[0]
// on GPU, derives n_groups = (past + rows) / pool, and uses a fixed 16-group tile per CTA so
// bucketed gridDim.x >= ceil(n_groups / 16) preserves exact 1-to-1 group coverage with instant
// early-exit for unused CTAs.
// Grid: (ceil(max_groups_bucket / 16), Q, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads) void hy4_index_scores_paged_meta_fast(
    const bf16* __restrict__ query,
    const bf16* __restrict__ head_weights,
    const bf16* __restrict__ pooled,
    const int* __restrict__ pages,
    const bf16* __restrict__ newly_pooled,
    float* __restrict__ scores,
    const int32_t* __restrict__ past_ptr,
    int rows,
    int page_stride_groups,
    int query_offset) {
    const int past = past_ptr[0];
    const int n_groups = (past + rows) / pool;
    if (n_groups <= 0) return;

    const int g_start = int(blockIdx.x) * 16;
    const int g_end = min(n_groups, g_start + 16);
    if (g_start >= g_end) return;

    run_index_scores_paged(
        query, head_weights, pooled, pages, newly_pooled, scores,
        past, n_groups, page_stride_groups, query_offset, g_start, g_end);
}

// 6. hy4_index_select_fast
// Same ABI as hy4_index_select.
// Grid: (Q, 1, 1), Block: 128 threads (4 warps).
// Preserves exact 4-pass radix histogram cutoff, then replaces the serial single-thread compaction
// loop with a parallel 128-thread compaction that deterministically selects the lowest-g ties and
// produces bit-identical output (including ascending group order and out[top] = own).
extern "C" __global__ __launch_bounds__(threads) void hy4_index_select_fast(
    const float* __restrict__ scores,
    int* __restrict__ selected,
    int past,
    int n_groups,
    int budget) {
    run_index_select(scores, selected, past, n_groups, budget);
}

// 6b. hy4_index_select_meta_fast
// Zero-recapture CUDA-Graph variant of hy4_index_select_fast: reads past = past_ptr[0] on GPU
// and derives n_groups = (past + rows) / pool. For short context (past + q < budget * pool),
// top == own || top == 0 hits the instant fast path without dereferencing scores.
// Grid: (Q, 1, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads) void hy4_index_select_meta_fast(
    const float* __restrict__ scores,
    int* __restrict__ selected,
    const int32_t* __restrict__ past_ptr,
    int rows,
    int budget) {
    const int past = past_ptr[0];
    const int n_groups = (past + rows) / pool;
    run_index_select(scores, selected, past, n_groups, budget);
}

namespace {

__device__ __forceinline__ void run_index_pool(
    const bf16* __restrict__ keys,
    const float* __restrict__ w_value,
    const float* __restrict__ w_gate,
    const float* __restrict__ ape,
    const float* __restrict__ norm,
    const float* __restrict__ group_cos,
    const float* __restrict__ group_sin,
    bf16* __restrict__ pooled,
    float eps) {
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // sh_buf holds keys[4][128] FP32 (2 KiB), then reuses storage for values[4][128].
    __shared__ alignas(16) float sh_buf[pool][index_dim];
    __shared__ alignas(16) float sh_a[pool][index_dim];
    __shared__ bf16 normalized[index_dim];

    // Step 1: Cooperative coalesced load of keys[g*4 + 0..3, 0..127] (128 uint2 = 1024 B total).
    {
        const bf16* key_row = keys + (size_t(g) * pool + warp) * index_dim;
        uint2 raw = *reinterpret_cast<const uint2*>(key_row + lane * 4);
        float2 p01 = unpack_bf16x2(raw.x);
        float2 p23 = unpack_bf16x2(raw.y);
        *reinterpret_cast<float4*>(&sh_buf[warp][lane * 4]) =
            make_float4(p01.x, p01.y, p23.x, p23.y);
    }
    __syncthreads();

    // Load this lane's 4 key slices (i = lane*4..lane*4+3 across t=0..3) into registers once.
    const float4 k0 = *reinterpret_cast<const float4*>(&sh_buf[0][lane * 4]);
    const float4 k1 = *reinterpret_cast<const float4*>(&sh_buf[1][lane * 4]);
    const float4 k2 = *reinterpret_cast<const float4*>(&sh_buf[2][lane * 4]);
    const float4 k3 = *reinterpret_cast<const float4*>(&sh_buf[3][lane * 4]);
    __syncthreads();

    // Step 2: Each warp computes 32 output dims d = warp*32 + j with 100% coalesced float4 loads.
    const int d_base = warp * 32;
    const int i_off = lane * 4;
    for (int j = 0; j < 32; ++j) {
        const int d = d_base + j;
        const size_t w_off = size_t(d) * index_dim + i_off;
        const float4 wv = *reinterpret_cast<const float4*>(w_value + w_off);
        const float4 wg = *reinterpret_cast<const float4*>(w_gate + w_off);

        float v0 = fmaf(k0.w, wv.w, fmaf(k0.z, wv.z, fmaf(k0.y, wv.y, k0.x * wv.x)));
        float v1 = fmaf(k1.w, wv.w, fmaf(k1.z, wv.z, fmaf(k1.y, wv.y, k1.x * wv.x)));
        float v2 = fmaf(k2.w, wv.w, fmaf(k2.z, wv.z, fmaf(k2.y, wv.y, k2.x * wv.x)));
        float v3 = fmaf(k3.w, wv.w, fmaf(k3.z, wv.z, fmaf(k3.y, wv.y, k3.x * wv.x)));

        float a0 = fmaf(k0.w, wg.w, fmaf(k0.z, wg.z, fmaf(k0.y, wg.y, k0.x * wg.x)));
        float a1 = fmaf(k1.w, wg.w, fmaf(k1.z, wg.z, fmaf(k1.y, wg.y, k1.x * wg.x)));
        float a2 = fmaf(k2.w, wg.w, fmaf(k2.z, wg.z, fmaf(k2.y, wg.y, k2.x * wg.x)));
        float a3 = fmaf(k3.w, wg.w, fmaf(k3.z, wg.z, fmaf(k3.y, wg.y, k3.x * wg.x)));

        v0 = warp_sum(v0);
        v1 = warp_sum(v1);
        v2 = warp_sum(v2);
        v3 = warp_sum(v3);
        a0 = warp_sum(a0);
        a1 = warp_sum(a1);
        a2 = warp_sum(a2);
        a3 = warp_sum(a3);

        if (lane == 0) {
            sh_buf[0][d] = v0;
            sh_buf[1][d] = v1;
            sh_buf[2][d] = v2;
            sh_buf[3][d] = v3;
            sh_a[0][d] = a0;
            sh_a[1][d] = a1;
            sh_a[2][d] = a2;
            sh_a[3][d] = a3;
        }
    }
    __syncthreads();

    // Step 3: Exact softmax over t=0..3 with ape, weighted sum, RMSNorm, and RoPE on d >= 64.
    const int d = tid;
    float v0 = sh_buf[0][d];
    float v1 = sh_buf[1][d];
    float v2 = sh_buf[2][d];
    float v3 = sh_buf[3][d];

    float g0 = sh_a[0][d] + ape[0 * index_dim + d];
    float g1 = sh_a[1][d] + ape[1 * index_dim + d];
    float g2 = sh_a[2][d] + ape[2 * index_dim + d];
    float g3 = sh_a[3][d] + ape[3 * index_dim + d];

    float peak = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
    g0 = expf(g0 - peak);
    g1 = expf(g1 - peak);
    g2 = expf(g2 - peak);
    g3 = expf(g3 - peak);
    float den = g0 + g1 + g2 + g3;

    float sum = 0.0f;
    sum += __fmul_rn(v0, g0 / den);
    sum += __fmul_rn(v1, g1 / den);
    sum += __fmul_rn(v2, g2 / den);
    sum += __fmul_rn(v3, g3 / den);

    float inv = rsqrtf(block_sum_128(sum * sum) / index_dim + eps);
    normalized[d] = rounded((sum * inv) * norm[d]);
    __syncthreads();

    bf16 out = normalized[d];
    if (d >= index_dim - rope) {
        size_t phase = size_t(g) * (rope / 2) + (d - (index_dim - rope)) / 2;
        out = rotated(normalized + (d & ~1), d & 1, group_cos[phase], group_sin[phase]);
    }
    pooled[size_t(g) * index_dim + d] = out;
}

}  // namespace

// 7. hy4_index_pool_fast
// Exact fast replacement for hy4_index_pool (kernels/hy4_indexer_cuda/indexpool.cu:15-49).
// Grid: (new_complete_groups, 1, 1), Block: 128 threads (4 warps).
// Cooperatively loads all 4 BF16 keys [4, 128] once into __shared__ float sh_buf[4][128] (2 KiB),
// caches each lane's 4 float4 key slices in registers, then streams w_value[d, 0..127] and
// w_gate[d, 0..127] with 100% coalesced float4 warp loads (32 lanes x 16B = 512B/row, 32 rows/warp).
// Reduces 4 value + 4 gate dot products via warp_sum into __shared__, then each thread d=0..127
// computes exact softmax with ape, weighted sum, RMSNorm, and RoPE on d >= 64.
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_index_pool_fast(
    const bf16* __restrict__ keys,
    const float* __restrict__ w_value,
    const float* __restrict__ w_gate,
    const float* __restrict__ ape,
    const float* __restrict__ norm,
    const float* __restrict__ group_cos,
    const float* __restrict__ group_sin,
    bf16* __restrict__ pooled,
    float eps) {
    run_index_pool(keys, w_value, w_gate, ape, norm, group_cos, group_sin, pooled, eps);
}

// 7b. hy4_index_pool_indirect_fast
// Zero-recapture CUDA-Graph variant of hy4_index_pool_fast: dereferences keys = (const bf16*)keys_ptr_slot[0]
// on GPU so DSA index pooling stays inside ONE captured graph even as pool_input advances across cache positions.
// Grid: (new_complete_groups, 1, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_index_pool_indirect_fast(
    const uint64_t* __restrict__ keys_ptr_slot,
    const float* __restrict__ w_value,
    const float* __restrict__ w_gate,
    const float* __restrict__ ape,
    const float* __restrict__ norm,
    const float* __restrict__ group_cos,
    const float* __restrict__ group_sin,
    bf16* __restrict__ pooled,
    float eps) {
    const bf16* keys = reinterpret_cast<const bf16*>(static_cast<uintptr_t>(keys_ptr_slot[0]));
    run_index_pool(keys, w_value, w_gate, ape, norm, group_cos, group_sin, pooled, eps);
}
