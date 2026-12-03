#include "fast_mla.cuh"

using namespace hy4_fast;

// 1. hy4_mla_absorb_q_fast
// Computes q_absorbed[q, h, l] = sum_{d=0..191} fp32(query[q, h, d]) * fp32(kv_b[h * 448 + d, l]).
// Grid: (Q, H, 16), Block: 128 threads (4 warps).
// Each CTA owns 32 contiguous latent dims l0..l0+31.
// Eliminates shared-memory Q staging & pre-loop barrier: each k_lane reads its 6 query elements
// directly via L1-cached __ldg while maintaining a 3-stage sliding window of coalesced .cs uint4
// weight loads (3x MLP per warp across 6 slices d = k_lane + iter * 32).
extern "C" __global__ __launch_bounds__(threads, 12) void hy4_mla_absorb_q_fast(
    const bf16* __restrict__ query,
    const bf16* __restrict__ kv_b,
    float* __restrict__ absorbed) {
    const int q = blockIdx.x;
    const int h = blockIdx.y;
    const int l0 = blockIdx.z * 32;
    const int tid = threadIdx.x;
    const size_t qh_row = size_t(q) * gridDim.y + h;

    __shared__ float red[warps][32];

    const int col_vec = tid & 3;     // 0..3 -> 8 latent dims each (32 total)
    const int k_lane = tid >> 2;     // 0..31 -> 32 parallel d slices across 192
    const bf16* q_ptr = query + qh_row * q_width + k_lane;
    const bf16* w_ptr = kv_b + (size_t(h) * expanded + k_lane) * rank + l0 + col_vec * 8;
    constexpr size_t w_stride = size_t(32) * rank;

    // Issue 3 streaming weight loads upfront + all 6 L1-cached query loads (zero pre-loop barrier).
    uint4 w0 = ld_global_cs_u4(w_ptr + size_t(0) * w_stride);
    uint4 w1 = ld_global_cs_u4(w_ptr + size_t(1) * w_stride);
    uint4 w2 = ld_global_cs_u4(w_ptr + size_t(2) * w_stride);

    const float q0 = fp(__ldg(q_ptr + 0 * 32));
    const float q1 = fp(__ldg(q_ptr + 1 * 32));
    const float q2 = fp(__ldg(q_ptr + 2 * 32));
    const float q3 = fp(__ldg(q_ptr + 3 * 32));
    const float q4 = fp(__ldg(q_ptr + 4 * 32));
    const float q5 = fp(__ldg(q_ptr + 5 * 32));

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    auto accum_slice = [&](float qv, const uint4& w) {
        const float2 p0 = unpack_bf16x2(w.x);
        const float2 p1 = unpack_bf16x2(w.y);
        const float2 p2 = unpack_bf16x2(w.z);
        const float2 p3 = unpack_bf16x2(w.w);
        acc0 = fmaf(qv, p0.x, acc0);
        acc1 = fmaf(qv, p0.y, acc1);
        acc2 = fmaf(qv, p1.x, acc2);
        acc3 = fmaf(qv, p1.y, acc3);
        acc4 = fmaf(qv, p2.x, acc4);
        acc5 = fmaf(qv, p2.y, acc5);
        acc6 = fmaf(qv, p3.x, acc6);
        acc7 = fmaf(qv, p3.y, acc7);
    };

    // 3-stage sliding pipeline across all 6 slices (keeps 3 LDG.E.128.CS in flight per warp).
    accum_slice(q0, w0);
    w0 = ld_global_cs_u4(w_ptr + size_t(3) * w_stride);
    accum_slice(q1, w1);
    w1 = ld_global_cs_u4(w_ptr + size_t(4) * w_stride);
    accum_slice(q2, w2);
    w2 = ld_global_cs_u4(w_ptr + size_t(5) * w_stride);
    accum_slice(q3, w0);
    accum_slice(q4, w1);
    accum_slice(q5, w2);

    // Intra-warp reduction across the 8 k_lanes sharing each col_vec (stride 4 in lane).
#pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
        acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
        acc2 += __shfl_down_sync(0xffffffffu, acc2, off);
        acc3 += __shfl_down_sync(0xffffffffu, acc3, off);
        acc4 += __shfl_down_sync(0xffffffffu, acc4, off);
        acc5 += __shfl_down_sync(0xffffffffu, acc5, off);
        acc6 += __shfl_down_sync(0xffffffffu, acc6, off);
        acc7 += __shfl_down_sync(0xffffffffu, acc7, off);
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    if ((lane >> 2) == 0) {
        int c = col_vec * 8;
        red[warp][c + 0] = acc0;
        red[warp][c + 1] = acc1;
        red[warp][c + 2] = acc2;
        red[warp][c + 3] = acc3;
        red[warp][c + 4] = acc4;
        red[warp][c + 5] = acc5;
        red[warp][c + 6] = acc6;
        red[warp][c + 7] = acc7;
    }
    __syncthreads();

    if (tid < 32) {
        absorbed[qh_row * rank + l0 + tid] =
            red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
    }
}

namespace {

__device__ __forceinline__ void run_mla_absorbed_paged_split(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    int past,
    int window,
    int budget,
    int page_stride_rows) {
    const int q = blockIdx.x;
    const int h = blockIdx.y;
    const int s = blockIdx.z;
    const int H = gridDim.y;
    const int splits = gridDim.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t qh_row = size_t(q) * H + h;

    const float4 ql = *reinterpret_cast<const float4*>(absorbed + qh_row * rank + tid * 4);
    float2 qr = make_float2(0.0f, 0.0f);
    if (tid < rope / 2) {
        unsigned int qr_raw =
            *reinterpret_cast<const unsigned int*>(query + qh_row * q_width + nope + tid * 2);
        qr = unpack_bf16x2(qr_raw);
    }

    const int position = past + q;
    const int own_group = position / pool;
    const bool use_groups = (window == 0) && (groups != nullptr) && (budget > 0) && (own_group >= budget);

    int first = 0;
    int start = 0;
    int end = 0;
    const int* g_row = nullptr;
    if (use_groups) {
        g_row = groups + size_t(q) * budget;
        const int total = budget * pool;
        const int groups_per_split = (budget + splits - 1) / splits;
        start = s * groups_per_split * pool;
        end = min(total, (s + 1) * groups_per_split * pool);
    } else {
        first = (window > 0) ? max(0, position + 1 - window) : 0;
        const int total = position - first + 1;
        const int per_split = (total + splits - 1) / splits;
        start = s * per_split;
        end = min(total, start + per_split);
    }

    // Ping-pong shared buffer cuts intra-loop __syncthreads() from 3 down to 1 per KV token.
    __shared__ float smem_sum[2][warps];
    int buf = 0;

    float peak = -CUDART_INF_F;
    float den = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int i = start; i < end; ++i) {
        int slot;
        if (use_groups) {
            int g = g_row[i >> 2];
            if (g < 0 || g > own_group) continue;
            slot = (g << 2) + (i & 3);
            if (slot > position) continue;
        } else {
            slot = first + i;
        }

        const bf16* kv = paged_kv_row(old, pages, chunk, past, window, page_stride_rows, slot);

        // 256B coalesced warp load across the 512-dim latent vector.
        uint2 k_raw = *reinterpret_cast<const uint2*>(kv + tid * 4);
        float2 k01 = unpack_bf16x2(k_raw.x);
        float2 k23 = unpack_bf16x2(k_raw.y);

        float dot = 0.0f;
        if (tid < rope / 2) {
            unsigned int kr_raw =
                *reinterpret_cast<const unsigned int*>(kv + rank + tid * 2);
            float2 kr = unpack_bf16x2(kr_raw);
            dot = fmaf(qr.x, kr.x, dot);
            dot = fmaf(qr.y, kr.y, dot);
        }
        dot = fmaf(ql.x, k01.x, dot);
        dot = fmaf(ql.y, k01.y, dot);
        dot = fmaf(ql.z, k23.x, dot);
        dot = fmaf(ql.w, k23.y, dot);

        dot = warp_sum(dot);
        if (lane == 0) smem_sum[buf][warp] = dot;
        __syncthreads();
        float total_dot = smem_sum[buf][0] + smem_sum[buf][1] + smem_sum[buf][2] + smem_sum[buf][3];
        buf ^= 1;

        float score = total_dot * 0.0625f;  // 1 / sqrt(192 + 64)
        float next_peak = fmaxf(peak, score);
        float old_scale = (den == 0.0f) ? 0.0f : expf(peak - next_peak);
        float weight = expf(score - next_peak);

        acc0 = fmaf(weight, k01.x, old_scale * acc0);
        acc1 = fmaf(weight, k01.y, old_scale * acc1);
        acc2 = fmaf(weight, k23.x, old_scale * acc2);
        acc3 = fmaf(weight, k23.y, old_scale * acc3);
        den = fmaf(den, old_scale, weight);
        peak = next_peak;
    }

    const size_t split_idx = qh_row * splits + s;
    *reinterpret_cast<float4*>(partial_out + split_idx * rank + tid * 4) =
        make_float4(acc0, acc1, acc2, acc3);
    if (tid == 0) {
        partial_max[split_idx] = peak;
        partial_den[split_idx] = den;
    }
}

}  // namespace

// 2. hy4_mla_absorbed_paged_split
// Direct paged DSA + circular SWA ring Split-KV absorbed attention (zero gather copy).
// Grid: (Q, H, splits), Block: 128 threads (4 warps).
// Each thread holds 4 contiguous elements of q_absorbed[512] in registers (float4) and loads
// 4 BF16s (uint2 = 8B -> 256B coalesced warp load) per KV row; warp 0 holds q_rope[64] as 2 floats/lane.
extern "C" __global__ __launch_bounds__(threads) void hy4_mla_absorbed_paged_split(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    int past,
    int window,
    int budget,
    int page_stride_rows) {
    run_mla_absorbed_paged_split(
        query, absorbed, old, pages, chunk, groups,
        partial_out, partial_max, partial_den,
        past, window, budget, page_stride_rows);
}

// 2b. hy4_mla_absorbed_paged_split_meta_fast
// Zero-recapture CUDA-Graph variant of hy4_mla_absorbed_paged_split reading past = past_ptr[0]
// on GPU so long-context decode (247K/988K) runs in ONE captured graph across all decode steps.
// Grid: (Q, H, splits), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_mla_absorbed_paged_split_meta_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    const int32_t* __restrict__ past_ptr,
    int window,
    int budget,
    int page_stride_rows) {
    const int past = past_ptr[0];
    run_mla_absorbed_paged_split(
        query, absorbed, old, pages, chunk, groups,
        partial_out, partial_max, partial_den,
        past, window, budget, page_stride_rows);
}

// 2c. hy4_mla_absorbed_paged_split_warp_meta_fast
// Zero-barrier 1-warp-per-split variant of hy4_mla_absorbed_paged_split_meta_fast.
// Grid: (Q, H, splits), Block: 32 threads (1 warp), ZERO __syncthreads(), ZERO shared memory.
// Each lane owns 16 latent dims (lane*8..+7 and 256+lane*8..+7) + 2 RoPE dims, pipelines 2 KV tokens
// per iteration via coalesced LDG.E.128 (512B/warp), reduces dots via 5-step SHFL.BFLY, computes
// online softmax in base-2 log space via fast_exp2f (MUFU.EX2), and converts partial_max back to
// natural-log once at store time so hy4_mla_absorbed_split_merge works unchanged.
extern "C" __global__ __launch_bounds__(32, 32) void hy4_mla_absorbed_paged_split_warp_meta_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    const int32_t* __restrict__ past_ptr,
    int window,
    int budget,
    int page_stride_rows) {
    const int q = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const int s = int(blockIdx.z);
    const int H = int(gridDim.y);
    const int splits = int(gridDim.z);
    const int lane = int(threadIdx.x);
    const size_t qh_row = size_t(q) * H + h;

    const int lo_off = lane * 8;
    const int hi_off = 256 + lane * 8;
    const int r_off = rank + lane * 2;

    const float* q_abs_ptr = absorbed + qh_row * rank + lo_off;
    const float4 q0 = *reinterpret_cast<const float4*>(q_abs_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_abs_ptr + 4);
    const float4 q2 = *reinterpret_cast<const float4*>(q_abs_ptr + 256);
    const float4 q3 = *reinterpret_cast<const float4*>(q_abs_ptr + 260);

    const unsigned int qr_raw =
        *reinterpret_cast<const unsigned int*>(query + qh_row * q_width + nope + lane * 2);

    float peak = -CUDART_INF_F;
    float den = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    auto dot_16 = [&](const uint4& k_lo, const uint4& k_hi, unsigned int kr_raw) -> float {
        float2 qr = unpack_bf16x2(qr_raw);
        float2 kr = unpack_bf16x2(kr_raw);
        float dot = fmaf(qr.x, kr.x, qr.y * kr.y);
        {
            float2 p = unpack_bf16x2(k_lo.x);
            dot = fmaf(q0.y, p.y, fmaf(q0.x, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_lo.y);
            dot = fmaf(q0.w, p.y, fmaf(q0.z, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_lo.z);
            dot = fmaf(q1.y, p.y, fmaf(q1.x, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_lo.w);
            dot = fmaf(q1.w, p.y, fmaf(q1.z, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_hi.x);
            dot = fmaf(q2.y, p.y, fmaf(q2.x, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_hi.y);
            dot = fmaf(q2.w, p.y, fmaf(q2.z, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_hi.z);
            dot = fmaf(q3.y, p.y, fmaf(q3.x, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_hi.w);
            dot = fmaf(q3.w, p.y, fmaf(q3.z, p.x, dot));
        }
        return dot;
    };

    auto accum_16 = [&](float w, const uint4& k_lo, const uint4& k_hi) {
        {
            float2 p = unpack_bf16x2_prmt(k_lo.x);
            a0 = fmaf(w, p.x, a0);
            a1 = fmaf(w, p.y, a1);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_lo.y);
            a2 = fmaf(w, p.x, a2);
            a3 = fmaf(w, p.y, a3);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_lo.z);
            a4 = fmaf(w, p.x, a4);
            a5 = fmaf(w, p.y, a5);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_lo.w);
            a6 = fmaf(w, p.x, a6);
            a7 = fmaf(w, p.y, a7);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_hi.x);
            a8 = fmaf(w, p.x, a8);
            a9 = fmaf(w, p.y, a9);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_hi.y);
            a10 = fmaf(w, p.x, a10);
            a11 = fmaf(w, p.y, a11);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_hi.z);
            a12 = fmaf(w, p.x, a12);
            a13 = fmaf(w, p.y, a13);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_hi.w);
            a14 = fmaf(w, p.x, a14);
            a15 = fmaf(w, p.y, a15);
        }
    };

    auto rescale_acc = [&](float old_scale) {
        a0 *= old_scale;
        a1 *= old_scale;
        a2 *= old_scale;
        a3 *= old_scale;
        a4 *= old_scale;
        a5 *= old_scale;
        a6 *= old_scale;
        a7 *= old_scale;
        a8 *= old_scale;
        a9 *= old_scale;
        a10 *= old_scale;
        a11 *= old_scale;
        a12 *= old_scale;
        a13 *= old_scale;
        a14 *= old_scale;
        a15 *= old_scale;
    };

    auto step_one = [&](const bf16* kv) {
        const uint4 k_lo = *reinterpret_cast<const uint4*>(kv + lo_off);
        const uint4 k_hi = *reinterpret_cast<const uint4*>(kv + hi_off);
        const unsigned int kr_raw = *reinterpret_cast<const unsigned int*>(kv + r_off);

        const float score = warp_sum_all(dot_16(k_lo, k_hi, kr_raw)) * attn_scale_log2;
        if (score > peak) {
            if (den != 0.0f) {
                const float old_scale = fast_exp2f(peak - score);
                rescale_acc(old_scale);
                den = fmaf(den, old_scale, 1.0f);
            } else {
                den = 1.0f;
            }
            accum_16(1.0f, k_lo, k_hi);
            peak = score;
        } else {
            const float weight = fast_exp2f(score - peak);
            accum_16(weight, k_lo, k_hi);
            den += weight;
        }
    };

    auto step_two = [&](const bf16* kv0, const bf16* kv1) {
        const uint4 k0_lo = *reinterpret_cast<const uint4*>(kv0 + lo_off);
        const uint4 k0_hi = *reinterpret_cast<const uint4*>(kv0 + hi_off);
        const unsigned int r0 = *reinterpret_cast<const unsigned int*>(kv0 + r_off);
        const uint4 k1_lo = *reinterpret_cast<const uint4*>(kv1 + lo_off);
        const uint4 k1_hi = *reinterpret_cast<const uint4*>(kv1 + hi_off);
        const unsigned int r1 = *reinterpret_cast<const unsigned int*>(kv1 + r_off);

        const float sc0 = warp_sum_all(dot_16(k0_lo, k0_hi, r0)) * attn_scale_log2;
        const float sc1 = warp_sum_all(dot_16(k1_lo, k1_hi, r1)) * attn_scale_log2;

        const float pair_max = fmaxf(sc0, sc1);
        if (pair_max > peak) {
            if (den != 0.0f) {
                const float old_scale = fast_exp2f(peak - pair_max);
                rescale_acc(old_scale);
                den *= old_scale;
            }
            peak = pair_max;
        }
        const float w0 = fast_exp2f(sc0 - peak);
        const float w1 = fast_exp2f(sc1 - peak);
        accum_16(w0, k0_lo, k0_hi);
        accum_16(w1, k1_lo, k1_hi);
        den += w0 + w1;
    };

    const int past = past_ptr[0];
    const int position = past + q;
    const int own_group = position / pool;
    const bool use_groups =
        (window == 0) && (groups != nullptr) && (budget > 0) && (own_group >= budget);

    if (!use_groups) {
        const int first = (window > 0) ? max(0, position + 1 - window) : 0;
        const int total = position - first + 1;
        const int per_split = (total + splits - 1) / splits;
        const int start = s * per_split;
        const int end = min(total, start + per_split);
        if (start < end) {
            const int slot_lo = first + start;
            const int slot_hi = first + end;
            const int old_end = min(slot_hi, past);
            const int n_old = max(0, old_end - slot_lo);
            const int chunk_start = max(slot_lo, past);
            const int n_chunk = max(0, slot_hi - chunk_start);

            const int ring = (window > 0) ? (slot_lo % window) : 0;
            const int run1 = (window > 0) ? min(n_old, window - ring) : 0;
            const int run2 = (window > 0) ? (n_old - run1) : 0;

            const int first_page = (window == 0 && n_old > 0) ? (slot_lo >> 6) : 0;
            const int last_page = (window == 0 && n_old > 0) ? ((old_end - 1) >> 6) : -1;
            const int n_pages = (window == 0 && n_old > 0) ? (last_page - first_page + 1) : 0;
            const int num_segs = (window > 0) ? 3 : (n_pages + 1);

#pragma unroll 1
            for (int seg = 0; seg < num_segs; ++seg) {
                const bf16* p;
                int seg_cnt;
                if (window > 0) {
                    if (seg == 0) {
                        p = old + size_t(ring) * packed;
                        seg_cnt = run1;
                    } else if (seg == 1) {
                        p = old;
                        seg_cnt = run2;
                    } else {
                        p = chunk + size_t(chunk_start - past) * packed;
                        seg_cnt = n_chunk;
                    }
                } else if (seg < n_pages) {
                    const int pg_idx = first_page + seg;
                    const int pg_start = max(slot_lo, pg_idx << 6);
                    const int pg_end = min(old_end, (pg_idx + 1) << 6);
                    const int page = pages[pg_idx];
                    const int in_page = pg_start & (page_rows - 1);
                    p = old + (size_t(page) * page_stride_rows + in_page) * packed;
                    seg_cnt = pg_end - pg_start;
                } else {
                    p = chunk + size_t(chunk_start - past) * packed;
                    seg_cnt = n_chunk;
                }
                if (seg_cnt <= 0) continue;

                const int n2 = seg_cnt >> 1;
#pragma unroll 1
                for (int t = 0; t < n2; ++t, p += 2 * packed) {
                    step_two(p, p + packed);
                }
                if (seg_cnt & 1) {
                    step_one(p);
                }
            }
        }
    } else {
        const int* g_row = groups + size_t(q) * budget;
        const int groups_per_split = (budget + splits - 1) / splits;
        const int g_start = s * groups_per_split;
        const int g_end = min(budget, g_start + groups_per_split);
#pragma unroll 1
        for (int gi = g_start; gi < g_end; ++gi) {
            const int g = g_row[gi];
            if (g < 0 || g > own_group) continue;
            const int slot0 = g << 2;
            const bf16* kv0 = nullptr;
            if (slot0 + 3 < past) {
                const int page = pages[slot0 >> 6];
                const int in_page = slot0 & (page_rows - 1);
                kv0 = old + (size_t(page) * page_stride_rows + in_page) * packed;
            } else if (slot0 >= past && slot0 + 3 <= position) {
                kv0 = chunk + size_t(slot0 - past) * packed;
            } else {
                const int slot_end = min(slot0 + 3, position);
                for (int slot = slot0; slot <= slot_end; ++slot) {
                    step_one(paged_kv_row(old, pages, chunk, past, 0, page_stride_rows, slot));
                }
                continue;
            }
#pragma unroll 1
            for (int pair = 0; pair < 2; ++pair, kv0 += 2 * packed) {
                step_two(kv0, kv0 + packed);
            }
        }
    }

    const size_t split_idx = qh_row * splits + s;
    float* out_ptr = partial_out + split_idx * rank + lo_off;
    *reinterpret_cast<float4*>(out_ptr) = make_float4(a0, a1, a2, a3);
    *reinterpret_cast<float4*>(out_ptr + 4) = make_float4(a4, a5, a6, a7);
    *reinterpret_cast<float4*>(out_ptr + 256) = make_float4(a8, a9, a10, a11);
    *reinterpret_cast<float4*>(out_ptr + 260) = make_float4(a12, a13, a14, a15);
    if (lane == 0) {
        partial_max[split_idx] = (den > 0.0f) ? (peak * ln2) : -CUDART_INF_F;
        partial_den[split_idx] = den;
    }
}

// 3. hy4_mla_absorbed_split_merge
// Merges 0..splits-1 partial (max, den, acc) with learnable_sink_param[h], writing FP32 context.
// Grid: (Q, H, 1), Block: 128 threads (4 warps).
// Handles empty splits (partial_den == 0 / -INF peak) and arbitrary splits >= 1 without NaN.
extern "C" __global__ __launch_bounds__(threads) void hy4_mla_absorbed_split_merge(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_max,
    const float* __restrict__ partial_den,
    const float* __restrict__ sinks,
    float* __restrict__ context,
    int splits) {
    const int q = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t qh_row = size_t(q) * gridDim.y + h;
    const size_t meta_base = qh_row * splits;

    __shared__ float s_peak;
    __shared__ float s_scale[64];

    // Step 1: global peak across sinks[h] and all non-empty splits.
    if (tid < 32) {
        float local_max = (tid == 0) ? sinks[h] : -CUDART_INF_F;
        for (int s = tid; s < splits; s += 32) {
            float dn = partial_den[meta_base + s];
            if (dn > 0.0f) {
                local_max = fmaxf(local_max, partial_max[meta_base + s]);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
        }
        if (tid == 0) s_peak = local_max;
    }
    __syncthreads();
    const float global_peak = s_peak;

    // Step 2: accumulate scaled partial_out and total denominator in chunks of up to 64 splits.
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float den_acc = (tid == 0) ? expf(sinks[h] - global_peak) : 0.0f;

    for (int s0 = 0; s0 < splits; s0 += 64) {
        int chunk_n = min(64, splits - s0);
        if (tid < chunk_n) {
            float dn = partial_den[meta_base + s0 + tid];
            float sc = (dn > 0.0f) ? expf(partial_max[meta_base + s0 + tid] - global_peak) : 0.0f;
            s_scale[tid] = sc;
            den_acc = fmaf(dn, sc, den_acc);
        }
        __syncthreads();

        for (int k = 0; k < chunk_n; ++k) {
            float sc = s_scale[k];
            if (sc != 0.0f) {
                float4 p = *reinterpret_cast<const float4*>(
                    partial_out + (meta_base + s0 + k) * rank + tid * 4);
                acc0 = fmaf(sc, p.x, acc0);
                acc1 = fmaf(sc, p.y, acc1);
                acc2 = fmaf(sc, p.z, acc2);
                acc3 = fmaf(sc, p.w, acc3);
            }
        }
        if (s0 + 64 < splits) __syncthreads();
    }

    const float total_den = block_sum_128(den_acc);
    *reinterpret_cast<float4*>(context + qh_row * rank + tid * 4) =
        make_float4(acc0 / total_den, acc1 / total_den, acc2 / total_den, acc3 / total_den);
}

// 4. hy4_mla_project_v_gated_fast
// Computes output[q, h, v] = gate_value(sum_{l=0..511} context[q, h, l] * fp32(W_UV[h, v, l]), gate).
// Grid: (Q, H, 16) (also supports any gridDim.z >= 1), Block: 128 threads (4 warps).
// ZERO shared memory, ZERO __syncthreads(): each warp independently loads its lane's 16 context
// elements directly via L1-cached __ldg while issuing 2-row software-pipelined contiguous .cs
// uint4 weight bursts (4 LDG.E.128.CS in flight per warp across contiguous W_UV rows).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_mla_project_v_gated_fast(
    const float* __restrict__ context,
    const bf16* __restrict__ kv_b,
    const bf16* __restrict__ gate,
    bf16* __restrict__ output) {
    const int q = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t qh_row = size_t(q) * gridDim.y + h;

    const int dims_per_cta = (value + int(gridDim.z) - 1) / int(gridDim.z);
    const int v_start = int(blockIdx.z) * dims_per_cta;
    const int v_end = min(value, v_start + dims_per_cta);
    const int rows_per_warp = (v_end - v_start + warps - 1) / warps;
    const int v_w_start = v_start + warp * rows_per_warp;
    const int v_w_end = min(v_end, v_w_start + rows_per_warp);
    if (v_w_start >= v_w_end) return;

    const size_t out_base = qh_row * value;
    const bf16* w_row = kv_b + (size_t(h) * expanded + nope + v_w_start) * rank + lane * 8;

    // Kick off first 2 contiguous rows' .cs streaming weight loads immediately alongside L1 context loads.
    uint4 w_lo_cur = ld_global_cs_u4(w_row);
    uint4 w_hi_cur = ld_global_cs_u4(w_row + 256);
    uint4 w_lo_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint4 w_hi_nxt = make_uint4(0u, 0u, 0u, 0u);
    if (v_w_start + 1 < v_w_end) {
        w_lo_nxt = ld_global_cs_u4(w_row + rank);
        w_hi_nxt = ld_global_cs_u4(w_row + rank + 256);
    }

    // Load this lane's 16 context elements directly via L1/L2 __ldg (zero smem, zero BAR.SYNC).
    const float* ctx_ptr = context + qh_row * rank + lane * 8;
    const float4 c0 = __ldg(reinterpret_cast<const float4*>(ctx_ptr));
    const float4 c1 = __ldg(reinterpret_cast<const float4*>(ctx_ptr + 4));
    const float4 c2 = __ldg(reinterpret_cast<const float4*>(ctx_ptr + 256));
    const float4 c3 = __ldg(reinterpret_cast<const float4*>(ctx_ptr + 260));

    auto dot_row = [&](const uint4& w_lo, const uint4& w_hi) -> float {
        const float2 a0 = unpack_bf16x2(w_lo.x);
        const float2 a1 = unpack_bf16x2(w_lo.y);
        const float2 a2 = unpack_bf16x2(w_lo.z);
        const float2 a3 = unpack_bf16x2(w_lo.w);

        float dot = 0.0f;
        dot = fmaf(c0.x, a0.x, dot);
        dot = fmaf(c0.y, a0.y, dot);
        dot = fmaf(c0.z, a1.x, dot);
        dot = fmaf(c0.w, a1.y, dot);
        dot = fmaf(c1.x, a2.x, dot);
        dot = fmaf(c1.y, a2.y, dot);
        dot = fmaf(c1.z, a3.x, dot);
        dot = fmaf(c1.w, a3.y, dot);

        const float2 b0 = unpack_bf16x2(w_hi.x);
        const float2 b1 = unpack_bf16x2(w_hi.y);
        const float2 b2 = unpack_bf16x2(w_hi.z);
        const float2 b3 = unpack_bf16x2(w_hi.w);

        dot = fmaf(c2.x, b0.x, dot);
        dot = fmaf(c2.y, b0.y, dot);
        dot = fmaf(c2.z, b1.x, dot);
        dot = fmaf(c2.w, b1.y, dot);
        dot = fmaf(c3.x, b2.x, dot);
        dot = fmaf(c3.y, b2.y, dot);
        dot = fmaf(c3.z, b3.x, dot);
        dot = fmaf(c3.w, b3.y, dot);
        return dot;
    };

    // 2-row lookahead software-pipelined streaming loop: issue row v+2 loads immediately after
    // consuming row v so HBM latency overlaps warp_sum + expf gate + STG as well as row v+1.
    for (int v = v_w_start; v < v_w_end; ++v) {
        const float dot = dot_row(w_lo_cur, w_hi_cur);
        if (v + 2 < v_w_end) {
            const bf16* w_pref = w_row + size_t(v + 2 - v_w_start) * rank;
            w_lo_cur = ld_global_cs_u4(w_pref);
            w_hi_cur = ld_global_cs_u4(w_pref + 256);
        }
        const float sum = warp_sum(dot);
        if (lane == 0) {
            output[out_base + v] = gate_value(sum, gate, out_base + v);
        }
        if (v + 1 < v_w_end) {
            uint4 t_lo = w_lo_cur;
            w_lo_cur = w_lo_nxt;
            w_lo_nxt = t_lo;
            uint4 t_hi = w_hi_cur;
            w_hi_cur = w_hi_nxt;
            w_hi_nxt = t_hi;
        }
    }
}

namespace {

struct ShortBatchMeta {
    uintptr_t old_ptr;
    uintptr_t page_ptr;
    uintptr_t chunk_ptr;
    uintptr_t group_ptr;
    int past;
    int global_q;
};

__device__ __forceinline__ void run_mla_absorbed_short(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    const float* __restrict__ sinks,
    float* __restrict__ context,
    int global_q,
    int local_q,
    int h,
    int H,
    int past,
    int window,
    int budget,
    int page_stride_rows) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t qh_row = size_t(global_q) * H + h;

    const float4 ql = *reinterpret_cast<const float4*>(absorbed + qh_row * rank + tid * 4);
    float2 qr = make_float2(0.0f, 0.0f);
    if (tid < rope / 2) {
        unsigned int qr_raw =
            *reinterpret_cast<const unsigned int*>(query + qh_row * q_width + nope + tid * 2);
        qr = unpack_bf16x2(qr_raw);
    }

    __shared__ float4 smem_sum4[2][warps];
    int buf = 0;

    // Initialize online softmax in log2 space with sinks[h]: den = exp2(0) = 1.0f.
    float peak = sinks[h] * log2e;
    float den = 1.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    auto step_one = [&](const bf16* kv) {
        uint2 k_raw = *reinterpret_cast<const uint2*>(kv + tid * 4);
        float2 k01 = unpack_bf16x2(k_raw.x);
        float2 k23 = unpack_bf16x2(k_raw.y);

        float dot = 0.0f;
        if (tid < rope / 2) {
            unsigned int kr_raw =
                *reinterpret_cast<const unsigned int*>(kv + rank + tid * 2);
            float2 kr = unpack_bf16x2(kr_raw);
            dot = fmaf(qr.x, kr.x, dot);
            dot = fmaf(qr.y, kr.y, dot);
        }
        dot = fmaf(ql.x, k01.x, dot);
        dot = fmaf(ql.y, k01.y, dot);
        dot = fmaf(ql.z, k23.x, dot);
        dot = fmaf(ql.w, k23.y, dot);

        dot = warp_sum(dot);
        if (lane == 0) smem_sum4[buf][warp].x = dot;
        __syncthreads();
        float total_dot = (smem_sum4[buf][0].x + smem_sum4[buf][1].x) +
                          (smem_sum4[buf][2].x + smem_sum4[buf][3].x);
        buf ^= 1;

        float score = total_dot * attn_scale_log2;
        if (score > peak) {
            float old_scale = fast_exp2f(peak - score);
            float2 a = unpack_bf16x2_prmt(k_raw.x);
            float2 b = unpack_bf16x2_prmt(k_raw.y);
            acc0 = fmaf(old_scale, acc0, a.x);
            acc1 = fmaf(old_scale, acc1, a.y);
            acc2 = fmaf(old_scale, acc2, b.x);
            acc3 = fmaf(old_scale, acc3, b.y);
            den = fmaf(den, old_scale, 1.0f);
            peak = score;
        } else {
            float weight = fast_exp2f(score - peak);
            float2 a = unpack_bf16x2_prmt(k_raw.x);
            float2 b = unpack_bf16x2_prmt(k_raw.y);
            acc0 = fmaf(weight, a.x, acc0);
            acc1 = fmaf(weight, a.y, acc1);
            acc2 = fmaf(weight, b.x, acc2);
            acc3 = fmaf(weight, b.y, acc3);
            den += weight;
        }
    };

    const int position = past + local_q;
    const int own_group = position / pool;
    const bool use_groups = (window == 0) && (groups != nullptr) && (budget > 0) && (own_group >= budget);

    if (!use_groups) {
        // Hoist mode dispatch out of the inner 4-token loop: SWA ring splits into <=3 contiguous
        // segments; dense causal splits into 64-row page segments + chunk (1 page lookup / 64 rows).
        const int first = (window > 0) ? max(0, position + 1 - window) : 0;
        const int old_end = min(position + 1, past);
        const int n_old = max(0, old_end - first);
        const int ring = (window > 0) ? (first % window) : 0;
        const int run1 = (window > 0) ? min(n_old, window - ring) : 0;
        const int run2 = (window > 0) ? (n_old - run1) : 0;
        const int chunk_start = max(first, past);
        const int n_chunk = max(0, position - chunk_start + 1);
        const int n_pages = (window > 0) ? 0 : ((past + page_rows - 1) >> 6);
        const int num_segs = (window > 0) ? 3 : (n_pages + 1);

#pragma unroll 1
        for (int seg = 0; seg < num_segs; ++seg) {
            const bf16* p;
            int seg_cnt;
            if (window > 0) {
                if (seg == 0) {
                    p = old + size_t(ring) * packed;
                    seg_cnt = run1;
                } else if (seg == 1) {
                    p = old;
                    seg_cnt = run2;
                } else {
                    p = chunk + size_t(chunk_start - past) * packed;
                    seg_cnt = n_chunk;
                }
            } else if (seg < n_pages) {
                const int s0 = seg << 6;
                const int page = pages[seg];
                p = old + size_t(page) * page_stride_rows * packed;
                seg_cnt = min(page_rows, past - s0);
            } else {
                p = chunk;
                seg_cnt = local_q + 1;
            }
            if (seg_cnt <= 0) continue;

            const int n4 = seg_cnt >> 2;
            if (n4 > 0) {
                // Prologue: issue loads for tile 0.
                uint2 k0 = *reinterpret_cast<const uint2*>(p + tid * 4);
                uint2 k1 = *reinterpret_cast<const uint2*>(p + packed + tid * 4);
                uint2 k2 = *reinterpret_cast<const uint2*>(p + 2 * packed + tid * 4);
                uint2 k3 = *reinterpret_cast<const uint2*>(p + 3 * packed + tid * 4);
                unsigned int r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
                if (tid < rope / 2) {
                    r0 = *reinterpret_cast<const unsigned int*>(p + rank + tid * 2);
                    r1 = *reinterpret_cast<const unsigned int*>(p + packed + rank + tid * 2);
                    r2 = *reinterpret_cast<const unsigned int*>(p + 2 * packed + rank + tid * 2);
                    r3 = *reinterpret_cast<const unsigned int*>(p + 3 * packed + rank + tid * 2);
                }

#pragma unroll 1
                for (int t = 0; t < n4; ++t) {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    if (tid < rope / 2) {
                        float2 kr0 = unpack_bf16x2(r0);
                        float2 kr1 = unpack_bf16x2(r1);
                        float2 kr2 = unpack_bf16x2(r2);
                        float2 kr3 = unpack_bf16x2(r3);
                        d0 = fmaf(qr.x, kr0.x, fmaf(qr.y, kr0.y, d0));
                        d1 = fmaf(qr.x, kr1.x, fmaf(qr.y, kr1.y, d1));
                        d2 = fmaf(qr.x, kr2.x, fmaf(qr.y, kr2.y, d2));
                        d3 = fmaf(qr.x, kr3.x, fmaf(qr.y, kr3.y, d3));
                    }
                    {
                        float2 a = unpack_bf16x2(k0.x), b = unpack_bf16x2(k0.y);
                        d0 = fmaf(ql.w, b.y, fmaf(ql.z, b.x, fmaf(ql.y, a.y, fmaf(ql.x, a.x, d0))));
                    }
                    {
                        float2 a = unpack_bf16x2(k1.x), b = unpack_bf16x2(k1.y);
                        d1 = fmaf(ql.w, b.y, fmaf(ql.z, b.x, fmaf(ql.y, a.y, fmaf(ql.x, a.x, d1))));
                    }
                    {
                        float2 a = unpack_bf16x2(k2.x), b = unpack_bf16x2(k2.y);
                        d2 = fmaf(ql.w, b.y, fmaf(ql.z, b.x, fmaf(ql.y, a.y, fmaf(ql.x, a.x, d2))));
                    }
                    {
                        float2 a = unpack_bf16x2(k3.x), b = unpack_bf16x2(k3.y);
                        d3 = fmaf(ql.w, b.y, fmaf(ql.z, b.x, fmaf(ql.y, a.y, fmaf(ql.x, a.x, d3))));
                    }

                    d0 = warp_sum(d0);
                    d1 = warp_sum(d1);
                    d2 = warp_sum(d2);
                    d3 = warp_sum(d3);
                    if (lane == 0) {
                        smem_sum4[buf][warp] = make_float4(d0, d1, d2, d3);
                    }

                    // Software-pipeline next tile loads across __syncthreads() + MUFU.EX2 + FMA.
                    p += 4 * packed;
                    uint2 nk0, nk1, nk2, nk3;
                    if (t + 1 < n4) {
                        nk0 = *reinterpret_cast<const uint2*>(p + tid * 4);
                        nk1 = *reinterpret_cast<const uint2*>(p + packed + tid * 4);
                        nk2 = *reinterpret_cast<const uint2*>(p + 2 * packed + tid * 4);
                        nk3 = *reinterpret_cast<const uint2*>(p + 3 * packed + tid * 4);
                        if (tid < rope / 2) {
                            r0 = *reinterpret_cast<const unsigned int*>(p + rank + tid * 2);
                            r1 = *reinterpret_cast<const unsigned int*>(p + packed + rank + tid * 2);
                            r2 = *reinterpret_cast<const unsigned int*>(p + 2 * packed + rank + tid * 2);
                            r3 = *reinterpret_cast<const unsigned int*>(p + 3 * packed + rank + tid * 2);
                        }
                    }

                    __syncthreads();
                    float4 s0 = smem_sum4[buf][0];
                    float4 s1 = smem_sum4[buf][1];
                    float4 s2 = smem_sum4[buf][2];
                    float4 s3 = smem_sum4[buf][3];
                    buf ^= 1;

                    float sc0 = ((s0.x + s1.x) + (s2.x + s3.x)) * attn_scale_log2;
                    float sc1 = ((s0.y + s1.y) + (s2.y + s3.y)) * attn_scale_log2;
                    float sc2 = ((s0.z + s1.z) + (s2.z + s3.z)) * attn_scale_log2;
                    float sc3 = ((s0.w + s1.w) + (s2.w + s3.w)) * attn_scale_log2;

                    float tile_max = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
                    if (tile_max > peak) {
                        float old_scale = fast_exp2f(peak - tile_max);
                        acc0 *= old_scale;
                        acc1 *= old_scale;
                        acc2 *= old_scale;
                        acc3 *= old_scale;
                        den *= old_scale;
                        peak = tile_max;
                    }
                    float w0 = fast_exp2f(sc0 - peak);
                    float w1 = fast_exp2f(sc1 - peak);
                    float w2 = fast_exp2f(sc2 - peak);
                    float w3 = fast_exp2f(sc3 - peak);

                    {
                        float2 a = unpack_bf16x2_prmt(k0.x), b = unpack_bf16x2_prmt(k0.y);
                        acc0 = fmaf(w0, a.x, acc0);
                        acc1 = fmaf(w0, a.y, acc1);
                        acc2 = fmaf(w0, b.x, acc2);
                        acc3 = fmaf(w0, b.y, acc3);
                    }
                    {
                        float2 a = unpack_bf16x2_prmt(k1.x), b = unpack_bf16x2_prmt(k1.y);
                        acc0 = fmaf(w1, a.x, acc0);
                        acc1 = fmaf(w1, a.y, acc1);
                        acc2 = fmaf(w1, b.x, acc2);
                        acc3 = fmaf(w1, b.y, acc3);
                    }
                    {
                        float2 a = unpack_bf16x2_prmt(k2.x), b = unpack_bf16x2_prmt(k2.y);
                        acc0 = fmaf(w2, a.x, acc0);
                        acc1 = fmaf(w2, a.y, acc1);
                        acc2 = fmaf(w2, b.x, acc2);
                        acc3 = fmaf(w2, b.y, acc3);
                    }
                    {
                        float2 a = unpack_bf16x2_prmt(k3.x), b = unpack_bf16x2_prmt(k3.y);
                        acc0 = fmaf(w3, a.x, acc0);
                        acc1 = fmaf(w3, a.y, acc1);
                        acc2 = fmaf(w3, b.x, acc2);
                        acc3 = fmaf(w3, b.y, acc3);
                    }
                    den += (w0 + w1) + (w2 + w3);

                    if (t + 1 < n4) {
                        k0 = nk0;
                        k1 = nk1;
                        k2 = nk2;
                        k3 = nk3;
                    }
                }
            }
            for (int rem = seg_cnt & 3; rem > 0; --rem, p += packed) {
                step_one(p);
            }
        }
    } else {
        // Sparse DSA group path: each complete 4-token group lies contiguously in one page or chunk.
        const int* g_row = groups + size_t(local_q) * budget;
#pragma unroll 1
        for (int gi = 0; gi < budget; ++gi) {
            const int g = g_row[gi];
            if (g < 0 || g > own_group) continue;
            const int slot0 = g << 2;
            const bf16* kv0 = nullptr;
            if (slot0 + 3 < past) {
                const int page = pages[slot0 >> 6];
                const int in_page = slot0 & (page_rows - 1);
                kv0 = old + (size_t(page) * page_stride_rows + in_page) * packed;
            } else if (slot0 >= past && slot0 + 3 <= position) {
                kv0 = chunk + size_t(slot0 - past) * packed;
            } else {
                const int slot_end = min(slot0 + 3, position);
                for (int slot = slot0; slot <= slot_end; ++slot) {
                    step_one(paged_kv_row(old, pages, chunk, past, 0, page_stride_rows, slot));
                }
                continue;
            }

            uint2 k0 = *reinterpret_cast<const uint2*>(kv0 + tid * 4);
            uint2 k1 = *reinterpret_cast<const uint2*>(kv0 + packed + tid * 4);
            uint2 k2 = *reinterpret_cast<const uint2*>(kv0 + 2 * packed + tid * 4);
            uint2 k3 = *reinterpret_cast<const uint2*>(kv0 + 3 * packed + tid * 4);

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (tid < rope / 2) {
                unsigned int r0 = *reinterpret_cast<const unsigned int*>(kv0 + rank + tid * 2);
                unsigned int r1 = *reinterpret_cast<const unsigned int*>(kv0 + packed + rank + tid * 2);
                unsigned int r2 = *reinterpret_cast<const unsigned int*>(kv0 + 2 * packed + rank + tid * 2);
                unsigned int r3 = *reinterpret_cast<const unsigned int*>(kv0 + 3 * packed + rank + tid * 2);
                float2 kr0 = unpack_bf16x2(r0);
                float2 kr1 = unpack_bf16x2(r1);
                float2 kr2 = unpack_bf16x2(r2);
                float2 kr3 = unpack_bf16x2(r3);
                d0 = fmaf(qr.x, kr0.x, fmaf(qr.y, kr0.y, d0));
                d1 = fmaf(qr.x, kr1.x, fmaf(qr.y, kr1.y, d1));
                d2 = fmaf(qr.x, kr2.x, fmaf(qr.y, kr2.y, d2));
                d3 = fmaf(qr.x, kr3.x, fmaf(qr.y, kr3.y, d3));
            }
            {
                float2 a = unpack_bf16x2(k0.x), b = unpack_bf16x2(k0.y);
                d0 = fmaf(ql.w, b.y, fmaf(ql.z, b.x, fmaf(ql.y, a.y, fmaf(ql.x, a.x, d0))));
            }
            {
                float2 a = unpack_bf16x2(k1.x), b = unpack_bf16x2(k1.y);
                d1 = fmaf(ql.w, b.y, fmaf(ql.z, b.x, fmaf(ql.y, a.y, fmaf(ql.x, a.x, d1))));
            }
            {
                float2 a = unpack_bf16x2(k2.x), b = unpack_bf16x2(k2.y);
                d2 = fmaf(ql.w, b.y, fmaf(ql.z, b.x, fmaf(ql.y, a.y, fmaf(ql.x, a.x, d2))));
            }
            {
                float2 a = unpack_bf16x2(k3.x), b = unpack_bf16x2(k3.y);
                d3 = fmaf(ql.w, b.y, fmaf(ql.z, b.x, fmaf(ql.y, a.y, fmaf(ql.x, a.x, d3))));
            }

            d0 = warp_sum(d0);
            d1 = warp_sum(d1);
            d2 = warp_sum(d2);
            d3 = warp_sum(d3);
            if (lane == 0) {
                smem_sum4[buf][warp] = make_float4(d0, d1, d2, d3);
            }
            __syncthreads();
            float4 s0 = smem_sum4[buf][0];
            float4 s1 = smem_sum4[buf][1];
            float4 s2 = smem_sum4[buf][2];
            float4 s3 = smem_sum4[buf][3];
            buf ^= 1;

            float sc0 = ((s0.x + s1.x) + (s2.x + s3.x)) * attn_scale_log2;
            float sc1 = ((s0.y + s1.y) + (s2.y + s3.y)) * attn_scale_log2;
            float sc2 = ((s0.z + s1.z) + (s2.z + s3.z)) * attn_scale_log2;
            float sc3 = ((s0.w + s1.w) + (s2.w + s3.w)) * attn_scale_log2;

            float tile_max = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
            if (tile_max > peak) {
                float old_scale = fast_exp2f(peak - tile_max);
                acc0 *= old_scale;
                acc1 *= old_scale;
                acc2 *= old_scale;
                acc3 *= old_scale;
                den *= old_scale;
                peak = tile_max;
            }
            float w0 = fast_exp2f(sc0 - peak);
            float w1 = fast_exp2f(sc1 - peak);
            float w2 = fast_exp2f(sc2 - peak);
            float w3 = fast_exp2f(sc3 - peak);

            {
                float2 a = unpack_bf16x2_prmt(k0.x), b = unpack_bf16x2_prmt(k0.y);
                acc0 = fmaf(w0, a.x, acc0);
                acc1 = fmaf(w0, a.y, acc1);
                acc2 = fmaf(w0, b.x, acc2);
                acc3 = fmaf(w0, b.y, acc3);
            }
            {
                float2 a = unpack_bf16x2_prmt(k1.x), b = unpack_bf16x2_prmt(k1.y);
                acc0 = fmaf(w1, a.x, acc0);
                acc1 = fmaf(w1, a.y, acc1);
                acc2 = fmaf(w1, b.x, acc2);
                acc3 = fmaf(w1, b.y, acc3);
            }
            {
                float2 a = unpack_bf16x2_prmt(k2.x), b = unpack_bf16x2_prmt(k2.y);
                acc0 = fmaf(w2, a.x, acc0);
                acc1 = fmaf(w2, a.y, acc1);
                acc2 = fmaf(w2, b.x, acc2);
                acc3 = fmaf(w2, b.y, acc3);
            }
            {
                float2 a = unpack_bf16x2_prmt(k3.x), b = unpack_bf16x2_prmt(k3.y);
                acc0 = fmaf(w3, a.x, acc0);
                acc1 = fmaf(w3, a.y, acc1);
                acc2 = fmaf(w3, b.x, acc2);
                acc3 = fmaf(w3, b.y, acc3);
            }
            den += (w0 + w1) + (w2 + w3);
        }
    }

    const float inv_den = 1.0f / den;
    *reinterpret_cast<float4*>(context + qh_row * rank + tid * 4) =
        make_float4(acc0 * inv_den, acc1 * inv_den, acc2 * inv_den, acc3 * inv_den);
}

}  // namespace

// 5. hy4_mla_absorbed_short_fast
// Single-pass non-split absorbed paged MLA kernel for short contexts (e.g. visible <= 256, M <= 8).
// Eliminates partial_out/partial_max/partial_den HBM round-trip and the second split_merge launch.
// Grid: (Q, H, 1), Block: 128 threads (4 warps).
// 4-token pipelined KV tiles issue 4 coalesced uint2 (8B/lane -> 1024B/CTA) + rope loads in parallel,
// reduce all 4 dot products in a single __syncthreads() via ping-pong float4 smem, and maintain
// online FP32 softmax initialized with sinks[h] before writing FP32 context[Q, H, 512] directly.
extern "C" __global__ __launch_bounds__(threads, 10) void hy4_mla_absorbed_short_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    const float* __restrict__ sinks,
    float* __restrict__ context,
    int past,
    int window,
    int budget,
    int page_stride_rows) {
    const int q = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const int H = int(gridDim.y);
    run_mla_absorbed_short(
        query, absorbed, old, pages, chunk, groups, sinks, context,
        q, q, h, H, past, window, budget, page_stride_rows);
}

// 5b. hy4_mla_absorbed_short_meta_fast
// CUDA-Graph-capturable device-metadata variant of hy4_mla_absorbed_short_fast.
// Reads past = past_ptr[0] on GPU so ONE captured CUDA Graph serves all past = 0..262144.
// Grid: (Q, H, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 10) void hy4_mla_absorbed_short_meta_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    const float* __restrict__ sinks,
    float* __restrict__ context,
    const int32_t* __restrict__ past_ptr,
    int window,
    int budget,
    int page_stride_rows) {
    const int q = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const int H = int(gridDim.y);
    const int past = past_ptr[0];
    run_mla_absorbed_short(
        query, absorbed, old, pages, chunk, groups, sinks, context,
        q, q, h, H, past, window, budget, page_stride_rows);
}

// 5c. hy4_mla_absorbed_short_batch_fast
// Batched multi-slot absorbed paged MLA kernel: executes B distinct cache slots in ONE launch.
// Eliminates serial per-slot Attention::forward_batch launches (e.g. 8x -> 1x per layer in c16).
// Uses __shared__ ShortBatchMeta so uniform per-slot pointers/offsets stay out of per-thread
// registers (REG <= 64, 0 spills, 8 CTAs/SM).
// Grid: (max_rows_per_slot, H, B), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_mla_absorbed_short_batch_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const uint64_t* __restrict__ kv_ptrs,
    const uint64_t* __restrict__ page_ptrs,
    const uint64_t* __restrict__ chunk_ptrs,
    const uint64_t* __restrict__ group_ptrs,
    const float* __restrict__ sinks,
    float* __restrict__ context,
    const int32_t* __restrict__ past_arr,
    const int32_t* __restrict__ row_off_arr,
    const int32_t* __restrict__ row_cnt_arr,
    int window,
    int budget,
    int page_stride_rows,
    int batch_slots) {
    const int local_q = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const int H = int(gridDim.y);
    const int slot_idx = int(blockIdx.z);
    if (slot_idx >= batch_slots) return;
    if (local_q >= row_cnt_arr[slot_idx]) return;

    __shared__ volatile ShortBatchMeta s_meta;
    const int tid = int(threadIdx.x);
    if (tid == 0) {
        s_meta.old_ptr = static_cast<uintptr_t>(kv_ptrs[slot_idx]);
        s_meta.page_ptr = page_ptrs ? static_cast<uintptr_t>(page_ptrs[slot_idx]) : uintptr_t(0);
        s_meta.chunk_ptr = static_cast<uintptr_t>(chunk_ptrs[slot_idx]);
        s_meta.group_ptr = group_ptrs ? static_cast<uintptr_t>(group_ptrs[slot_idx]) : uintptr_t(0);
        s_meta.past = past_arr[slot_idx];
        s_meta.global_q = row_off_arr[slot_idx] + local_q;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t qh_row_init = size_t(s_meta.global_q) * H + h;

    const float4 ql = *reinterpret_cast<const float4*>(absorbed + qh_row_init * rank + tid * 4);
    float2 qr = make_float2(0.0f, 0.0f);
    if (tid < rope / 2) {
        unsigned int qr_raw =
            *reinterpret_cast<const unsigned int*>(query + qh_row_init * q_width + nope + tid * 2);
        qr = unpack_bf16x2(qr_raw);
    }

    __shared__ float4 smem_sum4[2][warps];
    int buf = 0;

    float peak = sinks[h] * log2e;
    float den = 1.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    auto step_one = [&](const bf16* kv) {
        uint2 k_raw = *reinterpret_cast<const uint2*>(kv + tid * 4);
        float2 k01 = unpack_bf16x2(k_raw.x);
        float2 k23 = unpack_bf16x2(k_raw.y);

        float dot = 0.0f;
        if (tid < rope / 2) {
            unsigned int kr_raw =
                *reinterpret_cast<const unsigned int*>(kv + rank + tid * 2);
            float2 kr = unpack_bf16x2(kr_raw);
            dot = fmaf(qr.x, kr.x, dot);
            dot = fmaf(qr.y, kr.y, dot);
        }
        dot = fmaf(ql.x, k01.x, dot);
        dot = fmaf(ql.y, k01.y, dot);
        dot = fmaf(ql.z, k23.x, dot);
        dot = fmaf(ql.w, k23.y, dot);

        dot = warp_sum(dot);
        if (lane == 0) smem_sum4[buf][warp].x = dot;
        __syncthreads();
        float total_dot = (smem_sum4[buf][0].x + smem_sum4[buf][1].x) +
                          (smem_sum4[buf][2].x + smem_sum4[buf][3].x);
        buf ^= 1;

        float score = total_dot * attn_scale_log2;
        if (score > peak) {
            float old_scale = fast_exp2f(peak - score);
            float2 a = unpack_bf16x2_prmt(k_raw.x);
            float2 b = unpack_bf16x2_prmt(k_raw.y);
            acc0 = fmaf(old_scale, acc0, a.x);
            acc1 = fmaf(old_scale, acc1, a.y);
            acc2 = fmaf(old_scale, acc2, b.x);
            acc3 = fmaf(old_scale, acc3, b.y);
            den = fmaf(den, old_scale, 1.0f);
            peak = score;
        } else {
            float weight = fast_exp2f(score - peak);
            float2 a = unpack_bf16x2_prmt(k_raw.x);
            float2 b = unpack_bf16x2_prmt(k_raw.y);
            acc0 = fmaf(weight, a.x, acc0);
            acc1 = fmaf(weight, a.y, acc1);
            acc2 = fmaf(weight, b.x, acc2);
            acc3 = fmaf(weight, b.y, acc3);
            den += weight;
        }
    };

    const int past0 = s_meta.past;
    const int position = past0 + local_q;
    const int own_group = position / pool;
    const bool use_groups =
        (window == 0) && (s_meta.group_ptr != 0) && (budget > 0) && (own_group >= budget);
    const int first = use_groups ? 0 : ((window > 0) ? max(0, position + 1 - window) : 0);
    const int total = use_groups ? (budget * pool) : (position - first + 1);
    int ring = (window > 0) ? (first % window) : 0;

    int i = 0;
#pragma unroll 1
    for (; i + 4 <= total; i += 4) {
        const bf16* old = reinterpret_cast<const bf16*>(s_meta.old_ptr);
        const int* pages = reinterpret_cast<const int*>(s_meta.page_ptr);
        const bf16* chunk = reinterpret_cast<const bf16*>(s_meta.chunk_ptr);
        const int past = s_meta.past;

        int slot0;
        if (use_groups) {
            const int* g_row = reinterpret_cast<const int*>(s_meta.group_ptr) + size_t(local_q) * budget;
            int g = g_row[i >> 2];
            if (g < 0 || g > own_group) continue;
            slot0 = g << 2;
            if (slot0 + 3 > position) {
                for (int slot = slot0; slot <= position; ++slot) {
                    step_one(paged_kv_row(old, pages, chunk, past, 0, page_stride_rows, slot));
                }
                continue;
            }
        } else {
            slot0 = first + i;
        }

        const bf16* kv0;
        const bf16* kv1;
        const bf16* kv2;
        const bf16* kv3;
        if (slot0 >= past) {
            kv0 = chunk + size_t(slot0 - past) * packed;
            kv1 = kv0 + packed;
            kv2 = kv0 + 2 * packed;
            kv3 = kv0 + 3 * packed;
        } else if (window == 0 && slot0 + 3 < past) {
            int page = pages[slot0 >> 6];
            int in_page = slot0 & (page_rows - 1);
            kv0 = old + (size_t(page) * page_stride_rows + in_page) * packed;
            kv1 = kv0 + packed;
            kv2 = kv0 + 2 * packed;
            kv3 = kv0 + 3 * packed;
        } else if (window > 0 && slot0 + 3 < past && ring + 3 < window) {
            kv0 = old + size_t(ring) * packed;
            kv1 = kv0 + packed;
            kv2 = kv0 + 2 * packed;
            kv3 = kv0 + 3 * packed;
            ring += 4;
            if (ring == window) ring = 0;
        } else if (window > 0) {
            auto next_swa = [&](int slot) -> const bf16* {
                if (slot >= past) return chunk + size_t(slot - past) * packed;
                const bf16* ptr = old + size_t(ring) * packed;
                ++ring;
                if (ring == window) ring = 0;
                return ptr;
            };
            kv0 = next_swa(slot0);
            kv1 = next_swa(slot0 + 1);
            kv2 = next_swa(slot0 + 2);
            kv3 = next_swa(slot0 + 3);
        } else {
            kv0 = paged_kv_row(old, pages, chunk, past, 0, page_stride_rows, slot0);
            kv1 = paged_kv_row(old, pages, chunk, past, 0, page_stride_rows, slot0 + 1);
            kv2 = paged_kv_row(old, pages, chunk, past, 0, page_stride_rows, slot0 + 2);
            kv3 = paged_kv_row(old, pages, chunk, past, 0, page_stride_rows, slot0 + 3);
        }

        uint2 k0 = *reinterpret_cast<const uint2*>(kv0 + tid * 4);
        uint2 k1 = *reinterpret_cast<const uint2*>(kv1 + tid * 4);
        uint2 k2 = *reinterpret_cast<const uint2*>(kv2 + tid * 4);
        uint2 k3 = *reinterpret_cast<const uint2*>(kv3 + tid * 4);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (tid < rope / 2) {
            unsigned int r0 = *reinterpret_cast<const unsigned int*>(kv0 + rank + tid * 2);
            unsigned int r1 = *reinterpret_cast<const unsigned int*>(kv1 + rank + tid * 2);
            unsigned int r2 = *reinterpret_cast<const unsigned int*>(kv2 + rank + tid * 2);
            unsigned int r3 = *reinterpret_cast<const unsigned int*>(kv3 + rank + tid * 2);
            float2 kr0 = unpack_bf16x2(r0);
            float2 kr1 = unpack_bf16x2(r1);
            float2 kr2 = unpack_bf16x2(r2);
            float2 kr3 = unpack_bf16x2(r3);
            d0 = fmaf(qr.x, kr0.x, fmaf(qr.y, kr0.y, d0));
            d1 = fmaf(qr.x, kr1.x, fmaf(qr.y, kr1.y, d1));
            d2 = fmaf(qr.x, kr2.x, fmaf(qr.y, kr2.y, d2));
            d3 = fmaf(qr.x, kr3.x, fmaf(qr.y, kr3.y, d3));
        }

        {
            float2 a = unpack_bf16x2(k0.x), b = unpack_bf16x2(k0.y);
            d0 = fmaf(ql.w, b.y, fmaf(ql.z, b.x, fmaf(ql.y, a.y, fmaf(ql.x, a.x, d0))));
        }
        {
            float2 a = unpack_bf16x2(k1.x), b = unpack_bf16x2(k1.y);
            d1 = fmaf(ql.w, b.y, fmaf(ql.z, b.x, fmaf(ql.y, a.y, fmaf(ql.x, a.x, d1))));
        }
        {
            float2 a = unpack_bf16x2(k2.x), b = unpack_bf16x2(k2.y);
            d2 = fmaf(ql.w, b.y, fmaf(ql.z, b.x, fmaf(ql.y, a.y, fmaf(ql.x, a.x, d2))));
        }
        {
            float2 a = unpack_bf16x2(k3.x), b = unpack_bf16x2(k3.y);
            d3 = fmaf(ql.w, b.y, fmaf(ql.z, b.x, fmaf(ql.y, a.y, fmaf(ql.x, a.x, d3))));
        }

        d0 = warp_sum(d0);
        d1 = warp_sum(d1);
        d2 = warp_sum(d2);
        d3 = warp_sum(d3);
        if (lane == 0) {
            smem_sum4[buf][warp] = make_float4(d0, d1, d2, d3);
        }
        __syncthreads();
        float4 s0 = smem_sum4[buf][0];
        float4 s1 = smem_sum4[buf][1];
        float4 s2 = smem_sum4[buf][2];
        float4 s3 = smem_sum4[buf][3];
        buf ^= 1;

        float sc0 = ((s0.x + s1.x) + (s2.x + s3.x)) * attn_scale_log2;
        float sc1 = ((s0.y + s1.y) + (s2.y + s3.y)) * attn_scale_log2;
        float sc2 = ((s0.z + s1.z) + (s2.z + s3.z)) * attn_scale_log2;
        float sc3 = ((s0.w + s1.w) + (s2.w + s3.w)) * attn_scale_log2;

        float tile_max = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
        if (tile_max > peak) {
            float old_scale = fast_exp2f(peak - tile_max);
            acc0 *= old_scale;
            acc1 *= old_scale;
            acc2 *= old_scale;
            acc3 *= old_scale;
            den *= old_scale;
            peak = tile_max;
        }
        float w0 = fast_exp2f(sc0 - peak);
        float w1 = fast_exp2f(sc1 - peak);
        float w2 = fast_exp2f(sc2 - peak);
        float w3 = fast_exp2f(sc3 - peak);

        {
            float2 a = unpack_bf16x2_prmt(k0.x), b = unpack_bf16x2_prmt(k0.y);
            acc0 = fmaf(w0, a.x, acc0);
            acc1 = fmaf(w0, a.y, acc1);
            acc2 = fmaf(w0, b.x, acc2);
            acc3 = fmaf(w0, b.y, acc3);
        }
        {
            float2 a = unpack_bf16x2_prmt(k1.x), b = unpack_bf16x2_prmt(k1.y);
            acc0 = fmaf(w1, a.x, acc0);
            acc1 = fmaf(w1, a.y, acc1);
            acc2 = fmaf(w1, b.x, acc2);
            acc3 = fmaf(w1, b.y, acc3);
        }
        {
            float2 a = unpack_bf16x2_prmt(k2.x), b = unpack_bf16x2_prmt(k2.y);
            acc0 = fmaf(w2, a.x, acc0);
            acc1 = fmaf(w2, a.y, acc1);
            acc2 = fmaf(w2, b.x, acc2);
            acc3 = fmaf(w2, b.y, acc3);
        }
        {
            float2 a = unpack_bf16x2_prmt(k3.x), b = unpack_bf16x2_prmt(k3.y);
            acc0 = fmaf(w3, a.x, acc0);
            acc1 = fmaf(w3, a.y, acc1);
            acc2 = fmaf(w3, b.x, acc2);
            acc3 = fmaf(w3, b.y, acc3);
        }
        den += (w0 + w1) + (w2 + w3);
    }

    for (; i < total; ++i) {
        const bf16* old = reinterpret_cast<const bf16*>(s_meta.old_ptr);
        const int* pages = reinterpret_cast<const int*>(s_meta.page_ptr);
        const bf16* chunk = reinterpret_cast<const bf16*>(s_meta.chunk_ptr);
        const int past = s_meta.past;
        int slot = first + i;
        const bf16* kv;
        if (slot >= past) {
            kv = chunk + size_t(slot - past) * packed;
        } else if (window > 0) {
            kv = old + size_t(ring) * packed;
            ++ring;
            if (ring == window) ring = 0;
        } else {
            kv = paged_kv_row(old, pages, chunk, past, 0, page_stride_rows, slot);
        }
        step_one(kv);
    }

    const size_t qh_row_out = size_t(s_meta.global_q) * H + h;
    const float inv_den = 1.0f / den;
    *reinterpret_cast<float4*>(context + qh_row_out * rank + tid * 4) =
        make_float4(acc0 * inv_den, acc1 * inv_den, acc2 * inv_den, acc3 * inv_den);
}

namespace {

__device__ __forceinline__ void run_mla_absorbed_short_warp(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    const float* __restrict__ sinks,
    float* __restrict__ context,
    int global_q,
    int local_q,
    int h,
    int H,
    int past,
    int window,
    int budget,
    int page_stride_rows) {
    const int lane = int(threadIdx.x);
    const size_t qh_row = size_t(global_q) * H + h;

    const int lo_off = lane * 8;
    const int hi_off = 256 + lane * 8;
    const int r_off = rank + lane * 2;

    const float* q_abs_ptr = absorbed + qh_row * rank + lo_off;
    const float4 q0 = *reinterpret_cast<const float4*>(q_abs_ptr);
    const float4 q1 = *reinterpret_cast<const float4*>(q_abs_ptr + 4);
    const float4 q2 = *reinterpret_cast<const float4*>(q_abs_ptr + 256);
    const float4 q3 = *reinterpret_cast<const float4*>(q_abs_ptr + 260);

    const unsigned int qr_raw =
        *reinterpret_cast<const unsigned int*>(query + qh_row * q_width + nope + lane * 2);

    // Initialize online softmax in base-2 log space with sinks[h]: den = exp2(0) = 1.0f.
    float peak = sinks[h] * log2e;
    float den = 1.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    auto dot_16 = [&](const uint4& k_lo, const uint4& k_hi, unsigned int kr_raw) -> float {
        float2 qr = unpack_bf16x2(qr_raw);
        float2 kr = unpack_bf16x2(kr_raw);
        float dot = fmaf(qr.x, kr.x, qr.y * kr.y);
        {
            float2 p = unpack_bf16x2(k_lo.x);
            dot = fmaf(q0.y, p.y, fmaf(q0.x, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_lo.y);
            dot = fmaf(q0.w, p.y, fmaf(q0.z, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_lo.z);
            dot = fmaf(q1.y, p.y, fmaf(q1.x, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_lo.w);
            dot = fmaf(q1.w, p.y, fmaf(q1.z, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_hi.x);
            dot = fmaf(q2.y, p.y, fmaf(q2.x, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_hi.y);
            dot = fmaf(q2.w, p.y, fmaf(q2.z, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_hi.z);
            dot = fmaf(q3.y, p.y, fmaf(q3.x, p.x, dot));
        }
        {
            float2 p = unpack_bf16x2(k_hi.w);
            dot = fmaf(q3.w, p.y, fmaf(q3.z, p.x, dot));
        }
        return dot;
    };

    auto accum_16 = [&](float w, const uint4& k_lo, const uint4& k_hi) {
        // Use prmt.b32 so ptxas keeps packed BF16x2 in 8 regs instead of hoisting 16 unpacked floats across SHFL+MUFU.EX2.
        {
            float2 p = unpack_bf16x2_prmt(k_lo.x);
            a0 = fmaf(w, p.x, a0);
            a1 = fmaf(w, p.y, a1);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_lo.y);
            a2 = fmaf(w, p.x, a2);
            a3 = fmaf(w, p.y, a3);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_lo.z);
            a4 = fmaf(w, p.x, a4);
            a5 = fmaf(w, p.y, a5);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_lo.w);
            a6 = fmaf(w, p.x, a6);
            a7 = fmaf(w, p.y, a7);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_hi.x);
            a8 = fmaf(w, p.x, a8);
            a9 = fmaf(w, p.y, a9);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_hi.y);
            a10 = fmaf(w, p.x, a10);
            a11 = fmaf(w, p.y, a11);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_hi.z);
            a12 = fmaf(w, p.x, a12);
            a13 = fmaf(w, p.y, a13);
        }
        {
            float2 p = unpack_bf16x2_prmt(k_hi.w);
            a14 = fmaf(w, p.x, a14);
            a15 = fmaf(w, p.y, a15);
        }
    };

    auto rescale_acc = [&](float old_scale) {
        a0 *= old_scale;
        a1 *= old_scale;
        a2 *= old_scale;
        a3 *= old_scale;
        a4 *= old_scale;
        a5 *= old_scale;
        a6 *= old_scale;
        a7 *= old_scale;
        a8 *= old_scale;
        a9 *= old_scale;
        a10 *= old_scale;
        a11 *= old_scale;
        a12 *= old_scale;
        a13 *= old_scale;
        a14 *= old_scale;
        a15 *= old_scale;
    };

    auto step_one = [&](const bf16* kv) {
        const uint4 k_lo = __ldg(reinterpret_cast<const uint4*>(kv + lo_off));
        const uint4 k_hi = __ldg(reinterpret_cast<const uint4*>(kv + hi_off));
        const unsigned int kr_raw = __ldg(reinterpret_cast<const unsigned int*>(kv + r_off));

        const float score = warp_sum_all(dot_16(k_lo, k_hi, kr_raw)) * attn_scale_log2;
        if (score > peak) {
            const float old_scale = fast_exp2f(peak - score);
            rescale_acc(old_scale);
            accum_16(1.0f, k_lo, k_hi);
            den = fmaf(den, old_scale, 1.0f);
            peak = score;
        } else {
            const float weight = fast_exp2f(score - peak);
            accum_16(weight, k_lo, k_hi);
            den += weight;
        }
    };

    auto step_two = [&](const bf16* kv0, const bf16* kv1) {
        const uint4 k0_lo = __ldg(reinterpret_cast<const uint4*>(kv0 + lo_off));
        const uint4 k0_hi = __ldg(reinterpret_cast<const uint4*>(kv0 + hi_off));
        const unsigned int r0 = __ldg(reinterpret_cast<const unsigned int*>(kv0 + r_off));
        const uint4 k1_lo = __ldg(reinterpret_cast<const uint4*>(kv1 + lo_off));
        const uint4 k1_hi = __ldg(reinterpret_cast<const uint4*>(kv1 + hi_off));
        const unsigned int r1 = __ldg(reinterpret_cast<const unsigned int*>(kv1 + r_off));

        const float sc0 = warp_sum_all(dot_16(k0_lo, k0_hi, r0)) * attn_scale_log2;
        const float sc1 = warp_sum_all(dot_16(k1_lo, k1_hi, r1)) * attn_scale_log2;

        const float pair_max = fmaxf(sc0, sc1);
        if (pair_max > peak) {
            const float old_scale = fast_exp2f(peak - pair_max);
            rescale_acc(old_scale);
            den *= old_scale;
            peak = pair_max;
        }
        const float w0 = fast_exp2f(sc0 - peak);
        const float w1 = fast_exp2f(sc1 - peak);
        accum_16(w0, k0_lo, k0_hi);
        accum_16(w1, k1_lo, k1_hi);
        den += w0 + w1;
    };

    const int position = past + local_q;
    const int own_group = position / pool;
    const bool use_groups =
        (window == 0) && (groups != nullptr) && (budget > 0) && (own_group >= budget);

    if (!use_groups) {
        // Hoist mode dispatch out of the inner 2-token loop: SWA ring splits into <=3 contiguous
        // segments; dense causal splits into 64-row page segments + chunk (1 page lookup / 64 rows).
        const int first = (window > 0) ? max(0, position + 1 - window) : 0;
        const int old_end = min(position + 1, past);
        const int n_old = max(0, old_end - first);
        const int ring = (window > 0) ? (first % window) : 0;
        const int run1 = (window > 0) ? min(n_old, window - ring) : 0;
        const int run2 = (window > 0) ? (n_old - run1) : 0;
        const int chunk_start = max(first, past);
        const int n_chunk = max(0, position - chunk_start + 1);
        const int n_pages = (window > 0) ? 0 : ((past + page_rows - 1) >> 6);
        const int num_segs = (window > 0) ? 3 : (n_pages + 1);

#pragma unroll 1
        for (int seg = 0; seg < num_segs; ++seg) {
            const bf16* p;
            int seg_cnt;
            if (window > 0) {
                if (seg == 0) {
                    p = old + size_t(ring) * packed;
                    seg_cnt = run1;
                } else if (seg == 1) {
                    p = old;
                    seg_cnt = run2;
                } else {
                    p = chunk + size_t(chunk_start - past) * packed;
                    seg_cnt = n_chunk;
                }
            } else if (seg < n_pages) {
                const int s0 = seg << 6;
                const int page = __ldg(pages + seg);
                p = old + size_t(page) * page_stride_rows * packed;
                seg_cnt = min(page_rows, past - s0);
            } else {
                p = chunk;
                seg_cnt = local_q + 1;
            }
            if (seg_cnt <= 0) continue;

            const int n2 = seg_cnt >> 1;
#pragma unroll 1
            for (int t = 0; t < n2; ++t, p += 2 * packed) {
                step_two(p, p + packed);
            }
            if (seg_cnt & 1) {
                step_one(p);
            }
        }
    } else {
        // Sparse DSA group path: each complete 4-token group lies contiguously in one page or chunk.
        const int* g_row = groups + size_t(local_q) * budget;
#pragma unroll 1
        for (int gi = 0; gi < budget; ++gi) {
            const int g = __ldg(g_row + gi);
            if (g < 0 || g > own_group) continue;
            const int slot0 = g << 2;
            const bf16* kv0 = nullptr;
            if (slot0 + 3 < past) {
                const int page = __ldg(pages + (slot0 >> 6));
                const int in_page = slot0 & (page_rows - 1);
                kv0 = old + (size_t(page) * page_stride_rows + in_page) * packed;
            } else if (slot0 >= past && slot0 + 3 <= position) {
                kv0 = chunk + size_t(slot0 - past) * packed;
            } else {
                const int slot_end = min(slot0 + 3, position);
                for (int slot = slot0; slot <= slot_end; ++slot) {
                    const bf16* kv_s;
                    if (slot >= past) {
                        kv_s = chunk + size_t(slot - past) * packed;
                    } else {
                        const int page = __ldg(pages + (slot >> 6));
                        const int in_page = slot & (page_rows - 1);
                        kv_s = old + (size_t(page) * page_stride_rows + in_page) * packed;
                    }
                    step_one(kv_s);
                }
                continue;
            }
#pragma unroll 1
            for (int pair = 0; pair < 2; ++pair, kv0 += 2 * packed) {
                step_two(kv0, kv0 + packed);
            }
        }
    }

    const float inv_den = 1.0f / den;
    float* ctx_ptr = context + qh_row * rank + lo_off;
    *reinterpret_cast<float4*>(ctx_ptr) =
        make_float4(a0 * inv_den, a1 * inv_den, a2 * inv_den, a3 * inv_den);
    *reinterpret_cast<float4*>(ctx_ptr + 4) =
        make_float4(a4 * inv_den, a5 * inv_den, a6 * inv_den, a7 * inv_den);
    *reinterpret_cast<float4*>(ctx_ptr + 256) =
        make_float4(a8 * inv_den, a9 * inv_den, a10 * inv_den, a11 * inv_den);
    *reinterpret_cast<float4*>(ctx_ptr + 260) =
        make_float4(a12 * inv_den, a13 * inv_den, a14 * inv_den, a15 * inv_den);
}

}  // namespace

// 6. hy4_mla_absorbed_short_warp
// 1-warp-per-head single-pass absorbed paged MLA kernel with ZERO __syncthreads() and ZERO shared memory.
// Grid: (Q, H, 1), Block: 32 threads (1 warp).
// Each lane owns 16 latent dims (lane*8..+7 and 256+lane*8..+7) plus 2 RoPE dims (lane*2..+1).
// Issues 2 fully coalesced uint4 (LDG.E.128, 512B/warp) + 1 uint32 (LDG.E.U32, 128B/warp) per KV row,
// hoists SWA/page segment addressing out of the 2-token pipelined loop, reduces dot products via 5-step
// __shfl_xor_sync (SHFL.BFLY), maintains base-2 online FP32 softmax via fast_exp2f (MUFU.EX2)
// initialized with sinks[h], and stores FP32 context via 4 STG.E.128.
extern "C" __global__ __launch_bounds__(32, 32) void hy4_mla_absorbed_short_warp(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    const float* __restrict__ sinks,
    float* __restrict__ context,
    int past,
    int window,
    int budget,
    int page_stride_rows) {
    const int q = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const int H = int(gridDim.y);
    run_mla_absorbed_short_warp(
        query, absorbed, old, pages, chunk, groups, sinks, context,
        q, q, h, H, past, window, budget, page_stride_rows);
}

// 6b. hy4_mla_absorbed_short_warp_meta_fast
// Zero-barrier 1-warp CUDA-Graph-capturable device-metadata variant of hy4_mla_absorbed_short_warp.
// Reads past = past_ptr[0] on GPU; exact same 12-arg ABI as hy4_mla_absorbed_short_meta_fast.
// Grid: (Q, H, 1), Block: 32 threads (1 warp).
extern "C" __global__ __launch_bounds__(32, 32) void hy4_mla_absorbed_short_warp_meta_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    const float* __restrict__ sinks,
    float* __restrict__ context,
    const int32_t* __restrict__ past_ptr,
    int window,
    int budget,
    int page_stride_rows) {
    const int q = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const int H = int(gridDim.y);
    const int past = past_ptr[0];
    run_mla_absorbed_short_warp(
        query, absorbed, old, pages, chunk, groups, sinks, context,
        q, q, h, H, past, window, budget, page_stride_rows);
}

// 6c. hy4_mla_absorbed_short_batch_warp_fast
// Zero-barrier 1-warp batched multi-slot absorbed paged MLA kernel.
// Exact same 15-arg ABI as hy4_mla_absorbed_short_batch_fast with ZERO __syncthreads() and ZERO smem.
// Grid: (max_rows_per_slot, H, B), Block: 32 threads (1 warp).
extern "C" __global__ __launch_bounds__(32, 32) void hy4_mla_absorbed_short_batch_warp_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const uint64_t* __restrict__ kv_ptrs,
    const uint64_t* __restrict__ page_ptrs,
    const uint64_t* __restrict__ chunk_ptrs,
    const uint64_t* __restrict__ group_ptrs,
    const float* __restrict__ sinks,
    float* __restrict__ context,
    const int32_t* __restrict__ past_arr,
    const int32_t* __restrict__ row_off_arr,
    const int32_t* __restrict__ row_cnt_arr,
    int window,
    int budget,
    int page_stride_rows,
    int batch_slots) {
    const int local_q = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const int H = int(gridDim.y);
    const int slot_idx = int(blockIdx.z);
    if (slot_idx >= batch_slots) return;
    if (local_q >= row_cnt_arr[slot_idx]) return;

    const bf16* old = reinterpret_cast<const bf16*>(static_cast<uintptr_t>(kv_ptrs[slot_idx]));
    const int* pages = page_ptrs
        ? reinterpret_cast<const int*>(static_cast<uintptr_t>(page_ptrs[slot_idx]))
        : nullptr;
    const bf16* chunk = reinterpret_cast<const bf16*>(static_cast<uintptr_t>(chunk_ptrs[slot_idx]));
    const int* groups = group_ptrs
        ? reinterpret_cast<const int*>(static_cast<uintptr_t>(group_ptrs[slot_idx]))
        : nullptr;
    const int past = past_arr[slot_idx];
    const int global_q = row_off_arr[slot_idx] + local_q;

    run_mla_absorbed_short_warp(
        query, absorbed, old, pages, chunk, groups, sinks, context,
        global_q, local_q, h, H, past, window, budget, page_stride_rows);
}

// 7. hy4_mla_absorb_q_tc_fast
// SM80 HMMA.16816 Tensor Core replacement for hy4_mla_absorb_q_fast when m >= 2.
// Computes absorbed[q, h, l] = sum_{d=0..191} fp32(query[q, h, d]) * fp32(kv_b[h * 448 + d, l]).
// Grid: (cdiv(m, 16), H, 8), Block: 128 threads (4 warps).
// Each CTA computes [16, 64] (M=16 query rows x N=64 latent cols, K=192) loading W_UK[192, 64] ONCE
// across all m_tile <= 16 query rows via 2-stage cp.async + bank-conflict-free swizzled smem +
// ldmatrix.x4 / ldmatrix.x4.trans + mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_mla_absorb_q_tc_fast(
    const bf16* __restrict__ query,
    const bf16* __restrict__ kv_b,
    float* __restrict__ absorbed,
    int m) {
    const int m_base = int(blockIdx.x) * 16;
    if (m_base >= m) return;
    const int l0 = int(blockIdx.z) * 64;
    if (l0 >= rank) return;

    const int h = int(blockIdx.y);
    const int H = int(gridDim.y);
    const int m_tile = min(16, m - m_base);

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int ld_mat = lane >> 3;
    const int ld_row = lane & 7;

    // 2-stage swizzled smem: s_q[2][16][32] (2 KiB) + s_w[2][32][64] (8 KiB) = 10 KiB total.
    __shared__ alignas(16) uint16_t s_q[2][16][32];
    __shared__ alignas(16) uint16_t s_w[2][32][64];

    const bf16* w_base = kv_b + size_t(h) * expanded * rank + l0;

    // Per-thread cp.async coordinates for Q[16, 32] and W_UK[32, 64].
    const int q_r = tid >> 2;             // 0..15 for tid < 64
    const int q_c = tid & 3;              // 0..3 (8 BF16s = 16B per chunk)
    const int q_swiz_c = q_c ^ ((q_r >> 1) & 3);
    const bool q_valid = (tid < 64) && (q_r < m_tile);
    const bf16* q_row_ptr = q_valid
        ? (query + (size_t(m_base + q_r) * H + h) * q_width + q_c * 8)
        : query;

    const int w_r0 = tid >> 3;            // 0..15
    const int w_r1 = w_r0 + 16;           // 16..31
    const int w_c = tid & 7;              // 0..7 (8 BF16s = 16B per chunk)
    const int w_swiz_c0 = w_c ^ (w_r0 & 7);
    const int w_swiz_c1 = w_c ^ (w_r1 & 7);

    auto issue_stage = [&](int stage, int k_tile) {
        if (tid < 64) {
            cp_async_cg_16_zfill(
                smem_u32(&s_q[stage][q_r][q_swiz_c * 8]),
                q_row_ptr + k_tile,
                q_valid);
        }
        cp_async_cg_16(
            smem_u32(&s_w[stage][w_r0][w_swiz_c0 * 8]),
            w_base + size_t(k_tile + w_r0) * rank + w_c * 8);
        cp_async_cg_16(
            smem_u32(&s_w[stage][w_r1][w_swiz_c1 * 8]),
            w_base + size_t(k_tile + w_r1) * rank + w_c * 8);
        cp_async_commit();
    };

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // ldmatrix invariants:
    // A: row = (ld_mat & 1) * 8 + ld_row, k_chunk = kk * 2 + (ld_mat >> 1)
    // B (row-major [K, N] -> ldmatrix.x4.trans):
    //    k_row = kk * 16 + (ld_mat & 1) * 8 + ld_row, n_chunk = warp * 2 + (ld_mat >> 1)
    const int a_row = (ld_mat & 1) * 8 + ld_row;
    const int a_row_swiz = (a_row >> 1) & 3;
    const int b_k_in_16 = (ld_mat & 1) * 8 + ld_row;
    const int b_n_chunk = warp * 2 + (ld_mat >> 1);
    const int b_swiz_c = b_n_chunk ^ (b_k_in_16 & 7);

    // Prologue: load K-tile 0 into stage 0.
    issue_stage(0, 0);

    constexpr int num_k_tiles = nope / 32;  // 192 / 32 = 6
#pragma unroll
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int stage = kt & 1;
        if (kt + 1 < num_k_tiles) {
            issue_stage(stage ^ 1, (kt + 1) * 32);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int a_c = (kk * 2 + (ld_mat >> 1)) ^ a_row_swiz;
            uint32_t a_reg[4];
            ldmatrix_x4(
                a_reg[0], a_reg[1], a_reg[2], a_reg[3],
                smem_u32(&s_q[stage][a_row][a_c * 8]));

            const int b_k = kk * 16 + b_k_in_16;
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4_trans(
                b0_0, b1_0, b0_1, b1_1,
                smem_u32(&s_w[stage][b_k][b_swiz_c * 8]));

            mma_m16n8k16_bf16(acc0, a_reg, b0_0, b1_0);
            mma_m16n8k16_bf16(acc1, a_reg, b0_1, b1_1);
        }

        if (kt + 1 < num_k_tiles) {
            __syncthreads();
        }
    }

    // Epilogue: each warp writes its [m_tile, 16] FP32 output directly to absorbed.
    const int l_warp = l0 + warp * 16;
    const int r0 = g;
    const int r1 = g + 8;
    if (r0 < m_tile) {
        float* dst0 = absorbed + (size_t(m_base + r0) * H + h) * rank + l_warp;
        *reinterpret_cast<float2*>(dst0 + 2 * t) = make_float2(acc0[0], acc0[1]);
        *reinterpret_cast<float2*>(dst0 + 8 + 2 * t) = make_float2(acc1[0], acc1[1]);
    }
    if (r1 < m_tile) {
        float* dst1 = absorbed + (size_t(m_base + r1) * H + h) * rank + l_warp;
        *reinterpret_cast<float2*>(dst1 + 2 * t) = make_float2(acc0[2], acc0[3]);
        *reinterpret_cast<float2*>(dst1 + 8 + 2 * t) = make_float2(acc1[2], acc1[3]);
    }
}

// 8. hy4_mla_project_v_gated_tc_fast
// SM80 HMMA.16816 Tensor Core replacement for hy4_mla_project_v_gated_fast when m >= 2.
// Computes output[q, h, v] = gate_value(sum_{k=0..511} bf16(context[q, h, k]) * fp32(W_UV[h, v, k]), gate).
// Grid: (cdiv(m, 16), H, 4), Block: 128 threads (4 warps).
// Casts FP32 context -> BF16 (__floats2bfloat162_rn) into swizzled smem per K=32 tile, streams
// W_UV[64, 32] via 2-stage cp.async (already col-major [N, K]), accumulates FP32 via HMMA.16816,
// and applies exact gate_value in the epilogue.
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_mla_project_v_gated_tc_fast(
    const float* __restrict__ context,
    const bf16* __restrict__ kv_b,
    const bf16* __restrict__ gate,
    bf16* __restrict__ output,
    int m) {
    const int m_base = int(blockIdx.x) * 16;
    if (m_base >= m) return;
    const int v0 = int(blockIdx.z) * 64;
    if (v0 >= value) return;

    const int h = int(blockIdx.y);
    const int H = int(gridDim.y);
    const int m_tile = min(16, m - m_base);

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int ld_mat = lane >> 3;
    const int ld_row = lane & 7;

    // 2-stage swizzled smem: s_ctx[2][16][32] (2 KiB) + s_w[2][64][32] (8 KiB) = 10 KiB total.
    __shared__ alignas(16) uint16_t s_ctx[2][16][32];
    __shared__ alignas(16) uint16_t s_w[2][64][32];

    const bf16* w_base = kv_b + (size_t(h) * expanded + nope + v0) * rank;

    // Context FP32 -> BF16 cast coordinates: 128 threads cover [16 rows x 8 float4s = 512 floats].
    const int ctx_r = tid >> 3;           // 0..15
    const int ctx_h = tid & 7;            // 0..7 (4 floats = 1 float4 -> 4 BF16s = 1 uint2)
    const int ctx_c = ctx_h >> 1;         // 0..3 (8-BF16 chunk index)
    const int ctx_sub = ctx_h & 1;        // 0..1 (half of the 8-BF16 chunk)
    const int ctx_swiz_col = (ctx_c ^ ((ctx_r >> 1) & 3)) * 8 + ctx_sub * 4;
    const bool ctx_valid = (ctx_r < m_tile);
    const float* ctx_row_ptr = ctx_valid
        ? (context + (size_t(m_base + ctx_r) * H + h) * rank + ctx_h * 4)
        : nullptr;

    // W_UV [64, 32] BF16 cp.async coordinates: 256 chunks of 16B -> 2 cp.async per thread.
    const int w_v0 = tid >> 2;            // 0..31
    const int w_v1 = w_v0 + 32;           // 32..63
    const int w_c = tid & 3;              // 0..3 (8 BF16s = 16B per chunk)
    const int w_swiz_c0 = w_c ^ ((w_v0 >> 1) & 3);
    const int w_swiz_c1 = w_c ^ ((w_v1 >> 1) & 3);

    auto load_stage = [&](int stage, int k_tile) {
        cp_async_cg_16(
            smem_u32(&s_w[stage][w_v0][w_swiz_c0 * 8]),
            w_base + size_t(w_v0) * rank + k_tile + w_c * 8);
        cp_async_cg_16(
            smem_u32(&s_w[stage][w_v1][w_swiz_c1 * 8]),
            w_base + size_t(w_v1) * rank + k_tile + w_c * 8);
        cp_async_commit();

        uint32_t p0 = 0u, p1 = 0u;
        if (ctx_valid) {
            float4 v = *reinterpret_cast<const float4*>(ctx_row_ptr + k_tile);
            p0 = pack_bf16x2_rn(v.x, v.y);
            p1 = pack_bf16x2_rn(v.z, v.w);
        }
        *reinterpret_cast<uint2*>(&s_ctx[stage][ctx_r][ctx_swiz_col]) = make_uint2(p0, p1);
    };

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // ldmatrix invariants:
    // A: row = (ld_mat & 1) * 8 + ld_row, k_chunk = kk * 2 + (ld_mat >> 1)
    // B (already col-major [N=64, K=32] -> ldmatrix.x4):
    //    n_row = warp * 16 + (ld_mat >> 1) * 8 + ld_row, k_chunk = kk * 2 + (ld_mat & 1)
    const int a_row = (ld_mat & 1) * 8 + ld_row;
    const int a_row_swiz = (a_row >> 1) & 3;
    const int b_row = warp * 16 + (ld_mat >> 1) * 8 + ld_row;
    const int b_row_swiz = (b_row >> 1) & 3;

    auto compute_stage = [&](int stage) {
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int a_c = (kk * 2 + (ld_mat >> 1)) ^ a_row_swiz;
            uint32_t a_reg[4];
            ldmatrix_x4(
                a_reg[0], a_reg[1], a_reg[2], a_reg[3],
                smem_u32(&s_ctx[stage][a_row][a_c * 8]));

            const int b_c = (kk * 2 + (ld_mat & 1)) ^ b_row_swiz;
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4(
                b0_0, b1_0, b0_1, b1_1,
                smem_u32(&s_w[stage][b_row][b_c * 8]));

            mma_m16n8k16_bf16(acc0, a_reg, b0_0, b1_0);
            mma_m16n8k16_bf16(acc1, a_reg, b0_1, b1_1);
        }
    };

    // Prologue: load K-tile 0 into stage 0.
    load_stage(0, 0);

    constexpr int num_k_tiles = rank / 32;  // 512 / 32 = 16
#pragma unroll 1
    for (int kt = 0; kt < num_k_tiles - 2; kt += 2) {
        load_stage(1, (kt + 1) * 32);
        cp_async_wait<1>();
        __syncthreads();
        compute_stage(0);
        __syncthreads();

        load_stage(0, (kt + 2) * 32);
        cp_async_wait<1>();
        __syncthreads();
        compute_stage(1);
        __syncthreads();
    }

    // Drain final two K-tiles (kt = 14 in stage 0, kt = 15 in stage 1).
    load_stage(1, (num_k_tiles - 1) * 32);
    cp_async_wait<1>();
    __syncthreads();
    compute_stage(0);
    __syncthreads();

    cp_async_wait<0>();
    __syncthreads();
    compute_stage(1);

    // Epilogue: apply exact gate_value and store packed BF16x2 pairs to output.
    auto store_gated_pair = [&](size_t offset, float v0_val, float v1_val) {
        bf16 r0_out = rounded(v0_val);
        bf16 r1_out = rounded(v1_val);
        if (gate) {
            uint32_t g_raw = *reinterpret_cast<const uint32_t*>(gate + offset);
            float2 gv = unpack_bf16x2(g_raw);
            bf16 s0 = rounded(1.0f / (1.0f + expf(-gv.x)));
            bf16 s1 = rounded(1.0f / (1.0f + expf(-gv.y)));
            r0_out = rounded(fp(r0_out) * fp(s0));
            r1_out = rounded(fp(r1_out) * fp(s1));
        }
        __nv_bfloat162 pair = __halves2bfloat162(r0_out, r1_out);
        *reinterpret_cast<uint32_t*>(output + offset) = *reinterpret_cast<const uint32_t*>(&pair);
    };

    const int v_warp = v0 + warp * 16;
    const int r0 = g;
    const int r1 = g + 8;
    if (r0 < m_tile) {
        const size_t base0 = (size_t(m_base + r0) * H + h) * value + v_warp + 2 * t;
        store_gated_pair(base0, acc0[0], acc0[1]);
        store_gated_pair(base0 + 8, acc1[0], acc1[1]);
    }
    if (r1 < m_tile) {
        const size_t base1 = (size_t(m_base + r1) * H + h) * value + v_warp + 2 * t;
        store_gated_pair(base1, acc0[2], acc0[3]);
        store_gated_pair(base1 + 8, acc1[2], acc1[3]);
    }
}

// 9. hy4_cache_commit_bf16_fast
// Fused batched GPU D2D cache commit kernel (replaces hundreds of tiny cuMemcpyDtoDAsync calls/token
// and unblocks full-step CUDA Graph capture).
// Grid: (num_ops, 1, 1), Block: 128 threads (4 warps).
// Each CTA copies byte_lens[blockIdx.x] bytes from src_ptrs[blockIdx.x] to dst_ptrs[blockIdx.x]
// using coalesced 16B uint4 loads/stores when 16B-aligned, with clean u16 and byte tail fallback.
// Supports byte_lens[i] <= 0 (no-op) and src == dst (no-op).
extern "C" __global__ __launch_bounds__(threads, 16) void hy4_cache_commit_bf16_fast(
    const uint64_t* __restrict__ src_ptrs,
    const uint64_t* __restrict__ dst_ptrs,
    const int32_t* __restrict__ byte_lens,
    int32_t num_ops) {
    const int op = int(blockIdx.x);
    if (op >= num_ops) return;
    const int32_t nbytes = byte_lens[op];
    if (nbytes <= 0) return;

    const uint64_t src_addr = src_ptrs[op];
    const uint64_t dst_addr = dst_ptrs[op];
    if (src_addr == dst_addr) return;

    const int tid = int(threadIdx.x);

    if (((src_addr | dst_addr) & uint64_t(15)) == 0) {
        const int32_t vecs = nbytes >> 4;
        for (int32_t i = tid; i < vecs; i += threads) {
            const uint64_t off = uint64_t(i) << 4;
            uint32_t v0, v1, v2, v3;
            asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                         : "l"(src_addr + off));
            asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                         :
                         : "l"(dst_addr + off), "r"(v0), "r"(v1), "r"(v2), "r"(v3)
                         : "memory");
        }
        const int32_t tail_off = vecs << 4;
        for (int32_t i = tail_off + tid; i < nbytes; i += threads) {
            uint16_t b;
            asm volatile("ld.global.u8 %0, [%1];" : "=h"(b) : "l"(src_addr + uint64_t(i)));
            asm volatile("st.global.u8 [%0], %1;" :: "l"(dst_addr + uint64_t(i)), "h"(b) : "memory");
        }
    } else if (((src_addr | dst_addr) & uint64_t(1)) == 0) {
        const int32_t halves = nbytes >> 1;
        for (int32_t i = tid; i < halves; i += threads) {
            const uint64_t off = uint64_t(i) << 1;
            uint16_t h;
            asm volatile("ld.global.u16 %0, [%1];" : "=h"(h) : "l"(src_addr + off));
            asm volatile("st.global.u16 [%0], %1;" :: "l"(dst_addr + off), "h"(h) : "memory");
        }
        if ((nbytes & 1) && tid == 0) {
            const uint64_t last = uint64_t(nbytes - 1);
            uint16_t b;
            asm volatile("ld.global.u8 %0, [%1];" : "=h"(b) : "l"(src_addr + last));
            asm volatile("st.global.u8 [%0], %1;" :: "l"(dst_addr + last), "h"(b) : "memory");
        }
    } else {
        for (int32_t i = tid; i < nbytes; i += threads) {
            uint16_t b;
            asm volatile("ld.global.u8 %0, [%1];" : "=h"(b) : "l"(src_addr + uint64_t(i)));
            asm volatile("st.global.u8 [%0], %1;" :: "l"(dst_addr + uint64_t(i)), "h"(b) : "memory");
        }
    }
}

// 10. hy4_text_frequencies_meta_fast
// CUDA-Graph-capturable RoPE frequency generator reading absolute = pos_ptr[0] on GPU.
// Grid: (Q, 1, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads) void hy4_text_frequencies_meta_fast(
    const float* __restrict__ inv_freq,
    float* __restrict__ cosine,
    float* __restrict__ sine,
    const int32_t* __restrict__ pos_ptr,
    int step) {
    const int f = int(threadIdx.x);
    if (f >= rope / 2) return;
    const int absolute = pos_ptr[0];
    const float phase = float(absolute + int(blockIdx.x) * step) * inv_freq[f];
    const size_t i = size_t(blockIdx.x) * (rope / 2) + f;
    sincosf(phase, sine + i, cosine + i);
}

// 11. hy4_apply_rope_fast
// Vectorized drop-in fast replacement for hy4_apply_rope (supports in-place input == output
// without touching the leading dim - 64 unrotated channels).
// Grid: (Q, H, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads) void hy4_apply_rope_fast(
    const bf16* input,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    bf16* output,
    int dim) {
    if (dim < rope) return;
    const int t = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const size_t row = (size_t(t) * gridDim.y + blockIdx.y) * dim;
    const int nope_dim = dim - rope;

    if (input != output && nope_dim > 0) {
        const bf16* src = input + row;
        bf16* dst = output + row;
        const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src);
        const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
        if (((src_addr | dst_addr) & uintptr_t(15)) == 0 && (nope_dim & 7) == 0) {
            const int vecs = nope_dim >> 3;
            const uint4* sv = reinterpret_cast<const uint4*>(src);
            uint4* dv = reinterpret_cast<uint4*>(dst);
            for (int i = tid; i < vecs; i += threads) {
                dv[i] = sv[i];
            }
        } else {
            for (int i = tid; i < nope_dim; i += threads) {
                dst[i] = src[i];
            }
        }
    }

    // Rotate the trailing 64 channels (32 adjacent pairs) with exact GLM rounding (matches hy4.cuh:rotated).
    if (tid < rope / 2) {
        const size_t pair_off = row + nope_dim + tid * 2;
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(input + pair_off);
        const float2 v = unpack_bf16x2(raw);
        const size_t f = size_t(t) * (rope / 2) + tid;
        const float c = cosine[f];
        const float s = sine[f];
        const bf16 a = rounded(__fadd_rn(__fmul_rn(v.x, c), __fmul_rn(-v.y, s)));
        const bf16 b = rounded(__fadd_rn(__fmul_rn(v.y, c), __fmul_rn(v.x, s)));
        const __nv_bfloat162 rp = __halves2bfloat162(a, b);
        *reinterpret_cast<uint32_t*>(output + pair_off) = *reinterpret_cast<const uint32_t*>(&rp);
    }
}

// 12. hy4_mla_prepare_kv_fast
// Vectorized single-pass replacement for hy4_mla_prepare_kv (reads raw latent ONCE via uint2,
// applies RMSNorm + norm weight, and rotates trailing 64 PE channels via coalesced uint32 pairs).
// Grid: (Q, 1, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads) void hy4_mla_prepare_kv_fast(
    const bf16* __restrict__ raw,
    const bf16* __restrict__ norm,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    bf16* __restrict__ chunk,
    float eps) {
    const int t = int(blockIdx.x);
    const int d = int(threadIdx.x);
    const bf16* raw_row = raw + size_t(t) * packed;
    bf16* chunk_row = chunk + size_t(t) * packed;

    const uint2 raw_u2 = *reinterpret_cast<const uint2*>(raw_row + d * 4);
    const float2 r01 = unpack_bf16x2(raw_u2.x);
    const float2 r23 = unpack_bf16x2(raw_u2.y);

    const float ss = fmaf(r01.x, r01.x, fmaf(r01.y, r01.y, fmaf(r23.x, r23.x, r23.y * r23.y)));
    const float inv = rsqrtf(block_sum_128(ss) / float(rank) + eps);

    const uint2 norm_u2 = *reinterpret_cast<const uint2*>(norm + d * 4);
    const float2 n01 = unpack_bf16x2(norm_u2.x);
    const float2 n23 = unpack_bf16x2(norm_u2.y);

    const bf16 o0 = rounded(fp(rounded(r01.x * inv)) * n01.x);
    const bf16 o1 = rounded(fp(rounded(r01.y * inv)) * n01.y);
    const bf16 o2 = rounded(fp(rounded(r23.x * inv)) * n23.x);
    const bf16 o3 = rounded(fp(rounded(r23.y * inv)) * n23.y);
    const __nv_bfloat162 p01 = __halves2bfloat162(o0, o1);
    const __nv_bfloat162 p23 = __halves2bfloat162(o2, o3);
    *reinterpret_cast<uint2*>(chunk_row + d * 4) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&p01),
        *reinterpret_cast<const uint32_t*>(&p23));

    if (d < rope / 2) {
        const uint32_t pair_raw = *reinterpret_cast<const uint32_t*>(raw_row + rank + d * 2);
        const float2 v = unpack_bf16x2(pair_raw);
        const size_t f = size_t(t) * (rope / 2) + d;
        const float c = cosine[f];
        const float s = sine[f];
        const bf16 a = rounded(__fadd_rn(__fmul_rn(v.x, c), __fmul_rn(-v.y, s)));
        const bf16 b = rounded(__fadd_rn(__fmul_rn(v.y, c), __fmul_rn(v.x, s)));
        const __nv_bfloat162 rp = __halves2bfloat162(a, b);
        *reinterpret_cast<uint32_t*>(chunk_row + rank + d * 2) =
            *reinterpret_cast<const uint32_t*>(&rp);
    }
}

// 13. hy4_batch_rope_prepare_kv_fast
// Fused batched RoPE (inline sincosf + in-place Q rotation) and MLA KV prepare (RMSNorm + PE RoPE)
// across all batch slots in ONE launch, replacing 3 * B serial per-slot launches in Attention::forward_batch.
// Grid: (max_rows_per_slot, heads + 1, batch_slots), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_batch_rope_prepare_kv_fast(
    bf16* __restrict__ q,
    const bf16* __restrict__ raw_kv,
    const bf16* __restrict__ kv_norm,
    const float* __restrict__ inv_freq,
    const uint64_t* __restrict__ chunk_ptrs,
    const int32_t* __restrict__ pos_arr,
    const int32_t* __restrict__ row_off_arr,
    const int32_t* __restrict__ row_cnt_arr,
    int32_t heads,
    int32_t q_dim,
    float eps,
    int32_t batch_slots) {
    const int b = int(blockIdx.z);
    if (b >= batch_slots) return;
    const int r_local = int(blockIdx.x);
    if (r_local >= row_cnt_arr[b]) return;

    const int y_idx = int(blockIdx.y);
    if (y_idx > heads) return;
    const int tid = int(threadIdx.x);
    const int row_global = row_off_arr[b] + r_local;
    const int pos = pos_arr[b] + r_local;

    float rot_s = 0.0f, rot_c = 0.0f;
    if (tid < rope / 2) {
        sincosf_exact_nostack(float(pos) * inv_freq[tid], rot_s, rot_c);
    }

    if (y_idx < heads) {
        if (q_dim < rope || tid >= rope / 2) return;
        const int nope_dim = q_dim - rope;
        const size_t pair_off =
            (size_t(row_global) * size_t(heads) + size_t(y_idx)) * size_t(q_dim) +
            size_t(nope_dim) + size_t(tid) * 2;
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(q + pair_off);
        const float2 v = unpack_bf16x2(raw);
        const bf16 a = rounded(__fadd_rn(__fmul_rn(v.x, rot_c), __fmul_rn(-v.y, rot_s)));
        const bf16 b_val = rounded(__fadd_rn(__fmul_rn(v.y, rot_c), __fmul_rn(v.x, rot_s)));
        const __nv_bfloat162 rp = __halves2bfloat162(a, b_val);
        *reinterpret_cast<uint32_t*>(q + pair_off) = *reinterpret_cast<const uint32_t*>(&rp);
        return;
    }

    const bf16* raw_row = raw_kv + size_t(row_global) * packed;
    bf16* chunk_row =
        reinterpret_cast<bf16*>(static_cast<uintptr_t>(chunk_ptrs[b])) + size_t(r_local) * packed;

    const uint2 raw_u2 = *reinterpret_cast<const uint2*>(raw_row + tid * 4);
    const float2 r01 = unpack_bf16x2(raw_u2.x);
    const float2 r23 = unpack_bf16x2(raw_u2.y);

    const float ss = fmaf(r01.x, r01.x, fmaf(r01.y, r01.y, fmaf(r23.x, r23.x, r23.y * r23.y)));
    const float inv = rsqrtf(block_sum_128(ss) / float(rank) + eps);

    const uint2 norm_u2 = *reinterpret_cast<const uint2*>(kv_norm + tid * 4);
    const float2 n01 = unpack_bf16x2(norm_u2.x);
    const float2 n23 = unpack_bf16x2(norm_u2.y);

    const bf16 o0 = rounded(fp(rounded(r01.x * inv)) * n01.x);
    const bf16 o1 = rounded(fp(rounded(r01.y * inv)) * n01.y);
    const bf16 o2 = rounded(fp(rounded(r23.x * inv)) * n23.x);
    const bf16 o3 = rounded(fp(rounded(r23.y * inv)) * n23.y);
    const __nv_bfloat162 p01 = __halves2bfloat162(o0, o1);
    const __nv_bfloat162 p23 = __halves2bfloat162(o2, o3);
    *reinterpret_cast<uint2*>(chunk_row + tid * 4) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&p01),
        *reinterpret_cast<const uint32_t*>(&p23));

    if (tid < rope / 2) {
        const uint32_t pair_raw = *reinterpret_cast<const uint32_t*>(raw_row + rank + tid * 2);
        const float2 v = unpack_bf16x2(pair_raw);
        const bf16 a = rounded(__fadd_rn(__fmul_rn(v.x, rot_c), __fmul_rn(-v.y, rot_s)));
        const bf16 b_val = rounded(__fadd_rn(__fmul_rn(v.y, rot_c), __fmul_rn(v.x, rot_s)));
        const __nv_bfloat162 rp = __halves2bfloat162(a, b_val);
        *reinterpret_cast<uint32_t*>(chunk_row + rank + tid * 2) =
            *reinterpret_cast<const uint32_t*>(&rp);
    }
}

namespace {

constexpr int kMqMaxTile = 6;
constexpr int kMqGrpBatch = 32;

// Multi-query shared-KV absorbed paged MLA core (128 threads = 4 warps).
// Processes up to 6 queries (q_base .. q_base + m_cnt - 1) per CTA sharing a SINGLE KV HBM/L2 read
// per token, with exact per-slot causal/SWA masking and warp-0 k-way sorted group merge for sparse DSA.
// Template IsSplit=false: single-pass with sinks[h], writes FP32 context[rows, H, 512].
// Template IsSplit=true:  Split-KV across gridDim.z, writes partial_out/partial_max/partial_den
//                         in exact [rows, H, splits] layout for hy4_mla_absorbed_split_merge.
template <bool IsSplit>
__device__ __forceinline__ void run_mla_absorbed_mq(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    const float* __restrict__ sinks,
    float* __restrict__ context,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    int past,
    int window,
    int budget,
    int page_stride_rows,
    int rows) {
    if (rows <= 0) return;

    const int h = int(blockIdx.y);
    const int H = int(gridDim.y);
    const int s = IsSplit ? int(blockIdx.z) : 0;
    const int splits = IsSplit ? int(gridDim.z) : 1;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ alignas(16) float4 s_ql[kMqMaxTile][threads];
    __shared__ alignas(8) float2 s_qr[kMqMaxTile][rope / 2];
    __shared__ alignas(16) float smem_sum[2][kMqMaxTile][warps];
    __shared__ float s_den[kMqMaxTile];
    __shared__ int s_grp[kMqGrpBatch];
    __shared__ uint8_t s_gmask[kMqGrpBatch];
    __shared__ int s_batch_n;

    float init_peak = -CUDART_INF_F;
    if constexpr (!IsSplit) {
        init_peak = sinks[h] * log2e;
    }

    for (int q_base = 0; q_base < rows; q_base += kMqMaxTile) {
        const int m_cnt = min(kMqMaxTile, rows - q_base);

        // Thread tid writes and exclusively reads its own s_ql[r][tid] and s_qr[r][tid] (zero bank conflicts).
        for (int r = 0; r < m_cnt; ++r) {
            const size_t qh_row = size_t(q_base + r) * H + h;
            s_ql[r][tid] =
                __ldg(reinterpret_cast<const float4*>(absorbed + qh_row * rank + tid * 4));
            if (tid < rope / 2) {
                const uint32_t qr_raw = __ldg(reinterpret_cast<const uint32_t*>(
                    query + qh_row * q_width + nope + tid * 2));
                s_qr[r][tid] = unpack_bf16x2(qr_raw);
            }
        }

        float peak[kMqMaxTile];
        float acc[kMqMaxTile][4];
#pragma unroll
        for (int r = 0; r < kMqMaxTile; ++r) {
            peak[r] = init_peak;
            acc[r][0] = 0.0f;
            acc[r][1] = 0.0f;
            acc[r][2] = 0.0f;
            acc[r][3] = 0.0f;
        }
        float my_den = IsSplit ? 0.0f : 1.0f;
        int buf = 0;

        auto process_kv = [&](uint2 k_raw, uint32_t kr_raw, unsigned mask,
                              bool has_next, const bf16* next_kv,
                              uint2& k_next_out, uint32_t& kr_next_out) {
            if (mask == 0u) {
                if (has_next) {
                    k_next_out = __ldg(reinterpret_cast<const uint2*>(next_kv + tid * 4));
                    if (tid < rope / 2) {
                        kr_next_out =
                            __ldg(reinterpret_cast<const uint32_t*>(next_kv + rank + tid * 2));
                    }
                }
                return;
            }

            const float2 k01 = unpack_bf16x2(k_raw.x);
            const float2 k23 = unpack_bf16x2(k_raw.y);
            float2 kr = make_float2(0.0f, 0.0f);
            if (tid < rope / 2) {
                kr = unpack_bf16x2(kr_raw);
            }

#pragma unroll
            for (int r = 0; r < kMqMaxTile; ++r) {
                if (mask & (1u << r)) {
                    const float4 ql = s_ql[r][tid];
                    float dot = 0.0f;
                    if (tid < rope / 2) {
                        const float2 qr = s_qr[r][tid];
                        dot = fmaf(qr.x, kr.x, qr.y * kr.y);
                    }
                    dot = fmaf(
                        ql.w, k23.y, fmaf(ql.z, k23.x, fmaf(ql.y, k01.y, fmaf(ql.x, k01.x, dot))));
                    dot = warp_sum(dot);
                    if (lane == 0) {
                        smem_sum[buf][r][warp] = dot;
                    }
                }
            }

            // Software-pipeline next KV row load across __syncthreads() + MUFU.EX2 + O_acc FMAs.
            if (has_next) {
                k_next_out = __ldg(reinterpret_cast<const uint2*>(next_kv + tid * 4));
                if (tid < rope / 2) {
                    kr_next_out =
                        __ldg(reinterpret_cast<const uint32_t*>(next_kv + rank + tid * 2));
                }
            }

            __syncthreads();
            const int cur_buf = buf;
            buf ^= 1;

            // Re-unpack k_raw via prmt.b32 after BAR.SYNC so ptxas keeps packed uint2 (2 regs)
            // instead of 4 unpacked FP32 regs live across BAR.SYNC + MUFU.EX2.
            const float2 v01 = unpack_bf16x2_prmt(k_raw.x);
            const float2 v23 = unpack_bf16x2_prmt(k_raw.y);

#pragma unroll
            for (int r = 0; r < kMqMaxTile; ++r) {
                if (mask & (1u << r)) {
                    const float4 s4 = *reinterpret_cast<const float4*>(&smem_sum[cur_buf][r][0]);
                    const float total_dot = (s4.x + s4.y) + (s4.z + s4.w);
                    const float score = total_dot * attn_scale_log2;
                    const float pk = peak[r];
                    if (score > pk) {
                        float old_scale;
                        if constexpr (IsSplit) {
                            old_scale = (pk == -CUDART_INF_F) ? 0.0f : fast_exp2f(pk - score);
                        } else {
                            old_scale = fast_exp2f(pk - score);
                        }
                        acc[r][0] = fmaf(old_scale, acc[r][0], v01.x);
                        acc[r][1] = fmaf(old_scale, acc[r][1], v01.y);
                        acc[r][2] = fmaf(old_scale, acc[r][2], v23.x);
                        acc[r][3] = fmaf(old_scale, acc[r][3], v23.y);
                        if (tid == r) {
                            my_den = fmaf(my_den, old_scale, 1.0f);
                        }
                        peak[r] = score;
                    } else {
                        const float weight = fast_exp2f(score - pk);
                        acc[r][0] = fmaf(weight, v01.x, acc[r][0]);
                        acc[r][1] = fmaf(weight, v01.y, acc[r][1]);
                        acc[r][2] = fmaf(weight, v23.x, acc[r][2]);
                        acc[r][3] = fmaf(weight, v23.y, acc[r][3]);
                        if (tid == r) {
                            my_den += weight;
                        }
                    }
                }
            }
        };

        const int pos0 = past + q_base;
        const int max_pos = pos0 + m_cnt - 1;
        const bool any_use_groups =
            (window == 0) && (groups != nullptr) && (budget > 0) && ((max_pos / pool) >= budget);

        if (!any_use_groups) {
            const int union_lo = (window > 0) ? max(0, pos0 + 1 - window) : 0;
            const int union_hi = max_pos + 1;
            const int total = union_hi - union_lo;
            const int per_split = IsSplit ? ((total + splits - 1) / splits) : total;
            const int start = IsSplit ? (s * per_split) : 0;
            const int end = IsSplit ? min(total, start + per_split) : total;

            if (start < end) {
                const int slot_lo = union_lo + start;
                const int slot_hi = union_lo + end;
                const int old_end = min(slot_hi, past);
                const int n_old = max(0, old_end - slot_lo);
                const int chunk_start = max(slot_lo, past);
                const int n_chunk = max(0, slot_hi - chunk_start);

                const int ring = (window > 0) ? (slot_lo % window) : 0;
                const int run1 = (window > 0) ? min(n_old, window - ring) : 0;
                const int run2 = (window > 0) ? (n_old - run1) : 0;

                const int first_page = (window == 0 && n_old > 0) ? (slot_lo >> 6) : 0;
                const int last_page = (window == 0 && n_old > 0) ? ((old_end - 1) >> 6) : -1;
                const int n_pages =
                    (window == 0 && n_old > 0) ? (last_page - first_page + 1) : 0;
                const int num_segs = (window > 0) ? 3 : (n_pages + 1);

#pragma unroll 1
                for (int seg = 0; seg < num_segs; ++seg) {
                    const bf16* p;
                    int seg_cnt;
                    int seg_slot0;
                    if (window > 0) {
                        if (seg == 0) {
                            p = old + size_t(ring) * packed;
                            seg_cnt = run1;
                            seg_slot0 = slot_lo;
                        } else if (seg == 1) {
                            p = old;
                            seg_cnt = run2;
                            seg_slot0 = slot_lo + run1;
                        } else {
                            p = chunk + size_t(chunk_start - past) * packed;
                            seg_cnt = n_chunk;
                            seg_slot0 = chunk_start;
                        }
                    } else if (seg < n_pages) {
                        const int pg_idx = first_page + seg;
                        const int pg_start = max(slot_lo, pg_idx << 6);
                        const int pg_end = min(old_end, (pg_idx + 1) << 6);
                        const int page = __ldg(pages + pg_idx);
                        const int in_page = pg_start & (page_rows - 1);
                        p = old + (size_t(page) * page_stride_rows + in_page) * packed;
                        seg_cnt = pg_end - pg_start;
                        seg_slot0 = pg_start;
                    } else {
                        p = chunk + size_t(chunk_start - past) * packed;
                        seg_cnt = n_chunk;
                        seg_slot0 = chunk_start;
                    }
                    if (seg_cnt <= 0) continue;

                    uint2 k_cur = __ldg(reinterpret_cast<const uint2*>(p + tid * 4));
                    uint32_t kr_cur = (tid < rope / 2)
                        ? __ldg(reinterpret_cast<const uint32_t*>(p + rank + tid * 2))
                        : 0u;

#pragma unroll 1
                    for (int t = 0; t < seg_cnt; ++t) {
                        const int slot = seg_slot0 + t;
                        const int r_lo = max(0, slot - pos0);
                        const int r_hi = (window > 0)
                            ? min(m_cnt - 1, slot + window - 1 - pos0)
                            : (m_cnt - 1);
                        const unsigned mask = (r_lo <= r_hi)
                            ? (((1u << (r_hi - r_lo + 1)) - 1u) << r_lo)
                            : 0u;

                        uint2 k_next;
                        uint32_t kr_next = 0u;
                        process_kv(
                            k_cur, kr_cur, mask,
                            (t + 1 < seg_cnt), p + size_t(t + 1) * packed,
                            k_next, kr_next);
                        k_cur = k_next;
                        kr_cur = kr_next;
                    }
                }
            }
        } else {
            // Sparse indexed DSA path: warp 0 performs a hardware REDUX.SYNC.MIN k-way sorted
            // merge across the m_cnt queries (synthesizing dense [0..own] for any boundary query
            // with own_group < budget), partitioning unique groups across splits via union_idx % splits.
            const bool active_lane = (warp == 0) && (lane < m_cnt);
            const int my_q = q_base + lane;
            const int my_own = (past + my_q) / pool;
            const bool my_sparse = active_lane && (my_own >= budget);
            const int* my_g_row = my_sparse ? (groups + size_t(my_q) * budget) : nullptr;
            int cur_idx = 0;
            int cur_g = 0x7fffffff;
            int union_idx = 0;

            auto advance_cursor = [&](int min_allowed) {
                if (!active_lane) {
                    cur_g = 0x7fffffff;
                    return;
                }
                if (!my_sparse) {
                    if (cur_idx < min_allowed) cur_idx = min_allowed;
                    if (cur_idx <= my_own) {
                        cur_g = cur_idx;
                        ++cur_idx;
                    } else {
                        cur_g = 0x7fffffff;
                    }
                    return;
                }
                cur_g = 0x7fffffff;
                while (cur_idx < budget) {
                    const int g = __ldg(my_g_row + cur_idx);
                    ++cur_idx;
                    if (g >= min_allowed && g <= my_own) {
                        cur_g = g;
                        break;
                    }
                }
            };

            if (warp == 0) {
                advance_cursor(0);
            }

#pragma unroll 1
            while (true) {
                if (warp == 0) {
                    int batch_n = 0;
#pragma unroll 1
                    while (batch_n < kMqGrpBatch) {
                        const int min_g = __reduce_min_sync(0xffffffffu, cur_g);
                        if (min_g == 0x7fffffff) break;
                        const unsigned match_mask = __ballot_sync(0xffffffffu, cur_g == min_g);
                        if (cur_g == min_g) {
                            advance_cursor(min_g + 1);
                        }
                        if (lane == 0) {
                            if (!IsSplit || (union_idx % splits) == s) {
                                s_grp[batch_n] = min_g;
                                s_gmask[batch_n] = static_cast<uint8_t>(match_mask);
                                ++batch_n;
                            }
                            ++union_idx;
                        }
                        batch_n = __shfl_sync(0xffffffffu, batch_n, 0);
                    }
                    if (lane == 0) s_batch_n = batch_n;
                }
                __syncthreads();
                const int batch_n = s_batch_n;
                if (batch_n == 0) break;

#pragma unroll 1
                for (int bi = 0; bi < batch_n; ++bi) {
                    const int g = s_grp[bi];
                    const unsigned gmask = static_cast<unsigned>(s_gmask[bi]);
                    const int slot0 = g << 2;
                    if (slot0 + 3 < past) {
                        const int page = __ldg(pages + (slot0 >> 6));
                        const int in_page = slot0 & (page_rows - 1);
                        const bf16* kv0 =
                            old + (size_t(page) * page_stride_rows + in_page) * packed;
                        uint2 k_cur = __ldg(reinterpret_cast<const uint2*>(kv0 + tid * 4));
                        uint32_t kr_cur = (tid < rope / 2)
                            ? __ldg(reinterpret_cast<const uint32_t*>(kv0 + rank + tid * 2))
                            : 0u;
#pragma unroll 1
                        for (int k = 0; k < 4; ++k) {
                            uint2 k_next;
                            uint32_t kr_next = 0u;
                            process_kv(
                                k_cur, kr_cur, gmask,
                                (k + 1 < 4), kv0 + size_t(k + 1) * packed,
                                k_next, kr_next);
                            k_cur = k_next;
                            kr_cur = kr_next;
                        }
                    } else {
                        const int slot_end = min(slot0 + 3, max_pos);
#pragma unroll 1
                        for (int slot = slot0; slot <= slot_end; ++slot) {
                            unsigned slot_mask = gmask;
                            if (slot > pos0) {
                                const int r_lo = slot - pos0;
                                slot_mask &= (r_lo < kMqMaxTile) ? (~0u << r_lo) : 0u;
                            }
                            if (slot_mask == 0u) continue;
                            const bf16* kv_s =
                                paged_kv_row(old, pages, chunk, past, 0, page_stride_rows, slot);
                            const uint2 k_cur =
                                __ldg(reinterpret_cast<const uint2*>(kv_s + tid * 4));
                            const uint32_t kr_cur = (tid < rope / 2)
                                ? __ldg(reinterpret_cast<const uint32_t*>(kv_s + rank + tid * 2))
                                : 0u;
                            uint2 k_dummy;
                            uint32_t kr_dummy;
                            process_kv(
                                k_cur, kr_cur, slot_mask, false, nullptr, k_dummy, kr_dummy);
                        }
                    }
                }
                __syncthreads();
            }
        }

        if constexpr (IsSplit) {
#pragma unroll
            for (int r = 0; r < kMqMaxTile; ++r) {
                if (r < m_cnt) {
                    const size_t split_idx = (size_t(q_base + r) * H + h) * splits + s;
                    *reinterpret_cast<float4*>(partial_out + split_idx * rank + tid * 4) =
                        make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                    if (tid == r) {
                        partial_max[split_idx] = (my_den > 0.0f) ? (peak[r] * ln2) : -CUDART_INF_F;
                        partial_den[split_idx] = my_den;
                    }
                }
            }
        } else {
            if (tid < m_cnt) {
                s_den[tid] = my_den;
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < kMqMaxTile; ++r) {
                if (r < m_cnt) {
                    const float inv_den = 1.0f / s_den[r];
                    const size_t qh_row = size_t(q_base + r) * H + h;
                    *reinterpret_cast<float4*>(context + qh_row * rank + tid * 4) = make_float4(
                        acc[r][0] * inv_den,
                        acc[r][1] * inv_den,
                        acc[r][2] * inv_den,
                        acc[r][3] * inv_den);
                }
            }
        }

        if (q_base + kMqMaxTile < rows) {
            __syncthreads();
        }
    }
}

}  // namespace

// 14. hy4_mla_absorbed_mq_short_fast
// Multi-query shared-KV single-pass absorbed paged MLA (eliminates M-way redundant KV HBM reads
// on M=2..8 verify / warm-prefix). Grid: (1, H, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_mla_absorbed_mq_short_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    const float* __restrict__ sinks,
    float* __restrict__ context,
    int past,
    int window,
    int budget,
    int page_stride_rows,
    int rows) {
    run_mla_absorbed_mq<false>(
        query, absorbed, old, pages, chunk, groups, sinks, context,
        nullptr, nullptr, nullptr,
        past, window, budget, page_stride_rows, rows);
}

// 14b. hy4_mla_absorbed_mq_short_meta_fast
// Zero-recapture CUDA-Graph device-metadata variant of hy4_mla_absorbed_mq_short_fast.
// Reads past = past_ptr[0] on GPU. Grid: (1, H, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_mla_absorbed_mq_short_meta_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    const float* __restrict__ sinks,
    float* __restrict__ context,
    const int32_t* __restrict__ past_ptr,
    int window,
    int budget,
    int page_stride_rows,
    int rows) {
    const int past = past_ptr[0];
    run_mla_absorbed_mq<false>(
        query, absorbed, old, pages, chunk, groups, sinks, context,
        nullptr, nullptr, nullptr,
        past, window, budget, page_stride_rows, rows);
}

// 15. hy4_mla_absorbed_mq_split_fast
// Multi-query shared-KV Split-KV absorbed paged MLA for ungraphed/profile/warm-prefix verify.
// Writes exact [rows, H, splits] layout for hy4_mla_absorbed_split_merge (unchanged).
// Grid: (1, H, splits), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_mla_absorbed_mq_split_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    int past,
    int window,
    int budget,
    int page_stride_rows,
    int rows) {
    run_mla_absorbed_mq<true>(
        query, absorbed, old, pages, chunk, groups, nullptr, nullptr,
        partial_out, partial_max, partial_den,
        past, window, budget, page_stride_rows, rows);
}

// 15b. hy4_mla_absorbed_mq_split_meta_fast
// Zero-recapture CUDA-Graph device-metadata variant of hy4_mla_absorbed_mq_split_fast.
// Reads past = past_ptr[0] on GPU. Grid: (1, H, splits), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_mla_absorbed_mq_split_meta_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    const int32_t* __restrict__ past_ptr,
    int window,
    int budget,
    int page_stride_rows,
    int rows) {
    const int past = past_ptr[0];
    run_mla_absorbed_mq<true>(
        query, absorbed, old, pages, chunk, groups, nullptr, nullptr,
        partial_out, partial_max, partial_den,
        past, window, budget, page_stride_rows, rows);
}

namespace {

constexpr int Q1H32_BM = 16;
constexpr int Q1H32_BH = 32;
constexpr int Q1H32_M_GROUPS = 2;
constexpr int Q1H32_D_WARPS = 4;
constexpr int Q1H32_BN = 16;
constexpr int Q1H32_P_STRIDE = 24;  // 48 B: 16B-aligned, 0 bank conflicts on ldmatrix_x4 & softmax writes
constexpr int Q1H32_WARPS = Q1H32_M_GROUPS * Q1H32_D_WARPS;  // 8
constexpr int Q1H32_THREADS = Q1H32_WARPS * 32;              // 256
constexpr int Q1H32_D_PER_WARP = rank / Q1H32_D_WARPS;       // 128

// Static SMEM layout for 2-CTAs/SM head-packed (Q=1, BH=32) BN=16 2-stage cp.async Split-KV decode MLA:
//   k_lat[2][16*512]*2 (32768) + k_rope[2][16*64]*2 (4096)
// + scores[2][4][16][16]*4 (8192) + p[2][16][24]*2 (1536)
// + slot[3][16]*4 (192) + alpha[2][16]*4 (128) + row_max[2][16]*4 (128) + row_den[2][16]*4 (128)
// + tile_valid[4]*4 (16) + ring_base[4]*4 (16) + w0_meta[8]*4 (32) + dyn_ptrs[4]*8 (32)
// = 47,264 B (46.16 KiB <= 48 KiB static smem -> 2 CTAs/SM = 92.31 KiB <= 100 KiB SM80 carveout).
struct alignas(16) Q1H32SplitSmem {
    alignas(16) uint16_t k_lat[2][Q1H32_BN * rank];
    alignas(16) uint16_t k_rope[2][Q1H32_BN * rope];
    alignas(16) float scores[Q1H32_M_GROUPS][Q1H32_D_WARPS][Q1H32_BM][Q1H32_BN];
    alignas(16) uint16_t p[Q1H32_M_GROUPS][Q1H32_BM][Q1H32_P_STRIDE];
    alignas(16) int slot[3][Q1H32_BN];
    alignas(16) float alpha[Q1H32_M_GROUPS][Q1H32_BM];
    alignas(16) float row_max[Q1H32_M_GROUPS][Q1H32_BM];
    alignas(16) float row_den[Q1H32_M_GROUPS][Q1H32_BM];
    alignas(16) int tile_valid[4];
    alignas(16) int ring_base[4];
    // w0_meta:
    //   [0]: cursor (next group idx in [g_start, g_end) or next slot in [split_start, split_end))
    //   [1]: running_ring_base (for non-pow2 SWA)
    //   [2]: use_groups (0 or 1)
    //   [3]: own_group
    //   [4]: end_bound (g_end or split_end)
    //   [5]: pos_q (past + local_q)
    //   [6]: past
    //   [7]: local_q
    alignas(16) int w0_meta[8];
    // Per-slot device pointers for IsBatched (stored in SMEM to keep live register pressure <= 128).
    alignas(16) uintptr_t dyn_ptrs[4];
};

static_assert(sizeof(Q1H32SplitSmem) == 47264, "Q1H32SplitSmem must stay <= 48 KiB static smem");

// Head-packed (Q=1, BH=32) BN=16 2-stage cp.async HMMA.16816 Split-KV Absorbed FlashMLA core.
// Grid: (rows, ceil(heads / 32), splits), Block: 256 threads (8 warps = 2 M-groups x 4 D-warps).
// Reads each KV tile ONCE across 32 heads (32x HBM reduction vs 1-head-per-CTA split kernels),
// computes S[32, 16] = Q[32, 576] @ K[16, 576]^T and O[32, 512] += P[32, 16] @ V[16, 512] via
// SM80 HMMA.16816, maintains online base-2 FP32 softmax without sink, and emits exact
// [rows, H, splits, 512] FP32 partial_out + natural-log partial_max + partial_den for
// hy4_mla_absorbed_split_merge (unchanged).
template <bool IsBatched>
__device__ __forceinline__ void run_mla_absorbed_q1h32_split(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old_direct,
    const int* __restrict__ pages_direct,
    const bf16* __restrict__ chunk_direct,
    const int* __restrict__ groups_direct,
    const uint64_t* __restrict__ kv_ptrs,
    const uint64_t* __restrict__ page_ptrs,
    const uint64_t* __restrict__ chunk_ptrs,
    const uint64_t* __restrict__ group_ptrs,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    int past_direct,
    const int32_t* __restrict__ past_arr,
    const int32_t* __restrict__ row_off_arr,
    const int32_t* __restrict__ row_cnt_arr,
    int window,
    int budget,
    int page_stride_rows,
    int heads,
    int batch_slots) {
    if (static_cast<int>(blockIdx.y) * Q1H32_BH >= heads) {
        return;
    }

    int slot_idx_init = 0;
    if constexpr (IsBatched) {
        const int global_q = static_cast<int>(blockIdx.x);
        const int lane = static_cast<int>(threadIdx.x) & 31;
        slot_idx_init = -1;
        for (int b0 = 0; b0 < batch_slots; b0 += 32) {
            const int b = b0 + lane;
            bool hit = false;
            if (b < batch_slots) {
                const int off = row_off_arr[b];
                const int cnt = row_cnt_arr[b];
                hit = (global_q >= off) && (global_q < off + cnt);
            }
            const uint32_t m = __ballot_sync(0xffffffffu, hit);
            if (m != 0u) {
                slot_idx_init = b0 + (__ffs(m) - 1);
                break;
            }
        }
        if (slot_idx_init < 0) {
            return;
        }
    }

    __shared__ Q1H32SplitSmem smem;

    // 100% register-resident Q_abs[16, 128] (32 regs, FP32->BF16 RNE once) + Q_rope[16, 16] (4 regs).
    // Scoped prologue prevents keeping setup addresses live across the hot KV loop.
    uint32_t q_reg[8][4];
    uint32_t qr_reg[4];
    {
        const int global_q = static_cast<int>(blockIdx.x);
        const int h0 = static_cast<int>(blockIdx.y) * Q1H32_BH;
        const int s = static_cast<int>(blockIdx.z);
        const int splits = static_cast<int>(gridDim.z);
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int m_grp = warp >> 2;  // 0 or 1 (16 heads each)
        const int d_grp = warp & 3;   // 0..3 (128 latent dims & 16 RoPE dims each)
        const int h_base = h0 + m_grp * Q1H32_BM;
        const int d_base = d_grp * Q1H32_D_PER_WARP;

        const int r0 = lane >> 2;
        const int r1 = r0 + 8;
        const int tid_g = lane & 3;
        const int h_r0 = h_base + r0;
        const int h_r1 = h_base + r1;
        const bool valid_h0 = (h_r0 < heads);
        const bool valid_h1 = (h_r1 < heads);

        // Load FP32 absorbed[global_q, h_r0/h_r1, 0..511] and convert once to BF16x2 MMA A-fragments.
        const float* q_abs_p0 =
            absorbed + (valid_h0 ? ((size_t(global_q) * size_t(heads) + size_t(h_r0)) * rank) : 0u);
        const float* q_abs_p1 =
            absorbed + (valid_h1 ? ((size_t(global_q) * size_t(heads) + size_t(h_r1)) * rank) : 0u);
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int col0 = d_base + kt * 16 + 2 * tid_g;
            const int col1 = col0 + 8;
            if (valid_h0) {
                const float2 v0 = *reinterpret_cast<const float2*>(q_abs_p0 + col0);
                const float2 v2 = *reinterpret_cast<const float2*>(q_abs_p0 + col1);
                q_reg[kt][0] = pack_bf16x2_rn(v0.x, v0.y);
                q_reg[kt][2] = pack_bf16x2_rn(v2.x, v2.y);
            } else {
                q_reg[kt][0] = 0u;
                q_reg[kt][2] = 0u;
            }
            if (valid_h1) {
                const float2 v1 = *reinterpret_cast<const float2*>(q_abs_p1 + col0);
                const float2 v3 = *reinterpret_cast<const float2*>(q_abs_p1 + col1);
                q_reg[kt][1] = pack_bf16x2_rn(v1.x, v1.y);
                q_reg[kt][3] = pack_bf16x2_rn(v3.x, v3.y);
            } else {
                q_reg[kt][1] = 0u;
                q_reg[kt][3] = 0u;
            }
        }

        // Load BF16 query[global_q, h_r0/h_r1, nope..nope+63] (RoPE slice at offset 192..255).
        const size_t qr_row0 = valid_h0
            ? ((size_t(global_q) * size_t(heads) + size_t(h_r0)) * q_width + nope)
            : 0u;
        const size_t qr_row1 = valid_h1
            ? ((size_t(global_q) * size_t(heads) + size_t(h_r1)) * q_width + nope)
            : 0u;
        const int rcol0 = d_grp * 16 + 2 * tid_g;
        const int rcol1 = rcol0 + 8;
        qr_reg[0] = valid_h0 ? *reinterpret_cast<const uint32_t*>(query + qr_row0 + rcol0) : 0u;
        qr_reg[1] = valid_h1 ? *reinterpret_cast<const uint32_t*>(query + qr_row1 + rcol0) : 0u;
        qr_reg[2] = valid_h0 ? *reinterpret_cast<const uint32_t*>(query + qr_row0 + rcol1) : 0u;
        qr_reg[3] = valid_h1 ? *reinterpret_cast<const uint32_t*>(query + qr_row1 + rcol1) : 0u;

        // Initialize per-head Split-KV online softmax state (empty = -INF max, 0.0 den; no sink here).
        if (lane < 4) {
            const int h_local = d_grp * 4 + lane;
            smem.row_max[m_grp][h_local] = -CUDART_INF_F;
            smem.row_den[m_grp][h_local] = 0.0f;
        }

        // Initialize warp-0 split bounds, SWA ring base, and batched pointers in SMEM.
        if (warp == 0) {
            if (lane == 0) {
                int eff_past;
                int eff_local_q;
                bool has_groups;
                if constexpr (IsBatched) {
                    const uintptr_t p_old = static_cast<uintptr_t>(kv_ptrs[slot_idx_init]);
                    const uintptr_t p_pg =
                        page_ptrs ? static_cast<uintptr_t>(page_ptrs[slot_idx_init]) : uintptr_t(0);
                    const uintptr_t p_chk = static_cast<uintptr_t>(chunk_ptrs[slot_idx_init]);
                    const uintptr_t p_grp =
                        group_ptrs ? static_cast<uintptr_t>(group_ptrs[slot_idx_init]) : uintptr_t(0);
                    smem.dyn_ptrs[0] = p_old;
                    smem.dyn_ptrs[1] = p_pg;
                    smem.dyn_ptrs[2] = p_chk;
                    smem.dyn_ptrs[3] = p_grp;
                    eff_past = past_arr[slot_idx_init];
                    eff_local_q = global_q - row_off_arr[slot_idx_init];
                    has_groups = (p_grp != uintptr_t(0));
                } else {
                    eff_past = past_direct;
                    eff_local_q = global_q;
                    has_groups = (groups_direct != nullptr);
                }

                const int pos_q = eff_past + eff_local_q;
                const int own_group = pos_q / pool;
                const bool use_groups =
                    (window == 0) && has_groups && (budget > 0) && (own_group >= budget);
                smem.w0_meta[2] = use_groups ? 1 : 0;
                smem.w0_meta[3] = own_group;
                smem.w0_meta[5] = pos_q;
                smem.w0_meta[6] = eff_past;
                smem.w0_meta[7] = eff_local_q;

                if (use_groups) {
                    constexpr int g_per_tile = Q1H32_BN / pool;  // 4 groups per 16-slot tile
                    const int n_gtiles = (budget + g_per_tile - 1) / g_per_tile;
                    const int gtiles_per_split = (n_gtiles + splits - 1) / splits;
                    const int g_start = s * gtiles_per_split * g_per_tile;
                    const int g_end = min(budget, g_start + gtiles_per_split * g_per_tile);
                    smem.w0_meta[0] = g_start;
                    smem.w0_meta[1] = 0;
                    smem.w0_meta[4] = g_end;
                } else {
                    const int first = (window > 0) ? max(0, pos_q + 1 - window) : 0;
                    const int total = max(0, pos_q - first + 1);
                    const int n_tiles = (total + Q1H32_BN - 1) / Q1H32_BN;
                    const int tiles_per_split = (n_tiles + splits - 1) / splits;
                    const int split_start = first + s * tiles_per_split * Q1H32_BN;
                    const int split_end = min(pos_q + 1, split_start + tiles_per_split * Q1H32_BN);
                    smem.w0_meta[0] = split_start;
                    smem.w0_meta[1] =
                        (window > 0 && split_start < split_end) ? (split_start % window) : 0;
                    smem.w0_meta[4] = split_end;
                }
            }
            __syncwarp();
        }
    }

    // Output accumulator O[16, 128] for this warp's 128-dim latent slice (64 float regs).
    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    auto fill_tile_slots = [&](int s_buf) {
        const int tid = static_cast<int>(threadIdx.x);
        if ((tid >> 5) != 0) {
            return;
        }
        const int lane = tid & 31;
        const bool use_groups = (smem.w0_meta[2] != 0);
        const int end_bound = smem.w0_meta[4];
        if (use_groups) {
            const int own_group = smem.w0_meta[3];
            const int pos_q = smem.w0_meta[5];
            const int local_q = smem.w0_meta[7];
            const int* grp_base = IsBatched
                ? reinterpret_cast<const int*>(smem.dyn_ptrs[3])
                : groups_direct;
            const int* q_groups = grp_base + size_t(local_q) * size_t(budget);
            int g_cursor = smem.w0_meta[0];
            int slot_val = -1;
            bool any_valid = false;
            while (g_cursor < end_bound) {
                const int g_idx = g_cursor + lane;
                const int g_raw = (lane < (Q1H32_BN / pool) && g_idx < end_bound)
                    ? q_groups[g_idx]
                    : -1;
                const int g = __shfl_sync(0xffffffffu, g_raw, lane >> 2);
                int slot = -1;
                if (lane < Q1H32_BN && g >= 0 && g <= own_group) {
                    const int pos = (g << 2) + (lane & 3);
                    if (pos <= pos_q) {
                        slot = pos;
                    }
                }
                g_cursor += (Q1H32_BN / pool);
                if (__any_sync(0xffffffffu, slot >= 0)) {
                    slot_val = slot;
                    any_valid = true;
                    break;
                }
            }
            if (lane < Q1H32_BN) {
                smem.slot[s_buf][lane] = slot_val;
            }
            if (lane == 0) {
                smem.w0_meta[0] = g_cursor;
                smem.tile_valid[s_buf] = any_valid ? 1 : 0;
            }
        } else {
            const int cur_slot = smem.w0_meta[0];
            if (lane < Q1H32_BN) {
                const int pos = cur_slot + lane;
                smem.slot[s_buf][lane] = (pos < end_bound) ? pos : -1;
            }
            if (lane == 0) {
                smem.tile_valid[s_buf] = (cur_slot < end_bound) ? 1 : 0;
                smem.w0_meta[0] = cur_slot + Q1H32_BN;
                if (window > 0 && ((window & (window - 1)) != 0)) {
                    int rb = smem.w0_meta[1];
                    smem.ring_base[s_buf] = rb;
                    rb += Q1H32_BN;
                    while (rb >= window) {
                        rb -= window;
                    }
                    smem.w0_meta[1] = rb;
                }
            }
        }
    };

    // Cooperative 8-warp BN=16 KV loader: each warp copies 2 KV rows (warp, warp + 8).
    // Since (warp + 8) & 7 == warp, both rows share the exact XOR swizzle `warp`.
    auto issue_kv_load = [&](int kv_buf, int s_buf) {
        const int tid = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const bf16* old_ptr = IsBatched
            ? reinterpret_cast<const bf16*>(smem.dyn_ptrs[0])
            : old_direct;
        const int* pages_ptr = IsBatched
            ? reinterpret_cast<const int*>(smem.dyn_ptrs[1])
            : pages_direct;
        const bf16* chunk_ptr = IsBatched
            ? reinterpret_cast<const bf16*>(smem.dyn_ptrs[2])
            : chunk_direct;
        const int kv_past = smem.w0_meta[6];
        const bool win_pow2 = (window > 0) && ((window & (window - 1)) == 0);
        const int win_mask = window - 1;
        const int ring_base = (window > 0 && !win_pow2) ? smem.ring_base[s_buf] : 0;
#pragma unroll 1
        for (int iter = 0; iter < 2; ++iter) {
            const int r = warp + iter * Q1H32_WARPS;
            const int slot = smem.slot[s_buf][r];
            const bool valid = (slot >= 0);
            const bf16* src_row = chunk_ptr;
            if (valid) {
                if (slot >= kv_past) {
                    src_row = chunk_ptr + size_t(slot - kv_past) * packed;
                } else if (window > 0) {
                    int ring_idx;
                    if (win_pow2) {
                        ring_idx = slot & win_mask;
                    } else {
                        ring_idx = ring_base + r;
                        while (ring_idx >= window) {
                            ring_idx -= window;
                        }
                    }
                    src_row = old_ptr + size_t(ring_idx) * packed;
                } else {
                    const int page = pages_ptr[slot >> 6];
                    const int in_page = slot & (page_rows - 1);
                    src_row = old_ptr + (size_t(page) * size_t(page_stride_rows) + size_t(in_page)) * packed;
                }
            }

            const int c0 = lane;
            const int swiz0 = c0 ^ warp;
            cp_async_cg_16_zfill(
                smem_u32(smem.k_lat[kv_buf] + r * rank + swiz0 * 8),
                src_row + c0 * 8,
                valid);

            const int c1 = 32 + lane;
            const int swiz1 = c1 ^ warp;
            cp_async_cg_16_zfill(
                smem_u32(smem.k_lat[kv_buf] + r * rank + swiz1 * 8),
                src_row + c1 * 8,
                valid);

            if (lane < 8) {
                const int swiz_r = lane ^ warp;
                cp_async_cg_16_zfill(
                    smem_u32(smem.k_rope[kv_buf] + r * rope + swiz_r * 8),
                    src_row + rank + lane * 8,
                    valid);
            }
        }
        cp_async_commit();
    };

    // Prologue: populate tile 0 slots, kick off stage-0 cp.async, and overlap tile 1 slot fill.
    fill_tile_slots(0);
    __syncthreads();

    if (smem.tile_valid[0] != 0) {
        issue_kv_load(0, 0);
        fill_tile_slots(1);
        __syncthreads();

        // Single packed state register: bit 0 = kv_curr, bits [2:1]=s_curr, [4:3]=s_next, [6:5]=s_next2.
        uint32_t pipe_state = (0u) | (0u << 1) | (1u << 3) | (2u << 5);

        while (true) {
            const int kv_curr = static_cast<int>(pipe_state & 1u);
            const int kv_next = kv_curr ^ 1;
            const int s_curr = static_cast<int>((pipe_state >> 1) & 3u);
            const int s_next = static_cast<int>((pipe_state >> 3) & 3u);
            const int s_next2 = static_cast<int>((pipe_state >> 5) & 3u);
            const bool has_next = (smem.tile_valid[s_next] != 0);

            // 1. Issue tile `next` cp.async into smem[kv_next], overlap warp-0 `s_next2` slot lookup
            // behind in-flight HBM wait, then wait for tile `curr`.
            if (has_next) {
                issue_kv_load(kv_next, s_next);
                fill_tile_slots(s_next2);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int m_grp = warp >> 2;
            const int d_grp = warp & 3;
            const int d_base = d_grp * Q1H32_D_PER_WARP;

            // 2. Partial Q @ K^T via SM80 Tensor Core MMA: [16, 128] x [128, 16] + [16, 16] x [16, 16] -> [16, 16].
            {
                const int ld_mat = lane >> 3;
                const int ld_row = lane & 7;
                const int r0 = lane >> 2;
                const int r1 = r0 + 8;
                const int tid_g = lane & 3;
                const int k_row_qk = ((ld_mat >> 1) * 8) + ld_row;
                const int k_row_swiz = k_row_qk & 7;
                const int swiz_rope_chunk = (((d_grp * 16) >> 3) + (ld_mat & 1)) ^ k_row_swiz;

                float s_acc[2][4];
                s_acc[0][0] = 0.0f; s_acc[0][1] = 0.0f; s_acc[0][2] = 0.0f; s_acc[0][3] = 0.0f;
                s_acc[1][0] = 0.0f; s_acc[1][1] = 0.0f; s_acc[1][2] = 0.0f; s_acc[1][3] = 0.0f;

                {
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4(
                        b0_0, b1_0, b0_1, b1_1,
                        smem_u32(smem.k_rope[kv_curr] + k_row_qk * rope + swiz_rope_chunk * 8));
                    mma_m16n8k16_bf16(s_acc[0], qr_reg, b0_0, b1_0);
                    mma_m16n8k16_bf16(s_acc[1], qr_reg, b0_1, b1_1);
                }

                const uint32_t k_lat_base =
                    smem_u32(smem.k_lat[kv_curr] + k_row_qk * rank + d_base);
                const uint32_t k_offs[4] = {
                    (((0u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                    (((2u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                    (((4u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                    (((6u + (ld_mat & 1)) ^ k_row_swiz) << 4),
                };

                // Paired LDSM + 4x HMMA: issue both [addr] and [addr+128] back-to-back.
#pragma unroll
                for (int kp = 0; kp < 4; ++kp) {
                    const uint32_t k_addr = k_lat_base + k_offs[kp];
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                    ldmatrix_x4(a0, a1, a2, a3, k_addr);
                    ldmatrix_x4(c0, c1, c2, c3, k_addr + 128u);
                    mma_m16n8k16_bf16(s_acc[0], q_reg[kp], a0, a1);
                    mma_m16n8k16_bf16(s_acc[1], q_reg[kp], a2, a3);
                    mma_m16n8k16_bf16(s_acc[0], q_reg[kp + 4], c0, c1);
                    mma_m16n8k16_bf16(s_acc[1], q_reg[kp + 4], c2, c3);
                }

#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int col_pair = nt * 4 + tid_g;
                    const int swiz0 = col_pair ^ ((r0 & 2) << 1);
                    const int swiz1 = col_pair ^ ((r1 & 2) << 1);
                    *reinterpret_cast<float2*>(&smem.scores[m_grp][d_grp][r0][swiz0 * 2]) =
                        make_float2(s_acc[nt][0], s_acc[nt][1]);
                    *reinterpret_cast<float2*>(&smem.scores[m_grp][d_grp][r1][swiz1 * 2]) =
                        make_float2(s_acc[nt][2], s_acc[nt][3]);
                }
            }
            // Per-M-group 4-warp barrier (128 threads): publishes scores[m_grp].
            head_group_sync(m_grp);

            // 3. Parallel 4-warp score reduction + 2-row-per-warp 16-lane online FlashAttention-2 softmax.
            {
                const int h_base = static_cast<int>(blockIdx.y) * Q1H32_BH + m_grp * Q1H32_BM;
                const int sub_row = lane >> 4;   // 0 or 1
                const int k_lane = lane & 15;    // 0..15
                const bool valid_k = (smem.slot[s_curr][k_lane] >= 0);
                const int col_pair_sm = k_lane >> 1;
                const int col_sub_sm = k_lane & 1;

#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int h_local = d_grp * 4 + pair * 2 + sub_row;
                    const bool valid = valid_k && (h_base + h_local < heads);
                    const int swiz_c = ((col_pair_sm ^ ((h_local & 2) << 1)) << 1) | col_sub_sm;
                    const float* sc = &smem.scores[m_grp][0][h_local][swiz_c];
                    const float dot =
                        (sc[0 * 256] + sc[2 * 256]) + (sc[1 * 256] + sc[3 * 256]);
                    const float score = valid ? (dot * attn_scale_log2) : -CUDART_INF_F;
                    const float tile_max = warp_reduce_max_16(score);
                    const float prev_max = smem.row_max[m_grp][h_local];
                    const float next_max = fmaxf(prev_max, tile_max);
                    const float alpha = (next_max > prev_max)
                        ? ((prev_max == -CUDART_INF_F) ? 0.0f : fast_exp2f(prev_max - next_max))
                        : 1.0f;
                    const float prob = valid ? fast_exp2f(score - next_max) : 0.0f;
                    const float tile_sum = warp_reduce_sum_16(prob);

                    bf16 p_bf16 = rounded(prob);
                    smem.p[m_grp][h_local][k_lane] = *reinterpret_cast<const uint16_t*>(&p_bf16);
                    if (k_lane == 0) {
                        smem.alpha[m_grp][h_local] = alpha;
                        smem.row_max[m_grp][h_local] = next_max;
                        smem.row_den[m_grp][h_local] =
                            fmaf(smem.row_den[m_grp][h_local], alpha, tile_sum);
                    }
                }
            }
            // Per-M-group 4-warp barrier (128 threads): publishes p[m_grp], alpha[m_grp], row_max/den.
            head_group_sync(m_grp);

            // 4. Rescale O accumulators (skipping exact 1.0f halves) and single-step P @ V:
            // O[16, 128] += P[16, 16] @ K_lat[16, 128] via SM80 Tensor Core MMA.
            {
                const int r0 = lane >> 2;
                const float a0 = smem.alpha[m_grp][r0];
                if (__any_sync(0xffffffffu, a0 != 1.0f)) {
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        o_acc[nt][0] *= a0;
                        o_acc[nt][1] *= a0;
                    }
                }
                const float a1 = smem.alpha[m_grp][r0 + 8];
                if (__any_sync(0xffffffffu, a1 != 1.0f)) {
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        o_acc[nt][2] *= a1;
                        o_acc[nt][3] *= a1;
                    }
                }

                const int ld_mat = lane >> 3;
                const int ld_row = lane & 7;
                const int p_row_pv = (ld_mat & 1) * 8 + ld_row;
                const int p_col_pv = (ld_mat >> 1) * 8;
                const int v_row_pv_swiz = p_row_pv & 7;

                uint32_t p_reg[4];
                ldmatrix_x4(
                    p_reg[0], p_reg[1], p_reg[2], p_reg[3],
                    smem_u32(&smem.p[m_grp][p_row_pv][p_col_pv]));

                const uint32_t v_lat_base =
                    smem_u32(smem.k_lat[kv_curr] + p_row_pv * rank + d_base);
                const uint32_t v_offs[4] = {
                    (((0u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                    (((2u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                    (((4u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                    (((6u + (ld_mat >> 1)) ^ v_row_pv_swiz) << 4),
                };

                // Paired LDSM.MT88 + 4x HMMA across 4 independent O accumulators.
#pragma unroll
                for (int vp = 0; vp < 4; ++vp) {
                    const uint32_t v_addr = v_lat_base + v_offs[vp];
                    uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
                    ldmatrix_x4_trans(a0, a1, a2, a3, v_addr);
                    ldmatrix_x4_trans(c0, c1, c2, c3, v_addr + 128u);
                    mma_m16n8k16_bf16(o_acc[vp * 2 + 0], p_reg, a0, a1);
                    mma_m16n8k16_bf16(o_acc[vp * 2 + 1], p_reg, a2, a3);
                    mma_m16n8k16_bf16(o_acc[(vp + 4) * 2 + 0], p_reg, c0, c1);
                    mma_m16n8k16_bf16(o_acc[(vp + 4) * 2 + 1], p_reg, c2, c3);
                }
            }

            // Ensure all warps finish reading k_lat[kv_curr] & slot[s_curr] before the next
            // iteration overwrites them. Also publishes final row_max & row_den to epilogue.
            __syncthreads();
            if (!has_next) {
                break;
            }
            pipe_state =
                static_cast<uint32_t>(kv_next) |
                (static_cast<uint32_t>(s_next) << 1) |
                (static_cast<uint32_t>(s_next2) << 3) |
                (static_cast<uint32_t>(s_curr) << 5);
        }
    }

    // Epilogue: write unnormalized FP32 partial_out[global_q, h, s, 512],
    // natural-log partial_max[global_q, h, s], and partial_den[global_q, h, s].
    const int global_q = static_cast<int>(blockIdx.x);
    const int h0 = static_cast<int>(blockIdx.y) * Q1H32_BH;
    const int s = static_cast<int>(blockIdx.z);
    const int splits = static_cast<int>(gridDim.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_grp = warp >> 2;
    const int d_grp = warp & 3;
    const int h_base = h0 + m_grp * Q1H32_BM;
    const int d_base = d_grp * Q1H32_D_PER_WARP;

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int tid_g = lane & 3;
    const int h_r0 = h_base + r0;
    const int h_r1 = h_base + r1;
    const bool valid_h0 = (h_r0 < heads);
    const bool valid_h1 = (h_r1 < heads);

    const size_t out_row0 = valid_h0
        ? (((size_t(global_q) * size_t(heads) + size_t(h_r0)) * size_t(splits) + size_t(s)) * rank)
        : 0u;
    const size_t out_row1 = valid_h1
        ? (((size_t(global_q) * size_t(heads) + size_t(h_r1)) * size_t(splits) + size_t(s)) * rank)
        : 0u;

#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int d = d_base + nt * 8 + 2 * tid_g;
        if (valid_h0) {
            *reinterpret_cast<float2*>(partial_out + out_row0 + d) =
                make_float2(o_acc[nt][0], o_acc[nt][1]);
        }
        if (valid_h1) {
            *reinterpret_cast<float2*>(partial_out + out_row1 + d) =
                make_float2(o_acc[nt][2], o_acc[nt][3]);
        }
    }

    if (d_grp == 0 && lane < Q1H32_BM) {
        const int h_out = h_base + lane;
        if (h_out < heads) {
            const size_t split_idx =
                (size_t(global_q) * size_t(heads) + size_t(h_out)) * size_t(splits) + size_t(s);
            const float dn = smem.row_den[m_grp][lane];
            const float mx = smem.row_max[m_grp][lane];
            partial_max[split_idx] = (dn > 0.0f) ? (mx * ln2) : -CUDART_INF_F;
            partial_den[split_idx] = dn;
        }
    }
}

}  // namespace

// 16. hy4_mla_absorbed_q1h32_split_fast
// Head-packed (Q=1, BH=32) HMMA.16816 Tensor-Core Split-KV Absorbed FlashMLA-Decode.
// Grid: (Q, ceil(H/32), splits), Block: 256 threads (8 warps), static smem = 47,264 B (<= 48 KiB),
// <= 128 regs/thread, 0 spills, 2 CTAs/SM occupancy on SM80.
// Output layout [Q, H, splits] feeds hy4_mla_absorbed_split_merge directly with zero changes.
extern "C" __global__ __launch_bounds__(Q1H32_THREADS, 2) void hy4_mla_absorbed_q1h32_split_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    int past,
    int window,
    int budget,
    int page_stride_rows,
    int heads) {
    run_mla_absorbed_q1h32_split<false>(
        query, absorbed,
        old, pages, chunk, groups,
        nullptr, nullptr, nullptr, nullptr,
        partial_out, partial_max, partial_den,
        past, nullptr, nullptr, nullptr,
        window, budget, page_stride_rows, heads, 0);
}

// 16b. hy4_mla_absorbed_q1h32_split_meta_fast
// Zero-recapture CUDA-Graph variant of hy4_mla_absorbed_q1h32_split_fast reading past = past_ptr[0]
// on GPU. Grid: (Q, ceil(H/32), splits), Block: 256 threads (8 warps).
extern "C" __global__ __launch_bounds__(Q1H32_THREADS, 2) void hy4_mla_absorbed_q1h32_split_meta_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ old,
    const int* __restrict__ pages,
    const bf16* __restrict__ chunk,
    const int* __restrict__ groups,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    const int32_t* __restrict__ past_ptr,
    int window,
    int budget,
    int page_stride_rows,
    int heads) {
    const int past = past_ptr[0];
    run_mla_absorbed_q1h32_split<false>(
        query, absorbed,
        old, pages, chunk, groups,
        nullptr, nullptr, nullptr, nullptr,
        partial_out, partial_max, partial_den,
        past, nullptr, nullptr, nullptr,
        window, budget, page_stride_rows, heads, 0);
}

// 16c. hy4_mla_absorbed_q1h32_batch_split_meta_fast
// Batched continuous-batching head-packed HMMA.16816 Split-KV Absorbed FlashMLA-Decode.
// Handles uniform decode batches (row_cnt=1) and variable-length batched short-prompt prefill
// seamlessly in one launch. Grid: (total_rows, ceil(H/32), splits), Block: 256 threads (8 warps).
// Output layout [total_rows, H, splits] feeds hy4_mla_absorbed_split_merge directly.
extern "C" __global__ __launch_bounds__(Q1H32_THREADS, 2) void hy4_mla_absorbed_q1h32_batch_split_meta_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const uint64_t* __restrict__ kv_ptrs,
    const uint64_t* __restrict__ page_ptrs,
    const uint64_t* __restrict__ chunk_ptrs,
    const uint64_t* __restrict__ group_ptrs,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    const int32_t* __restrict__ past_arr,
    const int32_t* __restrict__ row_off_arr,
    const int32_t* __restrict__ row_cnt_arr,
    int window,
    int budget,
    int page_stride_rows,
    int heads,
    int batch_slots) {
    run_mla_absorbed_q1h32_split<true>(
        query, absorbed,
        nullptr, nullptr, nullptr, nullptr,
        kv_ptrs, page_ptrs, chunk_ptrs, group_ptrs,
        partial_out, partial_max, partial_den,
        0, past_arr, row_off_arr, row_cnt_arr,
        window, budget, page_stride_rows, heads, batch_slots);
}
