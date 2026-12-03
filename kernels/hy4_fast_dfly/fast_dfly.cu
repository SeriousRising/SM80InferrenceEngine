#include "fast_dfly.cuh"

using namespace hy4_fast_dfly;

// 1. hy4_dfly_absorb_q_fast
// Computes q_absorbed[q, h, l] = sum_{d=0..191} fp32(query[q, h, d]) * fp32(kv_b[h * 448 + d, l]).
// Grid: (Q, H, 8) -> for DFly2 (6, 32, 8) = 1,536 CTAs, Block: 128 threads (4 warps).
// Each CTA owns 64 contiguous latent dims (128B full cache line per W_UK row).
// 8 lanes per row issue coalesced uint4 loads (8 BF16s = 16B each -> 128B/row);
// 16 parallel K-lanes loop 12 iterations across d=0..191 while reading cached q_s[192].
extern "C" __global__ __launch_bounds__(threads) void hy4_dfly_absorb_q_fast(
    const bf16* __restrict__ query,
    const bf16* __restrict__ kv_b,
    float* __restrict__ absorbed) {
    const int q = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (int(blockIdx.z) >= 8) return;

    const size_t qh_row = size_t(q) * gridDim.y + h;

    __shared__ float q_s[nope];
    __shared__ float red[warps][64];

    // Cooperative vectorized load of query[q, h, 0..191] (24 uint4s = 384B).
    if (tid < nope / 8) {
        const uint4* q_vec = reinterpret_cast<const uint4*>(query + qh_row * q_width);
        uint4 raw = q_vec[tid];
        float2 p0 = unpack_bf16x2(raw.x);
        float2 p1 = unpack_bf16x2(raw.y);
        float2 p2 = unpack_bf16x2(raw.z);
        float2 p3 = unpack_bf16x2(raw.w);
        int base = tid * 8;
        q_s[base + 0] = p0.x;
        q_s[base + 1] = p0.y;
        q_s[base + 2] = p1.x;
        q_s[base + 3] = p1.y;
        q_s[base + 4] = p2.x;
        q_s[base + 5] = p2.y;
        q_s[base + 6] = p3.x;
        q_s[base + 7] = p3.y;
    }
    __syncthreads();

    const int col_vec = tid & 7;     // 0..7 -> 8 latent dims each (64 total = 128B)
    const int k_lane = tid >> 3;     // 0..15 -> 16 parallel d slices across 192
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bf16* w_base = kv_b + size_t(h) * expanded * rank + col_vec * 8;

    for (int chunk = int(blockIdx.z); chunk < 8; chunk += int(gridDim.z)) {
        const int l0 = chunk * 64;
        const bf16* w_head = w_base + l0;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

#pragma unroll
        for (int d = k_lane; d < nope; d += 16) {
            uint4 w_raw = *reinterpret_cast<const uint4*>(w_head + size_t(d) * rank);
            float qv = q_s[d];
            float2 w0 = unpack_bf16x2(w_raw.x);
            float2 w1 = unpack_bf16x2(w_raw.y);
            float2 w2 = unpack_bf16x2(w_raw.z);
            float2 w3 = unpack_bf16x2(w_raw.w);
            acc0 = fmaf(qv, w0.x, acc0);
            acc1 = fmaf(qv, w0.y, acc1);
            acc2 = fmaf(qv, w1.x, acc2);
            acc3 = fmaf(qv, w1.y, acc3);
            acc4 = fmaf(qv, w2.x, acc4);
            acc5 = fmaf(qv, w2.y, acc5);
            acc6 = fmaf(qv, w3.x, acc6);
            acc7 = fmaf(qv, w3.y, acc7);
        }

        // Intra-warp reduction across the 4 k_lanes sharing each col_vec (stride 8 in lane).
#pragma unroll
        for (int off = 16; off >= 8; off >>= 1) {
            acc0 += __shfl_down_sync(0xffffffffu, acc0, off);
            acc1 += __shfl_down_sync(0xffffffffu, acc1, off);
            acc2 += __shfl_down_sync(0xffffffffu, acc2, off);
            acc3 += __shfl_down_sync(0xffffffffu, acc3, off);
            acc4 += __shfl_down_sync(0xffffffffu, acc4, off);
            acc5 += __shfl_down_sync(0xffffffffu, acc5, off);
            acc6 += __shfl_down_sync(0xffffffffu, acc6, off);
            acc7 += __shfl_down_sync(0xffffffffu, acc7, off);
        }

        if (lane < 8) {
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

        if (tid < 64) {
            absorbed[qh_row * rank + l0 + tid] =
                red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
        }
        if (chunk + int(gridDim.z) < 8) __syncthreads();
    }
}

namespace {

__device__ __forceinline__ void run_dfly_mla_absorbed_split(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ latent,
    const bf16* __restrict__ rotary,
    const int* __restrict__ selected_count,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    int upper) {
    const int q = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const int s = int(blockIdx.z);
    const int H = int(gridDim.y);
    const int splits = int(gridDim.z);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t qh_row = size_t(q) * H + h;
    const size_t split_idx = qh_row * splits + s;

    const int past = *selected_count;
    if (past < 0 || past > upper) {
        *reinterpret_cast<float4*>(partial_out + split_idx * rank + tid * 4) =
            make_float4(CUDART_NAN_F, CUDART_NAN_F, CUDART_NAN_F, CUDART_NAN_F);
        if (tid == 0) {
            partial_max[split_idx] = CUDART_NAN_F;
            partial_den[split_idx] = CUDART_NAN_F;
        }
        return;
    }

    // 4-warp zero-barrier-in-loop Split-KV: cooperatively stage absorbed[qh_row, 0..511] once into
    // bank-conflict-free sh_q[4][32] (2 KiB, shared by all 4 warps), then each warp independently
    // runs a 1-warp 2-token pipelined pass over 1/4 of this split's visible KV rows via coalesced
    // LDG.E.128 (512B/warp) + SHFL.BFLY + MUFU.EX2, and merges all 4 warps in ONE epilogue barrier.
    __shared__ alignas(16) float4 sh_q[4][32];
    {
        const float4 qv = __ldg(reinterpret_cast<const float4*>(absorbed + qh_row * rank + tid * 4));
        const int p_half = tid >> 6;         // 0: 0..255, 1: 256..511
        const int p_lane = (tid >> 1) & 31;  // 0..31
        const int p_chunk = tid & 1;         // 0: +0..3, 1: +4..7
        sh_q[p_half * 2 + p_chunk][p_lane] = qv;
    }
    __syncthreads();

    const int lo_off = lane * 8;
    const int hi_off = 256 + lane * 8;
    const int r_off = lane * 2;

    const unsigned int qr_raw =
        __ldg(reinterpret_cast<const unsigned int*>(query + qh_row * q_width + nope + r_off));

    float peak = -CUDART_INF_F;
    float den = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    auto dot_16 = [&](const uint4& k_lo, const uint4& k_hi, unsigned int kr_raw) -> float {
        const float2 qr = unpack_bf16x2(qr_raw);
        const float2 kr = unpack_bf16x2(kr_raw);
        float dot = fmaf(qr.x, kr.x, qr.y * kr.y);
        {
            const float4 q0 = sh_q[0][lane];
            const float2 p0 = unpack_bf16x2(k_lo.x);
            const float2 p1 = unpack_bf16x2(k_lo.y);
            dot = fmaf(q0.w, p1.y, fmaf(q0.z, p1.x, fmaf(q0.y, p0.y, fmaf(q0.x, p0.x, dot))));
        }
        {
            const float4 q1 = sh_q[1][lane];
            const float2 p0 = unpack_bf16x2(k_lo.z);
            const float2 p1 = unpack_bf16x2(k_lo.w);
            dot = fmaf(q1.w, p1.y, fmaf(q1.z, p1.x, fmaf(q1.y, p0.y, fmaf(q1.x, p0.x, dot))));
        }
        {
            const float4 q2 = sh_q[2][lane];
            const float2 p0 = unpack_bf16x2(k_hi.x);
            const float2 p1 = unpack_bf16x2(k_hi.y);
            dot = fmaf(q2.w, p1.y, fmaf(q2.z, p1.x, fmaf(q2.y, p0.y, fmaf(q2.x, p0.x, dot))));
        }
        {
            const float4 q3 = sh_q[3][lane];
            const float2 p0 = unpack_bf16x2(k_hi.z);
            const float2 p1 = unpack_bf16x2(k_hi.w);
            dot = fmaf(q3.w, p1.y, fmaf(q3.z, p1.x, fmaf(q3.y, p0.y, fmaf(q3.x, p0.x, dot))));
        }
        return dot;
    };

    auto accum_16 = [&](float w, const uint4& k_lo, const uint4& k_hi) {
        {
            const float2 p = unpack_bf16x2_prmt(k_lo.x);
            a0 = fmaf(w, p.x, a0);
            a1 = fmaf(w, p.y, a1);
        }
        {
            const float2 p = unpack_bf16x2_prmt(k_lo.y);
            a2 = fmaf(w, p.x, a2);
            a3 = fmaf(w, p.y, a3);
        }
        {
            const float2 p = unpack_bf16x2_prmt(k_lo.z);
            a4 = fmaf(w, p.x, a4);
            a5 = fmaf(w, p.y, a5);
        }
        {
            const float2 p = unpack_bf16x2_prmt(k_lo.w);
            a6 = fmaf(w, p.x, a6);
            a7 = fmaf(w, p.y, a7);
        }
        {
            const float2 p = unpack_bf16x2_prmt(k_hi.x);
            a8 = fmaf(w, p.x, a8);
            a9 = fmaf(w, p.y, a9);
        }
        {
            const float2 p = unpack_bf16x2_prmt(k_hi.y);
            a10 = fmaf(w, p.x, a10);
            a11 = fmaf(w, p.y, a11);
        }
        {
            const float2 p = unpack_bf16x2_prmt(k_hi.z);
            a12 = fmaf(w, p.x, a12);
            a13 = fmaf(w, p.y, a13);
        }
        {
            const float2 p = unpack_bf16x2_prmt(k_hi.w);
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

    auto step_one = [&](const bf16* kl, const bf16* kr) {
        const uint4 k_lo = __ldg(reinterpret_cast<const uint4*>(kl + lo_off));
        const uint4 k_hi = __ldg(reinterpret_cast<const uint4*>(kl + hi_off));
        const unsigned int kr_raw = __ldg(reinterpret_cast<const unsigned int*>(kr + r_off));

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

    auto step_two = [&](const bf16* kl0, const bf16* kr0, const bf16* kl1, const bf16* kr1) {
        const uint4 k0_lo = __ldg(reinterpret_cast<const uint4*>(kl0 + lo_off));
        const uint4 k0_hi = __ldg(reinterpret_cast<const uint4*>(kl0 + hi_off));
        const unsigned int r0 = __ldg(reinterpret_cast<const unsigned int*>(kr0 + r_off));
        const uint4 k1_lo = __ldg(reinterpret_cast<const uint4*>(kl1 + lo_off));
        const uint4 k1_hi = __ldg(reinterpret_cast<const uint4*>(kl1 + hi_off));
        const unsigned int r1 = __ldg(reinterpret_cast<const unsigned int*>(kr1 + r_off));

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

    const int used = past + q + 1;
    const int per_split = (used + splits - 1) / splits;
    const int start = s * per_split;
    const int end = min(used, start + per_split);
    const int span = max(0, end - start);
    const int w_per = (span + warps - 1) >> 2;
    const int w_lo = start + warp * w_per;
    const int w_hi = min(end, w_lo + w_per);

    if (w_lo < w_hi) {
        // Hoist the two contiguous segments: [w_lo, min(w_hi, past)) and [max(w_lo, past), w_hi).
        const int seg0_end = min(w_hi, past);
        const int cnt0 = max(0, seg0_end - w_lo);
        const int seg1_start = max(w_lo, past);
        const int cnt1 = max(0, w_hi - seg1_start);

#pragma unroll 1
        for (int seg = 0; seg < 2; ++seg) {
            const int seg_cnt = (seg == 0) ? cnt0 : cnt1;
            if (seg_cnt <= 0) continue;
            const int pos0 = (seg == 0) ? w_lo : (upper + seg1_start - past);
            const bf16* kl = latent + size_t(pos0) * rank;
            const bf16* kr = rotary + size_t(pos0) * rope;

            const int n2 = seg_cnt >> 1;
#pragma unroll 1
            for (int t = 0; t < n2; ++t, kl += 2 * rank, kr += 2 * rope) {
                step_two(kl, kr, kl + rank, kr + rope);
            }
            if (seg_cnt & 1) {
                step_one(kl, kr);
            }
        }
    }

    // Single epilogue __syncthreads() to merge all 4 warps' partials into split_idx.
    __shared__ alignas(16) float sh_acc[warps][rank];
    __shared__ float sh_peak[warps];
    __shared__ float sh_den[warps];

    float* w_dst = &sh_acc[warp][lo_off];
    *reinterpret_cast<float4*>(w_dst) = make_float4(a0, a1, a2, a3);
    *reinterpret_cast<float4*>(w_dst + 4) = make_float4(a4, a5, a6, a7);
    *reinterpret_cast<float4*>(w_dst + 256) = make_float4(a8, a9, a10, a11);
    *reinterpret_cast<float4*>(w_dst + 260) = make_float4(a12, a13, a14, a15);
    if (lane == 0) {
        sh_peak[warp] = peak;
        sh_den[warp] = den;
    }
    __syncthreads();

    float g_peak = -CUDART_INF_F;
#pragma unroll
    for (int w = 0; w < warps; ++w) {
        if (sh_den[w] > 0.0f) {
            g_peak = fmaxf(g_peak, sh_peak[w]);
        }
    }
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    float g_den = 0.0f;
#pragma unroll
    for (int w = 0; w < warps; ++w) {
        const float dw = sh_den[w];
        if (dw > 0.0f) {
            const float sc = fast_exp2f(sh_peak[w] - g_peak);
            const float4 p = *reinterpret_cast<const float4*>(&sh_acc[w][tid * 4]);
            m0 = fmaf(sc, p.x, m0);
            m1 = fmaf(sc, p.y, m1);
            m2 = fmaf(sc, p.z, m2);
            m3 = fmaf(sc, p.w, m3);
            g_den = fmaf(dw, sc, g_den);
        }
    }

    *reinterpret_cast<float4*>(partial_out + split_idx * rank + tid * 4) =
        make_float4(m0, m1, m2, m3);
    if (tid == 0) {
        partial_max[split_idx] = (g_den > 0.0f) ? (g_peak * ln2) : -CUDART_INF_F;
        partial_den[split_idx] = g_den;
    }
}

}  // namespace

// 2. hy4_dfly_mla_absorbed_split
// Split-KV absorbed MLA directly on DFly2's gathered latent[rows, 512] and rotary[rows, 64]
// buffers (eliminating kv_b_proj expansion of s.expanded [rows, 32, 448]).
// Matches runtime/src/hy4_dfly/device.cu:dfly_attention visible-row mapping:
//   past = *selected_count; if (past < 0 || past > upper) -> NaN sentinel;
//   used = past + q + 1; for i in 0..used: pos = (i < past) ? i : (upper + i - past).
// Grid: (Q, H, splits) -> for DFly2 (6, 32, splits) with splits in 1..=8, Block: 128 threads.
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_dfly_mla_absorbed_split(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ latent,
    const bf16* __restrict__ rotary,
    const int* __restrict__ selected_count,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    int upper) {
    run_dfly_mla_absorbed_split(
        query, absorbed, latent, rotary, selected_count,
        partial_out, partial_max, partial_den, upper);
}

// 2b. hy4_dfly_mla_absorbed_split_meta_fast
// Zero-recapture CUDA-Graph variant of hy4_dfly_mla_absorbed_split.
// Reads upper = min(upper_ptr[0], max_selected) on GPU so either upper (= min(prefix.len, 2048))
// or raw prefix.len (past) can be passed via device metadata across all decode steps in ONE graph.
// Grid: (Q, H, splits) -> for DFly2 (6, 32, splits) with fixed splits (e.g. 8), Block: 128 threads.
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_dfly_mla_absorbed_split_meta_fast(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ latent,
    const bf16* __restrict__ rotary,
    const int* __restrict__ selected_count,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    const int32_t* __restrict__ upper_ptr) {
    const int upper = min(upper_ptr[0], max_selected);
    run_dfly_mla_absorbed_split(
        query, absorbed, latent, rotary, selected_count,
        partial_out, partial_max, partial_den, upper);
}

// 3. hy4_dfly_mla_split_merge
// Merges 0..splits-1 partial (max, den, acc) with DFly2's BF16 learnable_sink_param[h],
// writing FP32 context[Q, H, 512].
// Grid: (Q, H, 1) -> for DFly2 (6, 32, 1), Block: 128 threads (4 warps).
// Handles empty splits (partial_den == 0 / -INF peak) without NaN, and propagates NaN when any
// split flags an invalid selected_count (partial_den is NaN or < 0).
extern "C" __global__ __launch_bounds__(threads) void hy4_dfly_mla_split_merge(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_max,
    const float* __restrict__ partial_den,
    const bf16* __restrict__ sinks,
    float* __restrict__ context,
    int splits) {
    const int q = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t qh_row = size_t(q) * gridDim.y + h;
    const size_t meta_base = qh_row * splits;
    const float sink = fp(sinks[h]);

    __shared__ float s_peak;
    __shared__ int s_invalid;
    __shared__ float s_scale[64];

    // Step 1: global peak across fp(sinks[h]) and all non-empty splits, plus invalid check.
    if (tid < 32) {
        int local_invalid = 0;
        float local_max = (tid == 0) ? sink : -CUDART_INF_F;
        for (int s = tid; s < splits; s += 32) {
            float dn = partial_den[meta_base + s];
            if (!(dn >= 0.0f)) {
                local_invalid = 1;
            } else if (dn > 0.0f) {
                local_max = fmaxf(local_max, partial_max[meta_base + s]);
            }
        }
        unsigned invalid_mask = __ballot_sync(0xffffffffu, local_invalid != 0);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
        }
        if (tid == 0) {
            s_peak = local_max;
            s_invalid = (invalid_mask != 0) ? 1 : 0;
        }
    }
    __syncthreads();
    if (s_invalid) {
        *reinterpret_cast<float4*>(context + qh_row * rank + tid * 4) =
            make_float4(CUDART_NAN_F, CUDART_NAN_F, CUDART_NAN_F, CUDART_NAN_F);
        return;
    }
    const float global_peak = s_peak;

    // Step 2: accumulate scaled partial_out and total denominator in chunks of up to 64 splits.
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float den_acc = (tid == 0) ? expf(sink - global_peak) : 0.0f;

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

// 4. hy4_dfly_project_v_gated_fast
// Computes output[q, h, v] = gate_value(sum_{l=0..511} context[q, h, l] * fp32(W_UV[h, v, l]), gate).
// Grid: (Q, H, 8) -> for DFly2 (6, 32, 8) = 1,536 CTAs (also supports any gridDim.z >= 1),
// Block: 128 threads (4 warps).
// Caches context[q, h, 0..511] once per CTA in __shared__ float ctx_s[512], holds each lane's
// 16 context elements in registers, and streams W_UV rows with coalesced uint4 loads
// (8 BF16s = 16B/lane -> 256 elements/warp iter -> 2 iterations cover all 512 latent dims).
extern "C" __global__ __launch_bounds__(threads) void hy4_dfly_project_v_gated_fast(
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

    __shared__ alignas(16) float ctx_s[rank];
    *reinterpret_cast<float4*>(&ctx_s[tid * 4]) =
        *reinterpret_cast<const float4*>(context + qh_row * rank + tid * 4);
    __syncthreads();

    // Load this lane's 16 context elements (l = lane*8..+7 and 256+lane*8..+7) once into registers.
    const float4 c0 = *reinterpret_cast<const float4*>(&ctx_s[lane * 8]);
    const float4 c1 = *reinterpret_cast<const float4*>(&ctx_s[lane * 8 + 4]);
    const float4 c2 = *reinterpret_cast<const float4*>(&ctx_s[256 + lane * 8]);
    const float4 c3 = *reinterpret_cast<const float4*>(&ctx_s[256 + lane * 8 + 4]);

    const int dims_per_cta = (value + int(gridDim.z) - 1) / int(gridDim.z);
    const int v_start = int(blockIdx.z) * dims_per_cta;
    const int v_end = min(value, v_start + dims_per_cta);
    const size_t out_base = qh_row * value;

    for (int v = v_start + warp; v < v_end; v += warps) {
        const bf16* w_row = kv_b + (size_t(h) * expanded + nope + v) * rank;
        uint4 w_lo = *reinterpret_cast<const uint4*>(w_row + lane * 8);
        uint4 w_hi = *reinterpret_cast<const uint4*>(w_row + 256 + lane * 8);

        float2 a0 = unpack_bf16x2(w_lo.x);
        float2 a1 = unpack_bf16x2(w_lo.y);
        float2 a2 = unpack_bf16x2(w_lo.z);
        float2 a3 = unpack_bf16x2(w_lo.w);

        float dot = 0.0f;
        dot = fmaf(c0.x, a0.x, dot);
        dot = fmaf(c0.y, a0.y, dot);
        dot = fmaf(c0.z, a1.x, dot);
        dot = fmaf(c0.w, a1.y, dot);
        dot = fmaf(c1.x, a2.x, dot);
        dot = fmaf(c1.y, a2.y, dot);
        dot = fmaf(c1.z, a3.x, dot);
        dot = fmaf(c1.w, a3.y, dot);

        float2 b0 = unpack_bf16x2(w_hi.x);
        float2 b1 = unpack_bf16x2(w_hi.y);
        float2 b2 = unpack_bf16x2(w_hi.z);
        float2 b3 = unpack_bf16x2(w_hi.w);

        dot = fmaf(c2.x, b0.x, dot);
        dot = fmaf(c2.y, b0.y, dot);
        dot = fmaf(c2.z, b1.x, dot);
        dot = fmaf(c2.w, b1.y, dot);
        dot = fmaf(c3.x, b2.x, dot);
        dot = fmaf(c3.y, b2.y, dot);
        dot = fmaf(c3.z, b3.x, dot);
        dot = fmaf(c3.w, b3.y, dot);

        dot = warp_sum(dot);
        if (lane == 0) {
            output[out_base + v] = gate_value(dot, gate, out_base + v);
        }
    }
}

// 5. hy4_dfly_wide_choose_fast
// Parallel single-CTA replacement for scalar dfly_wide_choose (runtime/src/hy4_dfly/sampler_wide.cuh:56).
// Grid: (1, 1, 1), Block: 512 threads (16 warps).
// Coalesced single pass over weights[0..k) in <= 512 contiguous chunks (chunk_size = 256 for k = 120,832,
// aligned double2 loads), block-wide FP64 exclusive/inclusive prefix sum in __shared__, then O(chunk_size)
// exact top_p cutoff and inverse-CDF draw in the single unique boundary chunk.
// Exact same ABI as dfly_wide_choose; zero extra device scratch buffers.
extern "C" __global__ __launch_bounds__(wide_threads) void hy4_dfly_wide_choose_fast(
    const uint64_t* __restrict__ sorted,
    const float* __restrict__ logits,
    double* __restrict__ weights,
    uint64_t* __restrict__ record,
    int slot,
    int n,
    int k,
    float top_p,
    uint64_t seed,
    uint64_t position) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ double s_chunk_sum[wide_threads];
    __shared__ double s_excl[wide_threads];
    __shared__ double s_warp_sum[wide_warps];
    __shared__ double s_warp_pref[wide_warps];
    __shared__ int s_warp_min[wide_warps];
    __shared__ int s_abort;
    __shared__ int s_best;
    __shared__ float s_best_logit;
    __shared__ uint64_t s_start;
    __shared__ double s_total;
    __shared__ int s_count;
    __shared__ double s_mass;
    __shared__ double s_draw;

    // Step 0: Early-exit guard & initial best token (matches dfly_wide_choose:60-66).
    if (tid == 0) {
        int best = dfly_sorted_id(sorted, 0);
        uint64_t start = slot ? record[10 + slot - 1] : 0ULL;
        float best_logit = logits[best];
        int abort = (record[5 + slot] == ~uint64_t(0) || !isfinite(best_logit)) ? 1 : 0;
        if (abort) {
            record[slot] = ~uint64_t(0);
            record[10 + slot] = start;
        }
        s_abort = abort;
        s_best = best;
        s_best_logit = best_logit;
        s_start = start;
    }
    __syncthreads();
    if (s_abort) return;

    // Parallel zero-tie scan when logits[best] == 0.f (matches dfly_wide_choose:67-73).
    if (s_best_logit == 0.0f) {
        int local_best = s_best;
        for (int base = 1; base < n; base += wide_threads) {
            int i = base + tid;
            int id = 0x7fffffff;
            int stop_cand = n;
            if (i < n) {
                id = dfly_sorted_id(sorted, i);
                if (logits[id] != 0.0f) stop_cand = i;
            }
            int stop = block_min_512(stop_cand, s_warp_min);
            if (i < stop) {
                local_best = min(local_best, id);
            }
            if (stop < n) break;
        }
        int final_best = block_min_512(local_best, s_warp_min);
        if (tid == 0) s_best = final_best;
    }
    if (tid == 0) {
        record[5 + slot] = uint64_t(s_best);
    }

    if (k <= 0) {
        if (tid == 0) {
            record[slot] = uint64_t(s_best);
            record[10 + slot] = s_start;
            weights[n] = 0.0;
        }
        return;
    }

    // Step 1: Parallel coalesced pass over weights[0..k) in <= 512 contiguous chunks.
    int chunk_size = (k + wide_threads - 1) / wide_threads;
    if (chunk_size > 16) {
        chunk_size = (chunk_size + 31) & ~31;
    }

    int valid = k;
    if (chunk_size == 1) {
        double w = (tid < k) ? weights[tid] : 0.0;
        int zero_cand = (tid < k && !(w > 0.0)) ? tid : k;
        valid = block_min_512(zero_cand, s_warp_min);
        s_chunk_sum[tid] = (tid < valid) ? w : 0.0;
    } else {
        const bool aligned_d2 =
            ((reinterpret_cast<uintptr_t>(weights) & 15u) == 0u) && ((chunk_size & 63) == 0);
        int warp_first_zero = k;
        for (int s = 0; s < 32; ++s) {
            const int c = (warp << 5) + s;
            const int c_start = c * chunk_size;
            if (c_start >= k) {
                if (lane == 0) s_chunk_sum[c] = 0.0;
                continue;
            }
            const int c_end = min(k, c_start + chunk_size);
            double local_sum = 0.0;
            int local_zero = c_end;

            if (aligned_d2 && (c_end - c_start) == chunk_size) {
                const double2* w2 = reinterpret_cast<const double2*>(weights + c_start);
                const int pairs = chunk_size >> 1;
                for (int p = lane; p < pairs; p += 32) {
                    double2 v = w2[p];
                    const int i0 = c_start + (p << 1);
                    if (v.x > 0.0) {
                        local_sum = __dadd_rn(local_sum, v.x);
                    } else {
                        local_zero = min(local_zero, i0);
                    }
                    if (v.y > 0.0) {
                        local_sum = __dadd_rn(local_sum, v.y);
                    } else {
                        local_zero = min(local_zero, i0 + 1);
                    }
                }
            } else {
                for (int i = c_start + lane; i < c_end; i += 32) {
                    double v = weights[i];
                    if (v > 0.0) {
                        local_sum = __dadd_rn(local_sum, v);
                    } else {
                        local_zero = min(local_zero, i);
                    }
                }
            }

            int first_zero = warp_min_i32(local_zero);
            first_zero = __shfl_sync(0xffffffffu, first_zero, 0);
            if (first_zero < c_end) {
                // Re-sum strictly elements < first_zero so even non-monotonic inputs stay exact.
                double trim_sum = 0.0;
                for (int i = c_start + lane; i < first_zero; i += 32) {
                    trim_sum = __dadd_rn(trim_sum, weights[i]);
                }
                double csum = warp_sum_f64(trim_sum);
                if (lane == 0) s_chunk_sum[c] = csum;
                warp_first_zero = first_zero;
                for (int s2 = s + 1; s2 < 32; ++s2) {
                    if (lane == 0) s_chunk_sum[(warp << 5) + s2] = 0.0;
                }
                break;
            } else {
                double csum = warp_sum_f64(local_sum);
                if (lane == 0) s_chunk_sum[c] = csum;
            }
        }
        valid = block_min_512(warp_first_zero, s_warp_min);
        const int last_valid_chunk = (valid > 0) ? ((valid - 1) / chunk_size) : -1;
        if (tid > last_valid_chunk) {
            s_chunk_sum[tid] = 0.0;
        }
    }
    __syncthreads();

    // Step 2: Block-wide 512-element FP64 exclusive & inclusive prefix sum (pure __dadd_rn, no subtraction).
    double cval = s_chunk_sum[tid];
    double inc = cval;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        double up = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc = __dadd_rn(inc, up);
    }
    double excl_in_warp = __shfl_up_sync(0xffffffffu, inc, 1);
    if (lane == 0) excl_in_warp = 0.0;
    if (lane == 31) s_warp_sum[warp] = inc;
    __syncthreads();

    if (warp == 0) {
        double wv = (lane < wide_warps) ? s_warp_sum[lane] : 0.0;
        double winc = wv;
#pragma unroll
        for (int off = 1; off < wide_warps; off <<= 1) {
            double up = __shfl_up_sync(0xffffffffu, winc, off);
            if (lane >= off) winc = __dadd_rn(winc, up);
        }
        double wexcl = __shfl_up_sync(0xffffffffu, winc, 1);
        if (lane == 0) wexcl = 0.0;
        if (lane < wide_warps) s_warp_pref[lane] = wexcl;
        if (lane == wide_warps - 1) s_total = winc;
    }
    __syncthreads();

    const double wbase = s_warp_pref[warp];
    const double excl = __dadd_rn(wbase, excl_in_warp);
    const double incl = __dadd_rn(wbase, inc);
    s_excl[tid] = excl;
    __syncthreads();

    // Step 3: Nucleus (top_p) cutoff -> count & mass.
    const double total = s_total;
    const int last_valid_chunk = (valid > 0) ? ((valid - 1) / chunk_size) : 0;
    if (top_p >= 1.0f || valid == 0) {
        if (tid == 0) {
            s_count = valid;
            s_mass = total;
        }
    } else {
        const double cutoff = __dmul_rn(double(top_p), total);
        const int cand = (tid <= last_valid_chunk && incl >= cutoff) ? tid : last_valid_chunk;
        const int b = block_min_512(cand, s_warp_min);
        if (tid == 0) {
            int i = b * chunk_size;
            double m = s_excl[b];
            do {
                m = __dadd_rn(m, weights[i++]);
            } while (i < valid && m < cutoff);
            s_count = i;
            s_mass = m;
        }
    }
    __syncthreads();

    // Step 4: Inverse-CDF draw -> rank, record[slot], record[10+slot], weights[n].
    if (tid == 0) {
        s_draw = __dmul_rn(dfly_uniform(seed, position), s_mass);
    }
    __syncthreads();

    const int count = s_count;
    const int last_count_chunk = (count > 0) ? ((count - 1) / chunk_size) : 0;
    const double draw_target = s_draw;
    const int draw_cand = (tid <= last_count_chunk && incl > draw_target) ? tid : last_count_chunk;
    const int b_draw = block_min_512(draw_cand, s_warp_min);

    if (tid == 0) {
        int rank = (count > 0) ? (count - 1) : 0;
        double rem = __dsub_rn(draw_target, s_excl[b_draw]);
        for (int i = b_draw * chunk_size; i < count; ++i) {
            double w = weights[i];
            if (rem < w) {
                rank = i;
                break;
            }
            rem = __dsub_rn(rem, w);
        }
        record[slot] = uint64_t(dfly_sorted_id(sorted, rank));
        record[10 + slot] = s_start + uint64_t(count);
        weights[n] = s_mass;
    }
}

namespace {

__device__ __forceinline__ void load_x_tile_m1(
    uint4 (&sh_x1)[4][34],
    const bf16* __restrict__ x0,
    int k_tile,
    int k,
    int tid) {
    const int k_elem = k_tile + tid * 8;
    const uint4 v = (k_elem < k)
        ? __ldg(reinterpret_cast<const uint4*>(x0 + k_elem))
        : make_uint4(0u, 0u, 0u, 0u);
    sh_x1[tid & 3][tid >> 2] = v;
}

// Cooperative coalesced loader for one 512-K half (even: half=0, odd: half=1) of a 1024-K block
// where each warp w owns 256 contiguous K-elements [block_k + w*256 .. +255] split into two
// 128-K halves (half=0: +0..127, half=1: +128..255). Preserves 0 bank conflicts in sh_x.
__device__ __forceinline__ void load_x_half_m6(
    uint4 (&sh_x)[4][4][24],
    const bf16* __restrict__ x0,
    int m_cnt,
    int block_k,
    int half,
    int k,
    int tid) {
    const int r_sub = tid >> 6;           // 0 or 1
    const int u_idx = tid & 63;           // 0..63 (64 uint4s = 512 BF16s)
    const int w_dst = u_idx >> 4;         // 0..3
    const int in_w = u_idx & 15;          // 0..15 (128 BF16s = 256B contiguous per warp slice)
    const int t_dst = in_w >> 2;          // 0..3
    const int q_dst = in_w & 3;           // 0..3
    const int k_elem = block_k + (w_dst << 8) + (half << 7) + (in_w << 3);
    const bool k_valid = (k_elem < k);
    const size_t x_stride = static_cast<size_t>(k);

#pragma unroll
    for (int r_base = 0; r_base < nvfp4_m_tile; r_base += 2) {
        const int r = r_base + r_sub;
        const uint4 v = (r < m_cnt && k_valid)
            ? __ldg(reinterpret_cast<const uint4*>(x0 + static_cast<size_t>(r) * x_stride + k_elem))
            : make_uint4(0u, 0u, 0u, 0u);
        sh_x[w_dst][q_dst][r * 4 + t_dst] = v;
    }
}

__device__ __forceinline__ uint4 norm_u4_vec(uint4 xv, uint4 gv, float inv, int affine_fp32) {
    uint4 rv;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&rv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(x2[j]);
        if (affine_fp32) {
            const float2 gf = __bfloat1622float2(g2[j]);
            r2[j] = __floats2bfloat162_rn(
                __fmul_rn(__fmul_rn(xf.x, inv), gf.x),
                __fmul_rn(__fmul_rn(xf.y, inv), gf.y));
        } else {
            const __nv_bfloat162 n2 = __floats2bfloat162_rn(__fmul_rn(xf.x, inv), __fmul_rn(xf.y, inv));
            r2[j] = __hmul2(n2, g2[j]);
        }
    }
    return rv;
}

__device__ __forceinline__ float accum_ss_u4(uint4 xv, float ss) {
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(x2[j]);
        ss = __fmaf_rn(xf.x, xf.x, ss);
        ss = __fmaf_rn(xf.y, xf.y, ss);
    }
    return ss;
}

}  // namespace

// 6. hy4_dfly_nvfp4_gemv_fast
// High-bandwidth SM80 dense NVFP4 GEMV / small-batch Tensor Core GEMM (M = 1..6+).
// Reads raw row-major checkpoint codes[N, K/2] (uint8) + FP8 E4M3FN scales[N, K/16] (uint8)
// + global (fp32) with coalesced 128-bit uint4 weight loads, 16-bit vectorized scale loads,
// branchless decode_e4m3x2_f32, bank-conflict-free double-buffered shared memory for x,
// and SM80 BF16 Tensor Core mma.sync.aligned.m16n8k16 (exact bit-for-bit bf16(E2M1 * E4M3FN))
// for M > 1.
// Grid: (cdiv(N, 4), cdiv(M, 6), 1), Block: 128 threads (4 warps, 12 KiB static smem).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_dfly_nvfp4_gemv_fast(
    const bf16* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    float global,
    bf16* __restrict__ y,
    int m,
    int n,
    int k) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_base = int(blockIdx.x) * warps;
    if (n_base >= n || m <= 0 || k <= 0) return;

    __shared__ union {
        uint4 x[2][4][4][24];     // 12,288 B: M=2..6 double-buffered TC X tile (0 bank conflicts)
        uint4 x1[2][4][34];       //  4,352 B: M=1 double-buffered 1024-K X tile (0 bank conflicts)
        float red[4][6][4];       //    384 B: 4-warp split-K accumulator reduction
    } smem;

    const bool k_aligned_32 = ((k & 31) == 0);
    const size_t x_stride = size_t(k);
    const size_t y_stride = size_t(n);
    const size_t w_stride = size_t(k >> 1);
    const size_t s_stride = size_t(k >> 4);

    for (int m0 = int(blockIdx.y) * nvfp4_m_tile; m0 < m; m0 += int(gridDim.y) * nvfp4_m_tile) {
        const int m_cnt = min(nvfp4_m_tile, m - m0);
        const bf16* __restrict__ x0 = x + size_t(m0) * x_stride;

        if (m_cnt == 1) {
            const int n_idx = n_base + warp;
            const bool valid_warp = (n_idx < n);
            const uint8_t* __restrict__ codes_row = valid_warp ? (codes + size_t(n_idx) * w_stride) : nullptr;
            const uint8_t* __restrict__ scales_row = valid_warp ? (scales + size_t(n_idx) * s_stride) : nullptr;

            const int k_tiles = (k + 1023) >> 10;
            float acc = 0.0f;

            load_x_tile_m1(smem.x1[0], x0, 0, k, tid);
            uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
            uint16_t s_cur = 0u;
            if (valid_warp) {
                load_nvfp4_32_safe(codes_row, scales_row, lane * 32, k, k_aligned_32, w_cur, s_cur);
            }
            __syncthreads();

#pragma unroll 1
            for (int tile = 0; tile < k_tiles; ++tile) {
                const int buf = tile & 1;
                uint4 w_next = make_uint4(0u, 0u, 0u, 0u);
                uint16_t s_next = 0u;
                if (tile + 1 < k_tiles) {
                    const int next_k = (tile + 1) << 10;
                    load_x_tile_m1(smem.x1[buf ^ 1], x0, next_k, k, tid);
                    if (valid_warp) {
                        const int k_off = next_k + lane * 32;
                        if (k_aligned_32 && next_k + 1024 <= k) {
                            w_next = ld_global_cs_u4(codes_row + (k_off >> 1));
                            s_next = ld_global_cs_u16(scales_row + (k_off >> 4));
                        } else {
                            load_nvfp4_32_safe(codes_row, scales_row, k_off, k, k_aligned_32, w_next, s_next);
                        }
                    }
                }

                if (valid_warp) {
                    const uint4 xv0 = smem.x1[buf][0][lane];
                    const uint4 xv1 = smem.x1[buf][1][lane];
                    const uint4 xv2 = smem.x1[buf][2][lane];
                    const uint4 xv3 = smem.x1[buf][3][lane];
                    acc = accum32_nvfp4_m1(w_cur, s_cur, xv0, xv1, xv2, xv3, acc);
                }

                w_cur = w_next;
                s_cur = s_next;
                if (tile + 1 < k_tiles) __syncthreads();
            }

            if (valid_warp) {
                acc = warp_sum(acc);
                if (lane == 0) {
                    y[size_t(m0) * y_stride + size_t(n_idx)] = rounded(__fmul_rn(acc, global));
                }
            }
        } else {
            // SM80 BF16 Tensor Core path (m_cnt in 2..6):
            // 4-way in-CTA split-K over 1024-K blocks (256 K/warp = 2 x 128-K halves).
            // All 32 lanes load weights via evict-first .cs streaming (8 lanes/row = full 128B
            // cache line of codes + 16B contiguous scales, zero L2 thrashing of x).
            const int group = lane >> 2;  // 0..7
            const int t = lane & 3;       // 0..3
            const int w_sub = group & 3;  // 0..3 (output row within CTA)
            const int k_half = group >> 2;  // 0: even 128-K, 1: odd 128-K
            const int w_row = n_base + w_sub;
            const bool valid_w = (w_row < n);
            const uint8_t* __restrict__ codes_row = valid_w ? (codes + size_t(w_row) * w_stride) : nullptr;
            const uint8_t* __restrict__ scales_row = valid_w ? (scales + size_t(w_row) * s_stride) : nullptr;
            const int lane_k_off = (warp << 8) + (k_half << 7) + (t << 5);

            const int k_blocks = (k + 1023) >> 10;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            load_x_half_m6(smem.x[0], x0, m_cnt, 0, 0, k, tid);
            uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
            uint16_t s_cur = 0u;
            if (valid_w) {
                load_nvfp4_32_safe(codes_row, scales_row, lane_k_off, k, k_aligned_32, w_cur, s_cur);
            }
            __syncthreads();

#pragma unroll 1
            for (int blk = 0; blk < k_blocks; ++blk) {
                const int block_k = blk << 10;
                load_x_half_m6(smem.x[1], x0, m_cnt, block_k, 1, k, tid);

                // Even 128-K half (lanes 0..15 hold even weights for cols 0..3).
                {
                    const float2 sc = decode_e4m3x2_f32(static_cast<uint32_t>(s_cur));
                    const __nv_bfloat162 sc0_2 = __float2bfloat162_rn(sc.x);
                    const __nv_bfloat162 sc1_2 = __float2bfloat162_rn(sc.y);

                    const uint4 bx0 = (lane < 24) ? smem.x[0][warp][0][lane] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 bx1 = (lane < 24) ? smem.x[0][warp][1][lane] : make_uint4(0u, 0u, 0u, 0u);
                    tc_mma_group16(d, bx0, bx1, w_cur.x, w_cur.y, sc0_2);

                    const uint4 bx2 = (lane < 24) ? smem.x[0][warp][2][lane] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 bx3 = (lane < 24) ? smem.x[0][warp][3][lane] : make_uint4(0u, 0u, 0u, 0u);
                    tc_mma_group16(d, bx2, bx3, w_cur.z, w_cur.w, sc1_2);
                }
                __syncthreads();

                // Odd 128-K half: exchange lanes 16..31 -> lanes 0..15, then immediately prefetch next 1024-K block.
                const uint4 w_odd = make_uint4(
                    __shfl_xor_sync(0xffffffffu, w_cur.x, 16),
                    __shfl_xor_sync(0xffffffffu, w_cur.y, 16),
                    __shfl_xor_sync(0xffffffffu, w_cur.z, 16),
                    __shfl_xor_sync(0xffffffffu, w_cur.w, 16));
                const uint32_t s_odd = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(s_cur), 16);

                uint4 w_next = make_uint4(0u, 0u, 0u, 0u);
                uint16_t s_next = 0u;
                if (blk + 1 < k_blocks) {
                    const int next_k = block_k + 1024;
                    load_x_half_m6(smem.x[0], x0, m_cnt, next_k, 0, k, tid);
                    if (valid_w) {
                        const int k_off = next_k + lane_k_off;
                        if (k_aligned_32 && next_k + 1024 <= k) {
                            w_next = ld_global_cs_u4(codes_row + (k_off >> 1));
                            s_next = ld_global_cs_u16(scales_row + (k_off >> 4));
                        } else {
                            load_nvfp4_32_safe(codes_row, scales_row, k_off, k, k_aligned_32, w_next, s_next);
                        }
                    }
                }

                {
                    const float2 sc = decode_e4m3x2_f32(s_odd);
                    const __nv_bfloat162 sc0_2 = __float2bfloat162_rn(sc.x);
                    const __nv_bfloat162 sc1_2 = __float2bfloat162_rn(sc.y);

                    const uint4 bx0 = (lane < 24) ? smem.x[1][warp][0][lane] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 bx1 = (lane < 24) ? smem.x[1][warp][1][lane] : make_uint4(0u, 0u, 0u, 0u);
                    tc_mma_group16(d, bx0, bx1, w_odd.x, w_odd.y, sc0_2);

                    const uint4 bx2 = (lane < 24) ? smem.x[1][warp][2][lane] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 bx3 = (lane < 24) ? smem.x[1][warp][3][lane] : make_uint4(0u, 0u, 0u, 0u);
                    tc_mma_group16(d, bx2, bx3, w_odd.z, w_odd.w, sc1_2);
                }

                w_cur = w_next;
                s_cur = s_next;
                __syncthreads();
            }

            if (group < m_cnt && t < 2) {
                smem.red[warp][group][2 * t + 0] = d[0];
                smem.red[warp][group][2 * t + 1] = d[1];
            }
            __syncthreads();

            if (tid < m_cnt * 4) {
                const int r = tid >> 2;
                const int c = tid & 3;
                if (n_base + c < n) {
                    const float sum = (smem.red[0][r][c] + smem.red[1][r][c]) +
                                      (smem.red[2][r][c] + smem.red[3][r][c]);
                    y[size_t(m0 + r) * y_stride + size_t(n_base + c)] = rounded(__fmul_rn(sum, global));
                }
            }
        }

        if (m0 + int(gridDim.y) * nvfp4_m_tile < m) __syncthreads();
    }
}

// 7. hy4_dfly_nvfp4_gate_up_swiglu_fast
// Fused SM80 dense NVFP4 gate_proj + up_proj + exact DFly2 uncapped SwiGLU
// (matches runtime/src/hy4_dfly/device.cu:161-166 & backbone.rs:166:
//  rounded(fp(rounded(g / (1 + exp(-g)))) * u), zero clamping).
// Shares double-buffered bank-conflict-free smem x ONCE across both gate and up projections,
// streaming weights via evict-first .cs loads, and packing gate (cols 0..3) + up (cols 4..7)
// into ONE single SM80 BF16 Tensor Core m16n8k16 pass for M=2..6 (2x fewer MMAs & decodes).
// Grid: (cdiv(N, 4), cdiv(M, 6), 1), Block: 128 threads (4 warps, 12 KiB static smem).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_dfly_nvfp4_gate_up_swiglu_fast(
    const bf16* __restrict__ x,
    const uint8_t* __restrict__ g_codes,
    const uint8_t* __restrict__ g_scales,
    float g_global,
    const uint8_t* __restrict__ u_codes,
    const uint8_t* __restrict__ u_scales,
    float u_global,
    bf16* __restrict__ y,
    int m,
    int n,
    int k) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_base = int(blockIdx.x) * warps;
    if (n_base >= n || m <= 0 || k <= 0) return;

    __shared__ union {
        uint4 x[2][4][4][24];  // 12,288 B
        uint4 x1[2][4][34];    //  4,352 B
        struct {
            float g[4][6][4];  //    384 B
            float u[4][6][4];  //    384 B
        } red;
    } smem;

    const bool k_aligned_32 = ((k & 31) == 0);
    const size_t x_stride = size_t(k);
    const size_t y_stride = size_t(n);
    const size_t w_stride = size_t(k >> 1);
    const size_t s_stride = size_t(k >> 4);

    for (int m0 = int(blockIdx.y) * nvfp4_m_tile; m0 < m; m0 += int(gridDim.y) * nvfp4_m_tile) {
        const int m_cnt = min(nvfp4_m_tile, m - m0);
        const bf16* __restrict__ x0 = x + size_t(m0) * x_stride;

        if (m_cnt == 1) {
            const int n_idx = n_base + warp;
            const bool valid_warp = (n_idx < n);
            const uint8_t* __restrict__ gc_row = valid_warp ? (g_codes + size_t(n_idx) * w_stride) : nullptr;
            const uint8_t* __restrict__ gs_row = valid_warp ? (g_scales + size_t(n_idx) * s_stride) : nullptr;
            const uint8_t* __restrict__ uc_row = valid_warp ? (u_codes + size_t(n_idx) * w_stride) : nullptr;
            const uint8_t* __restrict__ us_row = valid_warp ? (u_scales + size_t(n_idx) * s_stride) : nullptr;

            const int k_tiles = (k + 1023) >> 10;
            float g_acc = 0.0f;
            float u_acc = 0.0f;

            load_x_tile_m1(smem.x1[0], x0, 0, k, tid);
            uint4 wg_cur = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sg_cur = 0u;
            if (valid_warp) {
                load_nvfp4_32_safe(gc_row, gs_row, lane * 32, k, k_aligned_32, wg_cur, sg_cur);
            }
            __syncthreads();

#pragma unroll 1
            for (int tile = 0; tile < k_tiles; ++tile) {
                const int buf = tile & 1;
                const int k_off_cur = (tile << 10) + lane * 32;
                uint4 wu_cur = make_uint4(0u, 0u, 0u, 0u);
                uint16_t su_cur = 0u;
                if (valid_warp) {
                    if (k_aligned_32 && (tile << 10) + 1024 <= k) {
                        wu_cur = ld_global_cs_u4(uc_row + (k_off_cur >> 1));
                        su_cur = ld_global_cs_u16(us_row + (k_off_cur >> 4));
                    } else {
                        load_nvfp4_32_safe(uc_row, us_row, k_off_cur, k, k_aligned_32, wu_cur, su_cur);
                    }
                }
                if (tile + 1 < k_tiles) {
                    load_x_tile_m1(smem.x1[buf ^ 1], x0, (tile + 1) << 10, k, tid);
                }

                if (valid_warp) {
                    const uint4 xv0 = smem.x1[buf][0][lane];
                    const uint4 xv1 = smem.x1[buf][1][lane];
                    const uint4 xv2 = smem.x1[buf][2][lane];
                    const uint4 xv3 = smem.x1[buf][3][lane];
                    g_acc = accum32_nvfp4_m1(wg_cur, sg_cur, xv0, xv1, xv2, xv3, g_acc);

                    if (tile + 1 < k_tiles) {
                        const int next_k = (tile + 1) << 10;
                        const int k_off_next = next_k + lane * 32;
                        if (k_aligned_32 && next_k + 1024 <= k) {
                            wg_cur = ld_global_cs_u4(gc_row + (k_off_next >> 1));
                            sg_cur = ld_global_cs_u16(gs_row + (k_off_next >> 4));
                        } else {
                            load_nvfp4_32_safe(gc_row, gs_row, k_off_next, k, k_aligned_32, wg_cur, sg_cur);
                        }
                    }

                    u_acc = accum32_nvfp4_m1(wu_cur, su_cur, xv0, xv1, xv2, xv3, u_acc);
                }

                if (tile + 1 < k_tiles) __syncthreads();
            }

            if (valid_warp) {
                g_acc = warp_sum(g_acc);
                u_acc = warp_sum(u_acc);
                if (lane == 0) {
                    y[size_t(m0) * y_stride + size_t(n_idx)] = dfly_swiglu_bf16(
                        __fmul_rn(g_acc, g_global), __fmul_rn(u_acc, u_global));
                }
            }
        } else {
            // Dual-column packed SM80 BF16 Tensor Core fused gate+up+SwiGLU path (m_cnt in 2..6):
            // Packs gate[n_base..+3] into B cols 0..3 (lanes 0..15) and up[n_base..+3] into B cols
            // 4..7 (lanes 16..31) inside ONE m16n8k16 pass (100% Tensor Core N-width, 2x fewer MMAs
            // & decodes, 1 accumulator d[4], and 8-lane full 128B cache-line .cs loads for both!).
            const int group = lane >> 2;
            const int t = lane & 3;
            const int w_sub = group & 3;
            const int k_half = group >> 2;
            const int w_row = n_base + w_sub;
            const bool valid_w = (w_row < n);
            const uint8_t* __restrict__ gc_row = valid_w ? (g_codes + size_t(w_row) * w_stride) : nullptr;
            const uint8_t* __restrict__ gs_row = valid_w ? (g_scales + size_t(w_row) * s_stride) : nullptr;
            const uint8_t* __restrict__ uc_row = valid_w ? (u_codes + size_t(w_row) * w_stride) : nullptr;
            const uint8_t* __restrict__ us_row = valid_w ? (u_scales + size_t(w_row) * s_stride) : nullptr;
            const int lane_k_off = (warp << 8) + (k_half << 7) + (t << 5);

            const int k_blocks = (k + 1023) >> 10;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            load_x_half_m6(smem.x[0], x0, m_cnt, 0, 0, k, tid);
            uint4 wg_cur = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sg_cur = 0u;
            uint4 wu_cur = make_uint4(0u, 0u, 0u, 0u);
            uint16_t su_cur = 0u;
            if (valid_w) {
                load_nvfp4_32_safe(gc_row, gs_row, lane_k_off, k, k_aligned_32, wg_cur, sg_cur);
                load_nvfp4_32_safe(uc_row, us_row, lane_k_off, k, k_aligned_32, wu_cur, su_cur);
            }
            __syncthreads();

#pragma unroll 1
            for (int blk = 0; blk < k_blocks; ++blk) {
                const int block_k = blk << 10;
                load_x_half_m6(smem.x[1], x0, m_cnt, block_k, 1, k, tid);

                // Even 128-K half: lanes 0..15 = gate_even, lanes 16..31 = up_even (shfl from 0..15).
                {
                    const uint4 wu_shfl = make_uint4(
                        __shfl_xor_sync(0xffffffffu, wu_cur.x, 16),
                        __shfl_xor_sync(0xffffffffu, wu_cur.y, 16),
                        __shfl_xor_sync(0xffffffffu, wu_cur.z, 16),
                        __shfl_xor_sync(0xffffffffu, wu_cur.w, 16));
                    const uint32_t su_shfl =
                        __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(su_cur), 16);
                    const uint4 w_even = (lane < 16) ? wg_cur : wu_shfl;
                    const uint32_t s_even =
                        (lane < 16) ? static_cast<uint32_t>(sg_cur) : su_shfl;

                    const float2 sc = decode_e4m3x2_f32(s_even);
                    const __nv_bfloat162 sc0_2 = __float2bfloat162_rn(sc.x);
                    const __nv_bfloat162 sc1_2 = __float2bfloat162_rn(sc.y);

                    const uint4 bx0 = (lane < 24) ? smem.x[0][warp][0][lane] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 bx1 = (lane < 24) ? smem.x[0][warp][1][lane] : make_uint4(0u, 0u, 0u, 0u);
                    tc_mma_group16(d, bx0, bx1, w_even.x, w_even.y, sc0_2);

                    const uint4 bx2 = (lane < 24) ? smem.x[0][warp][2][lane] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 bx3 = (lane < 24) ? smem.x[0][warp][3][lane] : make_uint4(0u, 0u, 0u, 0u);
                    tc_mma_group16(d, bx2, bx3, w_even.z, w_even.w, sc1_2);
                }
                __syncthreads();

                // Odd 128-K half: lanes 0..15 = gate_odd (shfl from 16..31), lanes 16..31 = up_odd.
                const uint4 wg_shfl = make_uint4(
                    __shfl_xor_sync(0xffffffffu, wg_cur.x, 16),
                    __shfl_xor_sync(0xffffffffu, wg_cur.y, 16),
                    __shfl_xor_sync(0xffffffffu, wg_cur.z, 16),
                    __shfl_xor_sync(0xffffffffu, wg_cur.w, 16));
                const uint32_t sg_shfl =
                    __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(sg_cur), 16);
                const uint4 w_odd = (lane < 16) ? wg_shfl : wu_cur;
                const uint32_t s_odd =
                    (lane < 16) ? sg_shfl : static_cast<uint32_t>(su_cur);

                // Both wg_cur and wu_cur are now dead; prefetch next 1024-K block while odd half executes.
                const bool has_next = (blk + 1 < k_blocks);
                const int next_k = block_k + 1024;
                uint4 wg_next = make_uint4(0u, 0u, 0u, 0u);
                uint16_t sg_next = 0u;
                uint4 wu_next = make_uint4(0u, 0u, 0u, 0u);
                uint16_t su_next = 0u;
                if (has_next) {
                    load_x_half_m6(smem.x[0], x0, m_cnt, next_k, 0, k, tid);
                    if (valid_w) {
                        const int k_off = next_k + lane_k_off;
                        if (k_aligned_32 && next_k + 1024 <= k) {
                            wg_next = ld_global_cs_u4(gc_row + (k_off >> 1));
                            sg_next = ld_global_cs_u16(gs_row + (k_off >> 4));
                        } else {
                            load_nvfp4_32_safe(gc_row, gs_row, k_off, k, k_aligned_32, wg_next, sg_next);
                        }
                    }
                }

                {
                    const float2 sc = decode_e4m3x2_f32(s_odd);
                    const __nv_bfloat162 sc0_2 = __float2bfloat162_rn(sc.x);
                    const __nv_bfloat162 sc1_2 = __float2bfloat162_rn(sc.y);

                    const uint4 bx0 = (lane < 24) ? smem.x[1][warp][0][lane] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 bx1 = (lane < 24) ? smem.x[1][warp][1][lane] : make_uint4(0u, 0u, 0u, 0u);
                    tc_mma_group16(d, bx0, bx1, w_odd.x, w_odd.y, sc0_2);

                    if (has_next && valid_w) {
                        const int k_off = next_k + lane_k_off;
                        if (k_aligned_32 && next_k + 1024 <= k) {
                            wu_next = ld_global_cs_u4(uc_row + (k_off >> 1));
                            su_next = ld_global_cs_u16(us_row + (k_off >> 4));
                        } else {
                            load_nvfp4_32_safe(uc_row, us_row, k_off, k, k_aligned_32, wu_next, su_next);
                        }
                    }

                    const uint4 bx2 = (lane < 24) ? smem.x[1][warp][2][lane] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 bx3 = (lane < 24) ? smem.x[1][warp][3][lane] : make_uint4(0u, 0u, 0u, 0u);
                    tc_mma_group16(d, bx2, bx3, w_odd.z, w_odd.w, sc1_2);
                }

                wg_cur = wg_next;
                sg_cur = sg_next;
                wu_cur = wu_next;
                su_cur = su_next;
                __syncthreads();
            }

            if (group < m_cnt) {
                if (t < 2) {
                    smem.red.g[warp][group][2 * t + 0] = d[0];
                    smem.red.g[warp][group][2 * t + 1] = d[1];
                } else {
                    smem.red.u[warp][group][2 * (t - 2) + 0] = d[0];
                    smem.red.u[warp][group][2 * (t - 2) + 1] = d[1];
                }
            }
            __syncthreads();

            if (tid < m_cnt * 4) {
                const int r = tid >> 2;
                const int c = tid & 3;
                if (n_base + c < n) {
                    const float g_sum = (smem.red.g[0][r][c] + smem.red.g[1][r][c]) +
                                        (smem.red.g[2][r][c] + smem.red.g[3][r][c]);
                    const float u_sum = (smem.red.u[0][r][c] + smem.red.u[1][r][c]) +
                                        (smem.red.u[2][r][c] + smem.red.u[3][r][c]);
                    y[size_t(m0 + r) * y_stride + size_t(n_base + c)] = dfly_swiglu_bf16(
                        __fmul_rn(g_sum, g_global), __fmul_rn(u_sum, u_global));
                }
            }
        }

        if (m0 + int(gridDim.y) * nvfp4_m_tile < m) __syncthreads();
    }
}

namespace {

__device__ __forceinline__ void run_dfly_selection(
    const int* __restrict__ groups,
    int* __restrict__ tokens,
    int* __restrict__ size,
    int past,
    int explicit_tokens) {
    const int tid = threadIdx.x;
    if (explicit_tokens >= 0) {
        if (tid == 0) *size = explicit_tokens;
        for (int i = tid; i < explicit_tokens; i += threads) {
            tokens[i] = groups[i];
        }
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int max_group = (past - 1) / 4;

    int g_val[4];
    if ((reinterpret_cast<uintptr_t>(groups) & 15u) == 0u) {
        const int4 gv = __ldg(reinterpret_cast<const int4*>(groups) + tid);
        g_val[0] = gv.x;
        g_val[1] = gv.y;
        g_val[2] = gv.z;
        g_val[3] = gv.w;
    } else {
        const int base = tid * 4;
        g_val[0] = __ldg(groups + base + 0);
        g_val[1] = __ldg(groups + base + 1);
        g_val[2] = __ldg(groups + base + 2);
        g_val[3] = __ldg(groups + base + 3);
    }

    int cnt[4];
    int local_invalid = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int g = g_val[j];
        if (g == -1) {
            cnt[j] = 0;
        } else if (g < 0 || g > max_group) {
            cnt[j] = 0;
            local_invalid = 1;
        } else {
            const int first = g * 4;
            const int end_t = min(first + 4, past);
            cnt[j] = max(0, end_t - first);
        }
    }

    const int thread_sum = cnt[0] + cnt[1] + cnt[2] + cnt[3];
    const int inc = warp_inclusive_scan_i32(thread_sum, lane);
    const unsigned warp_bad = __ballot_sync(0xffffffffu, local_invalid != 0);

    __shared__ int sh_warp_sum[warps];
    __shared__ int sh_warp_bad[warps];
    if (lane == 31) sh_warp_sum[warp] = inc;
    if (lane == 0) sh_warp_bad[warp] = (warp_bad != 0u) ? 1 : 0;
    __syncthreads();

    const int any_invalid = sh_warp_bad[0] | sh_warp_bad[1] | sh_warp_bad[2] | sh_warp_bad[3];
    const int total_count =
        (sh_warp_sum[0] + sh_warp_sum[1]) + (sh_warp_sum[2] + sh_warp_sum[3]);
    const int cap = min(past, max_selected);
    if (any_invalid || total_count > cap) {
        if (tid == 0) *size = -1;
        return;
    }

    int warp_off = 0;
#pragma unroll
    for (int w = 0; w < warps; ++w) {
        if (w < warp) warp_off += sh_warp_sum[w];
    }
    int dst = warp_off + (inc - thread_sum);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (cnt[j] > 0) {
            const int first = g_val[j] * 4;
            for (int t = 0; t < cnt[j]; ++t) {
                tokens[dst++] = first + t;
            }
        }
    }
    if (tid == 0) *size = total_count;
}

}  // namespace

// 8. hy4_dfly_selection_fast
// 128-thread parallel replacement for the 1-thread dfly_selection kernel
// (runtime/src/hy4_dfly/device.cu:170-190). Exact same ABI and bit-exact output.
// Grid: (1, 1, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_dfly_selection_fast(
    const int* __restrict__ groups,
    int* __restrict__ tokens,
    int* __restrict__ size,
    int past,
    int explicit_tokens) {
    run_dfly_selection(groups, tokens, size, past, explicit_tokens);
}

// 8b. hy4_dfly_selection_meta_fast
// Zero-recapture CUDA-Graph variant of hy4_dfly_selection_fast reading past = past_ptr[0] on GPU.
// Grid: (1, 1, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_dfly_selection_meta_fast(
    const int* __restrict__ groups,
    int* __restrict__ tokens,
    int* __restrict__ size,
    const int32_t* __restrict__ past_ptr,
    int explicit_tokens) {
    const int past = past_ptr[0];
    run_dfly_selection(groups, tokens, size, past, explicit_tokens);
}

// 9. hy4_dfly_rmsnorm_fast
// 4-warp uint4 register-cached RMSNorm replacing 1-warp dfly_eager_norm (affine_fp32=0)
// and dfly_mla_norm (affine_fp32=1) from runtime/src/hy4_dfly/device.cu:53-117.
// Supports in-place (x == out) safely.
// Grid: (rows, 1, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_dfly_rmsnorm_fast(
    const bf16* __restrict__ x,
    const bf16* __restrict__ gain,
    bf16* __restrict__ out,
    int width,
    int affine_fp32) {
    if (width <= 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = size_t(blockIdx.x) * size_t(width);
    const bf16* __restrict__ x_row = x + row_off;
    bf16* __restrict__ out_row = out + row_off;

    __shared__ float sh_warp_ss[warps];

    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gain) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u);

    if (width == 3072 && aligned16) {
        const uint4* xv_ptr = reinterpret_cast<const uint4*>(x_row);
        const uint4* gv_ptr = reinterpret_cast<const uint4*>(gain);
        uint4* ov_ptr = reinterpret_cast<uint4*>(out_row);

        uint4 reg[3];
        float ss = 0.0f;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            reg[c] = __ldg(xv_ptr + c * threads + tid);
            ss = accum_ss_u4(reg[c], ss);
        }
        ss = warp_sum(ss);
        if (lane == 0) sh_warp_ss[warp] = ss;
        __syncthreads();
        const float total = (sh_warp_ss[0] + sh_warp_ss[1]) + (sh_warp_ss[2] + sh_warp_ss[3]);
        const float inv = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, 3072.0f), 1e-5f)));

#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = c * threads + tid;
            ov_ptr[idx] = norm_u4_vec(reg[c], __ldg(gv_ptr + idx), inv, affine_fp32);
        }
        return;
    }

    if (width == 1024 && aligned16) {
        const uint4* xv_ptr = reinterpret_cast<const uint4*>(x_row);
        const uint4* gv_ptr = reinterpret_cast<const uint4*>(gain);
        uint4* ov_ptr = reinterpret_cast<uint4*>(out_row);

        const uint4 reg = __ldg(xv_ptr + tid);
        float ss = warp_sum(accum_ss_u4(reg, 0.0f));
        if (lane == 0) sh_warp_ss[warp] = ss;
        __syncthreads();
        const float total = (sh_warp_ss[0] + sh_warp_ss[1]) + (sh_warp_ss[2] + sh_warp_ss[3]);
        const float inv = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, 1024.0f), 1e-5f)));

        ov_ptr[tid] = norm_u4_vec(reg, __ldg(gv_ptr + tid), inv, affine_fp32);
        return;
    }

    // General width path (vectorized uint4 when width % 8 == 0 && 16B aligned, else scalar).
    const bool vec_gen = ((width & 7) == 0) && aligned16;
    float ss = 0.0f;
    if (vec_gen) {
        const int n_vecs = width >> 3;
        const uint4* xv_ptr = reinterpret_cast<const uint4*>(x_row);
        for (int idx = tid; idx < n_vecs; idx += threads) {
            ss = accum_ss_u4(__ldg(xv_ptr + idx), ss);
        }
    } else {
        for (int i = tid; i < width; i += threads) {
            const float v = fp(x_row[i]);
            ss = __fmaf_rn(v, v, ss);
        }
    }
    ss = warp_sum(ss);
    if (lane == 0) sh_warp_ss[warp] = ss;
    __syncthreads();
    const float total = (sh_warp_ss[0] + sh_warp_ss[1]) + (sh_warp_ss[2] + sh_warp_ss[3]);
    const float inv = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(width)), 1e-5f)));

    if (vec_gen) {
        const int n_vecs = width >> 3;
        const uint4* xv_ptr = reinterpret_cast<const uint4*>(x_row);
        const uint4* gv_ptr = reinterpret_cast<const uint4*>(gain);
        uint4* ov_ptr = reinterpret_cast<uint4*>(out_row);
        for (int idx = tid; idx < n_vecs; idx += threads) {
            ov_ptr[idx] = norm_u4_vec(__ldg(xv_ptr + idx), __ldg(gv_ptr + idx), inv, affine_fp32);
        }
    } else {
        for (int i = tid; i < width; i += threads) {
            const float v = fp(x_row[i]);
            const float g = fp(gain[i]);
            out_row[i] = affine_fp32
                ? rounded(__fmul_rn(__fmul_rn(v, inv), g))
                : rounded(__fmul_rn(fp(rounded(__fmul_rn(v, inv))), g));
        }
    }
}

// 10. hy4_dfly_residual_rmsnorm_fast
// Fused BF16 residual add (hidden += delta, matching dfly_residual with gain=null) +
// 4-warp uint4 register-cached RMSNorm (out = rmsnorm(hidden, gain)) in a single pass.
// Updates hidden in-place when out != hidden (preserving residual stream), and supports
// out == hidden (e.g. final_norm) without redundant global writes.
// Grid: (rows, 1, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_dfly_residual_rmsnorm_fast(
    bf16* __restrict__ hidden,
    const bf16* __restrict__ delta,
    const bf16* __restrict__ gain,
    bf16* __restrict__ out,
    int width,
    int affine_fp32) {
    if (width <= 0) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = size_t(blockIdx.x) * size_t(width);
    bf16* __restrict__ h_row = hidden + row_off;
    const bf16* __restrict__ d_row = delta + row_off;
    bf16* __restrict__ out_row = out + row_off;
    const bool write_hidden = (out != hidden);

    __shared__ float sh_warp_ss[warps];

    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(h_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(gain) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u);

    if (width == 3072 && aligned16) {
        uint4* hv_ptr = reinterpret_cast<uint4*>(h_row);
        const uint4* dv_ptr = reinterpret_cast<const uint4*>(d_row);
        const uint4* gv_ptr = reinterpret_cast<const uint4*>(gain);
        uint4* ov_ptr = reinterpret_cast<uint4*>(out_row);

        uint4 reg[3];
        float ss = 0.0f;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = c * threads + tid;
            const uint4 hv = hv_ptr[idx];
            const uint4 dv = __ldg(dv_ptr + idx);
            uint4 sv;
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
            __nv_bfloat162* s2 = reinterpret_cast<__nv_bfloat162*>(&sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s2[j] = __hadd2(h2[j], d2[j]);
            }
            if (write_hidden) hv_ptr[idx] = sv;
            reg[c] = sv;
            ss = accum_ss_u4(sv, ss);
        }
        ss = warp_sum(ss);
        if (lane == 0) sh_warp_ss[warp] = ss;
        __syncthreads();
        const float total = (sh_warp_ss[0] + sh_warp_ss[1]) + (sh_warp_ss[2] + sh_warp_ss[3]);
        const float inv = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, 3072.0f), 1e-5f)));

#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int idx = c * threads + tid;
            ov_ptr[idx] = norm_u4_vec(reg[c], __ldg(gv_ptr + idx), inv, affine_fp32);
        }
        return;
    }

    // General width path.
    const bool vec_gen = ((width & 7) == 0) && aligned16;
    float ss = 0.0f;
    if (vec_gen) {
        const int n_vecs = width >> 3;
        uint4* hv_ptr = reinterpret_cast<uint4*>(h_row);
        const uint4* dv_ptr = reinterpret_cast<const uint4*>(d_row);
        for (int idx = tid; idx < n_vecs; idx += threads) {
            const uint4 hv = hv_ptr[idx];
            const uint4 dv = __ldg(dv_ptr + idx);
            uint4 sv;
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
            __nv_bfloat162* s2 = reinterpret_cast<__nv_bfloat162*>(&sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s2[j] = __hadd2(h2[j], d2[j]);
            }
            hv_ptr[idx] = sv;
            ss = accum_ss_u4(sv, ss);
        }
    } else {
        for (int i = tid; i < width; i += threads) {
            const bf16 s = rounded(fp(h_row[i]) + fp(d_row[i]));
            h_row[i] = s;
            const float sf = fp(s);
            ss = __fmaf_rn(sf, sf, ss);
        }
    }
    ss = warp_sum(ss);
    if (lane == 0) sh_warp_ss[warp] = ss;
    __syncthreads();
    const float total = (sh_warp_ss[0] + sh_warp_ss[1]) + (sh_warp_ss[2] + sh_warp_ss[3]);
    const float inv = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(total, float(width)), 1e-5f)));

    if (vec_gen) {
        const int n_vecs = width >> 3;
        const uint4* hv_ptr = reinterpret_cast<const uint4*>(h_row);
        const uint4* gv_ptr = reinterpret_cast<const uint4*>(gain);
        uint4* ov_ptr = reinterpret_cast<uint4*>(out_row);
        for (int idx = tid; idx < n_vecs; idx += threads) {
            ov_ptr[idx] = norm_u4_vec(hv_ptr[idx], __ldg(gv_ptr + idx), inv, affine_fp32);
        }
    } else {
        for (int i = tid; i < width; i += threads) {
            const float v = fp(h_row[i]);
            const float g = fp(gain[i]);
            out_row[i] = affine_fp32
                ? rounded(__fmul_rn(__fmul_rn(v, inv), g))
                : rounded(__fmul_rn(fp(rounded(__fmul_rn(v, inv))), g));
        }
    }
}

// 11. hy4_dfly_frequencies_meta_fast
// Zero-recapture CUDA-Graph RoPE frequency generator for DFly2 reading absolute = pos_ptr[0] on GPU.
// Matches hy4_text_frequencies bit-for-bit so DFly2 on rank 1 needs no cross-pack dependency.
// Grid: (Q, 1, 1) -> for DFly2 (6, 1, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads) void hy4_dfly_frequencies_meta_fast(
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

// 12. hy4_dfly_gather_meta_fast
// Zero-recapture vectorized replacement for dfly_gather (runtime/src/hy4_dfly/device.cu:192-205).
// Launched with fixed grid (MAX_SELECTED + BLOCK, 1, 1) = (2054, 1, 1); reads
// upper = min(upper_ptr[0], max_selected) on GPU, exits immediately for blockIdx.x >= upper + BLOCK,
// and copies 512-dim latent + 64-dim rotary rows with coalesced uint2/uint32 loads & stores.
// Grid: (MAX_SELECTED + BLOCK, 1, 1), Block: 128 threads (4 warps).
extern "C" __global__ __launch_bounds__(threads, 8) void hy4_dfly_gather_meta_fast(
    const uint8_t* __restrict__ page0,
    const uint32_t* __restrict__ pages,
    const int* __restrict__ tokens,
    const int* __restrict__ size,
    const bf16* __restrict__ block,
    bf16* __restrict__ latent,
    bf16* __restrict__ rope_out,
    uint64_t page_stride,
    const int32_t* __restrict__ upper_ptr) {
    const int i = int(blockIdx.x);
    const int upper = min(upper_ptr[0], max_selected);
    if (upper < 0 || i >= upper + block_rows) return;

    const int tid = int(threadIdx.x);
    const bf16* src = nullptr;
    if (i >= upper) {
        src = block + size_t(i - upper) * packed;
    } else if (i < *size) {
        const int t = tokens[i];
        const uint8_t* page = page0 + uint64_t(pages[t >> 6]) * page_stride;
        src = reinterpret_cast<const bf16*>(page) + size_t(t & 63) * packed;
    }

    bf16* dst_lat = latent + size_t(i) * rank;
    bf16* dst_rot = rope_out + size_t(i) * rope;

    if (src != nullptr) {
        const bool aligned8 =
            ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst_lat)) & 7u) == 0u;
        if (aligned8) {
            *reinterpret_cast<uint2*>(dst_lat + tid * 4) =
                *reinterpret_cast<const uint2*>(src + tid * 4);
            if (tid < rope / 2) {
                *reinterpret_cast<uint32_t*>(dst_rot + tid * 2) =
                    *reinterpret_cast<const uint32_t*>(src + rank + tid * 2);
            }
        } else {
            for (int d = tid; d < rank; d += threads) dst_lat[d] = src[d];
            if (tid < rope) dst_rot[tid] = src[rank + tid];
        }
    } else {
        if ((reinterpret_cast<uintptr_t>(dst_lat) & 7u) == 0u) {
            *reinterpret_cast<uint2*>(dst_lat + tid * 4) = make_uint2(0u, 0u);
            if (tid < rope / 2) {
                *reinterpret_cast<uint32_t*>(dst_rot + tid * 2) = 0u;
            }
        } else {
            const bf16 z = rounded(0.0f);
            for (int d = tid; d < rank; d += threads) dst_lat[d] = z;
            if (tid < rope) dst_rot[tid] = z;
        }
    }
}
