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

// 2. hy4_dfly_mla_absorbed_split
// Split-KV absorbed MLA directly on DFly2's gathered latent[rows, 512] and rotary[rows, 64]
// buffers (eliminating kv_b_proj expansion of s.expanded [rows, 32, 448]).
// Matches runtime/src/hy4_dfly/device.cu:dfly_attention visible-row mapping:
//   past = *selected_count; if (past < 0 || past > upper) -> NaN sentinel;
//   used = past + q + 1; for i in 0..used: pos = (i < past) ? i : (upper + i - past).
// Grid: (Q, H, splits) -> for DFly2 (6, 32, splits) with splits in 1..=8, Block: 128 threads.
extern "C" __global__ __launch_bounds__(threads) void hy4_dfly_mla_absorbed_split(
    const bf16* __restrict__ query,
    const float* __restrict__ absorbed,
    const bf16* __restrict__ latent,
    const bf16* __restrict__ rotary,
    const int* __restrict__ selected_count,
    float* __restrict__ partial_out,
    float* __restrict__ partial_max,
    float* __restrict__ partial_den,
    int upper) {
    const int q = blockIdx.x;
    const int h = blockIdx.y;
    const int s = blockIdx.z;
    const int H = gridDim.y;
    const int splits = gridDim.z;
    const int tid = threadIdx.x;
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

    const float4 ql = *reinterpret_cast<const float4*>(absorbed + qh_row * rank + tid * 4);
    float2 qr = make_float2(0.0f, 0.0f);
    if (tid < rope / 2) {
        unsigned int qr_raw =
            *reinterpret_cast<const unsigned int*>(query + qh_row * q_width + nope + tid * 2);
        qr = unpack_bf16x2(qr_raw);
    }

    const int used = past + q + 1;
    const int per_split = (used + splits - 1) / splits;
    const int start = s * per_split;
    const int end = min(used, start + per_split);

    // Ping-pong shared buffer cuts intra-loop __syncthreads() to 1 per KV token.
    __shared__ float smem_sum[2][warps];
    int buf = 0;

    float peak = -CUDART_INF_F;
    float den = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int i = start; i < end; ++i) {
        const int pos = (i < past) ? i : (upper + i - past);

        // 256B coalesced warp load across the 512-dim latent vector.
        uint2 k_raw = *reinterpret_cast<const uint2*>(latent + size_t(pos) * rank + tid * 4);
        float2 k01 = unpack_bf16x2(k_raw.x);
        float2 k23 = unpack_bf16x2(k_raw.y);

        float dot = 0.0f;
        if (tid < rope / 2) {
            // 128B coalesced warp-0 load across the 64-dim MQA rotary key.
            unsigned int kr_raw =
                *reinterpret_cast<const unsigned int*>(rotary + size_t(pos) * rope + tid * 2);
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

        float score = total_dot * attn_scale;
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

    *reinterpret_cast<float4*>(partial_out + split_idx * rank + tid * 4) =
        make_float4(acc0, acc1, acc2, acc3);
    if (tid == 0) {
        partial_max[split_idx] = peak;
        partial_den[split_idx] = den;
    }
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

// 6. hy4_dfly_nvfp4_gemv_fast
// Fused SM80 dense NVFP4 GEMV / small-batch GEMM (M = 1..6+, zero intermediate BF16 dequant buffer).
// Reads raw row-major checkpoint codes[N, K/2] (uint8) + FP8 E4M3FN scales[N, K/16] (uint8) + global (fp32)
// directly into registers and writes BF16 y[M, N].
// Grid: (cdiv(N, 4), cdiv(M, 6), 1), Block: 128 threads (4 warps, 1 warp per output row n).
// Each CTA reuses decoded weights & scales across up to 6 batch rows (DFly2 BLOCK = 6) with dedicated
// M = 1 (hidden_correction / single-row) and M = 6 (draft MLP block) register paths.
extern "C" __global__ __launch_bounds__(threads, 10) void hy4_dfly_nvfp4_gemv_fast(
    const bf16* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    float global,
    bf16* __restrict__ y,
    int m,
    int n,
    int k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_idx = int(blockIdx.x) * warps + warp;
    if (n_idx >= n || m <= 0 || k <= 0) return;

    const int num_groups = k >> 4;  // K is a multiple of 16
    const uint8_t* __restrict__ codes_row = codes + size_t(n_idx) * size_t(k >> 1);
    const uint8_t* __restrict__ scales_row = scales + size_t(n_idx) * size_t(num_groups);
    const size_t x_stride = size_t(k);
    const size_t y_stride = size_t(n);

    for (int m0 = int(blockIdx.y) * nvfp4_m_tile; m0 < m; m0 += int(gridDim.y) * nvfp4_m_tile) {
        const int m_cnt = min(nvfp4_m_tile, m - m0);
        const bf16* __restrict__ x0 = x + size_t(m0) * x_stride;

        if (m_cnt == 1) {
            float acc0 = 0.0f;
            for (int g = lane; g < num_groups; g += 32) {
                const uint2 w_raw = __ldg(reinterpret_cast<const uint2*>(codes_row + size_t(g) * 8));
                const float sc = decode_e4m3fn(__ldg(scales_row + g));
                const bf16* __restrict__ xg = x0 + size_t(g) * 16;
                uint32_t w04 = decode_e2m1x2_bf16_bits(w_raw.x << 12);
                uint32_t w15 = decode_e2m1x2_bf16_bits(w_raw.x << 8);
                uint32_t w26 = decode_e2m1x2_bf16_bits(w_raw.x << 4);
                uint32_t w37 = decode_e2m1x2_bf16_bits(w_raw.x);
                float d0 = dot8_nvfp4_bf16(xg, w04, w15, w26, w37);

                w04 = decode_e2m1x2_bf16_bits(w_raw.y << 12);
                w15 = decode_e2m1x2_bf16_bits(w_raw.y << 8);
                w26 = decode_e2m1x2_bf16_bits(w_raw.y << 4);
                w37 = decode_e2m1x2_bf16_bits(w_raw.y);
                d0 += dot8_nvfp4_bf16(xg + 8, w04, w15, w26, w37);
                acc0 = fmaf(d0, sc, acc0);
            }
            acc0 = warp_sum(acc0);
            if (lane == 0) {
                y[size_t(m0) * y_stride + size_t(n_idx)] = rounded(__fmul_rn(acc0, global));
            }
        } else {
            // Unified weight-reusing path for m_cnt in 2..6 (warp-uniform guards, zero divergence).
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
            float acc3 = 0.0f, acc4 = 0.0f, acc5 = 0.0f;
            for (int g = lane; g < num_groups; g += 32) {
                const uint2 w_raw = __ldg(reinterpret_cast<const uint2*>(codes_row + size_t(g) * 8));
                const float sc = decode_e4m3fn(__ldg(scales_row + g));
                const size_t col = size_t(g) * 16;

                uint32_t w04 = decode_e2m1x2_bf16_bits(w_raw.x << 12);
                uint32_t w15 = decode_e2m1x2_bf16_bits(w_raw.x << 8);
                uint32_t w26 = decode_e2m1x2_bf16_bits(w_raw.x << 4);
                uint32_t w37 = decode_e2m1x2_bf16_bits(w_raw.x);
                const bf16* xr = x0 + col;
                acc0 = fmaf(dot8_nvfp4_bf16(xr, w04, w15, w26, w37), sc, acc0); xr += x_stride;
                acc1 = fmaf(dot8_nvfp4_bf16(xr, w04, w15, w26, w37), sc, acc1); xr += x_stride;
                if (m_cnt > 2) acc2 = fmaf(dot8_nvfp4_bf16(xr, w04, w15, w26, w37), sc, acc2); xr += x_stride;
                if (m_cnt > 3) acc3 = fmaf(dot8_nvfp4_bf16(xr, w04, w15, w26, w37), sc, acc3); xr += x_stride;
                if (m_cnt > 4) acc4 = fmaf(dot8_nvfp4_bf16(xr, w04, w15, w26, w37), sc, acc4); xr += x_stride;
                if (m_cnt > 5) acc5 = fmaf(dot8_nvfp4_bf16(xr, w04, w15, w26, w37), sc, acc5);

                w04 = decode_e2m1x2_bf16_bits(w_raw.y << 12);
                w15 = decode_e2m1x2_bf16_bits(w_raw.y << 8);
                w26 = decode_e2m1x2_bf16_bits(w_raw.y << 4);
                w37 = decode_e2m1x2_bf16_bits(w_raw.y);
                xr = x0 + col + 8;
                acc0 = fmaf(dot8_nvfp4_bf16(xr, w04, w15, w26, w37), sc, acc0); xr += x_stride;
                acc1 = fmaf(dot8_nvfp4_bf16(xr, w04, w15, w26, w37), sc, acc1); xr += x_stride;
                if (m_cnt > 2) acc2 = fmaf(dot8_nvfp4_bf16(xr, w04, w15, w26, w37), sc, acc2); xr += x_stride;
                if (m_cnt > 3) acc3 = fmaf(dot8_nvfp4_bf16(xr, w04, w15, w26, w37), sc, acc3); xr += x_stride;
                if (m_cnt > 4) acc4 = fmaf(dot8_nvfp4_bf16(xr, w04, w15, w26, w37), sc, acc4); xr += x_stride;
                if (m_cnt > 5) acc5 = fmaf(dot8_nvfp4_bf16(xr, w04, w15, w26, w37), sc, acc5);
            }
            acc0 = warp_sum(acc0);
            acc1 = warp_sum(acc1);
            if (m_cnt > 2) acc2 = warp_sum(acc2);
            if (m_cnt > 3) acc3 = warp_sum(acc3);
            if (m_cnt > 4) acc4 = warp_sum(acc4);
            if (m_cnt > 5) acc5 = warp_sum(acc5);
            if (lane == 0) {
                bf16* __restrict__ y0 = y + size_t(m0) * y_stride + size_t(n_idx);
                y0[0 * y_stride] = rounded(__fmul_rn(acc0, global));
                y0[1 * y_stride] = rounded(__fmul_rn(acc1, global));
                if (m_cnt > 2) y0[2 * y_stride] = rounded(__fmul_rn(acc2, global));
                if (m_cnt > 3) y0[3 * y_stride] = rounded(__fmul_rn(acc3, global));
                if (m_cnt > 4) y0[4 * y_stride] = rounded(__fmul_rn(acc4, global));
                if (m_cnt > 5) y0[5 * y_stride] = rounded(__fmul_rn(acc5, global));
            }
        }
    }
}
