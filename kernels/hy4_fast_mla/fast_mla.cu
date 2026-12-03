#include "fast_mla.cuh"

using namespace hy4_fast;

// 1. hy4_mla_absorb_q_fast
// Computes q_absorbed[q, h, l] = sum_{d=0..191} fp32(query[q, h, d]) * fp32(kv_b[h * 448 + d, l]).
// Grid: (Q, H, 16), Block: 128 threads (4 warps).
// Each CTA owns 32 contiguous latent dims l0..l0+31.
// Coalesced uint4 (8 BF16s = 16B) loads along stride-1 dim l (4 lanes cover 32 dims = 64B/row),
// 32 parallel K-lanes loop 6 iterations across d=0..191 while reading cached q_s[192].
extern "C" __global__ __launch_bounds__(threads) void hy4_mla_absorb_q_fast(
    const bf16* __restrict__ query,
    const bf16* __restrict__ kv_b,
    float* __restrict__ absorbed) {
    const int q = blockIdx.x;
    const int h = blockIdx.y;
    const int l0 = blockIdx.z * 32;
    const int tid = threadIdx.x;
    const size_t qh_row = size_t(q) * gridDim.y + h;

    __shared__ float q_s[nope];
    __shared__ float red[warps][32];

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

    const int col_vec = tid & 3;     // 0..3 -> 8 latent dims each (32 total)
    const int k_lane = tid >> 2;     // 0..31 -> 32 parallel d slices across 192
    const bf16* w_head = kv_b + size_t(h) * expanded * rank + l0 + col_vec * 8;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

#pragma unroll
    for (int d = k_lane; d < nope; d += 32) {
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
// Caches context[q, h, 0..511] once per CTA in __shared__ float ctx_s[512], loads each lane's
// 16 context elements into registers once, and streams W_UV rows with coalesced uint4 loads
// (8 BF16s = 16B/lane -> 256 elements/warp iter -> 2 iterations cover all 512 elements).
extern "C" __global__ __launch_bounds__(threads) void hy4_mla_project_v_gated_fast(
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
    const int q = blockIdx.x;
    const int h = blockIdx.y;
    const int H = gridDim.y;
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

    __shared__ float4 smem_sum4[2][warps];
    int buf = 0;

    // Initialize online softmax with sinks[h]: den = exp(sinks[h] - peak) = 1.0f.
    float peak = sinks[h];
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
        float total_dot = smem_sum4[buf][0].x + smem_sum4[buf][1].x +
                          smem_sum4[buf][2].x + smem_sum4[buf][3].x;
        buf ^= 1;

        float score = total_dot * 0.0625f;  // 1 / sqrt(192 + 64)
        if (score > peak) {
            float old_scale = expf(peak - score);
            acc0 = fmaf(old_scale, acc0, k01.x);
            acc1 = fmaf(old_scale, acc1, k01.y);
            acc2 = fmaf(old_scale, acc2, k23.x);
            acc3 = fmaf(old_scale, acc3, k23.y);
            den = fmaf(den, old_scale, 1.0f);
            peak = score;
        } else {
            float weight = expf(score - peak);
            acc0 = fmaf(weight, k01.x, acc0);
            acc1 = fmaf(weight, k01.y, acc1);
            acc2 = fmaf(weight, k23.x, acc2);
            acc3 = fmaf(weight, k23.y, acc3);
            den += weight;
        }
    };

    const int position = past + q;
    const int own_group = position / pool;
    const bool use_groups = (window == 0) && (groups != nullptr) && (budget > 0) && (own_group >= budget);
    const int first = use_groups ? 0 : ((window > 0) ? max(0, position + 1 - window) : 0);
    const int total = use_groups ? (budget * pool) : (position - first + 1);
    const int* g_row = use_groups ? (groups + size_t(q) * budget) : nullptr;
    int ring = (window > 0) ? (first % window) : 0;

    int i = 0;
    for (; i + 4 <= total; i += 4) {
        int slot0;
        if (use_groups) {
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
            // slot0 is 4-aligned (0, 4, ... or g << 2), so all 4 rows lie on the same 64-row page.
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

        float sc0 = (s0.x + s1.x + s2.x + s3.x) * 0.0625f;
        float sc1 = (s0.y + s1.y + s2.y + s3.y) * 0.0625f;
        float sc2 = (s0.z + s1.z + s2.z + s3.z) * 0.0625f;
        float sc3 = (s0.w + s1.w + s2.w + s3.w) * 0.0625f;

        float tile_max = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
        if (tile_max > peak) {
            float old_scale = expf(peak - tile_max);
            acc0 *= old_scale;
            acc1 *= old_scale;
            acc2 *= old_scale;
            acc3 *= old_scale;
            den *= old_scale;
            peak = tile_max;
        }
        float w0 = expf(sc0 - peak);
        float w1 = expf(sc1 - peak);
        float w2 = expf(sc2 - peak);
        float w3 = expf(sc3 - peak);

        {
            float2 a = unpack_bf16x2(k0.x), b = unpack_bf16x2(k0.y);
            acc0 = fmaf(w0, a.x, acc0);
            acc1 = fmaf(w0, a.y, acc1);
            acc2 = fmaf(w0, b.x, acc2);
            acc3 = fmaf(w0, b.y, acc3);
        }
        {
            float2 a = unpack_bf16x2(k1.x), b = unpack_bf16x2(k1.y);
            acc0 = fmaf(w1, a.x, acc0);
            acc1 = fmaf(w1, a.y, acc1);
            acc2 = fmaf(w1, b.x, acc2);
            acc3 = fmaf(w1, b.y, acc3);
        }
        {
            float2 a = unpack_bf16x2(k2.x), b = unpack_bf16x2(k2.y);
            acc0 = fmaf(w2, a.x, acc0);
            acc1 = fmaf(w2, a.y, acc1);
            acc2 = fmaf(w2, b.x, acc2);
            acc3 = fmaf(w2, b.y, acc3);
        }
        {
            float2 a = unpack_bf16x2(k3.x), b = unpack_bf16x2(k3.y);
            acc0 = fmaf(w3, a.x, acc0);
            acc1 = fmaf(w3, a.y, acc1);
            acc2 = fmaf(w3, b.x, acc2);
            acc3 = fmaf(w3, b.y, acc3);
        }
        den += (w0 + w1) + (w2 + w3);
    }

    for (; i < total; ++i) {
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

    *reinterpret_cast<float4*>(context + qh_row * rank + tid * 4) =
        make_float4(acc0 / den, acc1 / den, acc2 / den, acc3 / den);
}

// 6. hy4_mla_absorbed_short_warp
// 1-warp-per-head single-pass absorbed paged MLA kernel with ZERO __syncthreads() and ZERO shared memory.
// Grid: (Q, H, 1), Block: 32 threads (1 warp).
// Each lane owns 16 latent dims (lane*8..+7 and 256+lane*8..+7) plus 2 RoPE dims (lane*2..+1).
// Issues 2 fully coalesced uint4 (LDG.E.128, 512B/warp) + 1 uint32 (LDG.E.U32, 128B/warp) per KV row,
// pipelines 2 tokens at a time for MLP, reduces dot products via 5-step __shfl_xor_sync (SHFL.BFLY),
// maintains exact online FP32 softmax initialized with sinks[h], and stores FP32 context via 4 STG.E.128.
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
    const int q = blockIdx.x;
    const int h = blockIdx.y;
    const int H = gridDim.y;
    const int lane = threadIdx.x;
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

    // Initialize online softmax with sinks[h]: den = exp(sinks[h] - peak) = 1.0f.
    float peak = sinks[h];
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

    auto unpack_prmt = [](unsigned int u) -> float2 {
        unsigned int lo, hi;
        asm("prmt.b32 %0, %1, 0, 0x1044;" : "=r"(lo) : "r"(u));
        asm("prmt.b32 %0, %1, 0, 0x3244;" : "=r"(hi) : "r"(u));
        return make_float2(__uint_as_float(lo), __uint_as_float(hi));
    };

    auto accum_16 = [&](float w, const uint4& k_lo, const uint4& k_hi) {
        // Use prmt.b32 so ptxas keeps packed BF16x2 in 8 regs instead of hoisting 16 unpacked floats across SHFL+expf.
        {
            float2 p = unpack_prmt(k_lo.x);
            a0 = fmaf(w, p.x, a0);
            a1 = fmaf(w, p.y, a1);
        }
        {
            float2 p = unpack_prmt(k_lo.y);
            a2 = fmaf(w, p.x, a2);
            a3 = fmaf(w, p.y, a3);
        }
        {
            float2 p = unpack_prmt(k_lo.z);
            a4 = fmaf(w, p.x, a4);
            a5 = fmaf(w, p.y, a5);
        }
        {
            float2 p = unpack_prmt(k_lo.w);
            a6 = fmaf(w, p.x, a6);
            a7 = fmaf(w, p.y, a7);
        }
        {
            float2 p = unpack_prmt(k_hi.x);
            a8 = fmaf(w, p.x, a8);
            a9 = fmaf(w, p.y, a9);
        }
        {
            float2 p = unpack_prmt(k_hi.y);
            a10 = fmaf(w, p.x, a10);
            a11 = fmaf(w, p.y, a11);
        }
        {
            float2 p = unpack_prmt(k_hi.z);
            a12 = fmaf(w, p.x, a12);
            a13 = fmaf(w, p.y, a13);
        }
        {
            float2 p = unpack_prmt(k_hi.w);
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

        const float score = warp_sum_all(dot_16(k_lo, k_hi, kr_raw)) * 0.0625f;
        if (score > peak) {
            const float old_scale = expf(peak - score);
            rescale_acc(old_scale);
            accum_16(1.0f, k_lo, k_hi);
            den = fmaf(den, old_scale, 1.0f);
            peak = score;
        } else {
            const float weight = expf(score - peak);
            accum_16(weight, k_lo, k_hi);
            den += weight;
        }
    };

    const int position = past + q;
    const int own_group = position / pool;
    const bool use_groups = (window == 0) && (groups != nullptr) && (budget > 0) && (own_group >= budget);
    const int first = use_groups ? 0 : ((window > 0) ? max(0, position + 1 - window) : 0);
    const int total = use_groups ? (budget * pool) : (position - first + 1);
    const int* g_row = use_groups ? (groups + size_t(q) * budget) : nullptr;
    int ring = (window > 0) ? (first % window) : 0;

    int i = 0;
    for (; i + 2 <= total; i += 2) {
        int slot0;
        if (use_groups) {
            int g = g_row[i >> 2];
            if (g < 0 || g > own_group) continue;
            slot0 = (g << 2) + (i & 2);
            if (slot0 > position) continue;
            if (slot0 + 1 > position) {
                step_one(paged_kv_row(old, pages, chunk, past, 0, page_stride_rows, slot0));
                continue;
            }
        } else {
            slot0 = first + i;
        }

        const bf16* kv0;
        const bf16* kv1;
        if (slot0 >= past) {
            kv0 = chunk + size_t(slot0 - past) * packed;
            kv1 = kv0 + packed;
        } else if (window == 0 && slot0 + 1 < past) {
            // slot0 is 2-aligned (0, 2, ... or (g<<2)+(i&2)), so both rows lie on the same 64-row page.
            int page = pages[slot0 >> 6];
            int in_page = slot0 & (page_rows - 1);
            kv0 = old + (size_t(page) * page_stride_rows + in_page) * packed;
            kv1 = kv0 + packed;
        } else if (window > 0 && slot0 + 1 < past && ring + 1 < window) {
            kv0 = old + size_t(ring) * packed;
            kv1 = kv0 + packed;
            ring += 2;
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
        } else {
            kv0 = paged_kv_row(old, pages, chunk, past, 0, page_stride_rows, slot0);
            kv1 = paged_kv_row(old, pages, chunk, past, 0, page_stride_rows, slot0 + 1);
        }

        const uint4 k0_lo = *reinterpret_cast<const uint4*>(kv0 + lo_off);
        const uint4 k0_hi = *reinterpret_cast<const uint4*>(kv0 + hi_off);
        const unsigned int r0 = *reinterpret_cast<const unsigned int*>(kv0 + r_off);
        const uint4 k1_lo = *reinterpret_cast<const uint4*>(kv1 + lo_off);
        const uint4 k1_hi = *reinterpret_cast<const uint4*>(kv1 + hi_off);
        const unsigned int r1 = *reinterpret_cast<const unsigned int*>(kv1 + r_off);

        const float sc0 = warp_sum_all(dot_16(k0_lo, k0_hi, r0)) * 0.0625f;
        const float sc1 = warp_sum_all(dot_16(k1_lo, k1_hi, r1)) * 0.0625f;

        const float pair_max = fmaxf(sc0, sc1);
        if (pair_max > peak) {
            const float old_scale = expf(peak - pair_max);
            rescale_acc(old_scale);
            den *= old_scale;
            peak = pair_max;
        }
        const float w0 = expf(sc0 - peak);
        const float w1 = expf(sc1 - peak);
        accum_16(w0, k0_lo, k0_hi);
        accum_16(w1, k1_lo, k1_hi);
        den += w0 + w1;
    }

    if (i < total) {
        int slot = first + i;
        const bf16* kv;
        if (slot >= past) {
            kv = chunk + size_t(slot - past) * packed;
        } else if (window > 0) {
            kv = old + size_t(ring) * packed;
        } else {
            kv = paged_kv_row(old, pages, chunk, past, 0, page_stride_rows, slot);
        }
        step_one(kv);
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
