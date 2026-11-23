// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA Inkling-2 QKVR preparation + KV cache scatter & relative logits kernels (Unit I5).
//
// Entry points in one SM80 cubin (`inkling_qkv_prep.cubin`):
//   - inkling_qkv_prep_cuda: Fused per-token Q/R scale + L2-clip (+ global log-scaling tau),
//     K L2-clip + KV cache write (SWA ring or Global linear), and V parameterless RMSNorm +
//     KV cache write. Grid = (M, 10, 1), block = 128 (4 warps), 0 B static smem.
//   - inkling_qkv_prep_packed_cuda: Same QKV preparation from packed QRSG with sink/gate unpack.
//     Grid = (M, 13, 1), block = 128 (4 warps), 0 B static smem.
//   - inkling_rel_logits_cuda: Optional standalone R[M, 24, 16] @ rel_proj[16, 1024] -> BF16
//     [M, 24, 1024] materializer. Grid = (M, 24, 8), block = 128 (4 warps), 64 B static smem.
//
// Fixed Inkling-2-Mini geometry:
//   HEADS = 24, KV_HEADS = 8, GQA = 3, D = 128, D_REL = 16, REL_EXTENT = 1024.
//
// Exact rounding parity with `tools/reference_inkling2.py` & `mlx_vlm`:
//   - Q/R: FP32 multiply by q_scale/rel_scale -> L2 clip (norm + 1e-6) -> round to BF16 ->
//     if (!is_sliding && log_scaling_n_floor > 0), multiply BF16 value by FP32 tau and round to BF16.
//   - K: L2 clip (norm + 1e-6, no scale) -> round to BF16 -> store at (slot, cache_pos, kv_head, :).
//   - V: parameterless RMSNorm in FP32 (rsqrt(mean(v^2) + eps)) -> round to BF16 -> store at cache_pos.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int HEADS = 24;
constexpr int KV_HEADS = 8;
constexpr int D = 128;
constexpr int D_REL = 16;
constexpr int REL_EXTENT = 1024;
constexpr int NUM_WARPS = 4;
constexpr int BLOCK_THREADS = NUM_WARPS * 32;  // 128
constexpr float L2_CLIP_EPS = 1.0e-6f;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void unpack_u2_bf16x4(
    uint2 raw,
    float& v0,
    float& v1,
    float& v2,
    float& v3
) {
    const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f0 = __bfloat1622float2(p0);
    const float2 f1 = __bfloat1622float2(p1);
    v0 = f0.x;
    v1 = f0.y;
    v2 = f1.x;
    v3 = f1.y;
}

__device__ __forceinline__ uint2 pack_bf16x4_u2(
    __nv_bfloat16 b0,
    __nv_bfloat16 b1,
    __nv_bfloat16 b2,
    __nv_bfloat16 b3
) {
    const __nv_bfloat162 p0 = __halves2bfloat162(b0, b1);
    const __nv_bfloat162 p1 = __halves2bfloat162(b2, b3);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&p0);
    out.y = *reinterpret_cast<const uint32_t*>(&p1);
    return out;
}

}  // namespace

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 8) void inkling_qkv_prep_cuda(
    const __nv_bfloat16* __restrict__ q_in_ptr,
    const __nv_bfloat16* __restrict__ r_in_ptr,
    const __nv_bfloat16* __restrict__ k_in_ptr,
    const __nv_bfloat16* __restrict__ v_in_ptr,
    const __nv_bfloat16* __restrict__ q_scale_ptr,
    const __nv_bfloat16* __restrict__ rel_scale_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ r_out_ptr,
    __nv_bfloat16* __restrict__ k_cache_ptr,
    __nv_bfloat16* __restrict__ v_cache_ptr,
    int32_t kv_cache_slot_stride,
    int32_t /*sliding_window_size*/,
    int32_t is_sliding,
    int32_t log_scaling_n_floor,
    float log_scaling_alpha,
    float qk_clip_thresh,
    float rel_clip_thresh,
    float rms_norm_eps,
    int32_t use_value_norm
) {
    // Grid: (M, 10, 1), block: 128 (4 warps).
    //   blockIdx.y in [0..5]: 24 Q heads (dim 128) + matching 24 R heads (dim 16).
    //   blockIdx.y in [6..7]: 8 K heads (dim 128) -> L2 clip -> KV cache.
    //   blockIdx.y in [8..9]: 8 V heads (dim 128) -> parameterless RMSNorm -> KV cache.
    const int tok = static_cast<int>(blockIdx.x);
    const int group = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t slot = slot_ids_ptr[tok];
    const int32_t pos = positions_ptr[tok];

    if (group < 6) {
        const int h = group * NUM_WARPS + warp;
        const bool apply_tau = (is_sliding == 0) && (log_scaling_n_floor > 0);
        float tau = 1.0f;
        if (apply_tau) {
            const float pos_1based = (pos >= 0) ? static_cast<float>(pos + 1) : 1.0f;
            const float ratio = fmaxf(pos_1based / static_cast<float>(log_scaling_n_floor), 1.0f);
            tau = 1.0f + log_scaling_alpha * logf(ratio);
        }

        // 1. Q[tok, h, 0..127]: 4 contiguous BF16 elements per lane.
        const int d = lane * 4;
        const int64_t q_off = (static_cast<int64_t>(tok) * HEADS + h) * D + d;
        const int64_t qs_off = static_cast<int64_t>(h) * D + d;
        float q0, q1, q2, q3;
        float s0, s1, s2, s3;
        unpack_u2_bf16x4(*reinterpret_cast<const uint2*>(q_in_ptr + q_off), q0, q1, q2, q3);
        unpack_u2_bf16x4(*reinterpret_cast<const uint2*>(q_scale_ptr + qs_off), s0, s1, s2, s3);
        q0 *= s0;
        q1 *= s1;
        q2 *= s2;
        q3 *= s3;
        const float q_sum_sq = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        const float q_factor = fminf(qk_clip_thresh / (sqrtf(q_sum_sq) + L2_CLIP_EPS), 1.0f);

        __nv_bfloat16 qb0 = __float2bfloat16_rn(q0 * q_factor);
        __nv_bfloat16 qb1 = __float2bfloat16_rn(q1 * q_factor);
        __nv_bfloat16 qb2 = __float2bfloat16_rn(q2 * q_factor);
        __nv_bfloat16 qb3 = __float2bfloat16_rn(q3 * q_factor);
        if (apply_tau) {
            qb0 = __float2bfloat16_rn(__bfloat162float(qb0) * tau);
            qb1 = __float2bfloat16_rn(__bfloat162float(qb1) * tau);
            qb2 = __float2bfloat16_rn(__bfloat162float(qb2) * tau);
            qb3 = __float2bfloat16_rn(__bfloat162float(qb3) * tau);
        }
        *reinterpret_cast<uint2*>(q_out_ptr + q_off) = pack_bf16x4_u2(qb0, qb1, qb2, qb3);

        // 2. R[tok, h, 0..15]: lanes 0..7 each process 2 contiguous BF16 elements.
        float r0 = 0.0f;
        float r1 = 0.0f;
        const int rd = lane * 2;
        const int64_t r_off = (static_cast<int64_t>(tok) * HEADS + h) * D_REL + rd;
        if (lane < (D_REL / 2)) {
            const int64_t rs_off = static_cast<int64_t>(h) * D_REL + rd;
            const float2 rf = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(r_in_ptr + r_off)
            );
            const float2 rsf = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(rel_scale_ptr + rs_off)
            );
            r0 = rf.x * rsf.x;
            r1 = rf.y * rsf.y;
        }
        const float r_sum_sq = warp_reduce_sum(r0 * r0 + r1 * r1);
        const float r_factor = fminf(rel_clip_thresh / (sqrtf(r_sum_sq) + L2_CLIP_EPS), 1.0f);
        if (lane < (D_REL / 2)) {
            __nv_bfloat16 rb0 = __float2bfloat16_rn(r0 * r_factor);
            __nv_bfloat16 rb1 = __float2bfloat16_rn(r1 * r_factor);
            if (apply_tau) {
                rb0 = __float2bfloat16_rn(__bfloat162float(rb0) * tau);
                rb1 = __float2bfloat16_rn(__bfloat162float(rb1) * tau);
            }
            *reinterpret_cast<__nv_bfloat162*>(r_out_ptr + r_off) = __halves2bfloat162(rb0, rb1);
        }
        return;
    }

    if (slot < 0 || pos < 0 || kv_cache_slot_stride <= 0) {
        return;
    }
    const int32_t cache_pos = (is_sliding != 0) ? (pos % kv_cache_slot_stride) : pos;
    if (cache_pos < 0 || cache_pos >= kv_cache_slot_stride) {
        return;
    }

    const int d = lane * 4;
    if (group < 8) {
        // 3. K[tok, kh, 0..127] -> L2 clip (no scale) -> k_cache[slot, cache_pos, kh, :].
        const int kh = (group - 6) * NUM_WARPS + warp;
        const int64_t k_in_off = (static_cast<int64_t>(tok) * KV_HEADS + kh) * D + d;
        float k0, k1, k2, k3;
        unpack_u2_bf16x4(*reinterpret_cast<const uint2*>(k_in_ptr + k_in_off), k0, k1, k2, k3);
        const float k_sum_sq = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        const float k_factor = fminf(qk_clip_thresh / (sqrtf(k_sum_sq) + L2_CLIP_EPS), 1.0f);
        const uint2 packed = pack_bf16x4_u2(
            __float2bfloat16_rn(k0 * k_factor),
            __float2bfloat16_rn(k1 * k_factor),
            __float2bfloat16_rn(k2 * k_factor),
            __float2bfloat16_rn(k3 * k_factor)
        );
        const int64_t dst_off =
            ((static_cast<int64_t>(slot) * kv_cache_slot_stride + cache_pos) * KV_HEADS + kh) * D +
            d;
        *reinterpret_cast<uint2*>(k_cache_ptr + dst_off) = packed;
        return;
    }

    if (group < 10) {
        // 4. V[tok, kh, 0..127] -> parameterless RMSNorm -> v_cache[slot, cache_pos, kh, :].
        const int kh = (group - 8) * NUM_WARPS + warp;
        const int64_t v_in_off = (static_cast<int64_t>(tok) * KV_HEADS + kh) * D + d;
        const uint2 raw_v = *reinterpret_cast<const uint2*>(v_in_ptr + v_in_off);
        uint2 out_v = raw_v;
        if (use_value_norm != 0) {
            float v0, v1, v2, v3;
            unpack_u2_bf16x4(raw_v, v0, v1, v2, v3);
            const float v_sum_sq = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float inv_rms = rsqrtf(v_sum_sq * (1.0f / static_cast<float>(D)) + rms_norm_eps);
            out_v = pack_bf16x4_u2(
                __float2bfloat16_rn(v0 * inv_rms),
                __float2bfloat16_rn(v1 * inv_rms),
                __float2bfloat16_rn(v2 * inv_rms),
                __float2bfloat16_rn(v3 * inv_rms)
            );
        }
        const int64_t dst_off =
            ((static_cast<int64_t>(slot) * kv_cache_slot_stride + cache_pos) * KV_HEADS + kh) * D +
            d;
        *reinterpret_cast<uint2*>(v_cache_ptr + dst_off) = out_v;
    }
}

extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 8) void inkling_rel_logits_cuda(
    const __nv_bfloat16* __restrict__ r_ptr,
    const __nv_bfloat16* __restrict__ rel_proj_ptr,
    __nv_bfloat16* __restrict__ rel_logits_ptr,
    int32_t rel_extent
) {
    // Grid: (M, 24, 8), block: 128. Static smem: 64 B.
    const int tok = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int col_tile = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ alignas(16) float s_r[D_REL];

    if (tid < D_REL) {
        const int64_t r_off = (static_cast<int64_t>(tok) * HEADS + head) * D_REL + tid;
        s_r[tid] = __bfloat162float(r_ptr[r_off]);
    }
    __syncthreads();

    const int eff_extent = (rel_extent > 0) ? rel_extent : REL_EXTENT;
    const int col = col_tile * BLOCK_THREADS + tid;
    if (col < eff_extent) {
        float acc = 0.0f;
        #pragma unroll
        for (int d = 0; d < D_REL; ++d) {
            const float p = __bfloat162float(
                rel_proj_ptr[static_cast<int64_t>(d) * eff_extent + col]
            );
            acc += s_r[d] * p;
        }
        const int64_t out_off = (static_cast<int64_t>(tok) * HEADS + head) * eff_extent + col;
        rel_logits_ptr[out_off] = __float2bfloat16_rn(acc);
    }
}

namespace {

constexpr int Q_DIM = HEADS * D;
constexpr int R_DIM = HEADS * D_REL;
constexpr int SINK_OFFSET = Q_DIM + R_DIM;
constexpr int GATE_OFFSET = SINK_OFFSET + HEADS;
constexpr int PACKED_QRSG_DIM = GATE_OFFSET + Q_DIM;

__device__ __forceinline__ uint2 load_bf16x4(const __nv_bfloat16* src) {
    if ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) {
        return *reinterpret_cast<const uint2*>(src);
    }
    return pack_bf16x4_u2(src[0], src[1], src[2], src[3]);
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* dst, uint2 raw) {
    if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
        *reinterpret_cast<uint2*>(dst) = raw;
    } else {
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        dst[0] = __low2bfloat16(p0);
        dst[1] = __high2bfloat16(p0);
        dst[2] = __low2bfloat16(p1);
        dst[3] = __high2bfloat16(p1);
    }
}

__device__ __forceinline__ float2 load_bf16x2(const __nv_bfloat16* src) {
    if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u) {
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src));
    }
    return make_float2(__bfloat162float(src[0]), __bfloat162float(src[1]));
}

__device__ __forceinline__ void store_bf16x2(
    __nv_bfloat16* dst, __nv_bfloat16 a, __nv_bfloat16 b
) {
    if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) {
        *reinterpret_cast<__nv_bfloat162*>(dst) = __halves2bfloat162(a, b);
    } else {
        dst[0] = a;
        dst[1] = b;
    }
}

__device__ __forceinline__ void copy_bf16x8(const __nv_bfloat16* src, __nv_bfloat16* dst) {
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = src[i];
        }
    }
}

}  // namespace

// Keep the arithmetic and BF16 rounding order in sync with inkling_qkv_prep_cuda.
extern "C" __global__ __launch_bounds__(BLOCK_THREADS, 8) void inkling_qkv_prep_packed_cuda(
    const __nv_bfloat16* __restrict__ packed_qrsg_ptr,
    const __nv_bfloat16* __restrict__ k_in_ptr,
    const __nv_bfloat16* __restrict__ v_in_ptr,
    const __nv_bfloat16* __restrict__ q_scale_ptr,
    const __nv_bfloat16* __restrict__ rel_scale_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ positions_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ r_out_ptr,
    __nv_bfloat16* __restrict__ sink_out_ptr,
    __nv_bfloat16* __restrict__ gate_out_ptr,
    __nv_bfloat16* __restrict__ k_cache_ptr,
    __nv_bfloat16* __restrict__ v_cache_ptr,
    int32_t M,
    int32_t kv_cache_slot_stride,
    int32_t sliding_window_size,
    int32_t is_sliding,
    int32_t log_scaling_n_floor,
    float log_scaling_alpha,
    float qk_clip_thresh,
    float rel_clip_thresh,
    float rms_norm_eps,
    int32_t use_value_norm
) {
    // Grid: (M, 13, 1), block: 128. Groups 0..5 prepare Q/R, 6..7 scatter K,
    // 8..9 scatter V, and 10..12 unpack sink and gate.
    (void)sliding_window_size;
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= M || M <= 0) {
        return;
    }
    const int64_t tok64 = static_cast<int64_t>(tok);
    const int group = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* packed_row = packed_qrsg_ptr + tok64 * PACKED_QRSG_DIM;
    if (group >= 10) {
        const int gate_col = ((group - 10) * BLOCK_THREADS + tid) * 8;
        copy_bf16x8(packed_row + GATE_OFFSET + gate_col, gate_out_ptr + tok64 * Q_DIM + gate_col);
        if (group == 10 && tid < HEADS / 8) {
            const int sink_col = tid * 8;
            copy_bf16x8(packed_row + SINK_OFFSET + sink_col, sink_out_ptr + tok64 * HEADS + sink_col);
        }
        return;
    }

    const int32_t pos = positions_ptr[tok64];

    if (group < 6) {
        const int h = group * NUM_WARPS + warp;
        const bool apply_tau = (is_sliding == 0) && (log_scaling_n_floor > 0);
        float tau = 1.0f;
        if (apply_tau) {
            const int64_t pos_1based = static_cast<int64_t>(pos) + 1;
            const float ratio = pos_1based > static_cast<int64_t>(log_scaling_n_floor)
                ? static_cast<float>(pos_1based) / static_cast<float>(log_scaling_n_floor)
                : 1.0f;
            tau = 1.0f + log_scaling_alpha * logf(ratio);
        }

        // 1. Q[tok, h, 0..127]: 4 contiguous BF16 elements per lane.
        const int d = lane * 4;
        const int qs_off = h * D + d;
        const int64_t q_off = tok64 * Q_DIM + qs_off;
        float q0, q1, q2, q3;
        float s0, s1, s2, s3;
        unpack_u2_bf16x4(load_bf16x4(packed_row + qs_off), q0, q1, q2, q3);
        unpack_u2_bf16x4(load_bf16x4(q_scale_ptr + qs_off), s0, s1, s2, s3);
        q0 *= s0;
        q1 *= s1;
        q2 *= s2;
        q3 *= s3;
        const float q_sum_sq = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        const float q_factor = fminf(qk_clip_thresh / (sqrtf(q_sum_sq) + L2_CLIP_EPS), 1.0f);

        __nv_bfloat16 qb0 = __float2bfloat16_rn(q0 * q_factor);
        __nv_bfloat16 qb1 = __float2bfloat16_rn(q1 * q_factor);
        __nv_bfloat16 qb2 = __float2bfloat16_rn(q2 * q_factor);
        __nv_bfloat16 qb3 = __float2bfloat16_rn(q3 * q_factor);
        if (apply_tau) {
            qb0 = __float2bfloat16_rn(__bfloat162float(qb0) * tau);
            qb1 = __float2bfloat16_rn(__bfloat162float(qb1) * tau);
            qb2 = __float2bfloat16_rn(__bfloat162float(qb2) * tau);
            qb3 = __float2bfloat16_rn(__bfloat162float(qb3) * tau);
        }
        store_bf16x4(q_out_ptr + q_off, pack_bf16x4_u2(qb0, qb1, qb2, qb3));

        // 2. R[tok, h, 0..15]: lanes 0..7 each process 2 contiguous BF16 elements.
        float r0 = 0.0f;
        float r1 = 0.0f;
        const int rd = lane * 2;
        const int rs_off = h * D_REL + rd;
        if (lane < (D_REL / 2)) {
            const float2 rf = load_bf16x2(packed_row + Q_DIM + rs_off);
            const float2 rsf = load_bf16x2(rel_scale_ptr + rs_off);
            r0 = rf.x * rsf.x;
            r1 = rf.y * rsf.y;
        }
        const float r_sum_sq = warp_reduce_sum(r0 * r0 + r1 * r1);
        const float r_factor = fminf(rel_clip_thresh / (sqrtf(r_sum_sq) + L2_CLIP_EPS), 1.0f);
        if (lane < (D_REL / 2)) {
            __nv_bfloat16 rb0 = __float2bfloat16_rn(r0 * r_factor);
            __nv_bfloat16 rb1 = __float2bfloat16_rn(r1 * r_factor);
            if (apply_tau) {
                rb0 = __float2bfloat16_rn(__bfloat162float(rb0) * tau);
                rb1 = __float2bfloat16_rn(__bfloat162float(rb1) * tau);
            }
            store_bf16x2(r_out_ptr + tok64 * R_DIM + rs_off, rb0, rb1);
        }
        return;
    }

    const int32_t slot = slot_ids_ptr[tok64];
    if (slot < 0 || pos < 0 || kv_cache_slot_stride <= 0) {
        return;
    }
    const int32_t cache_pos = (is_sliding != 0) ? (pos % kv_cache_slot_stride) : pos;
    if (cache_pos < 0 || cache_pos >= kv_cache_slot_stride) {
        return;
    }

    const int d = lane * 4;
    if (group < 8) {
        // 3. K[tok, kh, 0..127] -> L2 clip (no scale) -> k_cache[slot, cache_pos, kh, :].
        const int kh = (group - 6) * NUM_WARPS + warp;
        const int64_t k_in_off = (tok64 * KV_HEADS + kh) * D + d;
        float k0, k1, k2, k3;
        unpack_u2_bf16x4(load_bf16x4(k_in_ptr + k_in_off), k0, k1, k2, k3);
        const float k_sum_sq = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        const float k_factor = fminf(qk_clip_thresh / (sqrtf(k_sum_sq) + L2_CLIP_EPS), 1.0f);
        const uint2 packed = pack_bf16x4_u2(
            __float2bfloat16_rn(k0 * k_factor),
            __float2bfloat16_rn(k1 * k_factor),
            __float2bfloat16_rn(k2 * k_factor),
            __float2bfloat16_rn(k3 * k_factor)
        );
        const int64_t dst_off =
            ((static_cast<int64_t>(slot) * kv_cache_slot_stride + cache_pos) * KV_HEADS + kh) * D +
            d;
        store_bf16x4(k_cache_ptr + dst_off, packed);
        return;
    }

    if (group < 10) {
        // 4. V[tok, kh, 0..127] -> parameterless RMSNorm -> v_cache[slot, cache_pos, kh, :].
        const int kh = (group - 8) * NUM_WARPS + warp;
        const int64_t v_in_off = (tok64 * KV_HEADS + kh) * D + d;
        const uint2 raw_v = load_bf16x4(v_in_ptr + v_in_off);
        uint2 out_v = raw_v;
        if (use_value_norm != 0) {
            float v0, v1, v2, v3;
            unpack_u2_bf16x4(raw_v, v0, v1, v2, v3);
            const float v_sum_sq = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float inv_rms = rsqrtf(v_sum_sq * (1.0f / static_cast<float>(D)) + rms_norm_eps);
            out_v = pack_bf16x4_u2(
                __float2bfloat16_rn(v0 * inv_rms),
                __float2bfloat16_rn(v1 * inv_rms),
                __float2bfloat16_rn(v2 * inv_rms),
                __float2bfloat16_rn(v3 * inv_rms)
            );
        }
        const int64_t dst_off =
            ((static_cast<int64_t>(slot) * kv_cache_slot_stride + cache_pos) * KV_HEADS + kh) * D +
            d;
        store_bf16x4(v_cache_ptr + dst_off, out_v);
    }
}
