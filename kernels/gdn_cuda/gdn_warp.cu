// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA sub-warp-private-row gated delta rule (GDN) recurrence kernels.
//
// Eight entry points:
//   - gdn_prefill_prepare: unpacks conv_output into L2-normalized FP32 q/k,
//     BF16 v, and FP32 decay/beta once per (token, head) (replaces
//     gdn_unpack_qkv on prefill so the recurrence loop does zero exp/log/norm).
//   - gdn_prefill_warp: prepared sub-warp-private-row recurrence with
//     FINAL_STATE_ONLY=true (writes final state once per sequence).
//   - gdn_recurrent_warp: prepared sub-warp-private-row recurrence for decode
//     and MTP steps (writes per-token state snapshots to ssm_state_indices,
//     stride 5).
//   - gdn_recurrent_warp_k8: Wave Q27 extended decode/MTP recurrence (stride 8,
//     supporting up to 7 drafts / 8 verify tokens).
//   - gdn_conv_prepare_ba_cuda: Wave Q21 fused decode/MTP causal-conv1d + SiLU +
//     conv_state update + snapshot + L2-normalized FP32 q/k + BF16 v + direct
//     in_proj_ba decay/beta (eliminates split_ba_bf16 + Triton gdn_conv_prepare,
//     stride/snapshot 5).
//   - gdn_conv_prepare_ba_k8_cuda: Wave Q27 extended fused decode/MTP conv+prepare
//     (stride/snapshot 8, supporting up to 7 drafts / 8 verify tokens).
//   - gdn_gated_rms_norm_cuda: Wave Q21 1-warp-per-(token, head) vectorized
//     gated RMSNorm replacing Triton gdn_gated_rms_norm_kernel.
//   - gdn_batch_commit_restore_cuda: Wave D4 (Q44) single-launch multi-layer
//     commit restore for GDN conv_state snapshots + QSA extended-ring snapshots.
//
// Zero shared memory and zero __syncthreads(): dot products reduce strictly in
// registers via log2(LANES_PER_ROW) interleaved __shfl_xor_sync butterfly steps.

#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#ifndef GDN_PREFILL_LANES_PER_ROW
#define GDN_PREFILL_LANES_PER_ROW 8
#endif

#ifndef GDN_PREFILL_R_V
#define GDN_PREFILL_R_V 1
#endif

#ifndef GDN_PREFILL_WARPS_PER_BLOCK
#define GDN_PREFILL_WARPS_PER_BLOCK 2
#endif

#ifndef GDN_DECODE_LANES_PER_ROW
#define GDN_DECODE_LANES_PER_ROW 16
#endif

#ifndef GDN_DECODE_R_V
#define GDN_DECODE_R_V 2
#endif

#ifndef GDN_DECODE_WARPS_PER_BLOCK
#define GDN_DECODE_WARPS_PER_BLOCK 2
#endif

#ifndef GDN_STREAMING_STORE
#define GDN_STREAMING_STORE 0
#endif

namespace {

constexpr int GDN_H = 16;
constexpr int GDN_HV = 48;
constexpr int GDN_GROUP = GDN_HV / GDN_H;
constexpr int GDN_K = 128;
constexpr int GDN_V = 128;
constexpr int GDN_KEY_DIM = GDN_H * GDN_K;        // 2048
constexpr int GDN_VALUE_DIM = GDN_HV * GDN_V;     // 6144
constexpr int GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_VALUE_DIM;  // 10240
constexpr int64_t GDN_HEAD_STATE_STRIDE = static_cast<int64_t>(GDN_V) * GDN_K;
constexpr int64_t GDN_STATE_STRIDE = static_cast<int64_t>(GDN_HV) * GDN_HEAD_STATE_STRIDE;
constexpr int64_t GDN_INDICES_SEQ_STRIDE = 5;
constexpr int GDN_CONV_STATE_STRIDE = 7;
constexpr int64_t GDN_CONV_STATE_SEQ_STRIDE =
    static_cast<int64_t>(GDN_CONV_DIM) * GDN_CONV_STATE_STRIDE;  // 71680
constexpr int GDN_SNAPSHOT_TOKENS = 5;
constexpr int GDN_BA_STRIDE = 2 * GDN_HV;  // 96: [b(0..48), a(48..96)]

__device__ __forceinline__ float4 load_bf16x4_as_f32(const __nv_bfloat16* ptr) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f0 = __bfloat1622float2(lo);
    const float2 f1 = __bfloat1622float2(hi);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float4 load_bf16x4_cg_as_f32(const __nv_bfloat16* ptr) {
    const uint2 raw = __ldcg(reinterpret_cast<const uint2*>(ptr));
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f0 = __bfloat1622float2(lo);
    const float2 f1 = __bfloat1622float2(hi);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

template <bool STREAMING>
__device__ __forceinline__ void store_f32x4(float* ptr, float4 val) {
    if constexpr (STREAMING) {
        __stcs(reinterpret_cast<float4*>(ptr), val);
    } else {
        *reinterpret_cast<float4*>(ptr) = val;
    }
}

template <int R_V>
__device__ __forceinline__ void load_v_rows(const __nv_bfloat16* ptr, float (&vals)[R_V]) {
    if constexpr (R_V == 4) {
        const float4 vf = load_bf16x4_as_f32(ptr);
        vals[0] = vf.x;
        vals[1] = vf.y;
        vals[2] = vf.z;
        vals[3] = vf.w;
    } else if constexpr (R_V == 2) {
        const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ptr));
        vals[0] = vf.x;
        vals[1] = vf.y;
    } else {
        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            vals[r] = __bfloat162float(ptr[r]);
        }
    }
}

template <int R_V>
__device__ __forceinline__ void store_o_rows(__nv_bfloat16* ptr, const float (&vals)[R_V]) {
    if constexpr (R_V == 4) {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(vals[0], vals[1]);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(vals[2], vals[3]);
        uint2 raw;
        raw.x = *reinterpret_cast<const unsigned int*>(&lo);
        raw.y = *reinterpret_cast<const unsigned int*>(&hi);
        *reinterpret_cast<uint2*>(ptr) = raw;
    } else if constexpr (R_V == 2) {
        const __nv_bfloat162 raw = __floats2bfloat162_rn(vals[0], vals[1]);
        *reinterpret_cast<__nv_bfloat162*>(ptr) = raw;
    } else {
        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            ptr[r] = __float2bfloat16_rn(vals[r]);
        }
    }
}

template <int L, int R_V>
__device__ __forceinline__ void subwarp_reduce_sum_rows(float (&vals)[R_V]) {
    #pragma unroll
    for (int offset = L >> 1; offset >= 1; offset >>= 1) {
        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            vals[r] += __shfl_xor_sync(0xffffffffu, vals[r], offset, L);
        }
    }
}

template <
    int L,
    int R_V,
    int WARPS_PER_BLOCK,
    bool FINAL_STATE_ONLY,
    bool OVERLAP_QK,
    bool STREAMING,
    int INDICES_SEQ_STRIDE = GDN_INDICES_SEQ_STRIDE>
__device__ __forceinline__ void gdn_recurrent_prepared_impl(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ o,
    const float* h0,  // May alias ht (states.recurrent); do not __restrict__.
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ num_accepted_tokens,
    const int64_t N,
    const int64_t T) {
    (void)T;
    static_assert(L == 4 || L == 8 || L == 16 || L == 32, "L must be 4, 8, 16, or 32");
    constexpr int GROUPS_PER_WARP = 32 / L;
    constexpr int VEC_COUNT = GDN_K / (L * 4);
    constexpr int VEC_STRIDE = L * 4;

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane_in_row = lane & (L - 1);
    const int group_in_warp = lane / L;
    const int v_base =
        ((static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp_id) * GROUPS_PER_WARP +
         group_in_warp) * R_V;
    const int i_nh = static_cast<int>(blockIdx.y);
    const int i_n = i_nh / GDN_HV;
    const int i_hv = i_nh % GDN_HV;
    const int i_h = i_hv / GDN_GROUP;

    if (static_cast<int64_t>(i_n) >= N || v_base >= GDN_V) {
        return;
    }

    const int64_t bos = static_cast<int64_t>(cu_seqlens[i_n]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[i_n + 1]);
    const int64_t seq_len = eos - bos;
    if (seq_len <= 0) {
        return;
    }

    const int64_t init_tok = static_cast<int64_t>(num_accepted_tokens[i_n]) - 1;
    const int64_t state_idx = static_cast<int64_t>(
        ssm_state_indices[static_cast<int64_t>(i_n) * static_cast<int64_t>(INDICES_SEQ_STRIDE) +
                          init_tok]);
    if (state_idx <= 0) {
        return;
    }

    const int64_t lane_k_off = static_cast<int64_t>(lane_in_row) * 4;
    const int64_t head_v_k_off =
        static_cast<int64_t>(i_hv) * GDN_HEAD_STATE_STRIDE +
        static_cast<int64_t>(v_base) * GDN_K + lane_k_off;
    const float* h0_base = h0 + state_idx * GDN_STATE_STRIDE + head_v_k_off;

    float4 h[R_V][VEC_COUNT];
    #pragma unroll
    for (int r = 0; r < R_V; ++r) {
        #pragma unroll
        for (int c = 0; c < VEC_COUNT; ++c) {
            h[r][c] = *reinterpret_cast<const float4*>(
                h0_base + static_cast<int64_t>(r) * GDN_K + c * VEC_STRIDE);
        }
    }

    const float* p_q = q + (bos * GDN_H + i_h) * GDN_K + lane_k_off;
    const float* p_k = k + (bos * GDN_H + i_h) * GDN_K + lane_k_off;
    const __nv_bfloat16* p_v = v + (bos * GDN_HV + i_hv) * GDN_V + v_base;
    __nv_bfloat16* p_o = o + (bos * GDN_HV + i_hv) * GDN_V + v_base;
    const float* p_decay = decay + bos * GDN_HV + i_hv;
    const float* p_beta = beta + bos * GDN_HV + i_hv;

    for (int64_t i_t = 0; i_t < seq_len; ++i_t) {
        const float decay_val = *p_decay;
        const float beta_val = *p_beta;
        float v_vals[R_V];
        float o_acc[R_V];

        if constexpr (OVERLAP_QK) {
            // Prefill: keep q and k loads in flight together to hide loop latency.
            float4 k_vec[VEC_COUNT];
            float4 q_vec[VEC_COUNT];
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                k_vec[c] = *reinterpret_cast<const float4*>(p_k + c * VEC_STRIDE);
                q_vec[c] = *reinterpret_cast<const float4*>(p_q + c * VEC_STRIDE);
            }
            load_v_rows<R_V>(p_v, v_vals);

            float kv_dot[R_V];
            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                float acc = 0.0f;
                #pragma unroll
                for (int c = 0; c < VEC_COUNT; ++c) {
                    h[r][c].x *= decay_val;
                    h[r][c].y *= decay_val;
                    h[r][c].z *= decay_val;
                    h[r][c].w *= decay_val;
                    acc = fmaf(h[r][c].x, k_vec[c].x,
                          fmaf(h[r][c].y, k_vec[c].y,
                          fmaf(h[r][c].z, k_vec[c].z,
                          fmaf(h[r][c].w, k_vec[c].w, acc))));
                }
                kv_dot[r] = acc;
            }
            subwarp_reduce_sum_rows<L, R_V>(kv_dot);

            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                const float dv = (v_vals[r] - kv_dot[r]) * beta_val;
                float acc = 0.0f;
                #pragma unroll
                for (int c = 0; c < VEC_COUNT; ++c) {
                    h[r][c].x = fmaf(dv, k_vec[c].x, h[r][c].x);
                    h[r][c].y = fmaf(dv, k_vec[c].y, h[r][c].y);
                    h[r][c].z = fmaf(dv, k_vec[c].z, h[r][c].z);
                    h[r][c].w = fmaf(dv, k_vec[c].w, h[r][c].w);
                    acc = fmaf(h[r][c].x, q_vec[c].x,
                          fmaf(h[r][c].y, q_vec[c].y,
                          fmaf(h[r][c].z, q_vec[c].z,
                          fmaf(h[r][c].w, q_vec[c].w, acc))));
                }
                o_acc[r] = acc;
            }
            subwarp_reduce_sum_rows<L, R_V>(o_acc);
        } else {
            // Decode: reuse one vector register bank for k then q to maximize HBM-bound occupancy.
            float4 vec[VEC_COUNT];
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                vec[c] = *reinterpret_cast<const float4*>(p_k + c * VEC_STRIDE);
            }
            load_v_rows<R_V>(p_v, v_vals);

            float kv_dot[R_V];
            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                float acc = 0.0f;
                #pragma unroll
                for (int c = 0; c < VEC_COUNT; ++c) {
                    h[r][c].x *= decay_val;
                    h[r][c].y *= decay_val;
                    h[r][c].z *= decay_val;
                    h[r][c].w *= decay_val;
                    acc = fmaf(h[r][c].x, vec[c].x,
                          fmaf(h[r][c].y, vec[c].y,
                          fmaf(h[r][c].z, vec[c].z,
                          fmaf(h[r][c].w, vec[c].w, acc))));
                }
                kv_dot[r] = acc;
            }
            subwarp_reduce_sum_rows<L, R_V>(kv_dot);

            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                const float dv = (v_vals[r] - kv_dot[r]) * beta_val;
                #pragma unroll
                for (int c = 0; c < VEC_COUNT; ++c) {
                    h[r][c].x = fmaf(dv, vec[c].x, h[r][c].x);
                    h[r][c].y = fmaf(dv, vec[c].y, h[r][c].y);
                    h[r][c].z = fmaf(dv, vec[c].z, h[r][c].z);
                    h[r][c].w = fmaf(dv, vec[c].w, h[r][c].w);
                }
            }

            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                vec[c] = *reinterpret_cast<const float4*>(p_q + c * VEC_STRIDE);
            }

            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                float acc = 0.0f;
                #pragma unroll
                for (int c = 0; c < VEC_COUNT; ++c) {
                    acc = fmaf(h[r][c].x, vec[c].x,
                          fmaf(h[r][c].y, vec[c].y,
                          fmaf(h[r][c].z, vec[c].z,
                          fmaf(h[r][c].w, vec[c].w, acc))));
                }
                o_acc[r] = acc;
            }
            subwarp_reduce_sum_rows<L, R_V>(o_acc);
        }

        if (lane_in_row == 0) {
            store_o_rows<R_V>(p_o, o_acc);
        }

        if constexpr (!FINAL_STATE_ONLY) {
            const int64_t final_state_idx = static_cast<int64_t>(
                ssm_state_indices[static_cast<int64_t>(i_n) *
                                      static_cast<int64_t>(INDICES_SEQ_STRIDE) +
                                  i_t]);
            if (final_state_idx > 0) {
                float* ht_base = ht + final_state_idx * GDN_STATE_STRIDE + head_v_k_off;
                #pragma unroll
                for (int r = 0; r < R_V; ++r) {
                    #pragma unroll
                    for (int c = 0; c < VEC_COUNT; ++c) {
                        store_f32x4<STREAMING>(
                            ht_base + static_cast<int64_t>(r) * GDN_K + c * VEC_STRIDE, h[r][c]);
                    }
                }
            }
        }

        p_q += GDN_H * GDN_K;
        p_k += GDN_H * GDN_K;
        p_v += GDN_HV * GDN_V;
        p_o += GDN_HV * GDN_V;
        p_decay += GDN_HV;
        p_beta += GDN_HV;
    }

    if constexpr (FINAL_STATE_ONLY) {
        const int64_t final_state_idx = static_cast<int64_t>(
            ssm_state_indices[static_cast<int64_t>(i_n) *
                              static_cast<int64_t>(INDICES_SEQ_STRIDE)]);
        if (final_state_idx > 0) {
            float* ht_base = ht + final_state_idx * GDN_STATE_STRIDE + head_v_k_off;
            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                #pragma unroll
                for (int c = 0; c < VEC_COUNT; ++c) {
                    store_f32x4<STREAMING>(
                        ht_base + static_cast<int64_t>(r) * GDN_K + c * VEC_STRIDE, h[r][c]);
                }
            }
        }
    }
}

}  // namespace

// Grid: (M, 80, 1), Block: (32, 1, 1) — one warp per (token, 128-element head).
extern "C" __global__ __launch_bounds__(32)
void gdn_prefill_prepare(
    const __nv_bfloat16* __restrict__ conv_ptr,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    float* __restrict__ prepared_q_ptr,
    float* __restrict__ prepared_k_ptr,
    __nv_bfloat16* __restrict__ v_ptr,
    float* __restrict__ decay_ptr,
    float* __restrict__ beta_ptr,
    float scale,
    float softplus_beta,
    float softplus_threshold) {
    const int64_t token = static_cast<int64_t>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* src = conv_ptr + token * GDN_CONV_DIM + chunk * GDN_K + lane * 4;

    if (chunk < 2 * GDN_H) {
        float4 val = load_bf16x4_as_f32(src);
        float sq = fmaf(val.x, val.x,
                   fmaf(val.y, val.y,
                   fmaf(val.z, val.z, val.w * val.w)));
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, offset);
        }
        const float inv = rsqrtf(sq + 1e-6f);
        if (chunk < GDN_H) {
            val.x = (val.x * inv) * scale;
            val.y = (val.y * inv) * scale;
            val.z = (val.z * inv) * scale;
            val.w = (val.w * inv) * scale;
            *reinterpret_cast<float4*>(
                prepared_q_ptr + token * GDN_KEY_DIM + chunk * GDN_K + lane * 4) = val;
        } else {
            val.x *= inv;
            val.y *= inv;
            val.z *= inv;
            val.w *= inv;
            const int head = chunk - GDN_H;
            *reinterpret_cast<float4*>(
                prepared_k_ptr + token * GDN_KEY_DIM + head * GDN_K + lane * 4) = val;
        }
    } else {
        const int head = chunk - 2 * GDN_H;
        const uint2 raw = *reinterpret_cast<const uint2*>(src);
        *reinterpret_cast<uint2*>(
            v_ptr + token * GDN_VALUE_DIM + head * GDN_V + lane * 4) = raw;
        if (lane == 0) {
            const int64_t gate_offset = token * GDN_HV + head;
            const float x =
                __bfloat162float(a_ptr[gate_offset]) + __bfloat162float(dt_bias_ptr[head]);
            const float bx = softplus_beta * x;
            const float softplus_x =
                (bx <= softplus_threshold) ? ((1.0f / softplus_beta) * logf(1.0f + expf(bx))) : x;
            const float g = -expf(A_log_ptr[head]) * softplus_x;
            decay_ptr[gate_offset] = expf(g);
            beta_ptr[gate_offset] = 1.0f / (1.0f + expf(-__bfloat162float(b_ptr[gate_offset])));
        }
    }
}

extern "C" __global__ __launch_bounds__(GDN_PREFILL_WARPS_PER_BLOCK * 32)
void gdn_prefill_warp(
    const float* decay,
    const float* beta,
    const float* q,
    const float* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* o,
    const float* h0,
    float* ht,
    const int32_t* cu_seqlens,
    const int32_t* ssm_state_indices,
    const int32_t* num_accepted_tokens,
    int64_t N,
    int64_t T) {
    gdn_recurrent_prepared_impl<
        GDN_PREFILL_LANES_PER_ROW,
        GDN_PREFILL_R_V,
        GDN_PREFILL_WARPS_PER_BLOCK,
        true,
        true,
        false>(
        decay, beta, q, k, v, o, h0, ht,
        cu_seqlens, ssm_state_indices, num_accepted_tokens, N, T);
}

extern "C" __global__ __launch_bounds__(GDN_DECODE_WARPS_PER_BLOCK * 32)
void gdn_recurrent_warp(
    const float* decay,
    const float* beta,
    const float* q,
    const float* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* o,
    const float* h0,
    float* ht,
    const int32_t* cu_seqlens,
    const int32_t* ssm_state_indices,
    const int32_t* num_accepted_tokens,
    int64_t N,
    int64_t T) {
    gdn_recurrent_prepared_impl<
        GDN_DECODE_LANES_PER_ROW,
        GDN_DECODE_R_V,
        GDN_DECODE_WARPS_PER_BLOCK,
        false,
        false,
        GDN_STREAMING_STORE != 0,
        GDN_INDICES_SEQ_STRIDE>(
        decay, beta, q, k, v, o, h0, ht,
        cu_seqlens, ssm_state_indices, num_accepted_tokens, N, T);
}

extern "C" __global__ __launch_bounds__(GDN_DECODE_WARPS_PER_BLOCK * 32)
void gdn_recurrent_warp_k8(
    const float* decay,
    const float* beta,
    const float* q,
    const float* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* o,
    const float* h0,
    float* ht,
    const int32_t* cu_seqlens,
    const int32_t* ssm_state_indices,
    const int32_t* num_accepted_tokens,
    int64_t N,
    int64_t T) {
    gdn_recurrent_prepared_impl<
        GDN_DECODE_LANES_PER_ROW,
        GDN_DECODE_R_V,
        GDN_DECODE_WARPS_PER_BLOCK,
        false,
        false,
        GDN_STREAMING_STORE != 0,
        8>(
        decay, beta, q, k, v, o, h0, ht,
        cu_seqlens, ssm_state_indices, num_accepted_tokens, N, T);
}

// Wave D10c (Q50): Fused GDN decode/MTP recurrence + last-CTA epilogue gated RMSNorm.
// Keeps full V_TILES = 16 CTAs/head (768 CTAs at batch=1) for full SM80 occupancy.
// Each CTA writes its 8 output elements to `o` (`core`, L2-hot), publishes them
// from every writer thread via `__threadfence()` before `__syncthreads()`, writes
// its 8-element partial sum-of-squares to `cta_sq_ptr[(tok * 48 + head) * V_TILES + v_tile]`
// via `__stcg` + `__threadfence()`, and arrives via `atom.acq_rel.gpu.global.add.u32`
// on `cta_done_ptr[tok * 48 + head]`.
// The V_TILES-th arriving CTA atomically resets `cta_done_ptr[...]` to 0 via `atomicExch`
// (self-cleaning!), executes `__threadfence()` in warp 0 before L2-coherent `__ldcg` loads,
// sums `cta_sq` in fixed deterministic order, computes `rsqrtf(sum_sq / 128.0f + eps)`,
// and runs the 1-warp gated RMSNorm (`o * inv_rms * w * sigmoid(z)`) directly on L2-hot
// `core`, eliminating all 36 `gdn_gated_rms_norm_cuda` launches/round.
//
// Zero dynamic shared memory, 0 B stack/spills. Supports both k5 and k8 via `indices_seq_stride`.
extern "C" __global__ __launch_bounds__(GDN_DECODE_WARPS_PER_BLOCK * 32)
void gdn_recurrent_warp_k8_fused_norm(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ o,
    const float* h0,  // May alias ht (states.recurrent); do not __restrict__.
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ num_accepted_tokens,
    int64_t N,
    int64_t T,
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ weight_ptr,
    __nv_bfloat16* __restrict__ gated_out_ptr,
    float* __restrict__ cta_sq_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    float eps,
    int32_t qkvz_stride,
    int32_t indices_seq_stride) {
    (void)T;
    constexpr int L = GDN_DECODE_LANES_PER_ROW;
    constexpr int R_V = GDN_DECODE_R_V;
    constexpr int WARPS_PER_BLOCK = GDN_DECODE_WARPS_PER_BLOCK;
    constexpr bool STREAMING = GDN_STREAMING_STORE != 0;
    constexpr int GROUPS_PER_WARP = 32 / L;
    constexpr int SUBWARPS_PER_BLOCK = WARPS_PER_BLOCK * GROUPS_PER_WARP;
    constexpr int ROWS_PER_BLOCK = SUBWARPS_PER_BLOCK * R_V;
    constexpr int V_TILES = GDN_V / ROWS_PER_BLOCK;
    constexpr int VEC_COUNT = GDN_K / (L * 4);
    constexpr int VEC_STRIDE = L * 4;
    static_assert(GDN_V % ROWS_PER_BLOCK == 0, "GDN_V must be divisible by ROWS_PER_BLOCK");

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane_in_row = lane & (L - 1);
    const int group_in_warp = lane / L;
    const int v_tile = static_cast<int>(blockIdx.x);
    const int v_base =
        ((v_tile * WARPS_PER_BLOCK + warp_id) * GROUPS_PER_WARP + group_in_warp) * R_V;
    const int i_nh = static_cast<int>(blockIdx.y);
    const int i_n = i_nh / GDN_HV;
    const int i_hv = i_nh % GDN_HV;
    const int i_h = i_hv / GDN_GROUP;

    if (static_cast<int64_t>(i_n) >= N || v_tile >= V_TILES) {
        return;
    }

    const int64_t bos = static_cast<int64_t>(cu_seqlens[i_n]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[i_n + 1]);
    const int64_t seq_len = eos - bos;
    if (seq_len <= 0) {
        return;
    }

    const int64_t stride_idx = static_cast<int64_t>(indices_seq_stride);
    const int64_t init_tok = static_cast<int64_t>(num_accepted_tokens[i_n]) - 1;
    const int64_t state_idx = static_cast<int64_t>(
        ssm_state_indices[static_cast<int64_t>(i_n) * stride_idx + init_tok]);
    if (state_idx <= 0) {
        return;
    }

    __shared__ float s_part_sq[SUBWARPS_PER_BLOCK];
    __shared__ int s_is_last;

    const int64_t lane_k_off = static_cast<int64_t>(lane_in_row) * 4;
    const int64_t head_v_k_off =
        static_cast<int64_t>(i_hv) * GDN_HEAD_STATE_STRIDE +
        static_cast<int64_t>(v_base) * GDN_K + lane_k_off;
    const float* h0_base = h0 + state_idx * GDN_STATE_STRIDE + head_v_k_off;

    float4 h[R_V][VEC_COUNT];
    #pragma unroll
    for (int r = 0; r < R_V; ++r) {
        #pragma unroll
        for (int c = 0; c < VEC_COUNT; ++c) {
            h[r][c] = *reinterpret_cast<const float4*>(
                h0_base + static_cast<int64_t>(r) * GDN_K + c * VEC_STRIDE);
        }
    }

    const float* p_q = q + (bos * GDN_H + i_h) * GDN_K + lane_k_off;
    const float* p_k = k + (bos * GDN_H + i_h) * GDN_K + lane_k_off;
    const __nv_bfloat16* p_v = v + (bos * GDN_HV + i_hv) * GDN_V + v_base;
    __nv_bfloat16* p_o = o + (bos * GDN_HV + i_hv) * GDN_V + v_base;
    const float* p_decay = decay + bos * GDN_HV + i_hv;
    const float* p_beta = beta + bos * GDN_HV + i_hv;

    for (int64_t i_t = 0; i_t < seq_len; ++i_t) {
        const float decay_val = *p_decay;
        const float beta_val = *p_beta;
        float v_vals[R_V];
        float o_acc[R_V];

        float4 vec[VEC_COUNT];
        #pragma unroll
        for (int c = 0; c < VEC_COUNT; ++c) {
            vec[c] = *reinterpret_cast<const float4*>(p_k + c * VEC_STRIDE);
        }
        load_v_rows<R_V>(p_v, v_vals);

        float kv_dot[R_V];
        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                h[r][c].x *= decay_val;
                h[r][c].y *= decay_val;
                h[r][c].z *= decay_val;
                h[r][c].w *= decay_val;
                acc = fmaf(h[r][c].x, vec[c].x,
                      fmaf(h[r][c].y, vec[c].y,
                      fmaf(h[r][c].z, vec[c].z,
                      fmaf(h[r][c].w, vec[c].w, acc))));
            }
            kv_dot[r] = acc;
        }
        subwarp_reduce_sum_rows<L, R_V>(kv_dot);

        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            const float dv = (v_vals[r] - kv_dot[r]) * beta_val;
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                h[r][c].x = fmaf(dv, vec[c].x, h[r][c].x);
                h[r][c].y = fmaf(dv, vec[c].y, h[r][c].y);
                h[r][c].z = fmaf(dv, vec[c].z, h[r][c].z);
                h[r][c].w = fmaf(dv, vec[c].w, h[r][c].w);
            }
        }

        #pragma unroll
        for (int c = 0; c < VEC_COUNT; ++c) {
            vec[c] = *reinterpret_cast<const float4*>(p_q + c * VEC_STRIDE);
        }

        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                acc = fmaf(h[r][c].x, vec[c].x,
                      fmaf(h[r][c].y, vec[c].y,
                      fmaf(h[r][c].z, vec[c].z,
                      fmaf(h[r][c].w, vec[c].w, acc))));
            }
            o_acc[r] = acc;
        }
        subwarp_reduce_sum_rows<L, R_V>(o_acc);

        if (lane_in_row == 0) {
            store_o_rows<R_V>(p_o, o_acc);
            float local_sq = 0.0f;
            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                const float c_bf = __bfloat162float(__float2bfloat16_rn(o_acc[r]));
                local_sq = fmaf(c_bf, c_bf, local_sq);
            }
            s_part_sq[warp_id * GROUPS_PER_WARP + group_in_warp] = local_sq;
            // Publish this writer thread's global `o` stores at GPU scope before CTA barrier
            // (PTX MCM: CTA-scope bar.sync is not transitive with another warp's fence).
            __threadfence();
        }
        __syncthreads();

        const int64_t tok = bos + i_t;
        const int64_t slot_head = tok * GDN_HV + i_hv;
        if (threadIdx.x == 0) {
            float tile_sq = 0.0f;
            #pragma unroll
            for (int s = 0; s < SUBWARPS_PER_BLOCK; ++s) {
                tile_sq += s_part_sq[s];
            }
            __stcg(&cta_sq_ptr[slot_head * V_TILES + v_tile], tile_sq);
            __threadfence();
            uint32_t prev = 0u;
            asm volatile(
                "atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                : "=r"(prev)
                : "l"(cta_done_ptr + slot_head)
                : "memory");
            const uint32_t arrived = prev + 1u;
            const int last = (arrived == static_cast<uint32_t>(V_TILES)) ? 1 : 0;
            if (last != 0) {
                atomicExch(&cta_done_ptr[slot_head], 0u);
            }
            s_is_last = last;
        }
        __syncthreads();

        if (s_is_last != 0) {
            if (warp_id == 0) {
                // Guarantee GPU-scope visibility of all arriving CTAs' `cta_sq_ptr` and `o`
                // writes for every lane in warp 0 before `__ldcg` loads.
                __threadfence();
                float inv_rms = 0.0f;
                if (lane == 0) {
                    float sum_sq = 0.0f;
                    const float* tile_sq_base = cta_sq_ptr + slot_head * V_TILES;
                    #pragma unroll
                    for (int t = 0; t < V_TILES; ++t) {
                        sum_sq += __ldcg(tile_sq_base + t);
                    }
                    inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(GDN_V)) + eps);
                }
                inv_rms = __shfl_sync(0xffffffffu, inv_rms, 0);

                const int col = lane * 4;
                const float4 c = load_bf16x4_cg_as_f32(
                    o + (tok * GDN_HV + i_hv) * GDN_V + col);
                const float4 z = load_bf16x4_as_f32(
                    z_ptr + tok * static_cast<int64_t>(qkvz_stride) +
                    static_cast<int64_t>(i_hv) * GDN_V + col);
                const float4 w = load_bf16x4_as_f32(weight_ptr + col);

                float out_vals[4];
                out_vals[0] = (c.x * inv_rms * w.x) * (1.0f / (1.0f + expf(-z.x)));
                out_vals[1] = (c.y * inv_rms * w.y) * (1.0f / (1.0f + expf(-z.y)));
                out_vals[2] = (c.z * inv_rms * w.z) * (1.0f / (1.0f + expf(-z.z)));
                out_vals[3] = (c.w * inv_rms * w.w) * (1.0f / (1.0f + expf(-z.w)));

                store_o_rows<4>(
                    gated_out_ptr + tok * GDN_VALUE_DIM +
                        static_cast<int64_t>(i_hv) * GDN_V + col,
                    out_vals);
            }
            __syncthreads();
        }

        const int64_t final_state_idx = static_cast<int64_t>(
            ssm_state_indices[static_cast<int64_t>(i_n) * stride_idx + i_t]);
        if (final_state_idx > 0) {
            float* ht_base = ht + final_state_idx * GDN_STATE_STRIDE + head_v_k_off;
            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                #pragma unroll
                for (int c = 0; c < VEC_COUNT; ++c) {
                    store_f32x4<STREAMING>(
                        ht_base + static_cast<int64_t>(r) * GDN_K + c * VEC_STRIDE, h[r][c]);
                }
            }
        }

        p_q += GDN_H * GDN_K;
        p_k += GDN_H * GDN_K;
        p_v += GDN_HV * GDN_V;
        p_o += GDN_HV * GDN_V;
        p_decay += GDN_HV;
        p_beta += GDN_HV;
    }
}

namespace {

template <int MAX_TOK, bool WRITE_SNAPSHOT = true>
__device__ __forceinline__ void gdn_conv_prepare_ba_impl(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ conv_state_indices_ptr,
    const int32_t* __restrict__ num_accepted_tokens_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    __nv_bfloat16* __restrict__ snapshot_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    float* __restrict__ q_ptr,
    float* __restrict__ k_ptr,
    __nv_bfloat16* __restrict__ v_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ ba_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    float* __restrict__ decay_ptr,
    float* __restrict__ beta_ptr,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int32_t batch,
    int32_t num_cache_lines,
    int64_t stride_x_token,
    int64_t stride_o_token) {
    const int idx_seq = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (idx_seq >= batch || chunk >= (GDN_CONV_DIM / GDN_K)) {
        return;
    }

    const int64_t conv_state_idx = static_cast<int64_t>(
        conv_state_indices_ptr[static_cast<int64_t>(idx_seq) * static_cast<int64_t>(MAX_TOK)]);
    if (conv_state_idx <= 0 || conv_state_idx >= static_cast<int64_t>(num_cache_lines)) {
        return;
    }

    const int64_t query_start = static_cast<int64_t>(query_start_loc_ptr[idx_seq]);
    const int64_t query_end = static_cast<int64_t>(query_start_loc_ptr[idx_seq + 1]);
    const int64_t req_seqlen = query_end - query_start;
    if (req_seqlen <= 0) {
        return;
    }

    const int64_t accepted_offset =
        static_cast<int64_t>(num_accepted_tokens_ptr[idx_seq]) - 1;
    if (accepted_offset < 0 || accepted_offset + 2 >= GDN_CONV_STATE_STRIDE) {
        return;
    }

    __shared__ float warp_sq[4];

    const int64_t feat = static_cast<int64_t>(chunk) * GDN_K + tid;
    __nv_bfloat16* conv_base =
        conv_state_ptr + conv_state_idx * GDN_CONV_STATE_SEQ_STRIDE +
        feat * GDN_CONV_STATE_STRIDE;

    // Read all prior conv_state taps into registers BEFORE writing updated state
    // (aliasing-safe for any accepted_offset in 0..=4, matching Triton's debug_barrier).
    const __nv_bfloat16* prior = conv_base + accepted_offset;
    __nv_bfloat16 col0 = prior[0];
    __nv_bfloat16 col1 = prior[1];
    __nv_bfloat16 col2 = prior[2];

    // Effective state_len = 7 - (5 - req_seqlen) = 2 + req_seqlen, so columns 0..2
    // always receive prior[1..3] = (col1, col2) and columns 2..2+req_seqlen receive x.
    conv_base[0] = col1;
    conv_base[1] = col2;

    // Load 4-tap conv1d weights for this thread's channel via aligned uint2 load.
    const float4 w = load_bf16x4_as_f32(w_ptr + feat * 4);

    // Hoist loop-invariant gate weights onto thread 0 for value chunks.
    float dt_bias_val = 0.0f;
    float neg_exp_a_log = 0.0f;
    if (chunk >= 2 * GDN_H && tid == 0) {
        const int head = chunk - 2 * GDN_H;
        dt_bias_val = __bfloat162float(dt_bias_ptr[head]);
        neg_exp_a_log = -expf(A_log_ptr[head]);
    }

    __nv_bfloat16* snap_base = nullptr;
    if constexpr (WRITE_SNAPSHOT) {
        if (snapshot_ptr != nullptr) {
            snap_base =
                snapshot_ptr +
                (conv_state_idx - 1) * static_cast<int64_t>(MAX_TOK) *
                    (static_cast<int64_t>(GDN_CONV_DIM) * 3) +
                feat * 3;
        }
    }

    for (int64_t idx_token = 0; idx_token < req_seqlen; ++idx_token) {
        const int64_t token = query_start + idx_token;
        const __nv_bfloat16 x_bf16 = x_ptr[token * stride_x_token + feat];

        if (2 + idx_token < GDN_CONV_STATE_STRIDE) {
            conv_base[2 + idx_token] = x_bf16;
        }

        if constexpr (WRITE_SNAPSHOT) {
            if (snap_base != nullptr && idx_token < MAX_TOK) {
                __nv_bfloat16* snap_tok =
                    snap_base + idx_token * (static_cast<int64_t>(GDN_CONV_DIM) * 3);
                snap_tok[0] = col1;
                snap_tok[1] = col2;
                snap_tok[2] = x_bf16;
            }
        }

        const float sum = fmaf(
            __bfloat162float(col0),
            w.x,
            fmaf(
                __bfloat162float(col1),
                w.y,
                fmaf(
                    __bfloat162float(col2),
                    w.z,
                    __bfloat162float(x_bf16) * w.w)));
        col0 = col1;
        col1 = col2;
        col2 = x_bf16;
        const float silu_val = sum / (1.0f + expf(-sum));
        const __nv_bfloat16 out_bf16 = __float2bfloat16_rn(silu_val);
        const float rounded = __bfloat162float(out_bf16);

        if (o_ptr != nullptr) {
            o_ptr[token * stride_o_token + feat] = out_bf16;
        }

        if (chunk < 2 * GDN_H) {
            float sq = rounded * rounded;
            #pragma unroll
            for (int offset = 16; offset >= 1; offset >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, offset);
            }
            if (lane == 0) {
                warp_sq[warp_id] = sq;
            }
            __syncthreads();
            const float total_sq =
                warp_sq[0] + warp_sq[1] + warp_sq[2] + warp_sq[3];
            const float inv = rsqrtf(total_sq + 1e-6f);
            if (chunk < GDN_H) {
                q_ptr[token * GDN_KEY_DIM + static_cast<int64_t>(chunk) * GDN_K + tid] =
                    (rounded * inv) * scale;
            } else {
                const int head = chunk - GDN_H;
                k_ptr[token * GDN_KEY_DIM + static_cast<int64_t>(head) * GDN_K + tid] =
                    rounded * inv;
            }
            if (idx_token + 1 < req_seqlen) {
                __syncthreads();
            }
        } else {
            const int head = chunk - 2 * GDN_H;
            v_ptr[token * GDN_VALUE_DIM + static_cast<int64_t>(head) * GDN_V + tid] =
                out_bf16;
            if (tid == 0) {
                const int64_t gate_offset = token * GDN_HV + head;
                const int64_t ba_row = token * GDN_BA_STRIDE;
                // in_proj_ba layout is [b(0..48), a(48..96)] per token (see split_ba_bf16).
                const float b_val = __bfloat162float(ba_ptr[ba_row + head]);
                const float a_val = __bfloat162float(ba_ptr[ba_row + GDN_HV + head]);
                const float x_gate = a_val + dt_bias_val;
                const float bx = softplus_beta * x_gate;
                const float softplus_x =
                    (bx <= softplus_threshold)
                        ? ((1.0f / softplus_beta) * logf(1.0f + expf(bx)))
                        : x_gate;
                const float g = neg_exp_a_log * softplus_x;
                decay_ptr[gate_offset] = expf(g);
                beta_ptr[gate_offset] = 1.0f / (1.0f + expf(-b_val));
            }
        }
    }
}

}  // namespace

// Wave Q21-v2: Fused decode/MTP causal-conv1d + conv_state shift/update + per-token
// snapshot + SiLU + BF16 rounding + L2-normalized FP32 q/k + BF16 v + direct
// in_proj_ba decay/beta (zero split_ba_bf16 launch, 4 warps/CTA for SM80 MLP).
//
// Grid: (batch, 80, 1), Block: (128, 1, 1) — 4 warps per (request, 128-ch chunk),
// 1 feature channel per thread (128 threads = 128 channels).
// Alignment: w_ptr must be 8-byte aligned (4 BF16 taps per channel).
extern "C" __global__ __launch_bounds__(128)
void gdn_conv_prepare_ba_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ conv_state_indices_ptr,
    const int32_t* __restrict__ num_accepted_tokens_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    __nv_bfloat16* __restrict__ snapshot_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    float* __restrict__ q_ptr,
    float* __restrict__ k_ptr,
    __nv_bfloat16* __restrict__ v_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ ba_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    float* __restrict__ decay_ptr,
    float* __restrict__ beta_ptr,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int32_t batch,
    int32_t num_cache_lines,
    int64_t stride_x_token,
    int64_t stride_o_token) {
    gdn_conv_prepare_ba_impl<GDN_SNAPSHOT_TOKENS>(
        x_ptr, w_ptr, conv_state_ptr, conv_state_indices_ptr, num_accepted_tokens_ptr,
        query_start_loc_ptr, snapshot_ptr, o_ptr, q_ptr, k_ptr, v_ptr, A_log_ptr,
        ba_ptr, dt_bias_ptr, decay_ptr, beta_ptr, scale, softplus_beta,
        softplus_threshold, batch, num_cache_lines, stride_x_token, stride_o_token);
}

// Wave Q27: Extended k8 fused decode/MTP conv+prepare (stride/snapshot = 8, up to 7 drafts).
extern "C" __global__ __launch_bounds__(128)
void gdn_conv_prepare_ba_k8_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ conv_state_indices_ptr,
    const int32_t* __restrict__ num_accepted_tokens_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    __nv_bfloat16* __restrict__ snapshot_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    float* __restrict__ q_ptr,
    float* __restrict__ k_ptr,
    __nv_bfloat16* __restrict__ v_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ ba_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    float* __restrict__ decay_ptr,
    float* __restrict__ beta_ptr,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int32_t batch,
    int32_t num_cache_lines,
    int64_t stride_x_token,
    int64_t stride_o_token) {
    gdn_conv_prepare_ba_impl<8, true>(
        x_ptr, w_ptr, conv_state_ptr, conv_state_indices_ptr, num_accepted_tokens_ptr,
        query_start_loc_ptr, snapshot_ptr, o_ptr, q_ptr, k_ptr, v_ptr, A_log_ptr,
        ba_ptr, dt_bias_ptr, decay_ptr, beta_ptr, scale, softplus_beta,
        softplus_threshold, batch, num_cache_lines, stride_x_token, stride_o_token);
}

// Wave V2A: Distinct window-commit entry points (WRITE_SNAPSHOT=false, snapshot_ptr unused)
// so older hash-verified gdn_cuda packs without these symbols are rejected at startup when
// --gdn-linear-conv-window-commit is enabled instead of dereferencing a null snapshot_ptr.
extern "C" __global__ __launch_bounds__(128)
void gdn_conv_prepare_ba_window_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ conv_state_indices_ptr,
    const int32_t* __restrict__ num_accepted_tokens_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    __nv_bfloat16* __restrict__ snapshot_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    float* __restrict__ q_ptr,
    float* __restrict__ k_ptr,
    __nv_bfloat16* __restrict__ v_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ ba_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    float* __restrict__ decay_ptr,
    float* __restrict__ beta_ptr,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int32_t batch,
    int32_t num_cache_lines,
    int64_t stride_x_token,
    int64_t stride_o_token) {
    gdn_conv_prepare_ba_impl<GDN_SNAPSHOT_TOKENS, false>(
        x_ptr, w_ptr, conv_state_ptr, conv_state_indices_ptr, num_accepted_tokens_ptr,
        query_start_loc_ptr, snapshot_ptr, o_ptr, q_ptr, k_ptr, v_ptr, A_log_ptr,
        ba_ptr, dt_bias_ptr, decay_ptr, beta_ptr, scale, softplus_beta,
        softplus_threshold, batch, num_cache_lines, stride_x_token, stride_o_token);
}

extern "C" __global__ __launch_bounds__(128)
void gdn_conv_prepare_ba_k8_window_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ conv_state_indices_ptr,
    const int32_t* __restrict__ num_accepted_tokens_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    __nv_bfloat16* __restrict__ snapshot_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    float* __restrict__ q_ptr,
    float* __restrict__ k_ptr,
    __nv_bfloat16* __restrict__ v_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ ba_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    float* __restrict__ decay_ptr,
    float* __restrict__ beta_ptr,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int32_t batch,
    int32_t num_cache_lines,
    int64_t stride_x_token,
    int64_t stride_o_token) {
    gdn_conv_prepare_ba_impl<8, false>(
        x_ptr, w_ptr, conv_state_ptr, conv_state_indices_ptr, num_accepted_tokens_ptr,
        query_start_loc_ptr, snapshot_ptr, o_ptr, q_ptr, k_ptr, v_ptr, A_log_ptr,
        ba_ptr, dt_bias_ptr, decay_ptr, beta_ptr, scale, softplus_beta,
        softplus_threshold, batch, num_cache_lines, stride_x_token, stride_o_token);
}

// Wave Q21-v2: Vectorized 1-warp-per-(token, head) gated RMSNorm (zero smem, zero barriers).
// Replaces Triton gdn_gated_rms_norm_kernel for both decode and prefill.
//
// Grid: (tokens, 48, 1), Block: (32, 1, 1) — 240 CTAs at M=5 saturating all 74 SM80 SMs
// (32 lanes * 4 BF16 = 128).
// Alignment: core_ptr, z_ptr, weight_ptr, out_ptr must be 8-byte aligned and qkvz_stride % 4 == 0.
extern "C" __global__ __launch_bounds__(32)
void gdn_gated_rms_norm_cuda(
    const __nv_bfloat16* __restrict__ core_ptr,
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ weight_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float eps,
    int32_t tokens,
    int32_t qkvz_stride) {
    const int64_t token = static_cast<int64_t>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    if (tokens <= 0 || token >= static_cast<int64_t>(tokens) || head >= GDN_HV) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x);
    const int col = lane * 4;

    const float4 c = load_bf16x4_as_f32(
        core_ptr + (token * GDN_HV + head) * GDN_V + col);
    const float4 z = load_bf16x4_as_f32(
        z_ptr + token * static_cast<int64_t>(qkvz_stride) +
        static_cast<int64_t>(head) * GDN_V + col);
    const float4 w = load_bf16x4_as_f32(weight_ptr + col);

    float sq = fmaf(c.x, c.x, fmaf(c.y, c.y, fmaf(c.z, c.z, c.w * c.w)));
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, offset);
    }
    const float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(GDN_V)) + eps);

    float out_vals[4];
    out_vals[0] = (c.x * inv_rms * w.x) * (1.0f / (1.0f + expf(-z.x)));
    out_vals[1] = (c.y * inv_rms * w.y) * (1.0f / (1.0f + expf(-z.y)));
    out_vals[2] = (c.z * inv_rms * w.z) * (1.0f / (1.0f + expf(-z.z)));
    out_vals[3] = (c.w * inv_rms * w.w) * (1.0f / (1.0f + expf(-z.w)));

    store_o_rows<4>(
        out_ptr + token * GDN_VALUE_DIM + static_cast<int64_t>(head) * GDN_V + col,
        out_vals);
}

// Wave D4 (Q44): Single-launch batched multi-layer commit restore.
// Restores all GDN layers' conv_state[slot+1, ch, 0..3] from conv_snapshots[slot, accepted, ch, 0..3]
// (bit-exact with gdn_restore_conv / gdn_restore_conv_k8) AND all QSA layers' extended-ring
// snapshots into caches.ring[slot, (start_ring + j) % 8, 0..128] in ONE CUDA kernel launch.
//
// Zero shared memory, zero local memory (0 B spills, 0 B stack frame).
// Grid: (gdn_work > 0 ? 80 : 1, gdn_work + qsa_work, 1)
//   where gdn_work = num_gdn_layers * gdn_restores,
//         qsa_work = num_qsa_layers * qsa_restores.
// Block: (128, 1, 1) — 4 warps/CTA.
//
// QSA packing: each 16-bit lane of qsa_pack{0..3} holds one active request entry:
//   bits  0..3 : slot (0..15)
//   bits  4..7 : start_k (0..7)
//   bits  8..10: count (1..3)
//   bits 11..13: start_ring = (first_pos + start_k) % 8 (0..7)
extern "C" __global__ __launch_bounds__(128)
void gdn_batch_commit_restore_cuda(
    const uint64_t* __restrict__ gdn_snap_ptrs,
    const uint64_t* __restrict__ gdn_conv_ptrs,
    const uint64_t* __restrict__ qsa_snap_ptrs,
    const uint64_t* __restrict__ qsa_ring_ptrs,
    uint64_t gdn_slots,
    uint64_t gdn_accepted,
    uint64_t qsa_pack0,
    uint64_t qsa_pack1,
    uint64_t qsa_pack2,
    uint64_t qsa_pack3,
    int32_t num_gdn_layers,
    int32_t gdn_restores,
    int32_t num_qsa_layers,
    int32_t qsa_restores,
    int32_t snapshot_tokens) {
    const int gdn_work = num_gdn_layers * gdn_restores;
    const int by = static_cast<int>(blockIdx.y);
    if (by < gdn_work) {
        if (gdn_restores <= 0 || num_gdn_layers <= 0) {
            return;
        }
        const int layer = by / gdn_restores;
        const int req = by % gdn_restores;
        const int channel = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
        if (channel >= GDN_CONV_DIM) {
            return;
        }
        const uint64_t shift = static_cast<uint64_t>(4 * req);
        const int64_t slot = static_cast<int64_t>((gdn_slots >> shift) & 15ull);
        const int64_t acc = static_cast<int64_t>((gdn_accepted >> shift) & 15ull);
        const int64_t row = slot * static_cast<int64_t>(snapshot_tokens) + acc;
        const uint16_t* __restrict__ snap =
            reinterpret_cast<const uint16_t*>(gdn_snap_ptrs[layer]);
        uint16_t* __restrict__ conv =
            reinterpret_cast<uint16_t*>(gdn_conv_ptrs[layer]);
        const uint16_t* src =
            snap + row * (static_cast<int64_t>(GDN_CONV_DIM) * 3) +
            static_cast<int64_t>(channel) * 3;
        uint16_t* dst =
            conv + (slot + 1) * GDN_CONV_STATE_SEQ_STRIDE +
            static_cast<int64_t>(channel) * GDN_CONV_STATE_STRIDE;
        const uint16_t v0 = src[0];
        const uint16_t v1 = src[1];
        const uint16_t v2 = src[2];
        dst[0] = v0;
        dst[1] = v1;
        dst[2] = v2;
        return;
    }
    if (blockIdx.x != 0) {
        return;
    }
    const int q_idx = by - gdn_work;
    const int qsa_work = num_qsa_layers * qsa_restores;
    if (q_idx >= qsa_work || qsa_restores <= 0 || num_qsa_layers <= 0) {
        return;
    }
    const int q_layer = q_idx / qsa_restores;
    const int q_req = q_idx % qsa_restores;
    const int dim = static_cast<int>(threadIdx.x);
    if (dim >= 128) {
        return;
    }
    const uint64_t word = (q_req < 4) ? qsa_pack0
                        : (q_req < 8) ? qsa_pack1
                        : (q_req < 12) ? qsa_pack2
                        : qsa_pack3;
    const uint32_t entry = static_cast<uint32_t>((word >> (16 * (q_req & 3))) & 0xffffu);
    const int64_t slot = static_cast<int64_t>(entry & 0xfu);
    const int64_t start_k = static_cast<int64_t>((entry >> 4) & 0xfu);
    const int64_t count = static_cast<int64_t>((entry >> 8) & 0x7u);
    const int64_t start_ring = static_cast<int64_t>((entry >> 11) & 0x7u);
    const uint16_t* __restrict__ snap =
        reinterpret_cast<const uint16_t*>(qsa_snap_ptrs[q_layer]);
    uint16_t* __restrict__ ring =
        reinterpret_cast<uint16_t*>(qsa_ring_ptrs[q_layer]);
    for (int64_t j = 0; j < count; ++j) {
        const int64_t src_row = slot * static_cast<int64_t>(snapshot_tokens) + (start_k + j);
        const int64_t dst_row = slot * 8 + ((start_ring + j) & 7);
        ring[dst_row * 128 + dim] = snap[src_row * 128 + dim];
    }
}

// ============================================================================
// MTP Tree Speculation (M <= 8, DFS preorder) — strictly opt-in additive entries
// ============================================================================

namespace {

constexpr int PLE_CHANNELS = 10240;
constexpr int PLE_STATE_LEN = 9;
constexpr int PLE_KERNEL_SIZE = 4;

template <int L, int R_V, int WARPS_PER_BLOCK, int INDICES_SEQ_STRIDE>
__device__ __forceinline__ void gdn_recurrent_tree_impl(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ o,
    const float* h0,  // May alias ht (states.recurrent); do not __restrict__.
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ num_accepted_tokens,
    const int64_t N,
    const int64_t T,
    const int32_t* __restrict__ tree_parent) {
    (void)T;
    static_assert(L == 4 || L == 8 || L == 16 || L == 32, "L must be 4, 8, 16, or 32");
    constexpr int GROUPS_PER_WARP = 32 / L;
    constexpr int VEC_COUNT = GDN_K / (L * 4);
    constexpr int VEC_STRIDE = L * 4;

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane_in_row = lane & (L - 1);
    const int group_in_warp = lane / L;
    const int v_base =
        ((static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp_id) * GROUPS_PER_WARP +
         group_in_warp) * R_V;
    const int i_nh = static_cast<int>(blockIdx.y);
    const int i_n = i_nh / GDN_HV;
    const int i_hv = i_nh % GDN_HV;
    const int i_h = i_hv / GDN_GROUP;

    if (static_cast<int64_t>(i_n) >= N || v_base >= GDN_V) {
        return;
    }

    const int64_t bos = static_cast<int64_t>(cu_seqlens[i_n]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[i_n + 1]);
    const int64_t seq_len = eos - bos;
    if (seq_len <= 0 || seq_len > INDICES_SEQ_STRIDE) {
        return;
    }

    const int64_t init_tok = static_cast<int64_t>(num_accepted_tokens[i_n]) - 1;
    if (init_tok < 0 || init_tok >= INDICES_SEQ_STRIDE) {
        return;
    }
    const int64_t req_idx_base = static_cast<int64_t>(i_n) * static_cast<int64_t>(INDICES_SEQ_STRIDE);
    const int64_t init_state_idx = static_cast<int64_t>(ssm_state_indices[req_idx_base + init_tok]);
    if (init_state_idx <= 0) {
        return;
    }

    const int64_t lane_k_off = static_cast<int64_t>(lane_in_row) * 4;
    const int64_t head_v_k_off =
        static_cast<int64_t>(i_hv) * GDN_HEAD_STATE_STRIDE +
        static_cast<int64_t>(v_base) * GDN_K + lane_k_off;
    const float* h0_base = h0 + init_state_idx * GDN_STATE_STRIDE + head_v_k_off;

    float4 h[R_V][VEC_COUNT];
    #pragma unroll
    for (int r = 0; r < R_V; ++r) {
        #pragma unroll
        for (int c = 0; c < VEC_COUNT; ++c) {
            h[r][c] = *reinterpret_cast<const float4*>(
                h0_base + static_cast<int64_t>(r) * GDN_K + c * VEC_STRIDE);
        }
    }

    const float* p_q = q + (bos * GDN_H + i_h) * GDN_K + lane_k_off;
    const float* p_k = k + (bos * GDN_H + i_h) * GDN_K + lane_k_off;
    const __nv_bfloat16* p_v = v + (bos * GDN_HV + i_hv) * GDN_V + v_base;
    __nv_bfloat16* p_o = o + (bos * GDN_HV + i_hv) * GDN_V + v_base;
    const float* p_decay = decay + bos * GDN_HV + i_hv;
    const float* p_beta = beta + bos * GDN_HV + i_hv;

    for (int64_t i_t = 0; i_t < seq_len; ++i_t) {
        if (i_t > 0) {
            const int64_t p_node = static_cast<int64_t>(tree_parent[bos + i_t]);
            if (p_node != i_t - 1) {
                // DFS preorder branch revisit: reload parent state written earlier by this
                // exact same CTA (strictly intra-CTA program-order coherent, L2-resident).
                const float* reload_base = h0_base;
                if (p_node >= 0 && p_node < i_t) {
                    const int64_t p_state_idx =
                        static_cast<int64_t>(ssm_state_indices[req_idx_base + p_node]);
                    if (p_state_idx > 0) {
                        reload_base = ht + p_state_idx * GDN_STATE_STRIDE + head_v_k_off;
                    }
                }
                #pragma unroll
                for (int r = 0; r < R_V; ++r) {
                    #pragma unroll
                    for (int c = 0; c < VEC_COUNT; ++c) {
                        h[r][c] = *reinterpret_cast<const float4*>(
                            reload_base + static_cast<int64_t>(r) * GDN_K + c * VEC_STRIDE);
                    }
                }
            }
        }

        const float decay_val = *p_decay;
        const float beta_val = *p_beta;
        float v_vals[R_V];
        float o_acc[R_V];
        float4 vec[VEC_COUNT];

        #pragma unroll
        for (int c = 0; c < VEC_COUNT; ++c) {
            vec[c] = *reinterpret_cast<const float4*>(p_k + c * VEC_STRIDE);
        }
        load_v_rows<R_V>(p_v, v_vals);

        float kv_dot[R_V];
        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                h[r][c].x *= decay_val;
                h[r][c].y *= decay_val;
                h[r][c].z *= decay_val;
                h[r][c].w *= decay_val;
                acc = fmaf(h[r][c].x, vec[c].x,
                      fmaf(h[r][c].y, vec[c].y,
                      fmaf(h[r][c].z, vec[c].z,
                      fmaf(h[r][c].w, vec[c].w, acc))));
            }
            kv_dot[r] = acc;
        }
        subwarp_reduce_sum_rows<L, R_V>(kv_dot);

        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            const float dv = (v_vals[r] - kv_dot[r]) * beta_val;
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                h[r][c].x = fmaf(dv, vec[c].x, h[r][c].x);
                h[r][c].y = fmaf(dv, vec[c].y, h[r][c].y);
                h[r][c].z = fmaf(dv, vec[c].z, h[r][c].z);
                h[r][c].w = fmaf(dv, vec[c].w, h[r][c].w);
            }
        }

        #pragma unroll
        for (int c = 0; c < VEC_COUNT; ++c) {
            vec[c] = *reinterpret_cast<const float4*>(p_q + c * VEC_STRIDE);
        }

        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                acc = fmaf(h[r][c].x, vec[c].x,
                      fmaf(h[r][c].y, vec[c].y,
                      fmaf(h[r][c].z, vec[c].z,
                      fmaf(h[r][c].w, vec[c].w, acc))));
            }
            o_acc[r] = acc;
        }
        subwarp_reduce_sum_rows<L, R_V>(o_acc);

        if (lane_in_row == 0) {
            store_o_rows<R_V>(p_o, o_acc);
        }

        // Always use normal cached stores (STREAMING=false) so revisited parent states stay L2-hot.
        const int64_t final_state_idx =
            static_cast<int64_t>(ssm_state_indices[req_idx_base + i_t]);
        if (final_state_idx > 0) {
            float* ht_base = ht + final_state_idx * GDN_STATE_STRIDE + head_v_k_off;
            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                #pragma unroll
                for (int c = 0; c < VEC_COUNT; ++c) {
                    store_f32x4<false>(
                        ht_base + static_cast<int64_t>(r) * GDN_K + c * VEC_STRIDE, h[r][c]);
                }
            }
        }

        p_q += GDN_H * GDN_K;
        p_k += GDN_H * GDN_K;
        p_v += GDN_HV * GDN_V;
        p_o += GDN_HV * GDN_V;
        p_decay += GDN_HV;
        p_beta += GDN_HV;
    }
}

__device__ __forceinline__ __nv_bfloat16 load_tree_conv_tap(
    int32_t anc,
    __nv_bfloat16 prior0,
    __nv_bfloat16 prior1,
    __nv_bfloat16 prior2,
    const __nv_bfloat16* __restrict__ x_ptr,
    int64_t query_start,
    int64_t stride_x_token,
    int64_t feat) {
    if (anc >= 0) {
        return x_ptr[(query_start + static_cast<int64_t>(anc)) * stride_x_token + feat];
    }
    if (anc == -1) {
        return prior2;
    }
    if (anc == -2) {
        return prior1;
    }
    return prior0;
}

}  // namespace

// Tree-aware k8 GDN recurrence (DFS preorder, M <= 8).
// Grid: (V_TILES, B * 48, 1), Block: (WARPS_PER_BLOCK * 32, 1, 1).
extern "C" __global__ __launch_bounds__(GDN_DECODE_WARPS_PER_BLOCK * 32)
void gdn_recurrent_warp_tree_k8(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ o,
    const float* h0,
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ num_accepted_tokens,
    const int64_t N,
    const int64_t T,
    const int32_t* __restrict__ tree_parent) {
    gdn_recurrent_tree_impl<
        GDN_DECODE_LANES_PER_ROW,
        GDN_DECODE_R_V,
        GDN_DECODE_WARPS_PER_BLOCK,
        8>(
        decay, beta, q, k, v, o, h0, ht, cu_seqlens, ssm_state_indices, num_accepted_tokens,
        N, T, tree_parent);
}

// Tree-aware k8 GDN conv+prepare (read-only conv_state; ancestor taps via tree_conv_anc_ptr[T, 3]).
// Grid: (B, 80, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128)
void gdn_conv_prepare_ba_tree_k8_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ conv_state_ptr,
    const int32_t* __restrict__ conv_state_indices_ptr,
    const int32_t* __restrict__ num_accepted_tokens_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    __nv_bfloat16* __restrict__ snapshot_ptr,
    __nv_bfloat16* __restrict__ o_ptr,
    float* __restrict__ q_ptr,
    float* __restrict__ k_ptr,
    __nv_bfloat16* __restrict__ v_ptr,
    const float* __restrict__ A_log_ptr,
    const __nv_bfloat16* __restrict__ ba_ptr,
    const __nv_bfloat16* __restrict__ dt_bias_ptr,
    float* __restrict__ decay_ptr,
    float* __restrict__ beta_ptr,
    float scale,
    float softplus_beta,
    float softplus_threshold,
    int32_t batch,
    int32_t num_cache_lines,
    int64_t stride_x_token,
    int64_t stride_o_token,
    const int32_t* __restrict__ tree_conv_anc_ptr) {
    constexpr int MAX_TOK = 8;
    const int idx_seq = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (idx_seq >= batch || chunk >= (GDN_CONV_DIM / GDN_K)) {
        return;
    }

    const int64_t conv_state_idx = static_cast<int64_t>(
        conv_state_indices_ptr[static_cast<int64_t>(idx_seq) * static_cast<int64_t>(MAX_TOK)]);
    if (conv_state_idx <= 0 || conv_state_idx >= static_cast<int64_t>(num_cache_lines)) {
        return;
    }

    const int64_t query_start = static_cast<int64_t>(query_start_loc_ptr[idx_seq]);
    const int64_t query_end = static_cast<int64_t>(query_start_loc_ptr[idx_seq + 1]);
    const int64_t req_seqlen = query_end - query_start;
    if (req_seqlen <= 0 || req_seqlen > MAX_TOK) {
        return;
    }

    const int64_t accepted_offset =
        static_cast<int64_t>(num_accepted_tokens_ptr[idx_seq]) - 1;
    if (accepted_offset < 0 || accepted_offset + 2 >= GDN_CONV_STATE_STRIDE) {
        return;
    }

    __shared__ float warp_sq[4];

    const int64_t feat = static_cast<int64_t>(chunk) * GDN_K + tid;
    const __nv_bfloat16* conv_base =
        conv_state_ptr + conv_state_idx * GDN_CONV_STATE_SEQ_STRIDE +
        feat * GDN_CONV_STATE_STRIDE;

    // Read committed 3-tap history into registers; NEVER mutate conv_state_ptr during tree verify.
    const __nv_bfloat16* prior = conv_base + accepted_offset;
    const __nv_bfloat16 prior0 = prior[0];
    const __nv_bfloat16 prior1 = prior[1];
    const __nv_bfloat16 prior2 = prior[2];

    const float4 w = load_bf16x4_as_f32(w_ptr + feat * 4);

    float dt_bias_val = 0.0f;
    float neg_exp_a_log = 0.0f;
    if (chunk >= 2 * GDN_H && tid == 0) {
        const int head = chunk - 2 * GDN_H;
        dt_bias_val = __bfloat162float(dt_bias_ptr[head]);
        neg_exp_a_log = -expf(A_log_ptr[head]);
    }

    __nv_bfloat16* snap_base =
        snapshot_ptr +
        (conv_state_idx - 1) * static_cast<int64_t>(MAX_TOK) *
            (static_cast<int64_t>(GDN_CONV_DIM) * 3) +
        feat * 3;

    for (int64_t idx_token = 0; idx_token < req_seqlen; ++idx_token) {
        const int64_t token = query_start + idx_token;
        const int32_t anc0 = tree_conv_anc_ptr[token * 3 + 0];  // dist 3
        const int32_t anc1 = tree_conv_anc_ptr[token * 3 + 1];  // dist 2
        const int32_t anc2 = tree_conv_anc_ptr[token * 3 + 2];  // dist 1

        const __nv_bfloat16 tap0 = load_tree_conv_tap(
            anc0, prior0, prior1, prior2, x_ptr, query_start, stride_x_token, feat);
        const __nv_bfloat16 tap1 = load_tree_conv_tap(
            anc1, prior0, prior1, prior2, x_ptr, query_start, stride_x_token, feat);
        const __nv_bfloat16 tap2 = load_tree_conv_tap(
            anc2, prior0, prior1, prior2, x_ptr, query_start, stride_x_token, feat);
        const __nv_bfloat16 x_bf16 = x_ptr[token * stride_x_token + feat];

        __nv_bfloat16* snap_tok =
            snap_base + idx_token * (static_cast<int64_t>(GDN_CONV_DIM) * 3);
        snap_tok[0] = tap1;
        snap_tok[1] = tap2;
        snap_tok[2] = x_bf16;

        const float sum = fmaf(
            __bfloat162float(tap0),
            w.x,
            fmaf(
                __bfloat162float(tap1),
                w.y,
                fmaf(
                    __bfloat162float(tap2),
                    w.z,
                    __bfloat162float(x_bf16) * w.w)));
        const float silu_val = sum / (1.0f + expf(-sum));
        const __nv_bfloat16 out_bf16 = __float2bfloat16_rn(silu_val);
        const float rounded = __bfloat162float(out_bf16);

        if (o_ptr != nullptr) {
            o_ptr[token * stride_o_token + feat] = out_bf16;
        }

        if (chunk < 2 * GDN_H) {
            float sq = rounded * rounded;
            #pragma unroll
            for (int offset = 16; offset >= 1; offset >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, offset);
            }
            if (lane == 0) {
                warp_sq[warp_id] = sq;
            }
            __syncthreads();
            const float total_sq =
                warp_sq[0] + warp_sq[1] + warp_sq[2] + warp_sq[3];
            const float inv = rsqrtf(total_sq + 1e-6f);
            if (chunk < GDN_H) {
                q_ptr[token * GDN_KEY_DIM + static_cast<int64_t>(chunk) * GDN_K + tid] =
                    (rounded * inv) * scale;
            } else {
                const int head = chunk - GDN_H;
                k_ptr[token * GDN_KEY_DIM + static_cast<int64_t>(head) * GDN_K + tid] =
                    rounded * inv;
            }
            if (idx_token + 1 < req_seqlen) {
                __syncthreads();
            }
        } else {
            const int head = chunk - 2 * GDN_H;
            v_ptr[token * GDN_VALUE_DIM + static_cast<int64_t>(head) * GDN_V + tid] =
                out_bf16;
            if (tid == 0) {
                const int64_t gate_offset = token * GDN_HV + head;
                const int64_t ba_row = token * GDN_BA_STRIDE;
                const float b_val = __bfloat162float(ba_ptr[ba_row + head]);
                const float a_val = __bfloat162float(ba_ptr[ba_row + GDN_HV + head]);
                const float x_gate = a_val + dt_bias_val;
                const float bx = softplus_beta * x_gate;
                const float softplus_x =
                    (bx <= softplus_threshold)
                        ? ((1.0f / softplus_beta) * logf(1.0f + expf(bx)))
                        : x_gate;
                const float g = neg_exp_a_log * softplus_x;
                decay_ptr[gate_offset] = expf(g);
                beta_ptr[gate_offset] = 1.0f / (1.0f + expf(-b_val));
            }
        }
    }
}

// Tree-aware Layer 1 PLE dilated short-conv (C = 10240, K = 4, D = 3, STATE_LEN = 9, MAX_TOK = 8).
// Bit-exact BF16 rounding matching kernels/layer0/ple.py:ple_short_conv_kernel.
// tree_ple_anc_ptr[t * 10 + d] gives ancestor at distance d in 0..=9:
//   anc >= 0  -> x_ptr[(q_start + anc) * C + c]
//   anc in -9..-1 -> state_ptr[sid * C * 9 + c * 9 + (9 + anc)]
// Grid: (M, 80, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128)
void ple_short_conv_tree_k8_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ state_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const __nv_bfloat16* outer_residual_ptr,
    __nv_bfloat16* out_ptr,
    __nv_bfloat16* __restrict__ history_ptr,
    const int32_t* __restrict__ state_indices_ptr,
    const int32_t* __restrict__ token_request_ptr,
    const int32_t* __restrict__ query_start_ptr,
    const int32_t* __restrict__ tree_ple_anc_ptr,
    int32_t tokens) {
    constexpr int MAX_TOK = 8;
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
    if (t >= tokens || c >= PLE_CHANNELS) {
        return;
    }

    const int32_t r = token_request_ptr[t];
    const int64_t q_start = static_cast<int64_t>(query_start_ptr[r]);
    const int64_t j = static_cast<int64_t>(t) - q_start;
    const int64_t sid = static_cast<int64_t>(state_indices_ptr[r]);
    if (sid <= 0 || j < 0 || j >= MAX_TOK) {
        return;
    }

    const __nv_bfloat16* base_state =
        state_ptr + (sid * PLE_CHANNELS + c) * PLE_STATE_LEN;
    const int32_t* anc = tree_ple_anc_ptr + static_cast<int64_t>(t) * 10;

    // Conv taps k = 0, 1, 2, 3 correspond to distances d = 9, 6, 3, 0.
    const float4 w = load_bf16x4_as_f32(w_ptr + static_cast<int64_t>(c) * PLE_KERNEL_SIZE);
    const auto load_anc = [&](int d) -> __nv_bfloat16 {
        const int32_t a = anc[d];
        if (a >= 0) {
            return x_ptr[(q_start + static_cast<int64_t>(a)) * PLE_CHANNELS + c];
        }
        const int idx = PLE_STATE_LEN + a;
        return (idx >= 0 && idx < PLE_STATE_LEN) ? base_state[idx] : __float2bfloat16_rn(0.0f);
    };

    const float tap0 = __bfloat162float(load_anc(9));
    const float tap1 = __bfloat162float(load_anc(6));
    const float tap2 = __bfloat162float(load_anc(3));
    const float tap3 = __bfloat162float(load_anc(0));

    // Match ple_short_conv_kernel ascending tap order: (((w0*tap0 + w1*tap1) + w2*tap2) + w3*tap3).
    const float acc = fmaf(w.w, tap3, fmaf(w.z, tap2, fmaf(w.y, tap1, w.x * tap0)));
    // Match ple_short_conv_kernel exact BF16 materialization order:
    const float conv = __bfloat162float(__float2bfloat16_rn(acc));
    const float silu_val = conv / (1.0f + expf(-conv));
    const __nv_bfloat16 conv_output = __float2bfloat16_rn(silu_val);
    const __nv_bfloat16 residual = residual_ptr[static_cast<int64_t>(t) * PLE_CHANNELS + c];
    const __nv_bfloat16 ple_output =
        __float2bfloat16_rn(__bfloat162float(residual) + __bfloat162float(conv_output));
    const __nv_bfloat16 outer_residual =
        outer_residual_ptr[static_cast<int64_t>(t) * PLE_CHANNELS + c];
    const __nv_bfloat16 final_out =
        __float2bfloat16_rn(__bfloat162float(outer_residual) + __bfloat162float(ple_output));
    out_ptr[static_cast<int64_t>(t) * PLE_CHANNELS + c] = final_out;

    // Post-token 9-tap snapshot: window slots i = 0..8 store distances d = 8..0.
    __nv_bfloat16* snap =
        history_ptr + (((sid - 1) * MAX_TOK + j) * PLE_CHANNELS + c) * PLE_STATE_LEN;
    #pragma unroll
    for (int i = 0; i < PLE_STATE_LEN; ++i) {
        snap[i] = load_anc(PLE_STATE_LEN - 1 - i);
    }
}

// ============================================================================
// Wave v16 (Neon A5): 4-warp GDN gated RMSNorm (128 threads = 4 heads/CTA)
// ============================================================================
// Grid: (tokens, 12, 1), Block: (128, 1, 1) — 0 B smem, 0 B spills, 0 ULP vs v1.
extern "C" __global__ __launch_bounds__(128)
void gdn_gated_rms_norm_v2_cuda(
    const __nv_bfloat16* __restrict__ core_ptr,
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ weight_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float eps,
    int32_t tokens,
    int32_t qkvz_stride) {
    const int64_t token = static_cast<int64_t>(blockIdx.x);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int head = static_cast<int>(blockIdx.y) * 4 + warp_id;
    if (tokens <= 0 || token >= static_cast<int64_t>(tokens) || head >= GDN_HV) {
        return;
    }
    const int col = lane * 4;

    const float4 c = load_bf16x4_as_f32(
        core_ptr + (token * GDN_HV + head) * GDN_V + col);
    const float4 z = load_bf16x4_as_f32(
        z_ptr + token * static_cast<int64_t>(qkvz_stride) +
        static_cast<int64_t>(head) * GDN_V + col);
    const float4 w = load_bf16x4_as_f32(weight_ptr + col);

    float sq = fmaf(c.x, c.x, fmaf(c.y, c.y, fmaf(c.z, c.z, c.w * c.w)));
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, offset);
    }
    const float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(GDN_V)) + eps);

    float out_vals[4];
    out_vals[0] = (c.x * inv_rms * w.x) * (1.0f / (1.0f + expf(-z.x)));
    out_vals[1] = (c.y * inv_rms * w.y) * (1.0f / (1.0f + expf(-z.y)));
    out_vals[2] = (c.z * inv_rms * w.z) * (1.0f / (1.0f + expf(-z.z)));
    out_vals[3] = (c.w * inv_rms * w.w) * (1.0f / (1.0f + expf(-z.w)));

    store_o_rows<4>(
        out_ptr + token * GDN_VALUE_DIM + static_cast<int64_t>(head) * GDN_V + col,
        out_vals);
}

// ============================================================================
// Wave v16 (Neon A1): GDN Rank-1 Delta Replay + Ping-Pong State + Smem Tree
// ============================================================================
// Replaces per-token 3 MiB FP32 state writes during decode/MTP verify with
// compact 33 KiB rank-1 deltas (decay, k, dv) in ping-pong banks (read_bank !=
// write_bank -> strictly race-free with zero global barriers). On the next
// round, Phase A replays only the accepted deltas onto h_base in exact FP32
// (0 ULP bit-identical), writes the single committed state to dst_row (other
// ping-pong buffer), and runs Phase B entirely in registers (plus 12 KiB
// thread-private smem branch points for arbitrary M <= 8 trees).

namespace {

constexpr int GDN_DELTA_MAX_STEPS = 8;

template <int L, int R_V, int VEC_COUNT, int VEC_STRIDE, bool STREAMING>
__device__ __forceinline__ void gdn_delta_replay_phase_a(
    float4 (&h)[R_V][VEC_COUNT],
    const float* h0,
    float* ht,
    const float* __restrict__ delta_decay,
    const float* __restrict__ delta_k,
    const float* __restrict__ delta_dv,
    int64_t base_row,
    int64_t dst_row,
    int64_t slot_id,
    int prev_acc,
    int read_bank,
    uint32_t path_packed,
    int i_hv,
    int i_h,
    int v_base,
    int64_t lane_k_off,
    int64_t head_v_k_off) {
    const float* h0_base = h0 + base_row * GDN_STATE_STRIDE + head_v_k_off;
    #pragma unroll
    for (int r = 0; r < R_V; ++r) {
        #pragma unroll
        for (int c = 0; c < VEC_COUNT; ++c) {
            h[r][c] = *reinterpret_cast<const float4*>(
                h0_base + static_cast<int64_t>(r) * GDN_K + c * VEC_STRIDE);
        }
    }

    if (prev_acc > 0) {
        const int64_t rb_base = (slot_id * 2 + static_cast<int64_t>(read_bank)) * GDN_DELTA_MAX_STEPS;
        for (int j = 0; j < prev_acc; ++j) {
            const int64_t node = static_cast<int64_t>((path_packed >> (4 * j)) & 0xFu);
            const int64_t entry = rb_base + node;
            const float dec = delta_decay[entry * GDN_HV + i_hv];
            const float* dk = delta_k + (entry * GDN_H + i_h) * GDN_K + lane_k_off;
            const float* ddv = delta_dv + (entry * GDN_HV + i_hv) * GDN_V + v_base;
            float4 k_vec[VEC_COUNT];
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                k_vec[c] = *reinterpret_cast<const float4*>(dk + c * VEC_STRIDE);
            }
            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                const float dv = ddv[r];
                #pragma unroll
                for (int c = 0; c < VEC_COUNT; ++c) {
                    h[r][c].x *= dec;
                    h[r][c].y *= dec;
                    h[r][c].z *= dec;
                    h[r][c].w *= dec;
                    h[r][c].x = fmaf(dv, k_vec[c].x, h[r][c].x);
                    h[r][c].y = fmaf(dv, k_vec[c].y, h[r][c].y);
                    h[r][c].z = fmaf(dv, k_vec[c].z, h[r][c].z);
                    h[r][c].w = fmaf(dv, k_vec[c].w, h[r][c].w);
                }
            }
        }
        if (dst_row > 0) {
            float* ht_base = ht + dst_row * GDN_STATE_STRIDE + head_v_k_off;
            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                #pragma unroll
                for (int c = 0; c < VEC_COUNT; ++c) {
                    store_f32x4<STREAMING>(
                        ht_base + static_cast<int64_t>(r) * GDN_K + c * VEC_STRIDE, h[r][c]);
                }
            }
        }
    }
}

template <int L, int R_V, int WARPS_PER_BLOCK, bool STREAMING, bool FUSED_NORM,
          bool BATCH_FUSED_NORM = false>
__device__ __forceinline__ void gdn_recurrent_delta_replay_linear_impl(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ o,
    const float* h0,
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    int64_t N,
    int64_t T,
    float* __restrict__ delta_decay,
    float* __restrict__ delta_k,
    float* __restrict__ delta_dv,
    const int32_t* __restrict__ delta_slot_ids,
    const int32_t* __restrict__ delta_base_rows,
    const int32_t* __restrict__ delta_dst_rows,
    const uint64_t* __restrict__ delta_meta_packed,
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ weight_ptr,
    __nv_bfloat16* __restrict__ gated_out_ptr,
    float* __restrict__ cta_sq_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    float eps,
    int32_t qkvz_stride) {
    (void)T;
    constexpr int GROUPS_PER_WARP = 32 / L;
    constexpr int SUBWARPS_PER_BLOCK = WARPS_PER_BLOCK * GROUPS_PER_WARP;
    constexpr int ROWS_PER_BLOCK = SUBWARPS_PER_BLOCK * R_V;
    constexpr int V_TILES = GDN_V / ROWS_PER_BLOCK;
    constexpr int VEC_COUNT = GDN_K / (L * 4);
    constexpr int VEC_STRIDE = L * 4;

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane_in_row = lane & (L - 1);
    const int group_in_warp = lane / L;
    const int v_tile = static_cast<int>(blockIdx.x);
    const int v_base =
        ((v_tile * WARPS_PER_BLOCK + warp_id) * GROUPS_PER_WARP + group_in_warp) * R_V;
    const int i_nh = static_cast<int>(blockIdx.y);
    const int i_n = i_nh / GDN_HV;
    const int i_hv = i_nh % GDN_HV;
    const int i_h = i_hv / GDN_GROUP;

    if (static_cast<int64_t>(i_n) >= N || v_tile >= V_TILES) {
        return;
    }

    using TokenIndex = std::conditional_t<BATCH_FUSED_NORM, int32_t, int64_t>;
    const TokenIndex bos = cu_seqlens[i_n];
    const TokenIndex eos = cu_seqlens[i_n + 1];
    const TokenIndex seq_len = eos - bos;
    if (seq_len <= 0 || seq_len > GDN_DELTA_MAX_STEPS) {
        return;
    }

    const int64_t base_row = static_cast<int64_t>(delta_base_rows[i_n]);
    const int64_t dst_row = static_cast<int64_t>(delta_dst_rows[i_n]);
    const int64_t slot_id = static_cast<int64_t>(delta_slot_ids[i_n]);
    if (base_row <= 0 || slot_id < 0) {
        return;
    }

    const uint64_t meta = delta_meta_packed[i_n];
    const int prev_acc = static_cast<int>(meta & 0xFu);
    const int read_bank = static_cast<int>((meta >> 4) & 1u);
    const int write_bank = static_cast<int>((meta >> 5) & 1u);
    const uint32_t path_packed = static_cast<uint32_t>(meta >> 32);

    const int64_t lane_k_off = static_cast<int64_t>(lane_in_row) * 4;
    const int64_t head_v_k_off =
        static_cast<int64_t>(i_hv) * GDN_HEAD_STATE_STRIDE +
        static_cast<int64_t>(v_base) * GDN_K + lane_k_off;

    float4 h[R_V][VEC_COUNT];
    gdn_delta_replay_phase_a<L, R_V, VEC_COUNT, VEC_STRIDE, STREAMING>(
        h, h0, ht, delta_decay, delta_k, delta_dv,
        base_row, dst_row, slot_id, prev_acc, read_bank, path_packed,
        i_hv, i_h, v_base, lane_k_off, head_v_k_off);

    __shared__ float s_part_sq[SUBWARPS_PER_BLOCK];
    __shared__ int s_is_last;
    __shared__ float s_head_sq[2][32];

    const int64_t wb_base = (slot_id * 2 + static_cast<int64_t>(write_bank)) * GDN_DELTA_MAX_STEPS;
    const float* p_q = q + (bos * GDN_H + i_h) * GDN_K + lane_k_off;
    const float* p_k = k + (bos * GDN_H + i_h) * GDN_K + lane_k_off;
    const __nv_bfloat16* p_v = v + (bos * GDN_HV + i_hv) * GDN_V + v_base;
    __nv_bfloat16* p_o = nullptr;
    if constexpr (!BATCH_FUSED_NORM) p_o = o + (bos * GDN_HV + i_hv) * GDN_V + v_base;
    const float* p_decay = decay + bos * GDN_HV + i_hv;
    const float* p_beta = beta + bos * GDN_HV + i_hv;

    for (TokenIndex i_t = 0; i_t < seq_len; ++i_t) {
        const float decay_val = *p_decay;
        const float beta_val = *p_beta;
        float v_vals[R_V];
        float o_acc[R_V];
        float dv_vals[R_V];
        float4 vec[VEC_COUNT];

        #pragma unroll
        for (int c = 0; c < VEC_COUNT; ++c) {
            vec[c] = *reinterpret_cast<const float4*>(p_k + c * VEC_STRIDE);
        }
        load_v_rows<R_V>(p_v, v_vals);

        const int64_t w_entry = wb_base + i_t;
        if (v_tile == 0) {
            if (threadIdx.x == 0) {
                delta_decay[w_entry * GDN_HV + i_hv] = decay_val;
            }
            if ((i_hv % GDN_GROUP) == 0 && warp_id == 0 && group_in_warp == 0) {
                float* dk_out = delta_k + (w_entry * GDN_H + i_h) * GDN_K + lane_k_off;
                #pragma unroll
                for (int c = 0; c < VEC_COUNT; ++c) {
                    *reinterpret_cast<float4*>(dk_out + c * VEC_STRIDE) = vec[c];
                }
            }
        }

        float kv_dot[R_V];
        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                h[r][c].x *= decay_val;
                h[r][c].y *= decay_val;
                h[r][c].z *= decay_val;
                h[r][c].w *= decay_val;
                acc = fmaf(h[r][c].x, vec[c].x,
                      fmaf(h[r][c].y, vec[c].y,
                      fmaf(h[r][c].z, vec[c].z,
                      fmaf(h[r][c].w, vec[c].w, acc))));
            }
            kv_dot[r] = acc;
        }
        subwarp_reduce_sum_rows<L, R_V>(kv_dot);

        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            const float dv = (v_vals[r] - kv_dot[r]) * beta_val;
            dv_vals[r] = dv;
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                h[r][c].x = fmaf(dv, vec[c].x, h[r][c].x);
                h[r][c].y = fmaf(dv, vec[c].y, h[r][c].y);
                h[r][c].z = fmaf(dv, vec[c].z, h[r][c].z);
                h[r][c].w = fmaf(dv, vec[c].w, h[r][c].w);
            }
        }

        if (lane_in_row == 0) {
            float* ddv_out = delta_dv + (w_entry * GDN_HV + i_hv) * GDN_V + v_base;
            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                ddv_out[r] = dv_vals[r];
            }
        }

        #pragma unroll
        for (int c = 0; c < VEC_COUNT; ++c) {
            vec[c] = *reinterpret_cast<const float4*>(p_q + c * VEC_STRIDE);
        }

        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                acc = fmaf(h[r][c].x, vec[c].x,
                      fmaf(h[r][c].y, vec[c].y,
                      fmaf(h[r][c].z, vec[c].z,
                      fmaf(h[r][c].w, vec[c].w, acc))));
            }
            o_acc[r] = acc;
        }
        subwarp_reduce_sum_rows<L, R_V>(o_acc);

        if constexpr (BATCH_FUSED_NORM) {
            static_assert(L == 16 && R_V == 4 && ROWS_PER_BLOCK == GDN_V);
            const int bank = i_t & 1;
            if (lane_in_row == 0) {
                float core[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    core[r] = __bfloat162float(__float2bfloat16_rn(o_acc[r]));
                }
                s_head_sq[bank][v_base / 4] = fmaf(core[0], core[0],
                    fmaf(core[1], core[1], fmaf(core[2], core[2], core[3] * core[3])));
            }
            // Alternating banks keep the previous sum readable while other warps advance.
            __syncthreads();
            float sq = s_head_sq[bank][lane];
            #pragma unroll
            for (int offset = 16; offset >= 1; offset >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, offset);
            }
            if (lane_in_row == 0) {
                float core[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    core[r] = __bfloat162float(__float2bfloat16_rn(o_acc[r]));
                }
                const TokenIndex tok = bos + i_t;
                const float inv_rms = rsqrtf(sq * (1.0f / GDN_V) + eps);
                const float4 z = load_bf16x4_as_f32(
                    z_ptr + tok * qkvz_stride + i_hv * GDN_V + v_base);
                const float4 w = load_bf16x4_as_f32(weight_ptr + v_base);
                float out_vals[] = {
                    (core[0] * inv_rms * w.x) * (1.0f / (1.0f + expf(-z.x))),
                    (core[1] * inv_rms * w.y) * (1.0f / (1.0f + expf(-z.y))),
                    (core[2] * inv_rms * w.z) * (1.0f / (1.0f + expf(-z.z))),
                    (core[3] * inv_rms * w.w) * (1.0f / (1.0f + expf(-z.w))),
                };
                store_o_rows<4>(
                    gated_out_ptr + tok * GDN_VALUE_DIM + i_hv * GDN_V + v_base, out_vals);
            }
        } else if constexpr (FUSED_NORM) {
            if (lane_in_row == 0) {
                store_o_rows<R_V>(p_o, o_acc);
                float local_sq = 0.0f;
                #pragma unroll
                for (int r = 0; r < R_V; ++r) {
                    const float c_bf = __bfloat162float(__float2bfloat16_rn(o_acc[r]));
                    local_sq = fmaf(c_bf, c_bf, local_sq);
                }
                s_part_sq[warp_id * GROUPS_PER_WARP + group_in_warp] = local_sq;
                __threadfence();
            }
            __syncthreads();

            const TokenIndex tok = bos + i_t;
            const int64_t slot_head = tok * GDN_HV + i_hv;
            if (threadIdx.x == 0) {
                float tile_sq = 0.0f;
                #pragma unroll
                for (int s = 0; s < SUBWARPS_PER_BLOCK; ++s) {
                    tile_sq += s_part_sq[s];
                }
                __stcg(&cta_sq_ptr[slot_head * V_TILES + v_tile], tile_sq);
                __threadfence();
                uint32_t prev = 0u;
                asm volatile(
                    "atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                    : "=r"(prev)
                    : "l"(cta_done_ptr + slot_head)
                    : "memory");
                const int last = ((prev + 1u) == static_cast<uint32_t>(V_TILES)) ? 1 : 0;
                if (last != 0) {
                    atomicExch(&cta_done_ptr[slot_head], 0u);
                }
                s_is_last = last;
            }
            __syncthreads();

            if (s_is_last != 0) {
                if (warp_id == 0) {
                    __threadfence();
                    float inv_rms = 0.0f;
                    if (lane == 0) {
                        float sum_sq = 0.0f;
                        const float* tile_sq_base = cta_sq_ptr + slot_head * V_TILES;
                        #pragma unroll
                        for (int t = 0; t < V_TILES; ++t) {
                            sum_sq += __ldcg(tile_sq_base + t);
                        }
                        inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(GDN_V)) + eps);
                    }
                    inv_rms = __shfl_sync(0xffffffffu, inv_rms, 0);

                    const int col = lane * 4;
                    const float4 c = load_bf16x4_cg_as_f32(
                        o + (tok * GDN_HV + i_hv) * GDN_V + col);
                    const float4 z = load_bf16x4_as_f32(
                        z_ptr + tok * static_cast<int64_t>(qkvz_stride) +
                        static_cast<int64_t>(i_hv) * GDN_V + col);
                    const float4 w = load_bf16x4_as_f32(weight_ptr + col);

                    float out_vals[4];
                    out_vals[0] = (c.x * inv_rms * w.x) * (1.0f / (1.0f + expf(-z.x)));
                    out_vals[1] = (c.y * inv_rms * w.y) * (1.0f / (1.0f + expf(-z.y)));
                    out_vals[2] = (c.z * inv_rms * w.z) * (1.0f / (1.0f + expf(-z.z)));
                    out_vals[3] = (c.w * inv_rms * w.w) * (1.0f / (1.0f + expf(-z.w)));

                    store_o_rows<4>(
                        gated_out_ptr + tok * GDN_VALUE_DIM +
                            static_cast<int64_t>(i_hv) * GDN_V + col,
                        out_vals);
                }
                __syncthreads();
            }
        } else {
            if (lane_in_row == 0) {
                store_o_rows<R_V>(p_o, o_acc);
            }
        }

        p_q += GDN_H * GDN_K;
        p_k += GDN_H * GDN_K;
        p_v += GDN_HV * GDN_V;
        if constexpr (!BATCH_FUSED_NORM) p_o += GDN_HV * GDN_V;
        p_decay += GDN_HV;
        p_beta += GDN_HV;
    }
}

}  // namespace

// Linear decode/MTP delta-replay recurrence (M <= 8 per request, 0 B smem).
// Grid: (V_TILES, B * 48, 1), Block: (WARPS_PER_BLOCK * 32, 1, 1).
extern "C" __global__ __launch_bounds__(GDN_DECODE_WARPS_PER_BLOCK * 32)
void gdn_recurrent_delta_replay_k8(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ o,
    const float* h0,
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    int64_t N,
    int64_t T,
    float* __restrict__ delta_decay,
    float* __restrict__ delta_k,
    float* __restrict__ delta_dv,
    const int32_t* __restrict__ delta_slot_ids,
    const int32_t* __restrict__ delta_base_rows,
    const int32_t* __restrict__ delta_dst_rows,
    const uint64_t* __restrict__ delta_meta_packed) {
    gdn_recurrent_delta_replay_linear_impl<
        GDN_DECODE_LANES_PER_ROW,
        GDN_DECODE_R_V,
        GDN_DECODE_WARPS_PER_BLOCK,
        GDN_STREAMING_STORE != 0,
        false>(
        decay, beta, q, k, v, o, h0, ht, cu_seqlens, N, T,
        delta_decay, delta_k, delta_dv, delta_slot_ids, delta_base_rows, delta_dst_rows,
        delta_meta_packed, nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f, 0);
}

// Linear decode/MTP delta-replay recurrence with fused last-CTA gated RMSNorm.
// Grid: (V_TILES, B * 48, 1), Block: (WARPS_PER_BLOCK * 32, 1, 1).
extern "C" __global__ __launch_bounds__(GDN_DECODE_WARPS_PER_BLOCK * 32)
void gdn_recurrent_delta_replay_k8_fused_norm(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ o,
    const float* h0,
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    int64_t N,
    int64_t T,
    float* __restrict__ delta_decay,
    float* __restrict__ delta_k,
    float* __restrict__ delta_dv,
    const int32_t* __restrict__ delta_slot_ids,
    const int32_t* __restrict__ delta_base_rows,
    const int32_t* __restrict__ delta_dst_rows,
    const uint64_t* __restrict__ delta_meta_packed,
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ weight_ptr,
    __nv_bfloat16* __restrict__ gated_out_ptr,
    float* __restrict__ cta_sq_ptr,
    uint32_t* __restrict__ cta_done_ptr,
    float eps,
    int32_t qkvz_stride) {
    gdn_recurrent_delta_replay_linear_impl<
        GDN_DECODE_LANES_PER_ROW,
        GDN_DECODE_R_V,
        GDN_DECODE_WARPS_PER_BLOCK,
        GDN_STREAMING_STORE != 0,
        true>(
        decay, beta, q, k, v, o, h0, ht, cu_seqlens, N, T,
        delta_decay, delta_k, delta_dv, delta_slot_ids, delta_base_rows, delta_dst_rows,
        delta_meta_packed, z_ptr, weight_ptr, gated_out_ptr, cta_sq_ptr, cta_done_ptr,
        eps, qkvz_stride);
}

// One CTA per request/head. Keep the legacy two-subwarp dot order for bit parity.
extern "C" __global__ __launch_bounds__(512, 2)
void gdn_recurrent_delta_replay_k8_batch_fused_norm(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* h0,
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    int64_t N,
    int64_t T,
    float* __restrict__ delta_decay,
    float* __restrict__ delta_k,
    float* __restrict__ delta_dv,
    const int32_t* __restrict__ delta_slot_ids,
    const int32_t* __restrict__ delta_base_rows,
    const int32_t* __restrict__ delta_dst_rows,
    const uint64_t* __restrict__ delta_meta_packed,
    const __nv_bfloat16* __restrict__ z_ptr,
    const __nv_bfloat16* __restrict__ weight_ptr,
    __nv_bfloat16* __restrict__ gated_out_ptr,
    float eps,
    int32_t qkvz_stride) {
    gdn_recurrent_delta_replay_linear_impl<16, 4, 16, true, false, true>(
        decay, beta, q, k, v, nullptr, h0, ht, cu_seqlens, N, T,
        delta_decay, delta_k, delta_dv, delta_slot_ids, delta_base_rows, delta_dst_rows,
        delta_meta_packed, z_ptr, weight_ptr, gated_out_ptr, nullptr, nullptr,
        eps, qkvz_stride);
}

// Tree-aware MTP delta-replay recurrence (DFS preorder, M <= 8).
// Uses 4 thread-private shared-memory branch slots (16 KiB total, 0 HBM branch
// reloads/writes, 0 B local spills). Slot 3 saves h_init if a forest ever jumps
// to parent == -1; slots 0..2 cover all <= floor((8-1)/2) = 3 branch points of
// any M <= 8 tree.
// Grid: (V_TILES, B * 48, 1), Block: (WARPS_PER_BLOCK * 32, 1, 1).
extern "C" __global__ __launch_bounds__(GDN_DECODE_WARPS_PER_BLOCK * 32)
void gdn_recurrent_delta_replay_tree_k8(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ o,
    const float* h0,
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    int64_t N,
    int64_t T,
    float* __restrict__ delta_decay,
    float* __restrict__ delta_k,
    float* __restrict__ delta_dv,
    const int32_t* __restrict__ delta_slot_ids,
    const int32_t* __restrict__ delta_base_rows,
    const int32_t* __restrict__ delta_dst_rows,
    const uint64_t* __restrict__ delta_meta_packed,
    const int32_t* __restrict__ tree_parent) {
    (void)T;
    constexpr int L = GDN_DECODE_LANES_PER_ROW;
    constexpr int R_V = GDN_DECODE_R_V;
    constexpr int WARPS_PER_BLOCK = GDN_DECODE_WARPS_PER_BLOCK;
    constexpr int GROUPS_PER_WARP = 32 / L;
    constexpr int SUBWARPS_PER_BLOCK = WARPS_PER_BLOCK * GROUPS_PER_WARP;
    constexpr int ROWS_PER_BLOCK = SUBWARPS_PER_BLOCK * R_V;
    constexpr int V_TILES = GDN_V / ROWS_PER_BLOCK;
    constexpr int VEC_COUNT = GDN_K / (L * 4);
    constexpr int VEC_STRIDE = L * 4;

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane_in_row = lane & (L - 1);
    const int group_in_warp = lane / L;
    const int v_tile = static_cast<int>(blockIdx.x);
    const int row_in_cta_base = (warp_id * GROUPS_PER_WARP + group_in_warp) * R_V;
    const int v_base = v_tile * ROWS_PER_BLOCK + row_in_cta_base;
    const int i_nh = static_cast<int>(blockIdx.y);
    const int i_n = i_nh / GDN_HV;
    const int i_hv = i_nh % GDN_HV;
    const int i_h = i_hv / GDN_GROUP;

    if (static_cast<int64_t>(i_n) >= N || v_tile >= V_TILES) {
        return;
    }

    const int64_t bos = static_cast<int64_t>(cu_seqlens[i_n]);
    const int64_t eos = static_cast<int64_t>(cu_seqlens[i_n + 1]);
    const int64_t seq_len = eos - bos;
    if (seq_len <= 0 || seq_len > GDN_DELTA_MAX_STEPS) {
        return;
    }

    const int64_t base_row = static_cast<int64_t>(delta_base_rows[i_n]);
    const int64_t dst_row = static_cast<int64_t>(delta_dst_rows[i_n]);
    const int64_t slot_id = static_cast<int64_t>(delta_slot_ids[i_n]);
    if (base_row <= 0 || slot_id < 0) {
        return;
    }

    __shared__ float4 s_branch[4][ROWS_PER_BLOCK][GDN_K / 4];
    __shared__ int8_t s_child_cnt[GDN_DELTA_MAX_STEPS];
    __shared__ int8_t s_node_slot[GDN_DELTA_MAX_STEPS];
    __shared__ int8_t s_need_init_slot;

    if (threadIdx.x == 0) {
        #pragma unroll
        for (int t = 0; t < GDN_DELTA_MAX_STEPS; ++t) {
            s_child_cnt[t] = 0;
            s_node_slot[t] = -1;
        }
        int8_t need_init = 0;
        for (int t = 1; t < static_cast<int>(seq_len); ++t) {
            const int p = tree_parent[bos + t];
            if (p < 0) {
                need_init = 1;
            } else if (p < static_cast<int>(seq_len)) {
                ++s_child_cnt[p];
            }
        }
        int next_slot = 0;
        for (int t = 0; t < static_cast<int>(seq_len); ++t) {
            if (s_child_cnt[t] >= 2 && next_slot < 3) {
                s_node_slot[t] = static_cast<int8_t>(next_slot++);
            }
        }
        s_need_init_slot = need_init;
    }
    __syncthreads();

    const uint64_t meta = delta_meta_packed[i_n];
    const int prev_acc = static_cast<int>(meta & 0xFu);
    const int read_bank = static_cast<int>((meta >> 4) & 1u);
    const int write_bank = static_cast<int>((meta >> 5) & 1u);
    const uint32_t path_packed = static_cast<uint32_t>(meta >> 32);

    const int64_t lane_k_off = static_cast<int64_t>(lane_in_row) * 4;
    const int64_t head_v_k_off =
        static_cast<int64_t>(i_hv) * GDN_HEAD_STATE_STRIDE +
        static_cast<int64_t>(v_base) * GDN_K + lane_k_off;

    float4 h[R_V][VEC_COUNT];
    gdn_delta_replay_phase_a<L, R_V, VEC_COUNT, VEC_STRIDE, false>(
        h, h0, ht, delta_decay, delta_k, delta_dv,
        base_row, dst_row, slot_id, prev_acc, read_bank, path_packed,
        i_hv, i_h, v_base, lane_k_off, head_v_k_off);

    if (s_need_init_slot != 0) {
        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                s_branch[3][row_in_cta_base + r][c * L + lane_in_row] = h[r][c];
            }
        }
    }

    const int64_t wb_base = (slot_id * 2 + static_cast<int64_t>(write_bank)) * GDN_DELTA_MAX_STEPS;
    const float* p_q = q + (bos * GDN_H + i_h) * GDN_K + lane_k_off;
    const float* p_k = k + (bos * GDN_H + i_h) * GDN_K + lane_k_off;
    const __nv_bfloat16* p_v = v + (bos * GDN_HV + i_hv) * GDN_V + v_base;
    __nv_bfloat16* p_o = o + (bos * GDN_HV + i_hv) * GDN_V + v_base;
    const float* p_decay = decay + bos * GDN_HV + i_hv;
    const float* p_beta = beta + bos * GDN_HV + i_hv;

    for (int64_t i_t = 0; i_t < seq_len; ++i_t) {
        if (i_t > 0) {
            const int p_node = tree_parent[bos + i_t];
            if (p_node != static_cast<int>(i_t) - 1) {
                const int bslot = (p_node >= 0 && p_node < static_cast<int>(i_t))
                                      ? static_cast<int>(s_node_slot[p_node])
                                      : 3;
                if (bslot >= 0) {
                    #pragma unroll
                    for (int r = 0; r < R_V; ++r) {
                        #pragma unroll
                        for (int c = 0; c < VEC_COUNT; ++c) {
                            h[r][c] = s_branch[bslot][row_in_cta_base + r][c * L + lane_in_row];
                        }
                    }
                }
            }
        }

        const float decay_val = *p_decay;
        const float beta_val = *p_beta;
        float v_vals[R_V];
        float o_acc[R_V];
        float dv_vals[R_V];
        float4 vec[VEC_COUNT];

        #pragma unroll
        for (int c = 0; c < VEC_COUNT; ++c) {
            vec[c] = *reinterpret_cast<const float4*>(p_k + c * VEC_STRIDE);
        }
        load_v_rows<R_V>(p_v, v_vals);

        const int64_t w_entry = wb_base + i_t;
        if (v_tile == 0) {
            if (threadIdx.x == 0) {
                delta_decay[w_entry * GDN_HV + i_hv] = decay_val;
            }
            if ((i_hv % GDN_GROUP) == 0 && warp_id == 0 && group_in_warp == 0) {
                float* dk_out = delta_k + (w_entry * GDN_H + i_h) * GDN_K + lane_k_off;
                #pragma unroll
                for (int c = 0; c < VEC_COUNT; ++c) {
                    *reinterpret_cast<float4*>(dk_out + c * VEC_STRIDE) = vec[c];
                }
            }
        }

        float kv_dot[R_V];
        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                h[r][c].x *= decay_val;
                h[r][c].y *= decay_val;
                h[r][c].z *= decay_val;
                h[r][c].w *= decay_val;
                acc = fmaf(h[r][c].x, vec[c].x,
                      fmaf(h[r][c].y, vec[c].y,
                      fmaf(h[r][c].z, vec[c].z,
                      fmaf(h[r][c].w, vec[c].w, acc))));
            }
            kv_dot[r] = acc;
        }
        subwarp_reduce_sum_rows<L, R_V>(kv_dot);

        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            const float dv = (v_vals[r] - kv_dot[r]) * beta_val;
            dv_vals[r] = dv;
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                h[r][c].x = fmaf(dv, vec[c].x, h[r][c].x);
                h[r][c].y = fmaf(dv, vec[c].y, h[r][c].y);
                h[r][c].z = fmaf(dv, vec[c].z, h[r][c].z);
                h[r][c].w = fmaf(dv, vec[c].w, h[r][c].w);
            }
        }

        if (lane_in_row == 0) {
            float* ddv_out = delta_dv + (w_entry * GDN_HV + i_hv) * GDN_V + v_base;
            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                ddv_out[r] = dv_vals[r];
            }
        }

        const int save_slot = static_cast<int>(s_node_slot[i_t]);
        if (save_slot >= 0) {
            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                #pragma unroll
                for (int c = 0; c < VEC_COUNT; ++c) {
                    s_branch[save_slot][row_in_cta_base + r][c * L + lane_in_row] = h[r][c];
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < VEC_COUNT; ++c) {
            vec[c] = *reinterpret_cast<const float4*>(p_q + c * VEC_STRIDE);
        }

        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < VEC_COUNT; ++c) {
                acc = fmaf(h[r][c].x, vec[c].x,
                      fmaf(h[r][c].y, vec[c].y,
                      fmaf(h[r][c].z, vec[c].z,
                      fmaf(h[r][c].w, vec[c].w, acc))));
            }
            o_acc[r] = acc;
        }
        subwarp_reduce_sum_rows<L, R_V>(o_acc);

        if (lane_in_row == 0) {
            store_o_rows<R_V>(p_o, o_acc);
        }

        p_q += GDN_H * GDN_K;
        p_k += GDN_H * GDN_K;
        p_v += GDN_HV * GDN_V;
        p_o += GDN_HV * GDN_V;
        p_decay += GDN_HV;
        p_beta += GDN_HV;
    }
}

// On-demand flush kernel: materializes pending accepted deltas into `ht[dst_row]`
// before `fork()`, prefill continuation, or diagnostic state reads.
// Grid: (V_TILES, N * 48, 1), Block: (WARPS_PER_BLOCK * 32, 1, 1).
extern "C" __global__ __launch_bounds__(GDN_DECODE_WARPS_PER_BLOCK * 32)
void gdn_flush_delta_replay_cuda(
    const float* h0,
    float* ht,
    int64_t N,
    const float* __restrict__ delta_decay,
    const float* __restrict__ delta_k,
    const float* __restrict__ delta_dv,
    const int32_t* __restrict__ delta_slot_ids,
    const int32_t* __restrict__ delta_base_rows,
    const int32_t* __restrict__ delta_dst_rows,
    const uint64_t* __restrict__ delta_meta_packed) {
    constexpr int L = GDN_DECODE_LANES_PER_ROW;
    constexpr int R_V = GDN_DECODE_R_V;
    constexpr int WARPS_PER_BLOCK = GDN_DECODE_WARPS_PER_BLOCK;
    constexpr int GROUPS_PER_WARP = 32 / L;
    constexpr int SUBWARPS_PER_BLOCK = WARPS_PER_BLOCK * GROUPS_PER_WARP;
    constexpr int ROWS_PER_BLOCK = SUBWARPS_PER_BLOCK * R_V;
    constexpr int V_TILES = GDN_V / ROWS_PER_BLOCK;
    constexpr int VEC_COUNT = GDN_K / (L * 4);
    constexpr int VEC_STRIDE = L * 4;

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane_in_row = lane & (L - 1);
    const int group_in_warp = lane / L;
    const int v_tile = static_cast<int>(blockIdx.x);
    const int v_base =
        ((v_tile * WARPS_PER_BLOCK + warp_id) * GROUPS_PER_WARP + group_in_warp) * R_V;
    const int i_nh = static_cast<int>(blockIdx.y);
    const int i_n = i_nh / GDN_HV;
    const int i_hv = i_nh % GDN_HV;
    const int i_h = i_hv / GDN_GROUP;

    if (static_cast<int64_t>(i_n) >= N || v_tile >= V_TILES) {
        return;
    }

    const int64_t base_row = static_cast<int64_t>(delta_base_rows[i_n]);
    const int64_t dst_row = static_cast<int64_t>(delta_dst_rows[i_n]);
    const int64_t slot_id = static_cast<int64_t>(delta_slot_ids[i_n]);
    if (base_row <= 0 || dst_row <= 0 || slot_id < 0) {
        return;
    }

    const uint64_t meta = delta_meta_packed[i_n];
    const int prev_acc = static_cast<int>(meta & 0xFu);
    if (prev_acc <= 0) {
        return;
    }
    const int read_bank = static_cast<int>((meta >> 4) & 1u);
    const uint32_t path_packed = static_cast<uint32_t>(meta >> 32);

    const int64_t lane_k_off = static_cast<int64_t>(lane_in_row) * 4;
    const int64_t head_v_k_off =
        static_cast<int64_t>(i_hv) * GDN_HEAD_STATE_STRIDE +
        static_cast<int64_t>(v_base) * GDN_K + lane_k_off;

    float4 h[R_V][VEC_COUNT];
    gdn_delta_replay_phase_a<L, R_V, VEC_COUNT, VEC_STRIDE, false>(
        h, h0, ht, delta_decay, delta_k, delta_dv,
        base_row, dst_row, slot_id, prev_acc, read_bank, path_packed,
        i_hv, i_h, v_base, lane_k_off, head_v_k_off);
}

// ============================================================================
// Wave V5B: Batched Multi-Warp Coalesced GDN Delta Replay v2 (--gdn-delta-replay-v2)
// ============================================================================
// Splits V = 128 across 4 CTAs/V-tiles per (req, head) with 8 warps/CTA (256 threads/CTA):
//   - L = 32 (full warp per V-row -> 512 B 100%-coalesced float4 bursts per row)
//   - R_V = 4 (4 contiguous V-rows per warp -> 16 FP32 regs for h[4], uint2 v/o, float4 dv)
//   - V_TILES = 4 (4x fewer CTAs & 4x less redundant metadata/k/q/delta_k traffic at c8/c16)
//   - Streaming __ldcs(h0) / __stcs(ht) so 100 MB state matrices never evict hot k/q/delta from L2
//   - Overlapped __ldg(k) + __ldg(q) in Phase B (only 1 float4 each at L=32)
//   - 0 B shared memory, 0 __syncthreads(), <= 64 regs, 0 B stack/local spills.
// Grid: (4, B * 48, 1), Block: (256, 1, 1). Exact 18-arg ABI matching gdn_recurrent_delta_replay_k8.
extern "C" __global__ __launch_bounds__(256, 5)
void gdn_recurrent_delta_replay_k8_v2(
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ o,
    const float* h0,
    float* ht,
    const int32_t* __restrict__ cu_seqlens,
    int64_t N,
    int64_t T,
    float* __restrict__ delta_decay,
    float* __restrict__ delta_k,
    float* __restrict__ delta_dv,
    const int32_t* __restrict__ delta_slot_ids,
    const int32_t* __restrict__ delta_base_rows,
    const int32_t* __restrict__ delta_dst_rows,
    const uint64_t* __restrict__ delta_meta_packed) {
    (void)T;
    constexpr int L = 32;
    constexpr int R_V = 4;
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int ROWS_PER_BLOCK = WARPS_PER_BLOCK * R_V;  // 32
    constexpr int V_TILES = GDN_V / ROWS_PER_BLOCK;        // 4

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int v_tile = static_cast<int>(blockIdx.x);
    const int v_base = (v_tile * WARPS_PER_BLOCK + warp_id) * R_V;
    const int i_nh = static_cast<int>(blockIdx.y);
    const int i_n = i_nh / GDN_HV;
    const int i_hv = i_nh % GDN_HV;
    const int i_h = i_hv / GDN_GROUP;

    if (static_cast<int64_t>(i_n) >= N || v_tile >= V_TILES) {
        return;
    }

    const int64_t bos = static_cast<int64_t>(__ldg(cu_seqlens + i_n));
    const int64_t eos = static_cast<int64_t>(__ldg(cu_seqlens + i_n + 1));
    const int64_t seq_len = eos - bos;
    if (seq_len <= 0 || seq_len > GDN_DELTA_MAX_STEPS) {
        return;
    }

    const int64_t base_row = static_cast<int64_t>(__ldg(delta_base_rows + i_n));
    const int64_t dst_row = static_cast<int64_t>(__ldg(delta_dst_rows + i_n));
    const int64_t slot_id = static_cast<int64_t>(__ldg(delta_slot_ids + i_n));
    if (base_row <= 0 || slot_id < 0) {
        return;
    }

    const uint64_t meta = __ldg(delta_meta_packed + i_n);
    const int prev_acc = static_cast<int>(meta & 0xFu);
    const int read_bank = static_cast<int>((meta >> 4) & 1u);
    const int write_bank = static_cast<int>((meta >> 5) & 1u);
    const uint32_t path_packed = static_cast<uint32_t>(meta >> 32);

    const int64_t lane_k_off = static_cast<int64_t>(lane) * 4;
    const int64_t head_v_k_off =
        static_cast<int64_t>(i_hv) * GDN_HEAD_STATE_STRIDE +
        static_cast<int64_t>(v_base) * GDN_K + lane_k_off;

    const float* h0_base = h0 + base_row * GDN_STATE_STRIDE + head_v_k_off;
    float4 h[R_V];
    #pragma unroll
    for (int r = 0; r < R_V; ++r) {
        h[r] = __ldcs(reinterpret_cast<const float4*>(
            h0_base + static_cast<int64_t>(r) * GDN_K));
    }

    if (prev_acc > 0) {
        const int64_t rb_base =
            (slot_id * 2 + static_cast<int64_t>(read_bank)) * GDN_DELTA_MAX_STEPS;
        for (int j = 0; j < prev_acc; ++j) {
            const int64_t node = static_cast<int64_t>((path_packed >> (4 * j)) & 0xFu);
            const int64_t entry = rb_base + node;
            const float dec = __ldg(delta_decay + entry * GDN_HV + i_hv);
            const float4 k_vec = __ldg(reinterpret_cast<const float4*>(
                delta_k + (entry * GDN_H + i_h) * GDN_K + lane_k_off));
            const float4 ddv_v = __ldg(reinterpret_cast<const float4*>(
                delta_dv + (entry * GDN_HV + i_hv) * GDN_V + v_base));
            const float dv_arr[R_V] = {ddv_v.x, ddv_v.y, ddv_v.z, ddv_v.w};
            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                const float dv = dv_arr[r];
                h[r].x *= dec;
                h[r].y *= dec;
                h[r].z *= dec;
                h[r].w *= dec;
                h[r].x = fmaf(dv, k_vec.x, h[r].x);
                h[r].y = fmaf(dv, k_vec.y, h[r].y);
                h[r].z = fmaf(dv, k_vec.z, h[r].z);
                h[r].w = fmaf(dv, k_vec.w, h[r].w);
            }
        }
        if (dst_row > 0) {
            float* ht_base = ht + dst_row * GDN_STATE_STRIDE + head_v_k_off;
            #pragma unroll
            for (int r = 0; r < R_V; ++r) {
                __stcs(
                    reinterpret_cast<float4*>(ht_base + static_cast<int64_t>(r) * GDN_K),
                    h[r]);
            }
        }
    }

    const int64_t wb_base =
        (slot_id * 2 + static_cast<int64_t>(write_bank)) * GDN_DELTA_MAX_STEPS;
    const float* p_q = q + (bos * GDN_H + i_h) * GDN_K + lane_k_off;
    const float* p_k = k + (bos * GDN_H + i_h) * GDN_K + lane_k_off;
    const __nv_bfloat16* p_v = v + (bos * GDN_HV + i_hv) * GDN_V + v_base;
    __nv_bfloat16* p_o = o + (bos * GDN_HV + i_hv) * GDN_V + v_base;
    const float* p_decay = decay + bos * GDN_HV + i_hv;
    const float* p_beta = beta + bos * GDN_HV + i_hv;

    for (int64_t i_t = 0; i_t < seq_len; ++i_t) {
        const float decay_val = __ldg(p_decay);
        const float beta_val = __ldg(p_beta);
        const float4 k_vec = __ldg(reinterpret_cast<const float4*>(p_k));
        const float4 q_vec = __ldg(reinterpret_cast<const float4*>(p_q));
        float v_vals[R_V];
        load_v_rows<R_V>(p_v, v_vals);

        const int64_t w_entry = wb_base + i_t;
        if (v_tile == 0) {
            if (threadIdx.x == 0) {
                delta_decay[w_entry * GDN_HV + i_hv] = decay_val;
            }
            if ((i_hv % GDN_GROUP) == 0 && warp_id == 0) {
                *reinterpret_cast<float4*>(
                    delta_k + (w_entry * GDN_H + i_h) * GDN_K + lane_k_off) = k_vec;
            }
        }

        float kv_dot[R_V];
        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            h[r].x *= decay_val;
            h[r].y *= decay_val;
            h[r].z *= decay_val;
            h[r].w *= decay_val;
            kv_dot[r] = fmaf(h[r].x, k_vec.x,
                        fmaf(h[r].y, k_vec.y,
                        fmaf(h[r].z, k_vec.z, h[r].w * k_vec.w)));
        }
        subwarp_reduce_sum_rows<L, R_V>(kv_dot);

        float dv_vals[R_V];
        float o_acc[R_V];
        #pragma unroll
        for (int r = 0; r < R_V; ++r) {
            const float dv = (v_vals[r] - kv_dot[r]) * beta_val;
            dv_vals[r] = dv;
            h[r].x = fmaf(dv, k_vec.x, h[r].x);
            h[r].y = fmaf(dv, k_vec.y, h[r].y);
            h[r].z = fmaf(dv, k_vec.z, h[r].z);
            h[r].w = fmaf(dv, k_vec.w, h[r].w);
            o_acc[r] = fmaf(h[r].x, q_vec.x,
                       fmaf(h[r].y, q_vec.y,
                       fmaf(h[r].z, q_vec.z, h[r].w * q_vec.w)));
        }
        if (lane == 0) {
            *reinterpret_cast<float4*>(
                delta_dv + (w_entry * GDN_HV + i_hv) * GDN_V + v_base) =
                make_float4(dv_vals[0], dv_vals[1], dv_vals[2], dv_vals[3]);
        }
        subwarp_reduce_sum_rows<L, R_V>(o_acc);

        if (lane == 0) {
            store_o_rows<R_V>(p_o, o_acc);
        }

        p_q += GDN_H * GDN_K;
        p_k += GDN_H * GDN_K;
        p_v += GDN_HV * GDN_V;
        p_o += GDN_HV * GDN_V;
        p_decay += GDN_HV;
        p_beta += GDN_HV;
    }
}
