// SPDX-License-Identifier: Apache-2.0
// Native SM80 CUDA GDN + Gated FullAttn + RMSNorm + DFlash2 ops kernels for
// single-card Qwen3.8-27B (unsloth/Qwen3.8-27B-NVFP4 + z-lab/Qwen3.8-27B-DFlash2).
//
// Model architecture & exact math:
//   - Qwen3_5RMSNorm (plus_one = 1): y = bf16((x * rsqrt(mean(x^2) + eps)) * (1.0f + w))
//   - Plain RMSNorm (plus_one = 0):  y = bf16((x * rsqrt(mean(x^2) + eps)) * w)
//   - Qwen3_5RMSNormGated (GDN linear_attn.norm [128]):
//       y = bf16((o * rsqrt(mean(o^2) + 1e-6f)) * w * silu(z))   [NO +1, silu(z) = z/(1+exp(-z))]
//   - GDN (48 layers): H_k=16, H_v=48, group=3 (hk = hv / 3), D_k=D_v=128,
//       conv_dim=10240 (q[0..2048], k[2048..4096], v[4096..10240]), conv_k=4,
//       L2-norm q/k (eps=1e-6, q *= 1/sqrt(128)),
//       g = -exp(A_log) * softplus(a + dt_bias), decay = exp(g), beta = sigmoid(b),
//       S[48, 128, 128] FP32: S *= decay; dv = (v - S@k)*beta; S += outer(dv, k); o = S@q.
//   - FullAttn (16 layers): n_q=24, n_kv=4, group=6, head_dim=256, rotary_dim=64,
//       rope_theta=1e7, scale=1/sqrt(256)=0.0625f, interleaved q_gate [M, 24, 512],
//       Qwen3_5RMSNorm(1+w) -> BF16 round -> NeoX split-half partial RoPE on 0..64,
//       fused output gate: attn_out * sigmoid(gate).
//   - DFlash2 (5 layers): H=5120, I=17408, n_q=32, n_kv=8, group=4, head_dim=128,
//       block_size=8, SWA=2048, is_causal=false, plain RMSNorm, grouped conv_k=2
//       conv_group_size=16, plain QK-norm + full NeoX RoPE (d=128, theta=1e7).
//
// CUDA 12.0+ compatible, zero PyTorch headers, zero local spills, <= 48 KiB static SMEM.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "../common_cuda/sm80_helpers.cuh"

namespace {

// ---------------------------------------------------------------------------
// Architecture constants
// ---------------------------------------------------------------------------
constexpr int Q38_GDN_HK = 16;
constexpr int Q38_GDN_HV = 48;
constexpr int Q38_GDN_GROUP = Q38_GDN_HV / Q38_GDN_HK;  // 3 -> hk = hv / 3
constexpr int Q38_GDN_K = 128;
constexpr int Q38_GDN_V = 128;
constexpr int Q38_GDN_KEY_DIM = Q38_GDN_HK * Q38_GDN_K;        // 2048
constexpr int Q38_GDN_VAL_DIM = Q38_GDN_HV * Q38_GDN_V;        // 6144
constexpr int Q38_GDN_CONV_DIM = 2 * Q38_GDN_KEY_DIM + Q38_GDN_VAL_DIM;  // 10240
constexpr int Q38_GDN_CONV_STATE_ELEMS = Q38_GDN_CONV_DIM * 3; // 30720
constexpr int Q38_GDN_HEAD_STATE = Q38_GDN_V * Q38_GDN_K;      // 16384
constexpr int Q38_GDN_SSM_ELEMS = Q38_GDN_HV * Q38_GDN_HEAD_STATE;       // 786432
constexpr float Q38_GDN_Q_SCALE = 0.08838834764831845f;        // 1.0f / sqrtf(128.0f)
constexpr float Q38_RMS_EPS = 1e-6f;

constexpr int Q38_ATTN_NQ = 24;
constexpr int Q38_ATTN_NKV = 4;
constexpr int Q38_ATTN_GROUP = Q38_ATTN_NQ / Q38_ATTN_NKV;     // 6
constexpr int Q38_ATTN_D = 256;
constexpr int Q38_ATTN_ROPE_DIM = 64;
constexpr int Q38_ATTN_ROPE_HALF = Q38_ATTN_ROPE_DIM / 2;      // 32
constexpr float Q38_ATTN_SCALE = 0.0625f;                      // 1.0f / sqrtf(256.0f)

constexpr int Q38_DF_NQ = 32;
constexpr int Q38_DF_NKV = 8;
constexpr int Q38_DF_GROUP = Q38_DF_NQ / Q38_DF_NKV;           // 4
constexpr int Q38_DF_D = 128;
constexpr int Q38_DF_ROPE_HALF = Q38_DF_D / 2;                 // 64
constexpr float Q38_DF_ATTN_SCALE = 0.08838834764831845f;      // 1.0f / sqrtf(128.0f)
constexpr int Q38_DF_CONV_GROUP = 16;

constexpr double Q38_INV_TWO_PI = 0.15915494309189533577;
constexpr double Q38_TWO_PI = 6.28318530717958647692;

// ---------------------------------------------------------------------------
// Conversion & math helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float4 load_bf16x4_f32(const __nv_bfloat16* ptr) {
  const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  return make_float4(
      bf16_lo_f32(raw.x),
      bf16_hi_f32(raw.x),
      bf16_lo_f32(raw.y),
      bf16_hi_f32(raw.y));
}

__device__ __forceinline__ void store_f32x4_bf16(
    __nv_bfloat16* ptr, float a, float b, float c, float d) {
  uint2 raw;
  raw.x = pack_bf16x2_rn(a, b);
  raw.y = pack_bf16x2_rn(c, d);
  *reinterpret_cast<uint2*>(ptr) = raw;
}

__device__ __forceinline__ uint4 add_vec8_bf16(const uint4& a, const uint4& b) {
  return make_uint4(
      add_pair_bf16(a.x, b.x), add_pair_bf16(a.y, b.y), add_pair_bf16(a.z, b.z), add_pair_bf16(a.w, b.w));
}

__device__ __forceinline__ float softplus_f32(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ void rope_cos_sin_f64(
    int pos, int pair_idx, int rope_dim, float rope_theta, float& c_out, float& s_out) {
  const double inv_freq =
      pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(pair_idx) / static_cast<double>(rope_dim));
  const double angle = static_cast<double>(pos) * inv_freq;
  const double k_turns = rint(angle * Q38_INV_TWO_PI);
  const float reduced = static_cast<float>(angle - k_turns * Q38_TWO_PI);
  __sincosf(reduced, &s_out, &c_out);
}

__device__ __forceinline__ uint32_t gconv_pair_bf16(
    uint32_t xp0,
    uint32_t bp0,
    float d0,
    bool has_prev,
    uint32_t xp1,
    uint32_t bp1,
    float d1) {
  float lo = (bf16_lo_f32(bp0) + d0) * bf16_lo_f32(xp0);
  float hi = (bf16_hi_f32(bp0) + d0) * bf16_hi_f32(xp0);
  if (has_prev) {
    lo = fmaf(bf16_lo_f32(bp1) + d1, bf16_lo_f32(xp1), lo);
    hi = fmaf(bf16_hi_f32(bp1) + d1, bf16_hi_f32(xp1), hi);
  }
  return pack_bf16x2_rn(lo, hi);
}

// ---------------------------------------------------------------------------
// Shared-memory layouts and swizzle helpers (Chunk-64 WY GDN prefill, GQA attention)
// ---------------------------------------------------------------------------
constexpr int Q38_PF_CHUNK = 64;
constexpr float Q38_GDN_MIN_LOG_DECAY = -87.4982300f;  // logf(1e-38f), guards finite g_cum diffs

__device__ __forceinline__ int q38_swz64_f32(int r, int c) {
  return r * 64 + swz_col_f32(r, c);
}

__device__ __forceinline__ int q38_swz128_f32(int r, int c) {
  return r * 128 + swz_col_f32(r, c);
}

constexpr float Q38_ATTN_SCALE_LOG2E = Q38_ATTN_SCALE * 1.44269504088896340736f;

struct alignas(16) Q38GqaDecodeSmem {
  union {
    struct {
      uint4 sh_k[16][32];             //  8,192 B (M=1 fast path, KV_TILE=16)
      uint4 sh_v[16][32];             //  8,192 B (M=1 fast path, KV_TILE=16)
    } m1;                             // 16,384 B
    struct {
      __nv_bfloat16 sh_q[48 * 256];   // 24,576 B (XOR-swizzled Q[<=48, 256])
      __nv_bfloat16 sh_kv[32 * 256];  // 16,384 B (XOR-swizzled K[32,256] then V[32,256])
      float sh_s[3][16 * 16];         //  3,072 B (right-half cols 16..31 from nk=1 warps)
      __nv_bfloat16 sh_p[48 * 32];    //  3,072 B (XOR-swizzled BF16 softmax weights P)
      float sh_alpha[48];             //    192 B (exp(m_old - m_new))
      float sh_m[48];                 //    192 B (final m_i per packed query row)
      float sh_l[48];                 //    192 B (final l_i per packed query row)
      int sh_qpos[48];                //    192 B (causal bound per packed query row)
    } tc;                             // 47,872 B <= 48 KiB
  };
};

static_assert(sizeof(Q38GqaDecodeSmem) <= 48 * 1024, "Q38GqaDecodeSmem must fit in 48 KiB");

struct alignas(16) Q38GqaPrefillSmem {
  __nv_bfloat16 sh_kv[32 * 256];      // 16,384 B (Q initial load, then K, then V, then gate/out)
  float sh_s[2][3][16 * 32];          // 12,288 B (D-split partials from wd=1,2,3)
  __nv_bfloat16 sh_p[32 * 32];        //  2,048 B (XOR-swizzled BF16 softmax weights P)
  float sh_alpha[32];                 //    128 B (exp2(m_old - m_new) per Q row)
  float sh_inv_l[32];                 //    128 B (final 1 / l_i per Q row)
};  // 30,976 B <= 48 KiB

static_assert(sizeof(Q38GqaPrefillSmem) <= 48 * 1024, "Q38GqaPrefillSmem must fit in 48 KiB");

__device__ __forceinline__ float warp_sum_sq(float4 v) {
  return warp_reduce_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
}

__device__ __forceinline__ void subwarp8_reduce_sum_2(float& v0, float& v1) {
#pragma unroll
  for (int offset = 4; offset >= 1; offset >>= 1) {
    v0 += __shfl_xor_sync(0xffffffffu, v0, offset, 8);
    v1 += __shfl_xor_sync(0xffffffffu, v1, offset, 8);
  }
}

struct alignas(16) Q38RecSmem {
  static constexpr int B_TILE = 8;
  float sh_q[B_TILE][Q38_GDN_K];
  float sh_k[B_TILE][Q38_GDN_K];
  float sh_v[B_TILE][Q38_GDN_V];
  float sh_o[B_TILE][Q38_GDN_V];
  float sh_onorm[Q38_GDN_V];
  float sh_z[Q38_GDN_V];  // preloaded for M=1 fast path
  float sh_decay[B_TILE];
  float sh_beta[B_TILE];
};  // 17,472 B

static_assert(sizeof(Q38RecSmem) <= 48 * 1024, "Q38RecSmem must fit in 48 KiB");

struct alignas(16) Q38PrefillSmem {
  union {
    struct {
      // Slot A (16 KiB): K_bf16[64, 128] OR half-chunk FP32 K-reduction red_f32[32, 128]
      union {
        __nv_bfloat16 K_bf16[Q38_PF_CHUNK * Q38_GDN_K];
        float red_f32[32 * Q38_GDN_V];
      } slot_a;
      // Slot B (16 KiB): exact FP32 T_f32[64, 64] OR W/V/Vnew[64, 128] BF16 OR red_f32[32, 128]
      union {
        float T_f32[Q38_PF_CHUNK * Q38_PF_CHUNK];
        __nv_bfloat16 W_bf16[Q38_PF_CHUNK * Q38_GDN_K];
        __nv_bfloat16 V_bf16[Q38_PF_CHUNK * Q38_GDN_V];
        __nv_bfloat16 Vnew_bf16[Q38_PF_CHUNK * Q38_GDN_V];
        float red_f32[32 * Q38_GDN_V];
      } slot_b;
    } ab;
    // Aliases slot_a + slot_b (32 KiB) during Phase 4 RMSNormGated epilogue.
    float O_f32[Q38_PF_CHUNK * Q38_GDN_V];
  } main;  // 32,768 B

  // Slot C (8 KiB): T_bf16[64, 64] OR Q_half[64, 64] OR P_bf16[64, 64]
  union {
    __nv_bfloat16 T_bf16[Q38_PF_CHUNK * Q38_PF_CHUNK];
    __nv_bfloat16 Q_half[Q38_PF_CHUNK * 64];
    __nv_bfloat16 P_bf16[Q38_PF_CHUNK * Q38_PF_CHUNK];
  } slot_c;  // 8,192 B

  float sh_onorm[Q38_GDN_V];      // 512 B
  float g_cum[Q38_PF_CHUNK];      // 256 B
  float beta[Q38_PF_CHUNK];       // 256 B
  float beta_exp_g[Q38_PF_CHUNK]; // 256 B
  float exp_g[Q38_PF_CHUNK];      // 256 B
  float exp_tail[Q38_PF_CHUNK];   // 256 B
  float q_sc[Q38_PF_CHUNK];       // 256 B (frees 8 live q_reg regs in Phase 3!)
  float half_sum;                 //   4 B (+12 pad)
};  // 43,024 B <= 48 KiB

static_assert(sizeof(Q38PrefillSmem) <= 48 * 1024, "Q38PrefillSmem must fit in 48 KiB");

// Qwen3_5RMSNormGated on the 4 values a lane holds of a 128-wide row: (o * inv_rms) * w * silu(z).
__device__ __forceinline__ void q38_store_gated_norm(
    __nv_bfloat16* y, float4 o4, float4 z4, float4 w4) {
  const float o_sq = warp_sum_sq(o4);
  const float inv_rms =
      rsqrtf(o_sq * (1.0f / static_cast<float>(Q38_GDN_V)) + Q38_RMS_EPS);
  store_f32x4_bf16(
      y,
      (o4.x * inv_rms) * w4.x * silu_f32(z4.x),
      (o4.y * inv_rms) * w4.y * silu_f32(z4.y),
      (o4.z * inv_rms) * w4.z * silu_f32(z4.z),
      (o4.w * inv_rms) * w4.w * silu_f32(z4.w));
}

// Both state rows: S *= dec, then kv = S . k over the subwarp's 32 columns.
__device__ __forceinline__ void q38_decay_and_dot(
    float4 (&s_reg)[2][4], const float4 (&vec)[4], const float& dec, float& kv0, float& kv1) {
  kv0 = 0.0f;
  kv1 = 0.0f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    s_reg[0][c].x *= dec; s_reg[0][c].y *= dec;
    s_reg[0][c].z *= dec; s_reg[0][c].w *= dec;
    kv0 = fmaf(s_reg[0][c].x, vec[c].x,
          fmaf(s_reg[0][c].y, vec[c].y,
          fmaf(s_reg[0][c].z, vec[c].z,
          fmaf(s_reg[0][c].w, vec[c].w, kv0))));

    s_reg[1][c].x *= dec; s_reg[1][c].y *= dec;
    s_reg[1][c].z *= dec; s_reg[1][c].w *= dec;
    kv1 = fmaf(s_reg[1][c].x, vec[c].x,
          fmaf(s_reg[1][c].y, vec[c].y,
          fmaf(s_reg[1][c].z, vec[c].z,
          fmaf(s_reg[1][c].w, vec[c].w, kv1))));
  }
  subwarp8_reduce_sum_2(kv0, kv1);
}

// o = S . q for both state rows.
__device__ __forceinline__ void q38_dot_rows(
    const float4 (&s_reg)[2][4], const float4 (&vec)[4], float& o0, float& o1) {
  o0 = 0.0f;
  o1 = 0.0f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    o0 = fmaf(s_reg[0][c].x, vec[c].x,
         fmaf(s_reg[0][c].y, vec[c].y,
         fmaf(s_reg[0][c].z, vec[c].z,
         fmaf(s_reg[0][c].w, vec[c].w, o0))));
    o1 = fmaf(s_reg[1][c].x, vec[c].x,
         fmaf(s_reg[1][c].y, vec[c].y,
         fmaf(s_reg[1][c].z, vec[c].z,
         fmaf(s_reg[1][c].w, vec[c].w, o1))));
  }
  subwarp8_reduce_sum_2(o0, o1);
}

// L2-normalises a 128-wide BF16 row (4 values per lane) and stores it times scale.
__device__ __forceinline__ void q38_store_l2norm(float* dst, const __nv_bfloat16* src, float scale) {
  const float4 v = load_bf16x4_f32(src);
  const float sc = rsqrtf(warp_sum_sq(v) + Q38_RMS_EPS) * scale;
  *reinterpret_cast<float4*>(dst) = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
}

// The 16 columns k_base + c * 32 .. + 3 that a lane owns of a 128-wide row.
__device__ __forceinline__ void q38_load_cols(float4 (&vec)[4], const float* row, int k_base) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    vec[c] = *reinterpret_cast<const float4*>(row + c * 32 + k_base);
  }
}

// FP32 accumulator rows r0 and r0 + 8 -> swizzled [.., 128] SMEM, columns v_base .. v_base + 15.
__device__ __forceinline__ void q38_store_acc_rows(
    float* dst, const float (&acc)[2][4], int r0, int v_base, int tid_in_g) {
#pragma unroll
  for (int nv = 0; nv < 2; ++nv) {
    const int c0 = v_base + nv * 8 + tid_in_g * 2;
    *reinterpret_cast<float2*>(&dst[q38_swz128_f32(r0, c0)]) = make_float2(acc[nv][0], acc[nv][1]);
    *reinterpret_cast<float2*>(&dst[q38_swz128_f32(r0 + 8, c0)]) = make_float2(acc[nv][2], acc[nv][3]);
  }
}

// Sums an accumulator over the two K-warps wk = 0, 1 through red_f32, with compile-time constant indices: afterwards
// wk = 1 holds the sums of tiles 2 and 3 in acc, and wk = 0 still has to add red_f32 to its tiles 0 and 1.
__device__ __forceinline__ void q38_k_exchange(
    float (&acc)[4][2][4], float* red, int wk, int group, int v_base, int tid_in_g) {
  if (wk == 0) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) q38_store_acc_rows(red, acc[2 + mi], mi * 16 + group, v_base, tid_in_g);
  }
  __syncthreads();
  if (wk == 1) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = mi * 16 + group;
#pragma unroll
      for (int nv = 0; nv < 2; ++nv) {
        const int c0 = v_base + nv * 8 + tid_in_g * 2;
        const float2 p0 = *reinterpret_cast<const float2*>(&red[q38_swz128_f32(r0, c0)]);
        const float2 p1 = *reinterpret_cast<const float2*>(&red[q38_swz128_f32(r0 + 8, c0)]);
        acc[2 + mi][nv][0] += p0.x; acc[2 + mi][nv][1] += p0.y;
        acc[2 + mi][nv][2] += p1.x; acc[2 + mi][nv][3] += p1.y;
      }
    }
  }
  __syncthreads();
  if (wk == 1) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) q38_store_acc_rows(red, acc[mi], mi * 16 + group, v_base, tid_in_g);
  }
  __syncthreads();
}

// acc += A @ S^T for the 64 rows of A (W columns wide in SMEM, from octet a_c8_0 on), S straight from the registers.
template <int W>
__device__ __forceinline__ void q38_mma_a_st(
    float (&acc)[4][2][4], const __nv_bfloat16* sh_a, const float (&s_reg)[8][4], int a_c8_0, int ld_mat, int ld_row) {
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t b0_top = pack_bf16x2_rn(s_reg[2 * p][0], s_reg[2 * p][1]);
    const uint32_t b1_top = pack_bf16x2_rn(s_reg[2 * p + 1][0], s_reg[2 * p + 1][1]);
    const uint32_t b0_bot = pack_bf16x2_rn(s_reg[2 * p][2], s_reg[2 * p][3]);
    const uint32_t b1_bot = pack_bf16x2_rn(s_reg[2 * p + 1][2], s_reg[2 * p + 1][3]);
    const int a_c8 = a_c8_0 + p * 2 + (ld_mat >> 1);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const int a_row = mt * 16 + (ld_mat & 1) * 8 + ld_row;
      uint32_t a_f[4];
      ldmatrix_x4(
          a_f[0], a_f[1], a_f[2], a_f[3],
          smem_u32(&sh_a[a_row * W + swz_bf16_c8<W>(a_row, a_c8) * 8]));
      mma_m16n8k16_bf16(acc[mt][0], a_f, b0_top, b1_top);
      mma_m16n8k16_bf16(acc[mt][1], a_f, b0_bot, b1_bot);
    }
  }
}

// acc += A @ B^T of one 16x16 tile (mt, np) over KT * 16 columns: A is W wide in SMEM, B is K_bf16 from octet b_c8_0 on.
template <int W, int KT>
__device__ __forceinline__ void q38_mma_a_kt(
    float (&acc)[2][4], const __nv_bfloat16* sh_a, const __nv_bfloat16* sh_k, int mt, int np, int b_c8_0, int ld_mat, int ld_row) {
  const int a_row = mt * 16 + (ld_mat & 1) * 8 + ld_row;
  const int b_row = np * 16 + (ld_mat >> 1) * 8 + ld_row;
#pragma unroll 1
  for (int kt = 0; kt < KT; ++kt) {
    const int a_c8 = kt * 2 + (ld_mat >> 1);
    uint32_t a_f[4];
    ldmatrix_x4(
        a_f[0], a_f[1], a_f[2], a_f[3],
        smem_u32(&sh_a[a_row * W + swz_bf16_c8<W>(a_row, a_c8) * 8]));

    const int b_c8 = b_c8_0 + kt * 2 + (ld_mat & 1);
    uint32_t b0_0, b1_0, b0_1, b1_1;
    ldmatrix_x4(
        b0_0, b1_0, b0_1, b1_1,
        smem_u32(&sh_k[b_row * Q38_GDN_K + swz_bf16_c8<128>(b_row, b_c8) * 8]));

    mma_m16n8k16_bf16(acc[0], a_f, b0_0, b1_0);
    mma_m16n8k16_bf16(acc[1], a_f, b0_1, b1_1);
  }
}

// acc[mi] += L @ V for tiles mt = wk * 2 + mi: L is a lower-triangular [64, 64] BF16 tile, V [64, 128] from column v_base on.
__device__ __forceinline__ void q38_mma_tril_v(
    float (&acc)[4][2][4], const __nv_bfloat16* sh_l, const __nv_bfloat16* sh_v, int wk, int v_base, int ld_mat, int ld_row) {
  const int b_c8 = (v_base >> 3) + (ld_mat >> 1);
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int mt = wk * 2 + mi;
    const int a_row = mt * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll 1
    for (int kt = 0; kt <= mt; ++kt) {
      const int a_c8 = kt * 2 + (ld_mat >> 1);
      uint32_t a_f[4];
      ldmatrix_x4(
          a_f[0], a_f[1], a_f[2], a_f[3],
          smem_u32(&sh_l[a_row * Q38_PF_CHUNK + swz_bf16_c8<64>(a_row, a_c8) * 8]));

      const int b_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
      uint32_t b0_0, b1_0, b0_1, b1_1;
      ldmatrix_x4_trans(
          b0_0, b1_0, b0_1, b1_1,
          smem_u32(&sh_v[b_row * Q38_GDN_V + swz_bf16_c8<128>(b_row, b_c8) * 8]));

      mma_m16n8k16_bf16(acc[mi][0], a_f, b0_0, b1_0);
      mma_m16n8k16_bf16(acc[mi][1], a_f, b0_1, b1_1);
    }
  }
}

// ---------------------------------------------------------------------------
// Optimized GDN decode/verify recurrence + Qwen3_5RMSNormGated (L=8, R_V=2)
//   Grid: (48, 1, 1), Block: (512, 1, 1) [16 warps, 1 CTA per hv head]
//   64 subwarps of L=8 lanes; each subwarp owns R_V=2 V-rows, each lane owns
//   4 x float4 (16 K-cols -> 128B full cache-line coalescing per warp load).
//   12 interleaved shuffles/token (down from 80 -> 6.7x fewer shuffles),
//   dedicated M=1 !DO_SNAP fast path with overlapped state load/store and
//   zero global loads after barrier 2.
// ---------------------------------------------------------------------------
template <bool DO_SNAP>
__device__ __forceinline__ void q38_gdn_recurrence_norm_impl(
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ o_norm_w,
    float* __restrict__ ssm_state,
    float* __restrict__ snap_ssm,
    __nv_bfloat16* __restrict__ y_out,
    int num_tokens,
    Q38RecSmem& smem) {
  const int hv = static_cast<int>(blockIdx.x);
  if (hv >= Q38_GDN_HV || num_tokens <= 0) {
    return;
  }
  const int hk = hv / Q38_GDN_GROUP;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;          // 0..15
  const int lane = tid & 31;             // 0..31
  const int k_col_w = lane * 4;          // 0, 4, ..., 124 (for warp-wide prep/norm)
  const int subwarp_id = tid >> 3;       // 0..63
  const int lane_in_row = tid & 7;       // 0..7 (L=8 lanes per V-row)
  const int v_base = subwarp_id * 2;     // 0, 2, ..., 126 (R_V=2 rows per subwarp)
  const int k_base = lane_in_row * 4;    // 0, 4, ..., 28

  const float neg_exp_a_log = -expf(bf16_to_f32(a_log[hv]));
  const float dt_bias_val = bf16_to_f32(dt_bias[hv]);
  float* s_head = ssm_state + static_cast<size_t>(hv) * Q38_GDN_HEAD_STATE;

  // Dedicated M=1 !DO_SNAP fast path:
  //   - Warps 0..3 prepare Q, K, V+g+beta, onorm+z in parallel (prioritizing tiny loads)
  //   - Warps 4..15 immediately stream s_reg[2][4] from ssm_state before Barrier 1
  //   - Warps 0..3 issue s_reg[2][4] loads right after SMEM prep (in flight during Barrier 1)
  //   - All 16 warps run L=8 R_V=2 recurrence (12 shuffles), immediately write s_reg back to
  //     ssm_state (overlapped with o_acc & RMSNorm), then Warp 0 runs zero-LDG RMSNormGated.
  if constexpr (!DO_SNAP) {
    if (num_tokens == 1) {
      float4 s_reg[2][4];
      if (warp_id == 0) {
        q38_store_l2norm(&smem.sh_q[0][k_col_w], conv_out + hk * Q38_GDN_K + k_col_w, Q38_GDN_Q_SCALE);
      } else if (warp_id == 1) {
        q38_store_l2norm(&smem.sh_k[0][k_col_w], conv_out + Q38_GDN_KEY_DIM + hk * Q38_GDN_K + k_col_w, 1.0f);
      } else if (warp_id == 2) {
        *reinterpret_cast<float4*>(&smem.sh_v[0][k_col_w]) = load_bf16x4_f32(
            conv_out + (2 * Q38_GDN_KEY_DIM) + hv * Q38_GDN_V + k_col_w);
        if (lane == 0) {
          const float x_gate = bf16_to_f32(a_in[hv]) + dt_bias_val;
          smem.sh_decay[0] = expf(neg_exp_a_log * softplus_f32(x_gate));
          smem.sh_beta[0] = sigmoid_f32(bf16_to_f32(b_in[hv]));
        }
      } else if (warp_id == 3) {
        *reinterpret_cast<float4*>(&smem.sh_onorm[k_col_w]) =
            load_bf16x4_f32(o_norm_w + k_col_w);
        *reinterpret_cast<float4*>(&smem.sh_z[k_col_w]) =
            load_bf16x4_f32(z_in + static_cast<size_t>(hv) * Q38_GDN_V + k_col_w);
      }

#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float* s_row = s_head + static_cast<size_t>(v_base + r) * Q38_GDN_K + k_base;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          s_reg[r][c] = *reinterpret_cast<const float4*>(s_row + c * 32);
        }
      }
      __syncthreads();

      const float dec = smem.sh_decay[0];
      const float bet = smem.sh_beta[0];
      const float2 v2 = *reinterpret_cast<const float2*>(&smem.sh_v[0][v_base]);
      float4 vec[4];
      q38_load_cols(vec, smem.sh_k[0], k_base);

      float kv0, kv1;
      q38_decay_and_dot(s_reg, vec, dec, kv0, kv1);

      const float dv0 = (v2.x - kv0) * bet;
      const float dv1 = (v2.y - kv1) * bet;
      float* s_row0 = s_head + static_cast<size_t>(v_base) * Q38_GDN_K + k_base;
      float* s_row1 = s_head + static_cast<size_t>(v_base + 1) * Q38_GDN_K + k_base;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s_reg[0][c].x = fmaf(dv0, vec[c].x, s_reg[0][c].x);
        s_reg[0][c].y = fmaf(dv0, vec[c].y, s_reg[0][c].y);
        s_reg[0][c].z = fmaf(dv0, vec[c].z, s_reg[0][c].z);
        s_reg[0][c].w = fmaf(dv0, vec[c].w, s_reg[0][c].w);
        *reinterpret_cast<float4*>(s_row0 + c * 32) = s_reg[0][c];

        s_reg[1][c].x = fmaf(dv1, vec[c].x, s_reg[1][c].x);
        s_reg[1][c].y = fmaf(dv1, vec[c].y, s_reg[1][c].y);
        s_reg[1][c].z = fmaf(dv1, vec[c].z, s_reg[1][c].z);
        s_reg[1][c].w = fmaf(dv1, vec[c].w, s_reg[1][c].w);
        *reinterpret_cast<float4*>(s_row1 + c * 32) = s_reg[1][c];
      }

      q38_load_cols(vec, smem.sh_q[0], k_base);

      float o0, o1;
      q38_dot_rows(s_reg, vec, o0, o1);
      if (lane_in_row == 0) {
        *reinterpret_cast<float2*>(&smem.sh_o[0][v_base]) = make_float2(o0, o1);
      }
      __syncthreads();

      if (warp_id == 0) {
        const size_t y_off = static_cast<size_t>(hv) * Q38_GDN_V + k_col_w;
        const float4 o4 = *reinterpret_cast<const float4*>(&smem.sh_o[0][k_col_w]);
        const float4 z4 = *reinterpret_cast<const float4*>(&smem.sh_z[k_col_w]);
        const float4 w4 = *reinterpret_cast<const float4*>(&smem.sh_onorm[k_col_w]);
        q38_store_gated_norm(y_out + y_off, o4, z4, w4);
      }
      return;
    }
  }

  // Multi-token path (M=1..8+ with optional per-step SSM snapshots).
  if (tid < Q38_GDN_V) {
    smem.sh_onorm[tid] = bf16_to_f32(o_norm_w[tid]);
  }

  float4 s_reg[2][4];
  bool state_loaded = false;

  for (int t0 = 0; t0 < num_tokens; t0 += Q38RecSmem::B_TILE) {
    const int tile_n =
        (num_tokens - t0 < Q38RecSmem::B_TILE) ? (num_tokens - t0) : Q38RecSmem::B_TILE;
    const bool is_last_tile = (t0 + Q38RecSmem::B_TILE >= num_tokens);

    // 1. Parallel prepare for all tile_n tokens in this batch (overlapped with initial s_reg load).
    if (warp_id < tile_n) {
      const int b = warp_id;
      const size_t t = static_cast<size_t>(t0 + b);
      const __nv_bfloat16* conv_row = conv_out + t * Q38_GDN_CONV_DIM;

      q38_store_l2norm(&smem.sh_q[b][k_col_w], conv_row + hk * Q38_GDN_K + k_col_w, Q38_GDN_Q_SCALE);

      *reinterpret_cast<float4*>(&smem.sh_v[b][k_col_w]) =
          load_bf16x4_f32(conv_row + (2 * Q38_GDN_KEY_DIM) + hv * Q38_GDN_V + k_col_w);

      if (lane == 0) {
        const size_t gate_idx = t * Q38_GDN_HV + hv;
        const float x_gate = bf16_to_f32(a_in[gate_idx]) + dt_bias_val;
        smem.sh_decay[b] = expf(neg_exp_a_log * softplus_f32(x_gate));
        smem.sh_beta[b] = sigmoid_f32(bf16_to_f32(b_in[gate_idx]));
      }
    } else if (warp_id >= 8 && (warp_id - 8) < tile_n) {
      const int b = warp_id - 8;
      const size_t t = static_cast<size_t>(t0 + b);
      const __nv_bfloat16* conv_row = conv_out + t * Q38_GDN_CONV_DIM;

      q38_store_l2norm(&smem.sh_k[b][k_col_w], conv_row + Q38_GDN_KEY_DIM + hk * Q38_GDN_K + k_col_w, 1.0f);
    }

    if (!state_loaded) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float* s_row = s_head + static_cast<size_t>(v_base + r) * Q38_GDN_K + k_base;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          s_reg[r][c] = *reinterpret_cast<const float4*>(s_row + c * 32);
        }
      }
      state_loaded = true;
    }
    __syncthreads();

    // 2. Register-resident L=8, R_V=2 recurrence across tile_n tokens (0 barriers inside).
    for (int b = 0; b < tile_n; ++b) {
      const float dec = smem.sh_decay[b];
      const float bet = smem.sh_beta[b];
      const float2 v2 = *reinterpret_cast<const float2*>(&smem.sh_v[b][v_base]);
      float4 vec[4];
      q38_load_cols(vec, smem.sh_k[b], k_base);

      float kv0, kv1;
      q38_decay_and_dot(s_reg, vec, dec, kv0, kv1);

      const float dv0 = (v2.x - kv0) * bet;
      const float dv1 = (v2.y - kv1) * bet;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s_reg[0][c].x = fmaf(dv0, vec[c].x, s_reg[0][c].x);
        s_reg[0][c].y = fmaf(dv0, vec[c].y, s_reg[0][c].y);
        s_reg[0][c].z = fmaf(dv0, vec[c].z, s_reg[0][c].z);
        s_reg[0][c].w = fmaf(dv0, vec[c].w, s_reg[0][c].w);

        s_reg[1][c].x = fmaf(dv1, vec[c].x, s_reg[1][c].x);
        s_reg[1][c].y = fmaf(dv1, vec[c].y, s_reg[1][c].y);
        s_reg[1][c].z = fmaf(dv1, vec[c].z, s_reg[1][c].z);
        s_reg[1][c].w = fmaf(dv1, vec[c].w, s_reg[1][c].w);
      }

      if constexpr (DO_SNAP) {
        float* snap_head = snap_ssm +
                           (static_cast<size_t>(t0 + b) * Q38_GDN_HV + hv) * Q38_GDN_HEAD_STATE;
        float* sn_row0 = snap_head + static_cast<size_t>(v_base) * Q38_GDN_K + k_base;
        float* sn_row1 = snap_head + static_cast<size_t>(v_base + 1) * Q38_GDN_K + k_base;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          *reinterpret_cast<float4*>(sn_row0 + c * 32) = s_reg[0][c];
          *reinterpret_cast<float4*>(sn_row1 + c * 32) = s_reg[1][c];
        }
      }

      if (is_last_tile && b == tile_n - 1) {
        float* s_row0 = s_head + static_cast<size_t>(v_base) * Q38_GDN_K + k_base;
        float* s_row1 = s_head + static_cast<size_t>(v_base + 1) * Q38_GDN_K + k_base;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          *reinterpret_cast<float4*>(s_row0 + c * 32) = s_reg[0][c];
          *reinterpret_cast<float4*>(s_row1 + c * 32) = s_reg[1][c];
        }
      }

      q38_load_cols(vec, smem.sh_q[b], k_base);

      float o0, o1;
      q38_dot_rows(s_reg, vec, o0, o1);
      if (lane_in_row == 0) {
        *reinterpret_cast<float2*>(&smem.sh_o[b][v_base]) = make_float2(o0, o1);
      }
    }
    __syncthreads();

    // 3. Parallel Qwen3_5RMSNormGated: (o * inv_rms) * o_norm_w * silu(z).
    if (warp_id < tile_n) {
      const int b = warp_id;
      const size_t t = static_cast<size_t>(t0 + b);
      const size_t y_off = (t * Q38_GDN_HV + hv) * Q38_GDN_V + k_col_w;

      const float4 o4 = *reinterpret_cast<const float4*>(&smem.sh_o[b][k_col_w]);
      const float4 z4 = load_bf16x4_f32(z_in + y_off);
      const float4 w4 = *reinterpret_cast<const float4*>(&smem.sh_onorm[k_col_w]);

      q38_store_gated_norm(y_out + y_off, o4, z4, w4);
    }

    if (!is_last_tile) {
      __syncthreads();
    }
  }
}

}  // namespace

// ============================================================================
// 1. q38_rmsnorm
//    Grid: (M, 1, 1), Block: (256, 1, 1) [supports blockDim 32..512]
//    plus_one != 0 -> Qwen3_5RMSNorm: (x * inv_rms) * (1.0f + w)
//    plus_one == 0 -> Plain RMSNorm:  (x * inv_rms) * w
// ============================================================================
extern "C" __global__ __launch_bounds__(512)
void q38_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M,
    int H,
    float eps,
    int plus_one) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || H <= 0) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int n_warps = bdim >> 5;
  const float w_offset = (plus_one != 0) ? 1.0f : 0.0f;

  const __nv_bfloat16* x_row = x + static_cast<size_t>(m) * H;
  __nv_bfloat16* y_row = y + static_cast<size_t>(m) * H;

  __shared__ float s_warp[16];

  const bool use_vec8 =
      ((H & 7) == 0) && is_aligned_16(x_row) && is_aligned_16(w) && is_aligned_16(y_row);

  if (use_vec8) {
    const int n_vec = H >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x_row);
    const uint4* wv = reinterpret_cast<const uint4*>(w);
    uint4* yv = reinterpret_cast<uint4*>(y_row);

    const float ss = row_sum_sq_vec8(xv, n_vec, tid, bdim);
    const float inv_rms = block_inv_rms(ss, s_warp, warp_id, lane, n_warps, H, eps);

    for (int i = tid; i < n_vec; i += bdim) {
      const uint4 x8 = xv[i];
      const uint4 w8 = wv[i];
      yv[i] = norm_vec8_bf16(x8, w8, inv_rms, w_offset);
    }
  } else {
    const float ss = row_sum_sq(x_row, H, tid, bdim);
    const float inv_rms = block_inv_rms(ss, s_warp, warp_id, lane, n_warps, H, eps);

    for (int h = tid; h < H; h += bdim) {
      const float v = bf16_to_f32(x_row[h]);
      const float wt = w_offset + bf16_to_f32(w[h]);
      y_row[h] = f32_to_bf16((v * inv_rms) * wt);
    }
  }
}

// ============================================================================
// 2. q38_add_rmsnorm
//    Grid: (M, 1, 1), Block: (256, 1, 1) [supports blockDim 32..512]
//    In-place residual = bf16(residual + delta), then RMSNorm(residual) -> y.
// ============================================================================
extern "C" __global__ __launch_bounds__(512)
void q38_add_rmsnorm(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M,
    int H,
    float eps,
    int plus_one) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || H <= 0) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int n_warps = bdim >> 5;
  const float w_offset = (plus_one != 0) ? 1.0f : 0.0f;

  __nv_bfloat16* r_row = residual + static_cast<size_t>(m) * H;
  const __nv_bfloat16* d_row = delta + static_cast<size_t>(m) * H;
  __nv_bfloat16* y_row = y + static_cast<size_t>(m) * H;

  __shared__ float s_warp[16];

  const bool use_vec8 =
      ((H & 7) == 0) && is_aligned_16(r_row) && is_aligned_16(d_row) &&
      is_aligned_16(w) && is_aligned_16(y_row);

  if (use_vec8) {
    const int n_vec = H >> 3;
    uint4* rv = reinterpret_cast<uint4*>(r_row);
    const uint4* dv = reinterpret_cast<const uint4*>(d_row);
    const uint4* wv = reinterpret_cast<const uint4*>(w);
    uint4* yv = reinterpret_cast<uint4*>(y_row);

    float ss = 0.0f;
    for (int i = tid; i < n_vec; i += bdim) {
      const uint4 r8 = rv[i];
      const uint4 d8 = dv[i];
      const uint4 sum8 = add_vec8_bf16(r8, d8);
      rv[i] = sum8;
      ss += vec8_sum_sq(sum8);
    }
    const float inv_rms = block_inv_rms(ss, s_warp, warp_id, lane, n_warps, H, eps);

    for (int i = tid; i < n_vec; i += bdim) {
      const uint4 r8 = rv[i];
      const uint4 w8 = wv[i];
      yv[i] = norm_vec8_bf16(r8, w8, inv_rms, w_offset);
    }
  } else {
    float ss = 0.0f;
    for (int h = tid; h < H; h += bdim) {
      const __nv_bfloat16 r_new = f32_to_bf16(bf16_to_f32(r_row[h]) + bf16_to_f32(d_row[h]));
      r_row[h] = r_new;
      const float v = bf16_to_f32(r_new);
      ss = fmaf(v, v, ss);
    }
    const float inv_rms = block_inv_rms(ss, s_warp, warp_id, lane, n_warps, H, eps);

    for (int h = tid; h < H; h += bdim) {
      const float v = bf16_to_f32(r_row[h]);
      const float wt = w_offset + bf16_to_f32(w[h]);
      y_row[h] = f32_to_bf16((v * inv_rms) * wt);
    }
  }
}

// ============================================================================
// 3. q38_embed_lookup
//    Grid: (M, 1, 1), Block: (256, 1, 1) [supports blockDim 32..512]
// ============================================================================
extern "C" __global__ __launch_bounds__(512)
void q38_embed_lookup(
    const __nv_bfloat16* __restrict__ embed,
    const int* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    int M,
    int H) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || H <= 0) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const int tok = token_ids[m];
  __nv_bfloat16* dst = out + static_cast<size_t>(m) * H;

  if (tok < 0) {
    if (((H & 7) == 0) && is_aligned_16(dst)) {
      uint4* dst4 = reinterpret_cast<uint4*>(dst);
      const int n_vec = H >> 3;
      const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
      for (int i = tid; i < n_vec; i += bdim) {
        dst4[i] = zero;
      }
    } else {
      const __nv_bfloat16 z = f32_to_bf16(0.0f);
      for (int h = tid; h < H; h += bdim) {
        dst[h] = z;
      }
    }
    return;
  }

  copy_row_bf16(dst, embed + static_cast<size_t>(tok) * H, H, tid, bdim);
}

// ============================================================================
// 4a. q38_gdn_conv_step_multi
//     Grid: (80, 1, 1), Block: (128, 1, 1)  [or (40, 1, 1) x (256, 1, 1)]
//     Causal 4-tap conv1d + SiLU on 10240 channels across M decode/verify steps.
//     If save_snaps != 0 && snap_conv != nullptr, saves post-step state [10240, 3]
//     at snap_conv[t] for rollback to exact accepted step.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void q38_gdn_conv_step_multi(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ snap_conv,
    __nv_bfloat16* __restrict__ conv_out,
    int M,
    int save_snaps) {
  const int ch = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                 static_cast<int>(threadIdx.x);
  if (ch >= Q38_GDN_CONV_DIM || M <= 0) {
    return;
  }

  const float4 w = load_bf16x4_f32(conv_w + static_cast<size_t>(ch) * 4);
  __nv_bfloat16* st = conv_state + static_cast<size_t>(ch) * 3;
  __nv_bfloat16 s0 = st[0];
  __nv_bfloat16 s1 = st[1];
  __nv_bfloat16 s2 = st[2];

  const bool do_snap = (save_snaps != 0 && snap_conv != nullptr);

  for (int t = 0; t < M; ++t) {
    const size_t io_idx = static_cast<size_t>(t) * Q38_GDN_CONV_DIM + ch;
    const __nv_bfloat16 x = qkv_in[io_idx];

    const float sum = fmaf(
        bf16_to_f32(s0), w.x,
        fmaf(bf16_to_f32(s1), w.y,
        fmaf(bf16_to_f32(s2), w.z, bf16_to_f32(x) * w.w)));

    s0 = s1;
    s1 = s2;
    s2 = x;

    conv_out[io_idx] = f32_to_bf16(silu_f32(sum));

    if (do_snap) {
      __nv_bfloat16* sn = snap_conv +
                          static_cast<size_t>(t) * Q38_GDN_CONV_STATE_ELEMS +
                          static_cast<size_t>(ch) * 3;
      sn[0] = s0;
      sn[1] = s1;
      sn[2] = s2;
    }
  }

  st[0] = s0;
  st[1] = s1;
  st[2] = s2;
}

// ============================================================================
// 4b. q38_gdn_recurrence_norm_multi
//     Grid: (48, 1, 1), Block: (512, 1, 1)
//     Register-resident GDN recurrence + Qwen3_5RMSNormGated across M=1..8+ steps,
//     with optional inline per-step SSM snapshots into snap_ssm[t, 48, 128, 128].
// ============================================================================
extern "C" __global__ __launch_bounds__(512, 1)
void q38_gdn_recurrence_norm_multi(
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ o_norm_w,
    float* __restrict__ ssm_state,
    float* __restrict__ snap_ssm,
    __nv_bfloat16* __restrict__ y_out,
    int M,
    int save_snaps) {
  __shared__ Q38RecSmem smem;
  if (save_snaps != 0 && snap_ssm != nullptr) {
    q38_gdn_recurrence_norm_impl<true>(
        conv_out, z_in, a_in, b_in, a_log, dt_bias, o_norm_w,
        ssm_state, snap_ssm, y_out, M, smem);
  } else {
    q38_gdn_recurrence_norm_impl<false>(
        conv_out, z_in, a_in, b_in, a_log, dt_bias, o_norm_w,
        ssm_state, nullptr, y_out, M, smem);
  }
}

// ============================================================================
// 5. q38_gdn_restore_snapshots_all
//    Grid: (num_layers, sub_tiles, 1) [e.g. (48, 4, 1) or (48, 8, 1)], Block: (256, 1, 1)
//    Single-launch rollback of all 48 GDN layers' conv_state & ssm_state from snap_idx.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void q38_gdn_restore_snapshots_all(
    const __nv_bfloat16* const* __restrict__ snap_conv_ptrs,
    __nv_bfloat16* const* __restrict__ conv_ptrs,
    const float* const* __restrict__ snap_ssm_ptrs,
    float* const* __restrict__ ssm_ptrs,
    int num_layers,
    int snap_idx) {
  const int layer = static_cast<int>(blockIdx.x);
  if (layer >= num_layers || snap_idx < 0) {
    return;
  }
  const int sub = static_cast<int>(blockIdx.y);
  const int nsub = static_cast<int>(gridDim.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);

  // Copy conv_state [10240, 3] BF16 (61440 bytes = 3840 uint4) on sub == 0.
  if (sub == 0 && snap_conv_ptrs != nullptr && conv_ptrs != nullptr) {
    const __nv_bfloat16* c_src_base = snap_conv_ptrs[layer];
    __nv_bfloat16* c_dst = conv_ptrs[layer];
    if (c_src_base != nullptr && c_dst != nullptr) {
      const __nv_bfloat16* c_src =
          c_src_base + static_cast<size_t>(snap_idx) * Q38_GDN_CONV_STATE_ELEMS;
      if (is_aligned_16(c_src) && is_aligned_16(c_dst)) {
        const uint4* s4 = reinterpret_cast<const uint4*>(c_src);
        uint4* d4 = reinterpret_cast<uint4*>(c_dst);
        constexpr int CONV_N4 = Q38_GDN_CONV_STATE_ELEMS / 8;  // 3840
        for (int i = tid; i < CONV_N4; i += bdim) {
          d4[i] = __ldg(&s4[i]);
        }
      } else {
        for (int i = tid; i < Q38_GDN_CONV_STATE_ELEMS; i += bdim) {
          c_dst[i] = c_src[i];
        }
      }
    }
  }

  // Copy ssm_state [48, 128, 128] FP32 (3 MiB = 196608 float4) partitioned across sub tiles.
  if (snap_ssm_ptrs != nullptr && ssm_ptrs != nullptr) {
    const float* s_src_base = snap_ssm_ptrs[layer];
    float* s_dst = ssm_ptrs[layer];
    if (s_src_base != nullptr && s_dst != nullptr) {
      const float* s_src =
          s_src_base + static_cast<size_t>(snap_idx) * Q38_GDN_SSM_ELEMS;
      if (is_aligned_16(s_src) && is_aligned_16(s_dst)) {
        constexpr int SSM_N4 = Q38_GDN_SSM_ELEMS / 4;  // 196608
        const int chunk = (SSM_N4 + nsub - 1) / nsub;
        const int i0 = sub * chunk;
        const int i1 = (i0 + chunk < SSM_N4) ? (i0 + chunk) : SSM_N4;
        const float4* s4 = reinterpret_cast<const float4*>(s_src);
        float4* d4 = reinterpret_cast<float4*>(s_dst);
        for (int i = i0 + tid; i < i1; i += bdim) {
          d4[i] = __ldg(&s4[i]);
        }
      } else {
        const int chunk = (Q38_GDN_SSM_ELEMS + nsub - 1) / nsub;
        const int i0 = sub * chunk;
        const int i1 = (i0 + chunk < Q38_GDN_SSM_ELEMS) ? (i0 + chunk) : Q38_GDN_SSM_ELEMS;
        for (int i = i0 + tid; i < i1; i += bdim) {
          s_dst[i] = s_src[i];
        }
      }
    }
  }
}

// ============================================================================
// 6. q38_gdn_prefill_conv_silu
//    Grid: (80, 1, 1), Block: (128, 1, 1)  [or (40, 1, 1) x (256, 1, 1)]
//    Causal 4-tap conv1d + SiLU across T prefill tokens, streaming coalesced
//    along channels and updating conv_state [10240, 3] once at end (race-free
//    for all T >= 1 including T < 3 and multi-chunk prefill).
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void q38_gdn_prefill_conv_silu(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_out,
    int T) {
  const int ch = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                 static_cast<int>(threadIdx.x);
  if (ch >= Q38_GDN_CONV_DIM || T <= 0) {
    return;
  }

  const float4 w = load_bf16x4_f32(conv_w + static_cast<size_t>(ch) * 4);
  __nv_bfloat16* st = conv_state + static_cast<size_t>(ch) * 3;
  float s0 = bf16_to_f32(st[0]);
  float s1 = bf16_to_f32(st[1]);
  float s2 = bf16_to_f32(st[2]);
  __nv_bfloat16 b0 = st[0];
  __nv_bfloat16 b1 = st[1];
  __nv_bfloat16 b2 = st[2];

  for (int t = 0; t < T; ++t) {
    const size_t io_idx = static_cast<size_t>(t) * Q38_GDN_CONV_DIM + ch;
    const __nv_bfloat16 xb = qkv_in[io_idx];
    const float xf = bf16_to_f32(xb);

    const float sum = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xf * w.w)));
    conv_out[io_idx] = f32_to_bf16(silu_f32(sum));

    s0 = s1;
    s1 = s2;
    s2 = xf;
    b0 = b1;
    b1 = b2;
    b2 = xb;
  }

  st[0] = b0;
  st[1] = b1;
  st[2] = b2;
}

// ============================================================================
// 7. q38_gdn_prefill_recurrence_norm
//    Grid: (48, 1, 1), Block: (512, 1, 1) [16 warps = 8(V) x 2(K), 1 CTA/head]
//    SM80 BF16 Tensor-Core (mma.m16n8k16 + ldmatrix.x4 / ldmatrix.x4.trans)
//    Chunk-64 WY GDN prefill + fused Qwen3_5RMSNormGated.
//    - Keeps full FP32 state S[128, 128] permanently in registers (s_reg[8][4] =
//      32 FP32 regs/thread -> 0 HBM traffic, 0 SMEM, and 0 shuffles for S!).
//    - Exact in-place FP32 64x64 2-level block triangular inversion T=(I+A)^{-1}
//      parallelized across all 512 threads (4x16 -> 2x32 -> 64x64).
//    - All 8 chunk GEMMs run on SM80 BF16 Tensor Cores (166 TF peak, 2x TF32)
//      with 0-bank-conflict XOR-swizzled SMEM (41.8 KiB <= 48 KiB static SMEM).
//    - Strict compile-time constant indexing on all local arrays -> 0 B stack/spills.
// ============================================================================
extern "C" __global__ __launch_bounds__(512, 1)
void q38_gdn_prefill_recurrence_norm(
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ a_in,
    const __nv_bfloat16* __restrict__ b_in,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ o_norm_w,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ y_out,
    int T) {
  const int hv = static_cast<int>(blockIdx.x);
  if (hv >= Q38_GDN_HV || T <= 0) {
    return;
  }
  const int hk = hv / Q38_GDN_GROUP;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;       // 0..15
  const int lane = tid & 31;          // 0..31
  const int wv = warp_id >> 1;        // 0..7 -> V-rows [wv*16 .. wv*16+15]
  const int wk = warp_id & 1;         // 0..1 -> K-cols [wk*64 .. wk*64+63]
  const int group = lane >> 2;        // 0..7
  const int tid_in_g = lane & 3;      // 0..3
  const int ld_mat = lane >> 3;       // 0..3
  const int ld_row = lane & 7;        // 0..7
  const int k_col_w = lane * 4;       // 0, 4, ..., 124
  const int v_base = wv * 16;         // 0, 16, ..., 112
  const int k_half_base = wk * 64;    // 0 or 64

  __shared__ Q38PrefillSmem smem;

  if (tid < Q38_GDN_V) {
    smem.sh_onorm[tid] = bf16_to_f32(o_norm_w[tid]);
  }

  // Load initial FP32 SSM state S[wv*16..+15, wk*64..+63] directly into mma D-layout registers.
  // Pairs (s_reg[2*p][0..1], s_reg[2*p+1][0..1]) map directly to mma.m16n8k16 B-fragments (0 shuffles!).
  float s_reg[8][4];
  {
    const float* s_head = ssm_state + static_cast<size_t>(hv) * Q38_GDN_HEAD_STATE;
    const float* s_r0 = s_head + static_cast<size_t>(v_base + group) * Q38_GDN_K + k_half_base;
    const float* s_r1 = s_head + static_cast<size_t>(v_base + group + 8) * Q38_GDN_K + k_half_base;
#pragma unroll
    for (int kn = 0; kn < 8; ++kn) {
      const int kc = kn * 8 + tid_in_g * 2;
      const float2 f0 = *reinterpret_cast<const float2*>(s_r0 + kc);
      const float2 f1 = *reinterpret_cast<const float2*>(s_r1 + kc);
      s_reg[kn][0] = f0.x;
      s_reg[kn][1] = f0.y;
      s_reg[kn][2] = f1.x;
      s_reg[kn][3] = f1.y;
    }
  }

  for (int t0 = 0; t0 < T; t0 += Q38_PF_CHUNK) {
    const int L = (T - t0 < Q38_PF_CHUNK) ? (T - t0) : Q38_PF_CHUNK;

    // -----------------------------------------------------------------------
    // Phase 0: 2-warp inclusive prefix sum of g_cum[0..63] + parallel L2-norm
    //          load of K[64, 128] BF16 into smem.main.ab.slot_a.K_bf16.
    // -----------------------------------------------------------------------
    if (tid < Q38_PF_CHUNK) {
      float g_val = 0.0f;
      float bet_val = 0.0f;
      if (tid < L) {
        const float neg_exp_a_log = -expf(bf16_to_f32(a_log[hv]));
        const float dt_bias_val = bf16_to_f32(dt_bias[hv]);
        const size_t gate_idx = static_cast<size_t>(t0 + tid) * Q38_GDN_HV + hv;
        const float x_gate = bf16_to_f32(a_in[gate_idx]) + dt_bias_val;
        g_val = fminf(fmaxf(neg_exp_a_log * softplus_f32(x_gate), Q38_GDN_MIN_LOG_DECAY), 0.0f);
        bet_val = sigmoid_f32(bf16_to_f32(b_in[gate_idx]));
      }
      float gc = g_val;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const float up = __shfl_up_sync(0xffffffffu, gc, offset);
        if (lane >= offset) {
          gc += up;
        }
      }
      if (tid == 31) {
        smem.half_sum = gc;
      }
      smem.g_cum[tid] = gc;
      smem.beta[tid] = bet_val;
    }

#pragma unroll
    for (int tok_it = 0; tok_it < 4; ++tok_it) {
      const int r = warp_id * 4 + tok_it;
      uint2 k_pk = make_uint2(0u, 0u);
      if (r < L) {
        const __nv_bfloat16* conv_row = conv_out + static_cast<size_t>(t0 + r) * Q38_GDN_CONV_DIM;
        const float4 k4 = load_bf16x4_f32(conv_row + Q38_GDN_KEY_DIM + hk * Q38_GDN_K + k_col_w);
        const float k_sq = warp_sum_sq(k4);
        const float k_sc = rsqrtf(k_sq + Q38_RMS_EPS);
        k_pk.x = pack_bf16x2_rn(k4.x * k_sc, k4.y * k_sc);
        k_pk.y = pack_bf16x2_rn(k4.z * k_sc, k4.w * k_sc);
      }
      const int sc = swz_bf16_c8<128>(r, lane >> 1) * 8 + (lane & 1) * 4;
      *reinterpret_cast<uint2*>(&smem.main.ab.slot_a.K_bf16[r * Q38_GDN_K + sc]) = k_pk;
    }
    __syncthreads();

    // Finalize g_cum[32..63], exp_g, beta_exp_g (overlapped before Barrier 2 with KK MMA).
    if (tid < Q38_PF_CHUNK) {
      float gc = smem.g_cum[tid];
      if (tid >= 32) {
        gc += smem.half_sum;
        smem.g_cum[tid] = gc;
      }
      const float eg = (tid < L) ? expf(gc) : 0.0f;
      smem.exp_g[tid] = eg;
      smem.beta_exp_g[tid] = (tid < L) ? (smem.beta[tid] * eg) : 0.0f;
    }

    // -----------------------------------------------------------------------
    // Phase 1: KK = K @ K^T (16 warps = 4x4 grid of 16x16 tiles, 0 K-reduction!)
    //          -> strictly lower-triangular FP32 A in slot_b.T_f32
    //          -> exact in-place FP32 64x64 2-level block inversion -> slot_c.T_bf16.
    // -----------------------------------------------------------------------
    {
      const int mt = warp_id >> 2;  // 0..3
      const int np = warp_id & 3;   // 0..3 -> 16 cols [np*16 .. np*16+15]
      const int r0 = mt * 16 + group;
      const int r1 = r0 + 8;

      float kk[2][4] = {};
      if (np <= mt) {
        q38_mma_a_kt<128, 8>(kk, smem.main.ab.slot_a.K_bf16, smem.main.ab.slot_a.K_bf16, mt, np, 0, ld_mat, ld_row);
      }
      // Ensures finalized g_cum[0..63] & exp_g[0..63] are visible to all warps.
      __syncthreads();

      if (tid < Q38_PF_CHUNK) {
        const float g_last = smem.g_cum[L - 1];
        smem.exp_tail[tid] = (tid < L) ? expf(fminf(g_last - smem.g_cum[tid], 0.0f)) : 0.0f;
      }

      const float b_r0 = smem.beta[r0];
      const float b_r1 = smem.beta[r1];
      const float g_r0 = smem.g_cum[r0];
      const float g_r1 = smem.g_cum[r1];
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int c0 = np * 16 + ni * 8 + tid_in_g * 2;
        const int c1 = c0 + 1;
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        if (np <= mt) {
          const float g_c0 = smem.g_cum[c0];
          const float g_c1 = smem.g_cum[c1];
          if (r0 < L && r0 > c0) a00 = b_r0 * expf(fminf(g_r0 - g_c0, 0.0f)) * kk[ni][0];
          if (r0 < L && r0 > c1) a01 = b_r0 * expf(fminf(g_r0 - g_c1, 0.0f)) * kk[ni][1];
          if (r1 < L && r1 > c0) a10 = b_r1 * expf(fminf(g_r1 - g_c0, 0.0f)) * kk[ni][2];
          if (r1 < L && r1 > c1) a11 = b_r1 * expf(fminf(g_r1 - g_c1, 0.0f)) * kk[ni][3];
        }
        *reinterpret_cast<float2*>(&smem.main.ab.slot_b.T_f32[q38_swz64_f32(r0, c0)]) =
            make_float2(a00, a01);
        *reinterpret_cast<float2*>(&smem.main.ab.slot_b.T_f32[q38_swz64_f32(r1, c0)]) =
            make_float2(a10, a11);
      }
      __syncthreads();

      // Step 1.3a: Invert four 16x16 diagonal blocks in-place (warps 0..3 in parallel).
      if (warp_id < 4) {
        const int blk_base = warp_id * 16;
        const int col = lane & 15;
        const int half = lane >> 4;
        if (half == 0) {
          smem.main.ab.slot_b.T_f32[q38_swz64_f32(blk_base + col, blk_base + col)] = 1.0f;
        }
        __syncwarp();
        for (int r = 1; r < 16; ++r) {
          float sum = 0.0f;
          if (r > col) {
            for (int m = col + half; m < r; m += 2) {
              sum = fmaf(
                  smem.main.ab.slot_b.T_f32[q38_swz64_f32(blk_base + r, blk_base + m)],
                  smem.main.ab.slot_b.T_f32[q38_swz64_f32(blk_base + m, blk_base + col)],
                  sum);
            }
          }
          sum += __shfl_xor_sync(0xffffffffu, sum, 16);
          __syncwarp();
          if (half == 0 && r > col) {
            smem.main.ab.slot_b.T_f32[q38_swz64_f32(blk_base + r, blk_base + col)] = -sum;
          }
          __syncwarp();
        }
      }
      __syncthreads();

      // Step 1.3b: Merge pairs of 16x16 -> two 32x32 inverses (512 elems -> 1 elem/thread!).
      {
        const int pair = tid >> 8;
        const int c = (tid >> 4) & 15;
        const int r = tid & 15;
        const int rb = pair * 32 + 16;
        const int cb = pair * 32;
        float sum = smem.main.ab.slot_b.T_f32[q38_swz64_f32(rb + r, cb + c)];
        for (int m = c + 1; m < 16; ++m) {
          sum = fmaf(
              smem.main.ab.slot_b.T_f32[q38_swz64_f32(rb + r, cb + m)],
              smem.main.ab.slot_b.T_f32[q38_swz64_f32(cb + m, cb + c)],
              sum);
        }
        smem.main.ab.slot_b.T_f32[q38_swz64_f32(pair * 16 + r, 32 + c)] = sum;
      }
      __syncthreads();

      {
        const int pair = tid >> 8;
        const int r = (tid >> 4) & 15;
        const int c = tid & 15;
        const int rb = pair * 32 + 16;
        const int cb = pair * 32;
        float sum = smem.main.ab.slot_b.T_f32[q38_swz64_f32(pair * 16 + r, 32 + c)];
        for (int m = 0; m < r; ++m) {
          sum = fmaf(
              smem.main.ab.slot_b.T_f32[q38_swz64_f32(rb + r, rb + m)],
              smem.main.ab.slot_b.T_f32[q38_swz64_f32(pair * 16 + m, 32 + c)],
              sum);
        }
        smem.main.ab.slot_b.T_f32[q38_swz64_f32(rb + r, cb + c)] = -sum;
      }
      __syncthreads();

      // Step 1.3c: Merge two 32x32 -> full 64x64 inverse (1024 elems -> 2 elems/thread!).
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = it * 512 + tid;
        const int c = idx >> 5;
        const int r = idx & 31;
        float sum = smem.main.ab.slot_b.T_f32[q38_swz64_f32(32 + r, c)];
        for (int m = c + 1; m < 32; ++m) {
          sum = fmaf(
              smem.main.ab.slot_b.T_f32[q38_swz64_f32(32 + r, m)],
              smem.main.ab.slot_b.T_f32[q38_swz64_f32(m, c)],
              sum);
        }
        smem.main.ab.slot_b.T_f32[q38_swz64_f32(r, 32 + c)] = sum;
      }
      __syncthreads();

#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = it * 512 + tid;
        const int r = idx >> 5;
        const int c = idx & 31;
        float sum = smem.main.ab.slot_b.T_f32[q38_swz64_f32(r, 32 + c)];
        for (int m = 0; m < r; ++m) {
          sum = fmaf(
              smem.main.ab.slot_b.T_f32[q38_swz64_f32(32 + r, 32 + m)],
              smem.main.ab.slot_b.T_f32[q38_swz64_f32(m, 32 + c)],
              sum);
        }
        smem.main.ab.slot_b.T_f32[q38_swz64_f32(32 + r, c)] = -sum;
      }
      __syncthreads();

      // Convert finalized FP32 T_inv into swizzled BF16 slot_c.T_bf16 (512 uint4 -> 1/thread!).
      {
        const int r = tid >> 3;  // 0..63
        const int c8 = tid & 7;  // 0..7
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (!(r < 32 && c8 >= 4)) {
          const float4 f0 = *reinterpret_cast<const float4*>(&smem.main.ab.slot_b.T_f32[q38_swz64_f32(r, c8 * 8)]);
          const float4 f1 = *reinterpret_cast<const float4*>(&smem.main.ab.slot_b.T_f32[q38_swz64_f32(r, c8 * 8 + 4)]);
          val = pack_f32x8_to_bf16x8(f0, f1);
        }
        *reinterpret_cast<uint4*>(
            &smem.slot_c.T_bf16[r * Q38_PF_CHUNK + swz_bf16_c8<64>(r, c8) * 8]) = val;
      }
      __syncthreads();
    }

    // -----------------------------------------------------------------------
    // Phase 2a: W[64, 128] = T_bf16 @ (beta_exp_g * K_bf16) -> slot_b.W_bf16.
    //           16 warps = 4 M-tiles (mt = warp_id>>2) x 4 N-quads of 32 cols.
    // -----------------------------------------------------------------------
    {
      const int mt = warp_id >> 2;          // 0..3
      const int n_quad = warp_id & 3;       // 0..3 -> 32 cols [n_quad*32 .. +31]
      const int r0 = mt * 16 + group;
      const int r1 = r0 + 8;
      const int a_row = mt * 16 + (ld_mat & 1) * 8 + ld_row;

      float w_acc[4][4] = {};

#pragma unroll 1
      for (int kt = 0; kt <= mt; ++kt) {
        const int a_c8 = kt * 2 + (ld_mat >> 1);
        uint32_t a_f[4];
        ldmatrix_x4(
            a_f[0], a_f[1], a_f[2], a_f[3],
            smem_u32(&smem.slot_c.T_bf16[a_row * Q38_PF_CHUNK + swz_bf16_c8<64>(a_row, a_c8) * 8]));

        const float2 e_lo = *reinterpret_cast<const float2*>(&smem.beta_exp_g[kt * 16 + tid_in_g * 2]);
        const float2 e_hi = *reinterpret_cast<const float2*>(&smem.beta_exp_g[kt * 16 + 8 + tid_in_g * 2]);
        const int b_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int b_c8 = n_quad * 4 + np * 2 + (ld_mat >> 1);
          uint32_t b0_0, b1_0, b0_1, b1_1;
          ldmatrix_x4_trans(
              b0_0, b1_0, b0_1, b1_1,
              smem_u32(&smem.main.ab.slot_a.K_bf16[b_row * Q38_GDN_K + swz_bf16_c8<128>(b_row, b_c8) * 8]));
          b0_0 = scale_bf16x2_f32(b0_0, e_lo);
          b1_0 = scale_bf16x2_f32(b1_0, e_hi);
          b0_1 = scale_bf16x2_f32(b0_1, e_lo);
          b1_1 = scale_bf16x2_f32(b1_1, e_hi);
          mma_m16n8k16_bf16(w_acc[np * 2 + 0], a_f, b0_0, b1_0);
          mma_m16n8k16_bf16(w_acc[np * 2 + 1], a_f, b0_1, b1_1);
        }
      }

      const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c8 = n_quad * 4 + nt;
        const int sc0 = swz_bf16_c8<128>(r0, c8) * 8 + tid_in_g * 2;
        const int sc1 = swz_bf16_c8<128>(r1, c8) * 8 + tid_in_g * 2;
        *reinterpret_cast<__nv_bfloat162*>(&smem.main.ab.slot_b.W_bf16[r0 * Q38_GDN_K + sc0]) =
            (r0 < L) ? __floats2bfloat162_rn(w_acc[nt][0], w_acc[nt][1]) : z2;
        *reinterpret_cast<__nv_bfloat162*>(&smem.main.ab.slot_b.W_bf16[r1 * Q38_GDN_K + sc1]) =
            (r1 < L) ? __floats2bfloat162_rn(w_acc[nt][2], w_acc[nt][3]) : z2;
      }
      __syncthreads();
    }

    // -----------------------------------------------------------------------
    // Phase 2b + 2c: WH = W_bf16 @ S^T (ZERO-shuffle direct register S!)
    //                -> exact FP32 K-reduction across wk=0,1 (0 B stack!)
    //                -> V_new = (-WH) + T_bf16 @ (beta * V_bf16) -> slot_b.Vnew_bf16.
    // -----------------------------------------------------------------------
    {
      float wh_acc[4][2][4] = {};

      q38_mma_a_st<128>(wh_acc, smem.main.ab.slot_b.W_bf16, s_reg, k_half_base >> 3, ld_mat, ld_row);
      __syncthreads();

      // Exact FP32 K-reduction in dead slot_b (16 KiB).
      q38_k_exchange(wh_acc, smem.main.ab.slot_b.red_f32, wk, group, v_base, tid_in_g);

      // Both wk=0 (rows 0..31) and wk=1 (rows 32..63) pack -WH into wh_acc[0..1] in-place.
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r0 = mi * 16 + group;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nv = 0; nv < 2; ++nv) {
          if (wk == 0) {
            const int c0 = v_base + nv * 8 + tid_in_g * 2;
            const float2 p0 = *reinterpret_cast<const float2*>(&smem.main.ab.slot_b.red_f32[q38_swz128_f32(r0, c0)]);
            const float2 p1 = *reinterpret_cast<const float2*>(&smem.main.ab.slot_b.red_f32[q38_swz128_f32(r1, c0)]);
            wh_acc[mi][nv][0] = -(wh_acc[mi][nv][0] + p0.x);
            wh_acc[mi][nv][1] = -(wh_acc[mi][nv][1] + p0.y);
            wh_acc[mi][nv][2] = -(wh_acc[mi][nv][2] + p1.x);
            wh_acc[mi][nv][3] = -(wh_acc[mi][nv][3] + p1.y);
          } else {
            wh_acc[mi][nv][0] = -wh_acc[2 + mi][nv][0];
            wh_acc[mi][nv][1] = -wh_acc[2 + mi][nv][1];
            wh_acc[mi][nv][2] = -wh_acc[2 + mi][nv][2];
            wh_acc[mi][nv][3] = -wh_acc[2 + mi][nv][3];
          }
        }
      }
      __syncthreads();

      // Load beta * V[64, 128] BF16 into smem.main.ab.slot_b.V_bf16.
#pragma unroll
      for (int tok_it = 0; tok_it < 4; ++tok_it) {
        const int r = warp_id * 4 + tok_it;
        uint2 v_pk = make_uint2(0u, 0u);
        if (r < L) {
          const __nv_bfloat16* conv_row = conv_out + static_cast<size_t>(t0 + r) * Q38_GDN_CONV_DIM;
          const float4 v4 = load_bf16x4_f32(conv_row + (2 * Q38_GDN_KEY_DIM) + hv * Q38_GDN_V + k_col_w);
          const float bet = smem.beta[r];
          v_pk.x = pack_bf16x2_rn(v4.x * bet, v4.y * bet);
          v_pk.y = pack_bf16x2_rn(v4.z * bet, v4.w * bet);
        }
        const int sc = swz_bf16_c8<128>(r, lane >> 1) * 8 + (lane & 1) * 4;
        *reinterpret_cast<uint2*>(&smem.main.ab.slot_b.V_bf16[r * Q38_GDN_V + sc]) = v_pk;
      }
      __syncthreads();

      // Accumulate V_new = (-WH) + T_bf16 @ (beta * V_bf16) into wh_acc[0..1].
      q38_mma_tril_v(wh_acc, smem.slot_c.T_bf16, smem.main.ab.slot_b.V_bf16, wk, v_base, ld_mat, ld_row);
      __syncthreads();

      // Store finalized V_new[64, 128] BF16 into slot_b.Vnew_bf16 (zeroing rows >= L).
      const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r0 = (wk * 2 + mi) * 16 + group;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nv = 0; nv < 2; ++nv) {
          const int c8 = (v_base >> 3) + nv;
          const int sc0 = swz_bf16_c8<128>(r0, c8) * 8 + tid_in_g * 2;
          const int sc1 = swz_bf16_c8<128>(r1, c8) * 8 + tid_in_g * 2;
          *reinterpret_cast<__nv_bfloat162*>(&smem.main.ab.slot_b.Vnew_bf16[r0 * Q38_GDN_V + sc0]) =
              (r0 < L) ? __floats2bfloat162_rn(wh_acc[mi][nv][0], wh_acc[mi][nv][1]) : z2;
          *reinterpret_cast<__nv_bfloat162*>(&smem.main.ab.slot_b.Vnew_bf16[r1 * Q38_GDN_V + sc1]) =
              (r1 < L) ? __floats2bfloat162_rn(wh_acc[mi][nv][2], wh_acc[mi][nv][3]) : z2;
        }
      }
    }

    // -----------------------------------------------------------------------
    // Phase 3: L2-norm Q[64, 128] (caching q_sc[64] in SMEM to save 8 regs!),
    //          compute P = tril((Q @ K^T) * exp(G_i - G_j)) and O_inter = Q @ S^T
    //          in two 64-col halves via slot_c.Q_half, then update S_next in-place!
    // -----------------------------------------------------------------------
    float o_acc[4][2][4] = {};

    {
#pragma unroll 1
      for (int tok_it = 0; tok_it < 4; ++tok_it) {
        const int r = warp_id * 4 + tok_it;
        uint2 q_pk = make_uint2(0u, 0u);
        float q_sc_val = 0.0f;
        if (r < L) {
          const __nv_bfloat16* conv_row = conv_out + static_cast<size_t>(t0 + r) * Q38_GDN_CONV_DIM;
          const float4 q4 = load_bf16x4_f32(conv_row + hk * Q38_GDN_K + k_col_w);
          const float q_sq = warp_sum_sq(q4);
          q_sc_val = rsqrtf(q_sq + Q38_RMS_EPS) * Q38_GDN_Q_SCALE;
          if (lane < 16) {
            q_pk.x = pack_bf16x2_rn(q4.x * q_sc_val, q4.y * q_sc_val);
            q_pk.y = pack_bf16x2_rn(q4.z * q_sc_val, q4.w * q_sc_val);
          }
        }
        if (lane == 0) {
          smem.q_sc[r] = q_sc_val;
        }
        if (lane < 16) {
          const int sc = swz_bf16_c8<64>(r, lane >> 1) * 8 + (lane & 1) * 4;
          *reinterpret_cast<uint2*>(&smem.slot_c.Q_half[r * 64 + sc]) = q_pk;
        }
      }
      // Synchronizes BOTH slot_b.Vnew_bf16 AND slot_c.Q_half (cols 0..63) AND smem.q_sc.
      __syncthreads();

      const int p_mt = warp_id >> 2;  // 0..3
      const int p_np = warp_id & 3;   // 0..3 -> 16 cols [p_np*16 .. +15]
      float p_acc[2][4] = {};

      // Pass k_half = 0 (cols 0..63): all 16 warps accumulate P; wk=0 accumulates O_inter.
      if (p_np <= p_mt) {
        q38_mma_a_kt<64, 4>(p_acc, smem.slot_c.Q_half, smem.main.ab.slot_a.K_bf16, p_mt, p_np, 0, ld_mat, ld_row);
      }
      if (wk == 0) q38_mma_a_st<64>(o_acc, smem.slot_c.Q_half, s_reg, 0, ld_mat, ld_row);
      __syncthreads();

      // Stage Q cols 64..127 from L1-hot conv_out * smem.q_sc into smem.slot_c.Q_half.
      if (lane >= 16) {
        const int c8_loc = (lane - 16) >> 1;
        const int sub4 = (lane & 1) * 4;
#pragma unroll 1
        for (int tok_it = 0; tok_it < 4; ++tok_it) {
          const int r = warp_id * 4 + tok_it;
          uint2 q_pk = make_uint2(0u, 0u);
          if (r < L) {
            const __nv_bfloat16* conv_row = conv_out + static_cast<size_t>(t0 + r) * Q38_GDN_CONV_DIM;
            const float4 q4 = load_bf16x4_f32(conv_row + hk * Q38_GDN_K + k_col_w);
            const float q_sc_val = smem.q_sc[r];
            q_pk.x = pack_bf16x2_rn(q4.x * q_sc_val, q4.y * q_sc_val);
            q_pk.y = pack_bf16x2_rn(q4.z * q_sc_val, q4.w * q_sc_val);
          }
          const int sc = swz_bf16_c8<64>(r, c8_loc) * 8 + sub4;
          *reinterpret_cast<uint2*>(&smem.slot_c.Q_half[r * 64 + sc]) = q_pk;
        }
      }
      __syncthreads();

      // Pass k_half = 1 (cols 64..127): all 16 warps finish P; wk=1 accumulates O_inter.
      if (p_np <= p_mt) {
        q38_mma_a_kt<64, 4>(p_acc, smem.slot_c.Q_half, smem.main.ab.slot_a.K_bf16, p_mt, p_np, 8, ld_mat, ld_row);
      }
      if (wk == 1) q38_mma_a_st<64>(o_acc, smem.slot_c.Q_half, s_reg, 0, ld_mat, ld_row);
      __syncthreads();

      // Write causal P_bf16[64, 64] directly into slot_c.P_bf16 (overwriting dead Q_half).
      const int p_r0 = p_mt * 16 + group;
      const int p_r1 = p_r0 + 8;
      const float g_r0 = smem.g_cum[p_r0];
      const float g_r1 = smem.g_cum[p_r1];
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int nt = p_np * 2 + ni;
        const int c0 = nt * 8 + tid_in_g * 2;
        const int c1 = c0 + 1;
        float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
        if (p_np <= p_mt) {
          const float g_c0 = smem.g_cum[c0];
          const float g_c1 = smem.g_cum[c1];
          if (p_r0 < L && p_r0 >= c0) p00 = p_acc[ni][0] * expf(fminf(g_r0 - g_c0, 0.0f));
          if (p_r0 < L && p_r0 >= c1) p01 = p_acc[ni][1] * expf(fminf(g_r0 - g_c1, 0.0f));
          if (p_r1 < L && p_r1 >= c0) p10 = p_acc[ni][2] * expf(fminf(g_r1 - g_c0, 0.0f));
          if (p_r1 < L && p_r1 >= c1) p11 = p_acc[ni][3] * expf(fminf(g_r1 - g_c1, 0.0f));
        }
        const int sc0 = swz_bf16_c8<64>(p_r0, nt) * 8 + tid_in_g * 2;
        const int sc1 = swz_bf16_c8<64>(p_r1, nt) * 8 + tid_in_g * 2;
        *reinterpret_cast<__nv_bfloat162*>(&smem.slot_c.P_bf16[p_r0 * Q38_PF_CHUNK + sc0]) =
            __floats2bfloat162_rn(p00, p01);
        *reinterpret_cast<__nv_bfloat162*>(&smem.slot_c.P_bf16[p_r1 * Q38_PF_CHUNK + sc1]) =
            __floats2bfloat162_rn(p10, p11);
      }

      // Update register-resident FP32 state: S_next = exp_last * S + (exp_tail * V_new)^T @ K.
      const float exp_last = smem.exp_g[L - 1];
#pragma unroll
      for (int kn = 0; kn < 8; ++kn) {
        s_reg[kn][0] *= exp_last;
        s_reg[kn][1] *= exp_last;
        s_reg[kn][2] *= exp_last;
        s_reg[kn][3] *= exp_last;
      }
      const int va_c8 = (v_base >> 3) + (ld_mat & 1);
#pragma unroll 1
      for (int tt = 0; tt < L; tt += 16) {
        const int va_row = tt + (ld_mat >> 1) * 8 + ld_row;
        uint32_t a_f[4];
        ldmatrix_x4_trans(
            a_f[0], a_f[1], a_f[2], a_f[3],
            smem_u32(&smem.main.ab.slot_b.Vnew_bf16[va_row * Q38_GDN_V + swz_bf16_c8<128>(va_row, va_c8) * 8]));
        const float2 e_lo = *reinterpret_cast<const float2*>(&smem.exp_tail[tt + tid_in_g * 2]);
        const float2 e_hi = *reinterpret_cast<const float2*>(&smem.exp_tail[tt + 8 + tid_in_g * 2]);
        a_f[0] = scale_bf16x2_f32(a_f[0], e_lo);
        a_f[1] = scale_bf16x2_f32(a_f[1], e_lo);
        a_f[2] = scale_bf16x2_f32(a_f[2], e_hi);
        a_f[3] = scale_bf16x2_f32(a_f[3], e_hi);

        const int kb_row = tt + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          const int kb_c8 = (k_half_base >> 3) + np * 2 + (ld_mat >> 1);
          uint32_t b0_0, b1_0, b0_1, b1_1;
          ldmatrix_x4_trans(
              b0_0, b1_0, b0_1, b1_1,
              smem_u32(&smem.main.ab.slot_a.K_bf16[kb_row * Q38_GDN_K + swz_bf16_c8<128>(kb_row, kb_c8) * 8]));
          mma_m16n8k16_bf16(s_reg[np * 2 + 0], a_f, b0_0, b1_0);
          mma_m16n8k16_bf16(s_reg[np * 2 + 1], a_f, b0_1, b1_1);
        }
      }
      __syncthreads();
    }

    // -----------------------------------------------------------------------
    // Phase 4: Exact FP32 K-reduction of O_inter in now-dead slot_a.red_f32
    //          -> scale by exp_g -> O = exp_g * O_inter + P_bf16 @ Vnew_bf16
    //          -> stage FP32 O[64, 128] in main.O_f32 -> fused Qwen3_5RMSNormGated.
    // -----------------------------------------------------------------------
    {
      q38_k_exchange(o_acc, smem.main.ab.slot_a.red_f32, wk, group, v_base, tid_in_g);

      // Pack scaled exp_g * O_inter into o_acc[0..1] in-place (compile-time constant indices!).
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r0 = (wk * 2 + mi) * 16 + group;
        const int r1 = r0 + 8;
        const float eg0 = smem.exp_g[r0];
        const float eg1 = smem.exp_g[r1];
#pragma unroll
        for (int nv = 0; nv < 2; ++nv) {
          if (wk == 0) {
            const int c0 = v_base + nv * 8 + tid_in_g * 2;
            const float2 p0 = *reinterpret_cast<const float2*>(&smem.main.ab.slot_a.red_f32[q38_swz128_f32(r0, c0)]);
            const float2 p1 = *reinterpret_cast<const float2*>(&smem.main.ab.slot_a.red_f32[q38_swz128_f32(r1, c0)]);
            o_acc[mi][nv][0] = (o_acc[mi][nv][0] + p0.x) * eg0;
            o_acc[mi][nv][1] = (o_acc[mi][nv][1] + p0.y) * eg0;
            o_acc[mi][nv][2] = (o_acc[mi][nv][2] + p1.x) * eg1;
            o_acc[mi][nv][3] = (o_acc[mi][nv][3] + p1.y) * eg1;
          } else {
            o_acc[mi][nv][0] = o_acc[2 + mi][nv][0] * eg0;
            o_acc[mi][nv][1] = o_acc[2 + mi][nv][1] * eg0;
            o_acc[mi][nv][2] = o_acc[2 + mi][nv][2] * eg1;
            o_acc[mi][nv][3] = o_acc[2 + mi][nv][3] * eg1;
          }
        }
      }

      // Accumulate intra-chunk O += P_bf16 @ Vnew_bf16 directly into o_acc[0..1].
      q38_mma_tril_v(o_acc, smem.slot_c.P_bf16, smem.main.ab.slot_b.Vnew_bf16, wk, v_base, ld_mat, ld_row);
      __syncthreads();

      // Stage full FP32 O[64, 128] into main.O_f32 (32 KiB aliasing dead slot_a + slot_b).
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        q38_store_acc_rows(smem.main.O_f32, o_acc[mi], (wk * 2 + mi) * 16 + group, v_base, tid_in_g);
      }
      __syncthreads();

      // Fused Qwen3_5RMSNormGated across full D_v=128 (4 tokens per warp).
#pragma unroll
      for (int tok_it = 0; tok_it < 4; ++tok_it) {
        const int r = warp_id * 4 + tok_it;
        if (r < L) {
          const size_t y_off = (static_cast<size_t>(t0 + r) * Q38_GDN_HV + hv) * Q38_GDN_V + k_col_w;
          const float4 o4 = *reinterpret_cast<const float4*>(&smem.main.O_f32[q38_swz128_f32(r, k_col_w)]);
          const float4 z4 = load_bf16x4_f32(z_in + y_off);
          const float4 w4 = *reinterpret_cast<const float4*>(&smem.sh_onorm[k_col_w]);
          q38_store_gated_norm(y_out + y_off, o4, z4, w4);
        }
      }
    }

    if (t0 + Q38_PF_CHUNK < T) {
      __syncthreads();
    }
  }

  // Write finalized FP32 SSM state once.
  {
    float* s_head = ssm_state + static_cast<size_t>(hv) * Q38_GDN_HEAD_STATE;
    float* s_r0 = s_head + static_cast<size_t>(v_base + group) * Q38_GDN_K + k_half_base;
    float* s_r1 = s_head + static_cast<size_t>(v_base + group + 8) * Q38_GDN_K + k_half_base;
#pragma unroll
    for (int kn = 0; kn < 8; ++kn) {
      const int kc = kn * 8 + tid_in_g * 2;
      *reinterpret_cast<float2*>(s_r0 + kc) = make_float2(s_reg[kn][0], s_reg[kn][1]);
      *reinterpret_cast<float2*>(s_r1 + kc) = make_float2(s_reg[kn][2], s_reg[kn][3]);
    }
  }
}

// ============================================================================
// 8. q38_attn_qk_norm_rope_kv_write
//    Grid: (M, 28, 1), Block: (256, 1, 1)
//    blockIdx.y in 0..23 -> Q heads + gate copy from interleaved q_gate_in [M, 24, 512]
//    blockIdx.y in 24..27 -> K heads + V copy into k_cache / v_cache [max_ctx, 4, 256]
//    Applies Qwen3_5RMSNorm (1.0f + w, eps=1e-6f) -> BF16 round -> NeoX partial
//    RoPE on dims 0..64 (leaving 64..255 untouched).
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void q38_attn_qk_norm_rope_kv_write(
    const __nv_bfloat16* __restrict__ q_gate_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int* __restrict__ d_pos,
    int pos_offset,
    int M,
    int max_ctx,
    float rope_theta) {
  const int m = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);  // 0..255
  if (m >= M || head >= (Q38_ATTN_NQ + Q38_ATTN_NKV) || d >= Q38_ATTN_D) {
    return;
  }

  const int base_pos = (d_pos != nullptr) ? *d_pos : pos_offset;
  const int pos = base_pos + m;
  const int warp_id = d >> 5;
  const int lane = d & 31;

  const bool is_q = (head < Q38_ATTN_NQ);
  const __nv_bfloat16* src_ptr;
  const __nv_bfloat16* norm_w;
  __nv_bfloat16* dst_ptr = nullptr;

  if (is_q) {
    const size_t qg_base = (static_cast<size_t>(m) * Q38_ATTN_NQ + head) * (2 * Q38_ATTN_D);
    const size_t q_base = (static_cast<size_t>(m) * Q38_ATTN_NQ + head) * Q38_ATTN_D;
    src_ptr = q_gate_in + qg_base;
    norm_w = q_norm_w;
    dst_ptr = q_out + q_base;
    // Copy per-head gate [256..511] -> gate_out [0..255]
    gate_out[q_base + d] = q_gate_in[qg_base + Q38_ATTN_D + d];
  } else {
    const int kvh = head - Q38_ATTN_NQ;
    if (pos < 0 || pos >= max_ctx) {
      return;
    }
    const size_t kv_in_base = (static_cast<size_t>(m) * Q38_ATTN_NKV + kvh) * Q38_ATTN_D;
    const size_t kv_dst_base = (static_cast<size_t>(pos) * Q38_ATTN_NKV + kvh) * Q38_ATTN_D;
    src_ptr = k_in + kv_in_base;
    norm_w = k_norm_w;
    dst_ptr = k_cache + kv_dst_base;
    // Copy raw V into v_cache
    v_cache[kv_dst_base + d] = v_in[kv_in_base + d];
  }

  const float x_val = bf16_to_f32(src_ptr[d]);

  __shared__ float s_warp[8];
  __shared__ float s_rot[Q38_ATTN_ROPE_DIM];  // 64 floats for partial RoPE pairs

  const float total_sq = block_reduce_sum(x_val * x_val, s_warp, warp_id, lane, 8);
  const float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(Q38_ATTN_D)) + Q38_RMS_EPS);

  // Qwen3_5RMSNorm uses (1.0f + w), then round to BF16 before partial RoPE.
  const __nv_bfloat16 y_bf16 = f32_to_bf16((x_val * inv_rms) * (1.0f + bf16_to_f32(norm_w[d])));

  if (d < Q38_ATTN_ROPE_DIM) {
    s_rot[d] = bf16_to_f32(y_bf16);
  } else {
    // Dims 64..255 are untouched by partial RoPE.
    dst_ptr[d] = y_bf16;
  }
  __syncthreads();

  if (d < Q38_ATTN_ROPE_HALF) {
    const float y_lo = s_rot[d];
    const float y_hi = s_rot[d + Q38_ATTN_ROPE_HALF];
    float c_val, s_val;
    rope_cos_sin_f64(pos, d, Q38_ATTN_ROPE_DIM, rope_theta, c_val, s_val);
    dst_ptr[d] = f32_to_bf16(y_lo * c_val - y_hi * s_val);
    dst_ptr[d + Q38_ATTN_ROPE_HALF] = f32_to_bf16(y_hi * c_val + y_lo * s_val);
  }
}

// Row `row` of head `head` out of `heads` -> swizzled SMEM row r, or zeros when the row is not valid.
__device__ __forceinline__ void q38_stage_row(
    __nv_bfloat16* sh, const __nv_bfloat16* src, int r, bool valid, int row, int heads, int head, int lane) {
  uint4 v = make_uint4(0u, 0u, 0u, 0u);
  if (valid) {
    v = __ldg(reinterpret_cast<const uint4*>(src + (static_cast<size_t>(row) * heads + head) * Q38_ATTN_D) + lane);
  }
  *reinterpret_cast<uint4*>(&sh[r * Q38_ATTN_D + swz_bf16_c8<256>(r, lane) * 8]) = v;
}

// Scales the scores of query rows 0 and 1 against keys col0 and col0 + 1 of the tile at k0; keys past the tile or past
// the row's causal bound get -inf.
__device__ __forceinline__ void q38_scale_scores(
    float (&s)[4], float scale, bool full_valid, int col0, int tile_n, int k0, int qpos0, int qpos1) {
  if (full_valid) {
    s[0] *= scale;
    s[1] *= scale;
    s[2] *= scale;
    s[3] *= scale;
  } else {
    const int col1 = col0 + 1;
    const int kpos0 = k0 + col0;
    const int kpos1 = k0 + col1;
    s[0] = (col0 < tile_n && kpos0 <= qpos0) ? (s[0] * scale) : -INFINITY;
    s[1] = (col1 < tile_n && kpos1 <= qpos0) ? (s[1] * scale) : -INFINITY;
    s[2] = (col0 < tile_n && kpos0 <= qpos1) ? (s[2] * scale) : -INFINITY;
    s[3] = (col1 < tile_n && kpos1 <= qpos1) ? (s[3] * scale) : -INFINITY;
  }
}

// exp2 for scores held in the log2 domain, exp for natural-log scores.
template <bool LOG2>
__device__ __forceinline__ float q38_attn_exp(float x) {
  return LOG2 ? exp2f(x) : expf(x);
}

// One online-softmax step over a 32-key tile for query rows r0 and r1 (masked scores are -inf): updates the running max and
// weight sum, writes the BF16 weights to sh_p [.., 32] and the rescale factors of the old accumulator to sh_alpha.
template <bool LOG2>
__device__ __forceinline__ void q38_softmax_step(
    const float (&s)[4][4], bool full_valid, int r0, int r1, int tid_in_g,
    float& m_i0, float& m_i1, float& l_i0, float& l_i1, __nv_bfloat16* sh_p, float* sh_alpha) {
  float rm0 = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                    fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
  float rm1 = fmaxf(fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3])),
                    fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
  rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
  rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
  rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
  rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

  const float m_new0 = fmaxf(m_i0, rm0);
  const float m_new1 = fmaxf(m_i1, rm1);
  const float alpha0 = (m_i0 > -1e30f && m_new0 > -1e30f) ? q38_attn_exp<LOG2>(m_i0 - m_new0) : 0.0f;
  const float alpha1 = (m_i1 > -1e30f && m_new1 > -1e30f) ? q38_attn_exp<LOG2>(m_i1 - m_new1) : 0.0f;
  const float m_sub0 = (m_new0 > -1e30f) ? m_new0 : 0.0f;
  const float m_sub1 = (m_new1 > -1e30f) ? m_new1 : 0.0f;

  float ps0 = 0.0f;
  float ps1 = 0.0f;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    float p00, p01, p10, p11;
    if (full_valid) {
      p00 = q38_attn_exp<LOG2>(s[nt][0] - m_new0);
      p01 = q38_attn_exp<LOG2>(s[nt][1] - m_new0);
      p10 = q38_attn_exp<LOG2>(s[nt][2] - m_new1);
      p11 = q38_attn_exp<LOG2>(s[nt][3] - m_new1);
    } else {
      p00 = (s[nt][0] > -1e30f) ? q38_attn_exp<LOG2>(s[nt][0] - m_sub0) : 0.0f;
      p01 = (s[nt][1] > -1e30f) ? q38_attn_exp<LOG2>(s[nt][1] - m_sub0) : 0.0f;
      p10 = (s[nt][2] > -1e30f) ? q38_attn_exp<LOG2>(s[nt][2] - m_sub1) : 0.0f;
      p11 = (s[nt][3] > -1e30f) ? q38_attn_exp<LOG2>(s[nt][3] - m_sub1) : 0.0f;
    }
    ps0 += p00 + p01;
    ps1 += p10 + p11;
    const int pc0 = swz_bf16_c8<32>(r0, nt) * 8 + tid_in_g * 2;
    const int pc1 = swz_bf16_c8<32>(r1, nt) * 8 + tid_in_g * 2;
    *reinterpret_cast<__nv_bfloat162*>(&sh_p[r0 * 32 + pc0]) =
        __floats2bfloat162_rn(p00, p01);
    *reinterpret_cast<__nv_bfloat162*>(&sh_p[r1 * 32 + pc1]) =
        __floats2bfloat162_rn(p10, p11);
  }

  ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
  ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
  ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
  ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
  l_i0 = fmaf(l_i0, alpha0, ps0);
  l_i1 = fmaf(l_i1, alpha1, ps1);
  m_i0 = m_new0;
  m_i1 = m_new1;

  if (tid_in_g == 0) {
    sh_alpha[r0] = alpha0;
    sh_alpha[r1] = alpha1;
  }
}

// ============================================================================
// 9a. q38_gqa_gated_decode
//     Grid: (num_splits, 4, 1), Block: (256, 1, 1)
//     Single-pass Split-KV GQA decode (n_q=24, n_kv=4, group=6, head_dim=256,
//     scale=0.0625f) across ALL M tokens (single KV pass for M=1..8; batched in
//     chunks of 8 for M > 8).
//       - M == 1: pure HBM-streaming 6-warp path with KV_TILE=16 (16 KiB SMEM).
//       - M >= 2: SM80 BF16 Tensor-Core (mma.m16n8k16 + ldmatrix.x4/.trans) path
//         packing all 6*M <= 48 queries against KV_TILE=32 with overlapped
//         softmax + V-load (1x HBM KV reads instead of Mx!).
//     Causal visible range per token m: [0 .. min(pos + m, max_ctx - 1)].
//     Writes (split_m, split_l, split_o) when non-null; if num_splits == 1 &&
//     out != nullptr, also writes gated BF16 output directly to out.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void q38_gqa_gated_decode(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    float* __restrict__ split_o,
    __nv_bfloat16* __restrict__ out,
    const int* __restrict__ d_pos,
    int pos_offset,
    int M,
    int max_ctx,
    int num_splits) {
  const int split = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  if (split >= num_splits || kvh >= Q38_ATTN_NKV || M <= 0 || num_splits <= 0 || max_ctx <= 0) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;  // 0..7
  const int lane = tid & 31;     // 0..31

  const int base_pos = (d_pos != nullptr) ? *d_pos : pos_offset;
  const bool write_splits = (split_m != nullptr && split_l != nullptr && split_o != nullptr);

  __shared__ Q38GqaDecodeSmem smem;

  // -------------------------------------------------------------------------
  // Fast path for M == 1: 6 active Q-head warps, 8 warps cooperatively stream
  // KV_TILE=16 rows of K and V (pure HBM streaming, zero TC overhead).
  // -------------------------------------------------------------------------
  if (M == 1) {
    const bool active_q = (warp_id < Q38_ATTN_GROUP);
    const int qh = kvh * Q38_ATTN_GROUP + warp_id;

    int kv_len = base_pos + 1;
    if (kv_len < 0) kv_len = 0;
    if (kv_len > max_ctx) kv_len = max_ctx;

    const int chunk = (kv_len + num_splits - 1) / num_splits;
    const int s_begin = split * chunk;
    const int s_end = (s_begin + chunk < kv_len) ? (s_begin + chunk) : kv_len;

    const size_t split_idx = static_cast<size_t>(qh) * static_cast<size_t>(num_splits) + split;

    if (s_begin >= s_end) {
      if (active_q) {
        if (write_splits) {
          if (lane == 0) {
            split_m[split_idx] = -INFINITY;
            split_l[split_idx] = 0.0f;
          }
          float* o_dst = split_o + split_idx * Q38_ATTN_D + lane * 8;
          *reinterpret_cast<float4*>(o_dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          *reinterpret_cast<float4*>(o_dst + 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (num_splits == 1 && out != nullptr) {
          const size_t out_off = static_cast<size_t>(qh) * Q38_ATTN_D + lane * 8;
          *reinterpret_cast<uint4*>(out + out_off) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      return;
    }

    float q_reg[8];
    if (active_q) {
      const uint4 qv = reinterpret_cast<const uint4*>(
          q + static_cast<size_t>(qh) * Q38_ATTN_D)[lane];
      q_reg[0] = bf16_lo_f32(qv.x) * Q38_ATTN_SCALE;
      q_reg[1] = bf16_hi_f32(qv.x) * Q38_ATTN_SCALE;
      q_reg[2] = bf16_lo_f32(qv.y) * Q38_ATTN_SCALE;
      q_reg[3] = bf16_hi_f32(qv.y) * Q38_ATTN_SCALE;
      q_reg[4] = bf16_lo_f32(qv.z) * Q38_ATTN_SCALE;
      q_reg[5] = bf16_hi_f32(qv.z) * Q38_ATTN_SCALE;
      q_reg[6] = bf16_lo_f32(qv.w) * Q38_ATTN_SCALE;
      q_reg[7] = bf16_hi_f32(qv.w) * Q38_ATTN_SCALE;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    constexpr int KV_TILE_M1 = 16;
    for (int k0 = s_begin; k0 < s_end; k0 += KV_TILE_M1) {
      const int tile_n = (s_end - k0 < KV_TILE_M1) ? (s_end - k0) : KV_TILE_M1;
      // 8 warps load 16 rows (2 rows per warp, 32 lanes = full 256-dim coalesced row).
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int r = warp_id * 2 + it;
        if (r < tile_n) {
          const size_t kv_row = (static_cast<size_t>(k0 + r) * Q38_ATTN_NKV + kvh) * Q38_ATTN_D;
          smem.m1.sh_k[r][lane] = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_row) + lane);
          smem.m1.sh_v[r][lane] = __ldg(reinterpret_cast<const uint4*>(v_cache + kv_row) + lane);
        }
      }
      __syncthreads();

      if (active_q) {
        for (int r = 0; r < tile_n; ++r) {
          const uint4 kv = smem.m1.sh_k[r][lane];
          const float dot = fmaf(q_reg[0], bf16_lo_f32(kv.x),
                            fmaf(q_reg[1], bf16_hi_f32(kv.x),
                            fmaf(q_reg[2], bf16_lo_f32(kv.y),
                            fmaf(q_reg[3], bf16_hi_f32(kv.y),
                            fmaf(q_reg[4], bf16_lo_f32(kv.z),
                            fmaf(q_reg[5], bf16_hi_f32(kv.z),
                            fmaf(q_reg[6], bf16_lo_f32(kv.w),
                                 q_reg[7] * bf16_hi_f32(kv.w))))))));
          const float score = warp_reduce_sum(dot);

          const float m_new = fmaxf(m_i, score);
          const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
          const float p = expf(score - m_new);
          l_i = fmaf(l_i, alpha, p);

          const uint4 vv = smem.m1.sh_v[r][lane];
          acc[0] = fmaf(acc[0], alpha, p * bf16_lo_f32(vv.x));
          acc[1] = fmaf(acc[1], alpha, p * bf16_hi_f32(vv.x));
          acc[2] = fmaf(acc[2], alpha, p * bf16_lo_f32(vv.y));
          acc[3] = fmaf(acc[3], alpha, p * bf16_hi_f32(vv.y));
          acc[4] = fmaf(acc[4], alpha, p * bf16_lo_f32(vv.z));
          acc[5] = fmaf(acc[5], alpha, p * bf16_hi_f32(vv.z));
          acc[6] = fmaf(acc[6], alpha, p * bf16_lo_f32(vv.w));
          acc[7] = fmaf(acc[7], alpha, p * bf16_hi_f32(vv.w));
          m_i = m_new;
        }
      }
      __syncthreads();
    }

    if (active_q) {
      if (write_splits) {
        if (lane == 0) {
          split_m[split_idx] = m_i;
          split_l[split_idx] = l_i;
        }
        float* o_dst = split_o + split_idx * Q38_ATTN_D + lane * 8;
        *reinterpret_cast<float4*>(o_dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(o_dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
      }
      if (num_splits == 1 && out != nullptr) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const size_t out_off = static_cast<size_t>(qh) * Q38_ATTN_D + lane * 8;
        uint4 out_vec;
        if (gate != nullptr) {
          const uint4 gv = *reinterpret_cast<const uint4*>(gate + out_off);
          out_vec.x = pack_bf16x2_rn(
              (acc[0] * inv_l) * sigmoid_f32(bf16_lo_f32(gv.x)),
              (acc[1] * inv_l) * sigmoid_f32(bf16_hi_f32(gv.x)));
          out_vec.y = pack_bf16x2_rn(
              (acc[2] * inv_l) * sigmoid_f32(bf16_lo_f32(gv.y)),
              (acc[3] * inv_l) * sigmoid_f32(bf16_hi_f32(gv.y)));
          out_vec.z = pack_bf16x2_rn(
              (acc[4] * inv_l) * sigmoid_f32(bf16_lo_f32(gv.z)),
              (acc[5] * inv_l) * sigmoid_f32(bf16_hi_f32(gv.z)));
          out_vec.w = pack_bf16x2_rn(
              (acc[6] * inv_l) * sigmoid_f32(bf16_lo_f32(gv.w)),
              (acc[7] * inv_l) * sigmoid_f32(bf16_hi_f32(gv.w)));
        } else {
          out_vec.x = pack_bf16x2_rn(acc[0] * inv_l, acc[1] * inv_l);
          out_vec.y = pack_bf16x2_rn(acc[2] * inv_l, acc[3] * inv_l);
          out_vec.z = pack_bf16x2_rn(acc[4] * inv_l, acc[5] * inv_l);
          out_vec.w = pack_bf16x2_rn(acc[6] * inv_l, acc[7] * inv_l);
        }
        *reinterpret_cast<uint4*>(out + out_off) = out_vec;
      }
    }
    return;
  }

  // -------------------------------------------------------------------------
  // Multi-token path (M >= 2, e.g. DFlash2 verify M=8):
  //   SM80 BF16 Tensor-Core single-pass Split-KV GQA packing up to 8 tokens x
  //   6 Q-heads = 48 query rows per KV pass (1x HBM KV reads instead of 8x!).
  // -------------------------------------------------------------------------
  const int group = lane >> 2;    // 0..7
  const int tid_in_g = lane & 3;  // 0..3
  const int ld_mat = lane >> 3;   // 0..3
  const int ld_row = lane & 7;    // 0..7

  for (int m0 = 0; m0 < M; m0 += 8) {
    const int m_cnt = (M - m0 < 8) ? (M - m0) : 8;
    const int num_rows = m_cnt * Q38_ATTN_GROUP;  // 6 .. 48

    int kv_len_max = base_pos + (m0 + m_cnt - 1) + 1;
    if (kv_len_max < 0) kv_len_max = 0;
    if (kv_len_max > max_ctx) kv_len_max = max_ctx;

    const int chunk = (kv_len_max + num_splits - 1) / num_splits;
    const int s_begin = split * chunk;
    const int s_end = (s_begin + chunk < kv_len_max) ? (s_begin + chunk) : kv_len_max;

    if (s_begin >= s_end) {
      for (int r = 0; r < num_rows; ++r) {
        const int lm = r / Q38_ATTN_GROUP;
        const int g = r - lm * Q38_ATTN_GROUP;
        const int m_idx = m0 + lm;
        const int qh = kvh * Q38_ATTN_GROUP + g;
        const size_t head_off = static_cast<size_t>(m_idx) * Q38_ATTN_NQ + qh;
        if (write_splits) {
          const size_t s_idx = head_off * static_cast<size_t>(num_splits) + split;
          if (tid == 0) {
            split_m[s_idx] = -INFINITY;
            split_l[s_idx] = 0.0f;
          }
          split_o[s_idx * Q38_ATTN_D + tid] = 0.0f;
        }
        if (num_splits == 1 && out != nullptr) {
          out[head_off * Q38_ATTN_D + tid] = f32_to_bf16(0.0f);
        }
      }
      continue;
    }

    // Precompute causal bound per packed row and load Q[num_rows, 256] into sh_q.
    if (tid < 48) {
      smem.tc.sh_qpos[tid] = (tid < num_rows) ? (base_pos + m0 + (tid / Q38_ATTN_GROUP)) : -1;
    }
#pragma unroll
    for (int it = 0; it < 6; ++it) {
      const int r = warp_id * 6 + it;
      uint4 qv = make_uint4(0u, 0u, 0u, 0u);
      if (r < num_rows) {
        const int lm = r / Q38_ATTN_GROUP;
        const int g = r - lm * Q38_ATTN_GROUP;
        const int qh = kvh * Q38_ATTN_GROUP + g;
        const size_t q_row = (static_cast<size_t>(m0 + lm) * Q38_ATTN_NQ + qh) * Q38_ATTN_D;
        qv = __ldg(reinterpret_cast<const uint4*>(q + q_row) + lane);
      }
      *reinterpret_cast<uint4*>(
          &smem.tc.sh_q[r * Q38_ATTN_D + swz_bf16_c8<256>(r, lane) * 8]) = qv;
    }

    // O accumulator: each warp owns 48 Q-rows (3 M-tiles) x 32 D-cols (4 N-tiles).
    float o_acc[3][4][4] = {};

    // Online softmax state (natural-log domain to match q38_gqa_gated_decode_merge).
    // Owned by warps 0..2 (mq = warp_id -> rows mq*16+group and mq*16+group+8).
    float m_i0 = -INFINITY;
    float m_i1 = -INFINITY;
    float l_i0 = 0.0f;
    float l_i1 = 0.0f;

    __syncthreads();

    for (int k0 = s_begin; k0 < s_end; k0 += 32) {
      const int tile_n = (s_end - k0 < 32) ? (s_end - k0) : 32;
      const bool full_valid = (tile_n == 32) && (k0 + 31 <= base_pos + m0);

      // Step 1: Load K[tile_n, 256] into sh_kv (all 8 warps, 4 rows/warp).
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int r = warp_id * 4 + it;
        q38_stage_row(smem.tc.sh_kv, k_cache, r, r < tile_n, k0 + r, Q38_ATTN_NKV, kvh, lane);
      }
      __syncthreads();

      // Step 2: S[48, 32] = Q[48, 256] @ K[32, 256]^T across warps 0..5.
      //   Warps 0..2: mq = warp_id, nk = 0 (KV cols 0..15, kept in regs s_acc).
      //   Warps 3..5: mq = warp_id - 3, nk = 1 (KV cols 16..31, written to sh_s[mq]).
      float s_acc[2][4] = {};
      if (warp_id < 6) {
        const int mq = (warp_id < 3) ? warp_id : (warp_id - 3);
        const int nk = (warp_id < 3) ? 0 : 1;
        if (mq * 16 < num_rows) {
          const int a_row = mq * 16 + (ld_mat & 1) * 8 + ld_row;
          const int b_row = nk * 16 + (ld_mat >> 1) * 8 + ld_row;
#pragma unroll 1
          for (int kt = 0; kt < 16; ++kt) {
            const int a_c8 = kt * 2 + (ld_mat >> 1);
            uint32_t a_f[4];
            ldmatrix_x4(
                a_f[0], a_f[1], a_f[2], a_f[3],
                smem_u32(&smem.tc.sh_q[a_row * Q38_ATTN_D + swz_bf16_c8<256>(a_row, a_c8) * 8]));

            const int b_c8 = kt * 2 + (ld_mat & 1);
            uint32_t b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4(
                b0_0, b1_0, b0_1, b1_1,
                smem_u32(&smem.tc.sh_kv[b_row * Q38_ATTN_D + swz_bf16_c8<256>(b_row, b_c8) * 8]));

            mma_m16n8k16_bf16(s_acc[0], a_f, b0_0, b1_0);
            mma_m16n8k16_bf16(s_acc[1], a_f, b0_1, b1_1);
          }
        }
        if (nk == 1) {
          float* s_dst = smem.tc.sh_s[mq];
          const int lr0 = group;
          const int lr1 = group + 8;
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const int sc = (nt ^ ((lr0 >> 1) & 1)) * 8 + tid_in_g * 2;
            *reinterpret_cast<float2*>(&s_dst[lr0 * 16 + sc]) =
                make_float2(s_acc[nt][0], s_acc[nt][1]);
            *reinterpret_cast<float2*>(&s_dst[lr1 * 16 + sc]) =
                make_float2(s_acc[nt][2], s_acc[nt][3]);
          }
        }
      }
      __syncthreads();

      // Step 3 (OVERLAPPED):
      //   - Warps 0..2: online softmax on S[mq*16..+15, 0..31] -> sh_p, sh_alpha.
      //   - Warps 3..7: cooperatively load V[tile_n, 256] -> sh_kv (hiding LDG latency).
      if (warp_id < 3) {
        const int mq = warp_id;
        const int lr0 = group;
        const int lr1 = group + 8;
        const int r0 = mq * 16 + lr0;
        const int r1 = mq * 16 + lr1;
        const int qpos0 = smem.tc.sh_qpos[r0];
        const int qpos1 = smem.tc.sh_qpos[r1];

        float s4[4][4];
        s4[0][0] = s_acc[0][0]; s4[0][1] = s_acc[0][1];
        s4[0][2] = s_acc[0][2]; s4[0][3] = s_acc[0][3];
        s4[1][0] = s_acc[1][0]; s4[1][1] = s_acc[1][1];
        s4[1][2] = s_acc[1][2]; s4[1][3] = s_acc[1][3];

        const float* s_src = smem.tc.sh_s[mq];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int sc = (nt ^ ((lr0 >> 1) & 1)) * 8 + tid_in_g * 2;
          const float2 p0 = *reinterpret_cast<const float2*>(&s_src[lr0 * 16 + sc]);
          const float2 p1 = *reinterpret_cast<const float2*>(&s_src[lr1 * 16 + sc]);
          s4[2 + nt][0] = p0.x;
          s4[2 + nt][1] = p0.y;
          s4[2 + nt][2] = p1.x;
          s4[2 + nt][3] = p1.y;
        }

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          q38_scale_scores(s4[nt], Q38_ATTN_SCALE, full_valid, nt * 8 + tid_in_g * 2, tile_n, k0, qpos0, qpos1);
        }

        q38_softmax_step<false>(s4, full_valid, r0, r1, tid_in_g, m_i0, m_i1, l_i0, l_i1, smem.tc.sh_p, smem.tc.sh_alpha);
      } else {
        const int v_warp = warp_id - 3;  // 0..4
        for (int r = v_warp; r < 32; r += 5) {
          q38_stage_row(smem.tc.sh_kv, v_cache, r, r < tile_n, k0 + r, Q38_ATTN_NKV, kvh, lane);
        }
      }
      __syncthreads();

      // Step 4: Rescale o_acc and accumulate O[48, 256] += P[48, 32] @ V[32, 256] (all 8 warps).
#pragma unroll
      for (int mq = 0; mq < 3; ++mq) {
        if (mq * 16 < num_rows) {
          const float a0 = smem.tc.sh_alpha[mq * 16 + group];
          const float a1 = smem.tc.sh_alpha[mq * 16 + group + 8];
          scale_rows(o_acc[mq], a0, a1);
        }
      }

#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const int v_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
        uint32_t b0_0[2], b1_0[2], b0_1[2], b1_1[2];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int v_c8 = warp_id * 4 + np * 2 + (ld_mat >> 1);
          ldmatrix_x4_trans(
              b0_0[np], b1_0[np], b0_1[np], b1_1[np],
              smem_u32(&smem.tc.sh_kv[v_row * Q38_ATTN_D + swz_bf16_c8<256>(v_row, v_c8) * 8]));
        }
#pragma unroll
        for (int mq = 0; mq < 3; ++mq) {
          if (mq * 16 < num_rows) {
            const int p_row = mq * 16 + (ld_mat & 1) * 8 + ld_row;
            const int p_c8 = kt * 2 + (ld_mat >> 1);
            uint32_t a_f[4];
            ldmatrix_x4(
                a_f[0], a_f[1], a_f[2], a_f[3],
                smem_u32(&smem.tc.sh_p[p_row * 32 + swz_bf16_c8<32>(p_row, p_c8) * 8]));

            mma_m16n8k16_bf16(o_acc[mq][0], a_f, b0_0[0], b1_0[0]);
            mma_m16n8k16_bf16(o_acc[mq][1], a_f, b0_1[0], b1_1[0]);
            mma_m16n8k16_bf16(o_acc[mq][2], a_f, b0_0[1], b1_0[1]);
            mma_m16n8k16_bf16(o_acc[mq][3], a_f, b0_1[1], b1_1[1]);
          }
        }
      }
      __syncthreads();
    }

    // Step 5: Store final split_m / split_l / split_o (and direct out when num_splits == 1).
    if (warp_id < 3 && tid_in_g == 0) {
      const int r0 = warp_id * 16 + group;
      const int r1 = r0 + 8;
      smem.tc.sh_m[r0] = m_i0;
      smem.tc.sh_m[r1] = m_i1;
      smem.tc.sh_l[r0] = l_i0;
      smem.tc.sh_l[r1] = l_i1;
    }
    __syncthreads();

    if (write_splits && tid < num_rows) {
      const int lm = tid / Q38_ATTN_GROUP;
      const int g = tid - lm * Q38_ATTN_GROUP;
      const int qh = kvh * Q38_ATTN_GROUP + g;
      const size_t s_idx =
          (static_cast<size_t>(m0 + lm) * Q38_ATTN_NQ + qh) * static_cast<size_t>(num_splits) + split;
      split_m[s_idx] = smem.tc.sh_m[tid];
      split_l[s_idx] = smem.tc.sh_l[tid];
    }

    const int d_col0 = warp_id * 32 + tid_in_g * 2;
#pragma unroll
    for (int mq = 0; mq < 3; ++mq) {
#pragma unroll
      for (int c = 0; c < 4; c += 2) {
        const int r = mq * 16 + group + c * 4;
        if (r >= num_rows) continue;
        const int lm = r / Q38_ATTN_GROUP;
        const int g = r - lm * Q38_ATTN_GROUP;
        const int qh = kvh * Q38_ATTN_GROUP + g;
        const size_t head_off = static_cast<size_t>(m0 + lm) * Q38_ATTN_NQ + qh;
        if (write_splits) {
          const size_t s_idx = head_off * static_cast<size_t>(num_splits) + split;
          float* o_dst = split_o + s_idx * Q38_ATTN_D + d_col0;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            *reinterpret_cast<float2*>(o_dst + nt * 8) =
                make_float2(o_acc[mq][nt][c], o_acc[mq][nt][c + 1]);
          }
        }
        if (num_splits == 1 && out != nullptr) {
          const float l = smem.tc.sh_l[r];
          const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
          const size_t out_base = head_off * Q38_ATTN_D + d_col0;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            float v0 = o_acc[mq][nt][c] * inv_l;
            float v1 = o_acc[mq][nt][c + 1] * inv_l;
            if (gate != nullptr) {
              const uint32_t gp = *reinterpret_cast<const uint32_t*>(gate + out_base + nt * 8);
              v0 *= sigmoid_f32(bf16_lo_f32(gp));
              v1 *= sigmoid_f32(bf16_hi_f32(gp));
            }
            *reinterpret_cast<uint32_t*>(out + out_base + nt * 8) = pack_bf16x2_rn(v0, v1);
          }
        }
      }
    }

    if (m0 + 8 < M) {
      __syncthreads();
    }
  }
}

// ============================================================================
// 9b. q38_gqa_gated_decode_merge
//     Grid: (24, M, 1), Block: (256, 1, 1)
//     Merges split_m / split_l / split_o across num_splits and applies fused
//     sigmoid(gate) epilogue -> out [M, 24, 256] BF16.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void q38_gqa_gated_decode_merge(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int M,
    int num_splits) {
  const int qh = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);  // 0..255
  if (qh >= Q38_ATTN_NQ || m >= M || d >= Q38_ATTN_D || num_splits <= 0) {
    return;
  }

  const size_t head_base = static_cast<size_t>(m) * Q38_ATTN_NQ + qh;
  const size_t split_base = head_base * static_cast<size_t>(num_splits);
  const float* m_row = split_m + split_base;
  const float* l_row = split_l + split_base;
  const float* o_base = split_o + split_base * Q38_ATTN_D + d;

  float m_global = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    m_global = fmaxf(m_global, m_row[s]);
  }

  const size_t out_idx = head_base * Q38_ATTN_D + d;
  if (m_global == -INFINITY) {
    out[out_idx] = f32_to_bf16(0.0f);
    return;
  }

  float denom = 0.0f;
  float acc = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float ms = m_row[s];
    const float ls = l_row[s];
    if (ls > 0.0f && ms != -INFINITY) {
      const float w = expf(ms - m_global);
      denom = fmaf(w, ls, denom);
      acc = fmaf(w, o_base[static_cast<size_t>(s) * Q38_ATTN_D], acc);
    }
  }

  const float o_val = (denom > 0.0f) ? (acc / denom) : 0.0f;
  const float g_val = (gate != nullptr) ? sigmoid_f32(bf16_to_f32(gate[out_idx])) : 1.0f;
  out[out_idx] = f32_to_bf16(o_val * g_val);
}

// ============================================================================
// 10. q38_gqa_gated_prefill
//     Grid: (ceil(T / 32), 24, 1), Block: (256, 1, 1) [2 Q-warps x 4 D-warps]
//     SM80 BF16 Tensor-Core FlashAttention-2 (mma.m16n8k16 + ldmatrix.x4/.trans)
//     for n_q=24, n_kv=4, head_dim=256, scale=0.0625f, causal (kv_pos <= pos_start + t),
//     with fused sigmoid(gate) epilogue.
//     Br=32, Bc=32; Q stays resident in q_frag[4][4] regs; sh_kv (16 KiB) is
//     reused for Q -> K -> V -> gate/out with overlapped softmax + V-load
//     (30,976 B static SMEM <= 48 KiB, ~92 regs/thread, 0 B spills).
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void q38_gqa_gated_prefill(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int pos_start,
    int T,
    int max_ctx) {
  const int q_tile = static_cast<int>(blockIdx.x);
  const int qh = static_cast<int>(blockIdx.y);
  if (qh >= Q38_ATTN_NQ || T <= 0 || max_ctx <= 0) {
    return;
  }

  constexpr int BR = 32;
  constexpr int BC = 32;
  const int t0 = q_tile * BR;
  if (t0 >= T) {
    return;
  }

  const int kvh = qh / Q38_ATTN_GROUP;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;   // 0..7
  const int lane = tid & 31;      // 0..31
  const int wq = warp_id >> 2;    // 0..1 -> 16 Q rows [wq*16 .. wq*16+15]
  const int wd = warp_id & 3;     // 0..3 -> 64 D cols [wd*64 .. wd*64+63]
  const int group = lane >> 2;    // 0..7
  const int tid_in_g = lane & 3;  // 0..3
  const int ld_mat = lane >> 3;   // 0..3
  const int ld_row = lane & 7;    // 0..7

  const int last_t = (t0 + BR - 1 < T) ? (t0 + BR - 1) : (T - 1);
  int max_k_pos = pos_start + last_t;
  if (max_k_pos >= max_ctx) max_k_pos = max_ctx - 1;

  __shared__ Q38GqaPrefillSmem smem;

  // Step 0: Stage Q[32, 256] into sh_kv, then load into warp-resident q_frag[4][4] regs.
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = warp_id * 4 + it;
    q38_stage_row(smem.sh_kv, q, r, t0 + r < T, t0 + r, Q38_ATTN_NQ, qh, lane);
  }
  __syncthreads();

  uint32_t q_frag[4][4];
  dsplit_load_q<256>(q_frag, smem.sh_kv, wq * 16, wd, ld_mat, ld_row);
  __syncthreads();

  // Initialize O accumulator: 16 Q rows x 64 D cols (8 N-tiles of 8 cols = 32 FP32 regs/thread).
  float o_acc[8][4] = {};

  // Online softmax state (log2-scaled domain, owned by wd == 0 warps).
  float m_i0 = -INFINITY;
  float m_i1 = -INFINITY;
  float l_i0 = 0.0f;
  float l_i1 = 0.0f;

  // Main KV tile loop (causally skips all KV tiles strictly beyond max_k_pos).
  for (int k0 = 0; k0 <= max_k_pos; k0 += BC) {
    const int tile_n = (max_k_pos - k0 + 1 < BC) ? (max_k_pos - k0 + 1) : BC;
    const bool full_valid = (tile_n == BC) && (k0 + BC - 1 <= pos_start + t0);

    // Step 1: Load K[tile_n, 256] into sh_kv (all 8 warps, 4 rows/warp).
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = warp_id * 4 + it;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      if (r < tile_n) {
        const size_t kv_row = (static_cast<size_t>(k0 + r) * Q38_ATTN_NKV + kvh) * Q38_ATTN_D;
        kv = __ldg(reinterpret_cast<const uint4*>(k_cache + kv_row) + lane);
      }
      *reinterpret_cast<uint4*>(
          &smem.sh_kv[r * Q38_ATTN_D + swz_bf16_c8<256>(r, lane) * 8]) = kv;
    }
    __syncthreads();

    // Step 2: S_wd[16, 32] = Q_reg[16, 64] @ K[32, 64]^T across all 8 warps.
    float s_acc[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}};
    dsplit_scores<256>(s_acc, q_frag, smem.sh_kv, wd, ld_mat, ld_row);

    if (wd > 0) dsplit_store_partial(smem.sh_s[wq][wd - 1], s_acc, group, tid_in_g);
    __syncthreads();

    // Step 3 (OVERLAPPED):
    //   - wd == 0 (2 warps): reduce D-partials, causal mask + online softmax -> sh_p, sh_alpha.
    //   - wd > 0  (6 warps): load V[tile_n, 256] into sh_kv (hiding V LDG latency).
    if (wd == 0) {
      const int lr0 = group;
      const int lr1 = group + 8;
      const int r0 = wq * 16 + lr0;
      const int r1 = wq * 16 + lr1;
      const int q_pos0 = pos_start + t0 + r0;
      const int q_pos1 = pos_start + t0 + r1;

#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int sc = (nt ^ (lr0 & 3)) * 8 + tid_in_g * 2;
#pragma unroll
        for (int slot = 0; slot < 3; ++slot) {
          const float2 p0 = *reinterpret_cast<const float2*>(&smem.sh_s[wq][slot][lr0 * BC + sc]);
          const float2 p1 = *reinterpret_cast<const float2*>(&smem.sh_s[wq][slot][lr1 * BC + sc]);
          s_acc[nt][0] += p0.x;
          s_acc[nt][1] += p0.y;
          s_acc[nt][2] += p1.x;
          s_acc[nt][3] += p1.y;
        }
        q38_scale_scores(s_acc[nt], Q38_ATTN_SCALE_LOG2E, full_valid, nt * 8 + tid_in_g * 2, tile_n, k0, q_pos0, q_pos1);
      }

      q38_softmax_step<true>(s_acc, full_valid, r0, r1, tid_in_g, m_i0, m_i1, l_i0, l_i1, smem.sh_p, smem.sh_alpha);
    } else {
      const int v_warp = wq * 3 + (wd - 1);  // 0..5
      for (int r = v_warp; r < BC; r += 6) {
        q38_stage_row(smem.sh_kv, v_cache, r, r < tile_n, k0 + r, Q38_ATTN_NKV, kvh, lane);
      }
    }
    __syncthreads();

    // Step 4: Rescale o_acc and accumulate O[16, 64] += P[16, 32] @ V[32, 64] (all 8 warps).
    {
      const float a0 = smem.sh_alpha[wq * 16 + group];
      const float a1 = smem.sh_alpha[wq * 16 + group + 8];
      scale_rows(o_acc, a0, a1);
    }

    dsplit_values<256>(o_acc, smem.sh_p, smem.sh_kv, wq * 16, wd, ld_mat, ld_row);
    __syncthreads();
  }

  // Step 5: Final normalization + fused sigmoid(gate) epilogue via sh_kv -> coalesced uint4 out.
  if (wd == 0 && tid_in_g == 0) {
    smem.sh_inv_l[wq * 16 + group] = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    smem.sh_inv_l[wq * 16 + group + 8] = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
  }
  if (gate != nullptr) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = warp_id * 4 + it;
      q38_stage_row(smem.sh_kv, gate, r, t0 + r < T, t0 + r, Q38_ATTN_NQ, qh, lane);
    }
  }
  __syncthreads();

  {
    const int r0 = wq * 16 + group;
    const int r1 = r0 + 8;
    const float inv_l0 = smem.sh_inv_l[r0];
    const float inv_l1 = smem.sh_inv_l[r1];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c8 = wd * 8 + nt;
      const int sc0 = swz_bf16_c8<256>(r0, c8) * 8 + tid_in_g * 2;
      const int sc1 = swz_bf16_c8<256>(r1, c8) * 8 + tid_in_g * 2;
      float v00 = o_acc[nt][0] * inv_l0;
      float v01 = o_acc[nt][1] * inv_l0;
      float v10 = o_acc[nt][2] * inv_l1;
      float v11 = o_acc[nt][3] * inv_l1;
      if (gate != nullptr) {
        const uint32_t gp0 = *reinterpret_cast<const uint32_t*>(&smem.sh_kv[r0 * Q38_ATTN_D + sc0]);
        const uint32_t gp1 = *reinterpret_cast<const uint32_t*>(&smem.sh_kv[r1 * Q38_ATTN_D + sc1]);
        v00 *= sigmoid_f32(bf16_lo_f32(gp0));
        v01 *= sigmoid_f32(bf16_hi_f32(gp0));
        v10 *= sigmoid_f32(bf16_lo_f32(gp1));
        v11 *= sigmoid_f32(bf16_hi_f32(gp1));
      }
      *reinterpret_cast<uint32_t*>(&smem.sh_kv[r0 * Q38_ATTN_D + sc0]) = pack_bf16x2_rn(v00, v01);
      *reinterpret_cast<uint32_t*>(&smem.sh_kv[r1 * Q38_ATTN_D + sc1]) = pack_bf16x2_rn(v10, v11);
    }
  }
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = warp_id * 4 + it;
    if (t0 + r < T) {
      const size_t out_row = (static_cast<size_t>(t0 + r) * Q38_ATTN_NQ + qh) * Q38_ATTN_D;
      const uint4 ov = *reinterpret_cast<const uint4*>(
          &smem.sh_kv[r * Q38_ATTN_D + swz_bf16_c8<256>(r, lane) * 8]);
      *reinterpret_cast<uint4*>(out + out_row + lane * 8) = ov;
    }
  }
}

// ============================================================================
// 11. q38_swiglu_bf16
//     Grid: (ceil(n_elems / 2048), 1, 1), Block: (256, 1, 1) [grid-stride safe]
//     out[i] = bf16(silu(gate[i]) * up[i])
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void q38_swiglu_bf16(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int n_elems) {
  swiglu_elems_bf16(gate, up, out, n_elems);
}

// ============================================================================
// 12. q38_dflash2_concat_taps
//     Grid: (M, 5, 1) [or (M, 1, 1)], Block: (256, 1, 1)
//     Concatenates 5 taps [M, H] BF16 -> out [M, 5 * H] BF16.
// ============================================================================
extern "C" __global__ __launch_bounds__(512)
void q38_dflash2_concat_taps(
    const __nv_bfloat16* __restrict__ t0,
    const __nv_bfloat16* __restrict__ t1,
    const __nv_bfloat16* __restrict__ t2,
    const __nv_bfloat16* __restrict__ t3,
    const __nv_bfloat16* __restrict__ t4,
    __nv_bfloat16* __restrict__ out,
    int M,
    int H) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || H <= 0) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);

  const int tap_start = (gridDim.y >= 5u) ? static_cast<int>(blockIdx.y) : 0;
  const int tap_end = (gridDim.y >= 5u) ? (tap_start + 1) : 5;
  if (tap_start >= 5) {
    return;
  }

  for (int tap = tap_start; tap < tap_end; ++tap) {
    const __nv_bfloat16* base = (tap == 0) ? t0 : (tap == 1) ? t1 : (tap == 2) ? t2 : (tap == 3) ? t3 : t4;
    const __nv_bfloat16* src = base + static_cast<size_t>(m) * H;
    __nv_bfloat16* dst = out + (static_cast<size_t>(m) * 5 + tap) * H;

    if (((H & 7) == 0) && is_aligned_16(src) && is_aligned_16(dst)) {
      const uint4* s4 = reinterpret_cast<const uint4*>(src);
      uint4* d4 = reinterpret_cast<uint4*>(dst);
      const int n_vec = H >> 3;
      for (int i = tid; i < n_vec; i += bdim) {
        d4[i] = s4[i];
      }
    } else {
      for (int h = tid; h < H; h += bdim) {
        dst[h] = src[h];
      }
    }
  }
}

// ============================================================================
// 13. q38_dflash2_conv_side
//     Grid: (M, 1, 1), Block: (256, 1, 1) [supports blockDim 32..512]
//     DFlashGroupedConv (conv_kernel_size=2, conv_group_size=16) for side 0 or 1:
//       base_k: [2(side), 2(tap), H] BF16
//       coef:   [M, 2(side), 2(tap), H / 16] BF16
//       y[m, h] = (base[side, 0, h] + coef[m, side, 0, h/16]) * x[m, h]
//               + (m > 0 ? (base[side, 1, h] + coef[m, side, 1, h/16]) * x[m-1, h] : 0)
//     If add_residual != 0 && residual != nullptr:
//       out[m, h] = bf16(residual[m, h] + bf16(y[m, h]))  [safe if out == residual]
// ============================================================================
extern "C" __global__ __launch_bounds__(512)
void q38_dflash2_conv_side(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_k,
    const __nv_bfloat16* __restrict__ coef,
    __nv_bfloat16* out,
    int M,
    int H,
    int side,
    int add_residual,
    const __nv_bfloat16* residual) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || H <= 0) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const int num_groups = H / Q38_DF_CONV_GROUP;
  const int side_clamped = (side != 0) ? 1 : 0;
  const bool has_prev = (m > 0);
  const bool do_res = (add_residual != 0 && residual != nullptr);

  const __nv_bfloat16* x0_row = x + static_cast<size_t>(m) * H;
  const __nv_bfloat16* x1_row = has_prev ? (x + static_cast<size_t>(m - 1) * H) : nullptr;
  const __nv_bfloat16* b0_row = base_k + (static_cast<size_t>(side_clamped) * 2) * H;
  const __nv_bfloat16* b1_row = b0_row + H;
  const __nv_bfloat16* coef_side =
      coef + (static_cast<size_t>(m) * 4 + static_cast<size_t>(side_clamped) * 2) * num_groups;
  __nv_bfloat16* out_row = out + static_cast<size_t>(m) * H;
  const __nv_bfloat16* res_row = do_res ? (residual + static_cast<size_t>(m) * H) : nullptr;

  const bool use_vec8 =
      ((H & 15) == 0) && is_aligned_16(x0_row) && is_aligned_16(b0_row) &&
      is_aligned_16(out_row) && (!do_res || is_aligned_16(res_row));

  if (use_vec8) {
    const int n_vec = H >> 3;  // 8 channels per uint4; group=16 -> all 8 in same group!
    const uint4* x0v = reinterpret_cast<const uint4*>(x0_row);
    const uint4* x1v = has_prev ? reinterpret_cast<const uint4*>(x1_row) : nullptr;
    const uint4* b0v = reinterpret_cast<const uint4*>(b0_row);
    const uint4* b1v = reinterpret_cast<const uint4*>(b1_row);
    uint4* ov = reinterpret_cast<uint4*>(out_row);
    const uint4* rv = do_res ? reinterpret_cast<const uint4*>(res_row) : nullptr;

    for (int i = tid; i < n_vec; i += bdim) {
      const int grp = i >> 1;
      const float d0 = bf16_to_f32(coef_side[grp]);
      const float d1 = has_prev ? bf16_to_f32(coef_side[num_groups + grp]) : 0.0f;

      const uint4 x0_8 = x0v[i];
      const uint4 b0_8 = b0v[i];
      const uint4 x1_8 = has_prev ? x1v[i] : make_uint4(0u, 0u, 0u, 0u);
      const uint4 b1_8 = has_prev ? b1v[i] : make_uint4(0u, 0u, 0u, 0u);

      uint4 c8 = make_uint4(
          gconv_pair_bf16(x0_8.x, b0_8.x, d0, has_prev, x1_8.x, b1_8.x, d1),
          gconv_pair_bf16(x0_8.y, b0_8.y, d0, has_prev, x1_8.y, b1_8.y, d1),
          gconv_pair_bf16(x0_8.z, b0_8.z, d0, has_prev, x1_8.z, b1_8.z, d1),
          gconv_pair_bf16(x0_8.w, b0_8.w, d0, has_prev, x1_8.w, b1_8.w, d1));

      if (do_res) {
        const uint4 r8 = rv[i];
        c8 = add_vec8_bf16(r8, c8);
      }
      ov[i] = c8;
    }
  } else {
    for (int h = tid; h < H; h += bdim) {
      const int grp = h / Q38_DF_CONV_GROUP;
      const float d0 = bf16_to_f32(coef_side[grp]);
      float acc = (bf16_to_f32(b0_row[h]) + d0) * bf16_to_f32(x0_row[h]);
      if (has_prev) {
        const float d1 = bf16_to_f32(coef_side[num_groups + grp]);
        acc = fmaf(bf16_to_f32(b1_row[h]) + d1, bf16_to_f32(x1_row[h]), acc);
      }
      const __nv_bfloat16 c_bf16 = f32_to_bf16(acc);
      if (do_res) {
        out_row[h] = f32_to_bf16(bf16_to_f32(res_row[h]) + bf16_to_f32(c_bf16));
      } else {
        out_row[h] = c_bf16;
      }
    }
  }
}

// ============================================================================
// 14. q38_dflash2_qk_norm_rope_kv
//     Grid: (M, 40, 1), Block: (128, 1, 1)
//     blockIdx.y in 0..31 -> Q heads (plain RMSNorm + full NeoX RoPE, d=128)
//     blockIdx.y in 32..39 -> K heads (plain RMSNorm + full NeoX RoPE, d=128)
//                             + optional write to k_out and/or k_ring/v_ring.
// ============================================================================
extern "C" __global__ __launch_bounds__(128)
void q38_dflash2_qk_norm_rope_kv(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    int write_ring,
    const int* __restrict__ d_pos,
    int pos_offset,
    int M,
    int window,
    float rope_theta) {
  const int m = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);  // 0..127
  if (m >= M || head >= (Q38_DF_NQ + Q38_DF_NKV) || d >= Q38_DF_D) {
    return;
  }

  const bool is_q = (head < Q38_DF_NQ);
  if (is_q && (q_in == nullptr || q_out == nullptr)) {
    return;
  }
  if (!is_q && k_in == nullptr) {
    return;
  }

  const int base_pos = (d_pos != nullptr) ? *d_pos : pos_offset;
  const int pos = base_pos + m;
  const int warp_id = d >> 5;
  const int lane = d & 31;

  const __nv_bfloat16* src_ptr;
  const __nv_bfloat16* norm_w;
  if (is_q) {
    src_ptr = q_in + (static_cast<size_t>(m) * Q38_DF_NQ + head) * Q38_DF_D;
    norm_w = q_norm_w;
  } else {
    const int kvh = head - Q38_DF_NQ;
    src_ptr = k_in + (static_cast<size_t>(m) * Q38_DF_NKV + kvh) * Q38_DF_D;
    norm_w = k_norm_w;
  }

  const float x_val = bf16_to_f32(src_ptr[d]);

  __shared__ float s_warp[4];
  __shared__ float s_y[Q38_DF_D];

  const float total_sq = block_reduce_sum(x_val * x_val, s_warp, warp_id, lane, 4);
  const float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(Q38_DF_D)) + Q38_RMS_EPS);

  // Plain RMSNorm (NO +1) for DFlash2
  s_y[d] = (x_val * inv_rms) * bf16_to_f32(norm_w[d]);
  __syncthreads();

  const int pair = d & (Q38_DF_ROPE_HALF - 1);
  const bool is_hi = (d >= Q38_DF_ROPE_HALF);
  const float lo = s_y[pair];
  const float hi = s_y[pair + Q38_DF_ROPE_HALF];

  float c_val, s_val;
  rope_cos_sin_f64(pos, pair, Q38_DF_D, rope_theta, c_val, s_val);
  const float rotated = is_hi ? (hi * c_val + lo * s_val) : (lo * c_val - hi * s_val);
  const __nv_bfloat16 rot_bf16 = f32_to_bf16(rotated);

  if (is_q) {
    q_out[(static_cast<size_t>(m) * Q38_DF_NQ + head) * Q38_DF_D + d] = rot_bf16;
  } else {
    const int kvh = head - Q38_DF_NQ;
    const size_t kv_blk_off = (static_cast<size_t>(m) * Q38_DF_NKV + kvh) * Q38_DF_D + d;
    if (k_out != nullptr) {
      k_out[kv_blk_off] = rot_bf16;
    }
    if (write_ring != 0 && k_ring != nullptr && v_ring != nullptr && pos >= 0 && window > 0) {
      const int ring_pos = wrap_ring_pos(pos, window);
      const size_t ring_off =
          (static_cast<size_t>(ring_pos) * Q38_DF_NKV + kvh) * Q38_DF_D + d;
      k_ring[ring_off] = rot_bf16;
      if (v_in != nullptr) {
        v_ring[ring_off] = v_in[kv_blk_off];
      }
    }
  }
}

// ============================================================================
// 15. q38_dflash2_swa_attn
//     Grid: (M, 8, 1), Block: (128, 1, 1) [or (256, 1, 1)]
//     DFlash2 SWA-2048 ring KV + block self-attention (n_q=32, n_kv=8, group=4,
//     head_dim=128, scale=1/sqrt(128)).
//     Each CTA handles 1 (m, kv_head) across all 4 Q heads sharing kv_head,
//     staging KV_TILE=16 rows in 8 KiB SMEM for 4x HBM reuse.
//     Supports both non-causal (is_causal == 0, DFlash2 block-8) and causal.
// ============================================================================
extern "C" __global__ __launch_bounds__(256)
void q38_dflash2_swa_attn(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    __nv_bfloat16* __restrict__ out,
    const int* __restrict__ d_ctx_len,
    int ctx_len_val,
    int M,
    int window,
    int is_causal) {
  const int m = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  if (m >= M || kvh >= Q38_DF_NKV) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const int warp_id = tid >> 5;  // 0..3 compute the 4 Q heads in this GQA group
  const int lane = tid & 31;     // 0..31 -> 4 contiguous elems d = lane*4 .. lane*4+3
  const bool active_q = (warp_id < Q38_DF_GROUP);
  const int qh = kvh * Q38_DF_GROUP + warp_id;

  const int ctx_len_raw = (d_ctx_len != nullptr) ? *d_ctx_len : ctx_len_val;
  const int ctx_len = (ctx_len_raw > 0) ? ctx_len_raw : 0;
  const bool has_ring = (k_ring != nullptr && v_ring != nullptr && window > 0 && ctx_len > 0);

  int min_ctx_pos = 0;
  int vis_ctx = 0;
  if (has_ring) {
    const int q_pos = ctx_len + m;
    const int win_floor = q_pos - (window - 1);
    const int ring_floor = ctx_len - window;
    min_ctx_pos = (win_floor > ring_floor) ? win_floor : ring_floor;
    if (min_ctx_pos < 0) min_ctx_pos = 0;
    vis_ctx = (ctx_len > min_ctx_pos) ? (ctx_len - min_ctx_pos) : 0;
  }

  const bool has_blk = (k_blk != nullptr && v_blk != nullptr);
  const int vis_blk = has_blk ? ((is_causal != 0) ? (m + 1) : M) : 0;
  const int total_vis = vis_ctx + vis_blk;

  if (total_vis <= 0) {
    if (active_q) {
      const size_t out_off = (static_cast<size_t>(m) * Q38_DF_NQ + qh) * Q38_DF_D + lane * 4;
      store_f32x4_bf16(out + out_off, 0.0f, 0.0f, 0.0f, 0.0f);
    }
    return;
  }

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (active_q) {
    const float4 qv = load_bf16x4_f32(
        q + (static_cast<size_t>(m) * Q38_DF_NQ + qh) * Q38_DF_D + lane * 4);
    q0 = qv.x * Q38_DF_ATTN_SCALE;
    q1 = qv.y * Q38_DF_ATTN_SCALE;
    q2 = qv.z * Q38_DF_ATTN_SCALE;
    q3 = qv.w * Q38_DF_ATTN_SCALE;
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  constexpr int KV_TILE = 16;
  __shared__ __align__(16) uint2 sh_k[KV_TILE][32];  // 4 KiB (16 * 128 BF16)
  __shared__ __align__(16) uint2 sh_v[KV_TILE][32];  // 4 KiB (16 * 128 BF16)

  for (int idx0 = 0; idx0 < total_vis; idx0 += KV_TILE) {
    const int tile_n = (total_vis - idx0 < KV_TILE) ? (total_vis - idx0) : KV_TILE;
    const int total_vecs = tile_n * 16;  // 16 uint4s = 128 BF16s per row
    for (int i = tid; i < total_vecs; i += bdim) {
      const int r = i >> 4;
      const int c = i & 15;
      const int idx = idx0 + r;
      const __nv_bfloat16* k_src;
      const __nv_bfloat16* v_src;
      if (idx < vis_ctx) {
        const int k_pos = min_ctx_pos + idx;
        const int ring_pos = wrap_ring_pos(k_pos, window);
        const size_t off = (static_cast<size_t>(ring_pos) * Q38_DF_NKV + kvh) * Q38_DF_D;
        k_src = k_ring + off;
        v_src = v_ring + off;
      } else {
        const int j = idx - vis_ctx;
        const size_t off = (static_cast<size_t>(j) * Q38_DF_NKV + kvh) * Q38_DF_D;
        k_src = k_blk + off;
        v_src = v_blk + off;
      }
      reinterpret_cast<uint4*>(sh_k[r])[c] = __ldg(reinterpret_cast<const uint4*>(k_src) + c);
      reinterpret_cast<uint4*>(sh_v[r])[c] = __ldg(reinterpret_cast<const uint4*>(v_src) + c);
    }
    __syncthreads();

    if (active_q) {
      for (int r = 0; r < tile_n; ++r) {
        const uint2 kv = sh_k[r][lane];
        const float dot = fmaf(q0, bf16_lo_f32(kv.x),
                          fmaf(q1, bf16_hi_f32(kv.x),
                          fmaf(q2, bf16_lo_f32(kv.y),
                               q3 * bf16_hi_f32(kv.y))));
        const float score = warp_reduce_sum(dot);

        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = fmaf(l_i, alpha, p);

        const uint2 vv = sh_v[r][lane];
        acc0 = fmaf(acc0, alpha, p * bf16_lo_f32(vv.x));
        acc1 = fmaf(acc1, alpha, p * bf16_hi_f32(vv.x));
        acc2 = fmaf(acc2, alpha, p * bf16_lo_f32(vv.y));
        acc3 = fmaf(acc3, alpha, p * bf16_hi_f32(vv.y));
        m_i = m_new;
      }
    }
    __syncthreads();
  }

  if (active_q) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    const size_t out_off = (static_cast<size_t>(m) * Q38_DF_NQ + qh) * Q38_DF_D + lane * 4;
    store_f32x4_bf16(out + out_off, acc0 * inv_l, acc1 * inv_l, acc2 * inv_l, acc3 * inv_l);
  }
}
