// Native SM80 CUDA 50L ViT-G/14 Perception Encoder kernels for Muse Glimmer 1.5 30B NVFP4.
//
// Ten `extern "C" __global__` entry points in one SM80 cubin (`muse_vision.cubin`),
// CUDA 12.0+ compatible (no <cuda_fp8.h>), 0 B stack frame / 0 B local spills,
// <= 48 KiB static shared memory:
//   1. mg_vit_add_pos_emb_ij
//   2. mg_vit_layernorm_bf16
//   3. mg_vit_permute_gather
//   4. mg_vit_rope_2d_neox
//   5. mg_vit_attn_bf16
//   6. mg_mxfp8_dequant_bf16_2d
//   7. mg_vit_bias_gelu_exact
//   8. mg_vit_bias_add_residual
//   9. mg_vit_add_bias
//  10. mg_vit_pixel_shuffle_channel_major

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

__device__ __forceinline__ float ldg_bf16_to_f32(const __nv_bfloat16* p) {
  const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
  return bf16_bits_to_f32(bits);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
  return __float2bfloat16_rn(v);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
  const __nv_bfloat16 b = __float2bfloat16_rn(v);
  return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float mul_rn_f32(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* sh_warp) {
  v = warp_reduce_sum(v);
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) {
    sh_warp[wid] = v;
  }
  __syncthreads();
  float total = (threadIdx.x < 8) ? sh_warp[threadIdx.x] : 0.0f;
  if (wid == 0) {
    total = warp_reduce_sum(total);
    if (lane == 0) {
      sh_warp[0] = total;
    }
  }
  __syncthreads();
  return sh_warp[0];
}

// Exact OCP FP8 E4M3FN -> FP32 (no <cuda_fp8.h>).
//   0x7F / 0xFF : NaN
//   exp == 0    : (-1)^s * (m / 8) * 2^-6  (signed zero when m == 0)
//   exp >= 1    : (-1)^s * (1 + m / 8) * 2^(exp - 7)
__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b) {
  const uint32_t sign_bit = static_cast<uint32_t>(b & 0x80u) << 24;
  const uint32_t abs_b = static_cast<uint32_t>(b & 0x7Fu);
  if (abs_b == 0x7Fu) {
    return __uint_as_float(sign_bit | 0x7FC00000u);
  }
  const uint32_t exp = abs_b >> 3;
  const uint32_t mant = abs_b & 0x7u;
  if (exp == 0u) {
    if (mant == 0u) {
      return __uint_as_float(sign_bit);
    }
    const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
    return sign_bit ? -mag : mag;
  }
  const uint32_t f32_bits = sign_bit | ((exp + 120u) << 23) | (mant << 20);
  return __uint_as_float(f32_bits);
}

// Exact OCP UE8M0 -> FP32.
//   u == 0      : 2^-127 = __uint_as_float(0x00400000u)
//   1..254      : 2^(u - 127) = __uint_as_float(u << 23)
//   u == 255    : NaN
__device__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
  if (u == 0u) {
    return __uint_as_float(0x00400000u);
  }
  if (u == 255u) {
    return __uint_as_float(0x7FC00000u);
  }
  return __uint_as_float(static_cast<uint32_t>(u) << 23);
}

}  // namespace

// 1. Exact zero-padded bilinear 2D positional embedding add
//    (align_corners=False, padding_mode="zeros", use_ij_pos_encoding=true).
//    Grid: (grid_h * grid_w, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void mg_vit_add_pos_emb_ij(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ pos_table,
    int grid_h,
    int grid_w,
    int pos_h,
    int pos_w,
    int D) {
  const int patch = blockIdx.x;
  if (patch >= grid_h * grid_w || grid_h <= 0 || grid_w <= 0 || pos_h <= 0 || pos_w <= 0 || D <= 0) {
    return;
  }

  const int i = patch / grid_w;
  const int j = patch % grid_w;

  const float scale_h = __fdiv_rn(static_cast<float>(pos_h), static_cast<float>(grid_h));
  const float scale_w = __fdiv_rn(static_cast<float>(pos_w), static_cast<float>(grid_w));
  const float yi = (static_cast<float>(i) + 0.5f) * scale_h - 0.5f;
  const float xj = (static_cast<float>(j) + 0.5f) * scale_w - 0.5f;

  const int y0 = static_cast<int>(floorf(yi));
  const int y1 = y0 + 1;
  const float fy = yi - static_cast<float>(y0);

  const int x0 = static_cast<int>(floorf(xj));
  const int x1 = x0 + 1;
  const float fx = xj - static_cast<float>(x0);

  const bool vy0 = (y0 >= 0 && y0 < pos_h);
  const bool vy1 = (y1 >= 0 && y1 < pos_h);
  const bool vx0 = (x0 >= 0 && x0 < pos_w);
  const bool vx1 = (x1 >= 0 && x1 < pos_w);

  const int cy0 = max(0, min(pos_h - 1, y0));
  const int cy1 = max(0, min(pos_h - 1, y1));
  const int cx0 = max(0, min(pos_w - 1, x0));
  const int cx1 = max(0, min(pos_w - 1, x1));

  const bool ok00 = vy0 && vx0;
  const bool ok01 = vy0 && vx1;
  const bool ok10 = vy1 && vx0;
  const bool ok11 = vy1 && vx1;

  const float w00 = ok00 ? ((1.0f - fy) * (1.0f - fx)) : 0.0f;
  const float w01 = ok01 ? ((1.0f - fy) * fx) : 0.0f;
  const float w10 = ok10 ? (fy * (1.0f - fx)) : 0.0f;
  const float w11 = ok11 ? (fy * fx) : 0.0f;

  const __nv_bfloat16* p00 = pos_table + (static_cast<size_t>(cy0) * pos_w + cx0) * D;
  const __nv_bfloat16* p01 = pos_table + (static_cast<size_t>(cy0) * pos_w + cx1) * D;
  const __nv_bfloat16* p10 = pos_table + (static_cast<size_t>(cy1) * pos_w + cx0) * D;
  const __nv_bfloat16* p11 = pos_table + (static_cast<size_t>(cy1) * pos_w + cx1) * D;
  __nv_bfloat16* x_row = x + static_cast<size_t>(patch) * D;

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float pos_f32 = 0.0f;
    if (ok00) pos_f32 += w00 * ldg_bf16_to_f32(p00 + d);
    if (ok01) pos_f32 += w01 * ldg_bf16_to_f32(p01 + d);
    if (ok10) pos_f32 += w10 * ldg_bf16_to_f32(p10 + d);
    if (ok11) pos_f32 += w11 * ldg_bf16_to_f32(p11 + d);

    const float pos_bf16 = bf16_to_f32(f32_to_bf16(pos_f32));
    const float x_f32 = bf16_to_f32(x_row[d]);
    x_row[d] = f32_to_bf16(x_f32 + pos_bf16);
  }
}

// 2. Standard BF16 LayerNorm in FP32: (x - mean) * rsqrt(var + eps) * w + b.
//    Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void mg_vit_layernorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* out,
    int N,
    int D,
    float eps) {
  const int row = blockIdx.x;
  if (row >= N || D <= 0) return;

  __shared__ float sh_warp1[8];
  __shared__ float sh_warp2[8];

  const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * D;
  __nv_bfloat16* out_row = out + static_cast<size_t>(row) * D;
  const float inv_d = __fdiv_rn(1.0f, static_cast<float>(D));

  float sum = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    sum += bf16_to_f32(x_row[d]);
  }
  const float mean = block_reduce_sum_256(sum, sh_warp1) * inv_d;

  float var_sum = 0.0f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float diff = bf16_to_f32(x_row[d]) - mean;
    var_sum += diff * diff;
  }
  const float var = block_reduce_sum_256(var_sum, sh_warp2) * inv_d;
  const float inv_std = rsqrtf(var + eps);

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float xn = (bf16_to_f32(x_row[d]) - mean) * inv_std;
    const float wv = (w != nullptr) ? ldg_bf16_to_f32(w + d) : 1.0f;
    const float bv = (b != nullptr) ? ldg_bf16_to_f32(b + d) : 0.0f;
    out_row[d] = f32_to_bf16(xn * wv + bv);
  }
}

// 3. Row permutation gather: dst[row, d] = src[idx[row], d].
//    Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void mg_vit_permute_gather(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ idx,
    __nv_bfloat16* __restrict__ dst,
    int N,
    int D) {
  const int row = blockIdx.x;
  if (row >= N || D <= 0) return;

  const int32_t src_row = __ldg(idx + row);
  const __nv_bfloat16* s_ptr = src + static_cast<size_t>(src_row) * D;
  __nv_bfloat16* d_ptr = dst + static_cast<size_t>(row) * D;

  const bool aligned16 = ((D & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(s_ptr) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(d_ptr) & 15u) == 0);
  if (aligned16) {
    const uint4* s4 = reinterpret_cast<const uint4*>(s_ptr);
    uint4* d4 = reinterpret_cast<uint4*>(d_ptr);
    const int vec_n = D >> 3;
    for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
      d4[i] = __ldg(s4 + i);
    }
  } else {
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
      d_ptr[i] = s_ptr[i];
    }
  }
}

// 4. Exact NEOX half-split 2D RoPE in FP32 on Q and K.
//    Grid: (N, num_heads, 1), Block: (64, 1, 1).
//    cos_tbl, sin_tbl: [N, head_dim / 2] FP32.
extern "C" __global__ __launch_bounds__(64) void mg_vit_rope_2d_neox(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int N,
    int num_heads,
    int head_dim) {
  const int tok = blockIdx.x;
  const int head = blockIdx.y;
  if (tok >= N || head >= num_heads || head_dim <= 0) return;

  const int half_d = head_dim >> 1;
  const size_t qk_base = (static_cast<size_t>(tok) * num_heads + head) * head_dim;
  const size_t cs_base = static_cast<size_t>(tok) * half_d;

  for (int i = threadIdx.x; i < half_d; i += blockDim.x) {
    const float c = __ldg(cos_tbl + cs_base + i);
    const float s = __ldg(sin_tbl + cs_base + i);

    const float q1 = bf16_to_f32(q[qk_base + i]);
    const float q2 = bf16_to_f32(q[qk_base + i + half_d]);
    q[qk_base + i] = f32_to_bf16(q1 * c - q2 * s);
    q[qk_base + i + half_d] = f32_to_bf16(q2 * c + q1 * s);

    const float k1 = bf16_to_f32(k[qk_base + i]);
    const float k2 = bf16_to_f32(k[qk_base + i + half_d]);
    k[qk_base + i] = f32_to_bf16(k1 * c - k2 * s);
    k[qk_base + i + half_d] = f32_to_bf16(k2 * c + k1 * s);
  }
}

// 5. Bidirectional varlen multi-head self-attention (num_heads=16, head_dim=96).
//    Grid: (ceil(max_seqlen / 16), num_heads, num_seqs), Block: (128, 1, 1).
//    4 warps/CTA, each warp handles 4 query rows; Bc=32 K/V tiles in SMEM [32, 96] BF16 (12 KiB).
extern "C" __global__ __launch_bounds__(128) void mg_vit_attn_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens,
    int num_seqs,
    int max_seqlen,
    int num_heads,
    int head_dim,
    float scale) {
  (void)max_seqlen;
  constexpr int TILE_K = 32;
  constexpr int MAX_HD = 96;

  __shared__ uint16_t sh_k[TILE_K][MAX_HD];
  __shared__ uint16_t sh_v[TILE_K][MAX_HD];

  const int seq_idx = blockIdx.z;
  const int head = blockIdx.y;
  if (seq_idx >= num_seqs || head >= num_heads || head_dim <= 0 || head_dim > MAX_HD) {
    return;
  }

  const int seq_start = __ldg(cu_seqlens + seq_idx);
  const int seq_end = __ldg(cu_seqlens + seq_idx + 1);
  const int seq_len = seq_end - seq_start;
  const int q_block_start = blockIdx.x * 16;
  if (seq_len <= 0 || q_block_start >= seq_len) {
    return;
  }

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int q_base = q_block_start + warp_id * 4;
  const int qi0 = q_base + 0;
  const int qi1 = q_base + 1;
  const int qi2 = q_base + 2;
  const int qi3 = q_base + 3;

  const bool v0 = (qi0 < seq_len);
  const bool v1 = (qi1 < seq_len);
  const bool v2 = (qi2 < seq_len);
  const bool v3 = (qi3 < seq_len);

  const bool d0_ok = (lane < head_dim);
  const bool d1_ok = (lane + 32 < head_dim);
  const bool d2_ok = (lane + 64 < head_dim);

  float q0_0 = 0.0f, q0_1 = 0.0f, q0_2 = 0.0f;
  float q1_0 = 0.0f, q1_1 = 0.0f, q1_2 = 0.0f;
  float q2_0 = 0.0f, q2_1 = 0.0f, q2_2 = 0.0f;
  float q3_0 = 0.0f, q3_1 = 0.0f, q3_2 = 0.0f;

  const size_t head_stride = static_cast<size_t>(num_heads) * head_dim;
  const size_t head_off = static_cast<size_t>(head) * head_dim;

  if (v0) {
    const uint16_t* qr = reinterpret_cast<const uint16_t*>(
        q + static_cast<size_t>(seq_start + qi0) * head_stride + head_off);
    if (d0_ok) q0_0 = bf16_bits_to_f32(__ldg(qr + lane));
    if (d1_ok) q0_1 = bf16_bits_to_f32(__ldg(qr + lane + 32));
    if (d2_ok) q0_2 = bf16_bits_to_f32(__ldg(qr + lane + 64));
  }
  if (v1) {
    const uint16_t* qr = reinterpret_cast<const uint16_t*>(
        q + static_cast<size_t>(seq_start + qi1) * head_stride + head_off);
    if (d0_ok) q1_0 = bf16_bits_to_f32(__ldg(qr + lane));
    if (d1_ok) q1_1 = bf16_bits_to_f32(__ldg(qr + lane + 32));
    if (d2_ok) q1_2 = bf16_bits_to_f32(__ldg(qr + lane + 64));
  }
  if (v2) {
    const uint16_t* qr = reinterpret_cast<const uint16_t*>(
        q + static_cast<size_t>(seq_start + qi2) * head_stride + head_off);
    if (d0_ok) q2_0 = bf16_bits_to_f32(__ldg(qr + lane));
    if (d1_ok) q2_1 = bf16_bits_to_f32(__ldg(qr + lane + 32));
    if (d2_ok) q2_2 = bf16_bits_to_f32(__ldg(qr + lane + 64));
  }
  if (v3) {
    const uint16_t* qr = reinterpret_cast<const uint16_t*>(
        q + static_cast<size_t>(seq_start + qi3) * head_stride + head_off);
    if (d0_ok) q3_0 = bf16_bits_to_f32(__ldg(qr + lane));
    if (d1_ok) q3_1 = bf16_bits_to_f32(__ldg(qr + lane + 32));
    if (d2_ok) q3_2 = bf16_bits_to_f32(__ldg(qr + lane + 64));
  }

  float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
  float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
  float o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f;
  float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f;
  float o2_0 = 0.0f, o2_1 = 0.0f, o2_2 = 0.0f;
  float o3_0 = 0.0f, o3_1 = 0.0f, o3_2 = 0.0f;

  for (int kb = 0; kb < seq_len; kb += TILE_K) {
    const int tile_len = min(TILE_K, seq_len - kb);

    for (int tk = warp_id; tk < tile_len; tk += 4) {
      const size_t row_off = static_cast<size_t>(seq_start + kb + tk) * head_stride + head_off;
      const uint16_t* kr = reinterpret_cast<const uint16_t*>(k + row_off);
      const uint16_t* vr = reinterpret_cast<const uint16_t*>(v + row_off);
      if (d0_ok) {
        sh_k[tk][lane] = __ldg(kr + lane);
        sh_v[tk][lane] = __ldg(vr + lane);
      }
      if (d1_ok) {
        sh_k[tk][lane + 32] = __ldg(kr + lane + 32);
        sh_v[tk][lane + 32] = __ldg(vr + lane + 32);
      }
      if (d2_ok) {
        sh_k[tk][lane + 64] = __ldg(kr + lane + 64);
        sh_v[tk][lane + 64] = __ldg(vr + lane + 64);
      }
    }
    __syncthreads();

    if (v0) {
      for (int tk = 0; tk < tile_len; ++tk) {
        const float k0 = d0_ok ? bf16_bits_to_f32(sh_k[tk][lane]) : 0.0f;
        const float k1 = d1_ok ? bf16_bits_to_f32(sh_k[tk][lane + 32]) : 0.0f;
        const float k2 = d2_ok ? bf16_bits_to_f32(sh_k[tk][lane + 64]) : 0.0f;

        const float s0 = warp_reduce_sum(q0_0 * k0 + q0_1 * k1 + q0_2 * k2) * scale;
        const float s1 = warp_reduce_sum(q1_0 * k0 + q1_1 * k1 + q1_2 * k2) * scale;
        const float s2 = warp_reduce_sum(q2_0 * k0 + q2_1 * k1 + q2_2 * k2) * scale;
        const float s3 = warp_reduce_sum(q3_0 * k0 + q3_1 * k1 + q3_2 * k2) * scale;

        const float vd0 = d0_ok ? bf16_bits_to_f32(sh_v[tk][lane]) : 0.0f;
        const float vd1 = d1_ok ? bf16_bits_to_f32(sh_v[tk][lane + 32]) : 0.0f;
        const float vd2 = d2_ok ? bf16_bits_to_f32(sh_v[tk][lane + 64]) : 0.0f;

        {
          const float m_new = fmaxf(m0, s0);
          const float alpha = (m0 == -INFINITY) ? 0.0f : __expf(m0 - m_new);
          const float w = __expf(s0 - m_new);
          l0 = l0 * alpha + w;
          o0_0 = o0_0 * alpha + w * vd0;
          o0_1 = o0_1 * alpha + w * vd1;
          o0_2 = o0_2 * alpha + w * vd2;
          m0 = m_new;
        }
        {
          const float m_new = fmaxf(m1, s1);
          const float alpha = (m1 == -INFINITY) ? 0.0f : __expf(m1 - m_new);
          const float w = __expf(s1 - m_new);
          l1 = l1 * alpha + w;
          o1_0 = o1_0 * alpha + w * vd0;
          o1_1 = o1_1 * alpha + w * vd1;
          o1_2 = o1_2 * alpha + w * vd2;
          m1 = m_new;
        }
        {
          const float m_new = fmaxf(m2, s2);
          const float alpha = (m2 == -INFINITY) ? 0.0f : __expf(m2 - m_new);
          const float w = __expf(s2 - m_new);
          l2 = l2 * alpha + w;
          o2_0 = o2_0 * alpha + w * vd0;
          o2_1 = o2_1 * alpha + w * vd1;
          o2_2 = o2_2 * alpha + w * vd2;
          m2 = m_new;
        }
        {
          const float m_new = fmaxf(m3, s3);
          const float alpha = (m3 == -INFINITY) ? 0.0f : __expf(m3 - m_new);
          const float w = __expf(s3 - m_new);
          l3 = l3 * alpha + w;
          o3_0 = o3_0 * alpha + w * vd0;
          o3_1 = o3_1 * alpha + w * vd1;
          o3_2 = o3_2 * alpha + w * vd2;
          m3 = m_new;
        }
      }
    }
    __syncthreads();
  }

  if (v0) {
    const float inv_l = (l0 > 0.0f) ? __fdiv_rn(1.0f, l0) : 0.0f;
    uint16_t* dst = reinterpret_cast<uint16_t*>(
        out + static_cast<size_t>(seq_start + qi0) * head_stride + head_off);
    if (d0_ok) dst[lane] = f32_to_bf16_bits(o0_0 * inv_l);
    if (d1_ok) dst[lane + 32] = f32_to_bf16_bits(o0_1 * inv_l);
    if (d2_ok) dst[lane + 64] = f32_to_bf16_bits(o0_2 * inv_l);
  }
  if (v1) {
    const float inv_l = (l1 > 0.0f) ? __fdiv_rn(1.0f, l1) : 0.0f;
    uint16_t* dst = reinterpret_cast<uint16_t*>(
        out + static_cast<size_t>(seq_start + qi1) * head_stride + head_off);
    if (d0_ok) dst[lane] = f32_to_bf16_bits(o1_0 * inv_l);
    if (d1_ok) dst[lane + 32] = f32_to_bf16_bits(o1_1 * inv_l);
    if (d2_ok) dst[lane + 64] = f32_to_bf16_bits(o1_2 * inv_l);
  }
  if (v2) {
    const float inv_l = (l2 > 0.0f) ? __fdiv_rn(1.0f, l2) : 0.0f;
    uint16_t* dst = reinterpret_cast<uint16_t*>(
        out + static_cast<size_t>(seq_start + qi2) * head_stride + head_off);
    if (d0_ok) dst[lane] = f32_to_bf16_bits(o2_0 * inv_l);
    if (d1_ok) dst[lane + 32] = f32_to_bf16_bits(o2_1 * inv_l);
    if (d2_ok) dst[lane + 64] = f32_to_bf16_bits(o2_2 * inv_l);
  }
  if (v3) {
    const float inv_l = (l3 > 0.0f) ? __fdiv_rn(1.0f, l3) : 0.0f;
    uint16_t* dst = reinterpret_cast<uint16_t*>(
        out + static_cast<size_t>(seq_start + qi3) * head_stride + head_off);
    if (d0_ok) dst[lane] = f32_to_bf16_bits(o3_0 * inv_l);
    if (d1_ok) dst[lane + 32] = f32_to_bf16_bits(o3_1 * inv_l);
    if (d2_ok) dst[lane + 64] = f32_to_bf16_bits(o3_2 * inv_l);
  }
}

// 6. Exact OCP MXFP8 (E4M3FN x UE8M0, block size 32 along K) -> BF16 2D dequant.
//    Grid: (min(1184, ceil((N*K/8)/256)), 1, 1), Block: (256, 1, 1).
//    Persistent 8-weights/thread coalesced, K multiple of 32.
extern "C" __global__ __launch_bounds__(256) void mg_mxfp8_dequant_bf16_2d(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale_inv,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K) {
  if (N <= 0 || K <= 0) return;

  const int64_t total_g = (static_cast<int64_t>(N) * K) >> 3;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const uint2* w_vec = reinterpret_cast<const uint2*>(w_fp8);
  uint4* out_vec = reinterpret_cast<uint4*>(out);

  for (int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       g < total_g;
       g += stride) {
    const uint2 raw = __ldg(w_vec + g);
    const uint8_t sc_u8 = __ldg(w_scale_inv + (g >> 2));
    const float sc = ue8m0_to_f32(sc_u8);

    const float v0 = mul_rn_f32(fp8_e4m3fn_to_f32(static_cast<uint8_t>(raw.x & 0xFFu)), sc);
    const float v1 = mul_rn_f32(fp8_e4m3fn_to_f32(static_cast<uint8_t>((raw.x >> 8) & 0xFFu)), sc);
    const float v2 = mul_rn_f32(fp8_e4m3fn_to_f32(static_cast<uint8_t>((raw.x >> 16) & 0xFFu)), sc);
    const float v3 = mul_rn_f32(fp8_e4m3fn_to_f32(static_cast<uint8_t>((raw.x >> 24) & 0xFFu)), sc);
    const float v4 = mul_rn_f32(fp8_e4m3fn_to_f32(static_cast<uint8_t>(raw.y & 0xFFu)), sc);
    const float v5 = mul_rn_f32(fp8_e4m3fn_to_f32(static_cast<uint8_t>((raw.y >> 8) & 0xFFu)), sc);
    const float v6 = mul_rn_f32(fp8_e4m3fn_to_f32(static_cast<uint8_t>((raw.y >> 16) & 0xFFu)), sc);
    const float v7 = mul_rn_f32(fp8_e4m3fn_to_f32(static_cast<uint8_t>((raw.y >> 24) & 0xFFu)), sc);

    uint4 res;
    res.x = pack_bf16x2_u32(v0, v1);
    res.y = pack_bf16x2_u32(v2, v3);
    res.z = pack_bf16x2_u32(v4, v5);
    res.w = pack_bf16x2_u32(v6, v7);
    out_vec[g] = res;
  }
}

// 7. In-place optional bias + exact GELU (erf).
//    Grid: (min(1184, ceil((N*D)/256)), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void mg_vit_bias_gelu_exact(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int N,
    int D) {
  if (N <= 0 || D <= 0) return;

  const int64_t total = static_cast<int64_t>(N) * D;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += stride) {
    float v = bf16_to_f32(x[idx]);
    if (bias != nullptr) {
      const int col = static_cast<int>(idx % D);
      v += ldg_bf16_to_f32(bias + col);
    }
    const float y = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    x[idx] = f32_to_bf16(y);
  }
}

// 8. Fused residual add with optional bias:
//    residual[idx] = residual[idx] + x[idx] + (bias ? bias[idx % D] : 0).
//    Grid: (min(1184, ceil((N*D)/256)), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void mg_vit_bias_add_residual(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ residual,
    int N,
    int D) {
  if (N <= 0 || D <= 0) return;

  const int64_t total = static_cast<int64_t>(N) * D;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += stride) {
    float v = bf16_to_f32(residual[idx]) + ldg_bf16_to_f32(x + idx);
    if (bias != nullptr) {
      const int col = static_cast<int>(idx % D);
      v += ldg_bf16_to_f32(bias + col);
    }
    residual[idx] = f32_to_bf16(v);
  }
}

// 9. In-place bias add: x[idx] += bias[idx % D].
//    Grid: (min(1184, ceil((N*D)/256)), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void mg_vit_add_bias(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int N,
    int D) {
  if (N <= 0 || D <= 0 || bias == nullptr) return;

  const int64_t total = static_cast<int64_t>(N) * D;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += stride) {
    const int col = static_cast<int>(idx % D);
    const float v = bf16_to_f32(x[idx]) + ldg_bf16_to_f32(bias + col);
    x[idx] = f32_to_bf16(v);
  }
}

// 10. Exact channel-major 2x2 pixel shuffle: [H', W', 2, 2, D] -> [H'*W', D, 4].
//     Grid: ((grid_h / 2) * (grid_w / 2), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void mg_vit_pixel_shuffle_channel_major(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int grid_h,
    int grid_w,
    int D) {
  const int out_h = grid_h >> 1;
  const int out_w = grid_w >> 1;
  const int blk = blockIdx.x;
  if (blk >= out_h * out_w || out_h <= 0 || out_w <= 0 || D <= 0) return;

  const int bh = blk / out_w;
  const int bw = blk % out_w;

  const uint16_t* s00 = reinterpret_cast<const uint16_t*>(
      src + static_cast<size_t>((2 * bh + 0) * grid_w + (2 * bw + 0)) * D);
  const uint16_t* s01 = reinterpret_cast<const uint16_t*>(
      src + static_cast<size_t>((2 * bh + 0) * grid_w + (2 * bw + 1)) * D);
  const uint16_t* s10 = reinterpret_cast<const uint16_t*>(
      src + static_cast<size_t>((2 * bh + 1) * grid_w + (2 * bw + 0)) * D);
  const uint16_t* s11 = reinterpret_cast<const uint16_t*>(
      src + static_cast<size_t>((2 * bh + 1) * grid_w + (2 * bw + 1)) * D);

  uint16_t* out_row = reinterpret_cast<uint16_t*>(
      dst + static_cast<size_t>(blk) * (static_cast<size_t>(D) * 4));
  const bool aligned8 = ((reinterpret_cast<uintptr_t>(out_row) & 7u) == 0);

  if (aligned8) {
    uint2* out_u2 = reinterpret_cast<uint2*>(out_row);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      const uint16_t v0 = __ldg(s00 + d);
      const uint16_t v1 = __ldg(s01 + d);
      const uint16_t v2 = __ldg(s10 + d);
      const uint16_t v3 = __ldg(s11 + d);
      uint2 packed;
      packed.x = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16);
      packed.y = static_cast<uint32_t>(v2) | (static_cast<uint32_t>(v3) << 16);
      out_u2[d] = packed;
    }
  } else {
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      const size_t base = static_cast<size_t>(d) * 4;
      out_row[base + 0] = __ldg(s00 + d);
      out_row[base + 1] = __ldg(s01 + d);
      out_row[base + 2] = __ldg(s10 + d);
      out_row[base + 3] = __ldg(s11 + d);
    }
  }
}

namespace {
__device__ __forceinline__ uint32_t mvit_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mvit_cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(mvit_smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void mvit_cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void mvit_cp_wait0() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ void mvit_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mvit_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mvit_mma_m16n8k16_bf16(
    float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}
// Padded stride 104 BF16s (208 B = 13 * 16 B, gcd(13,8)=1 -> 0-way bank conflict!)
struct alignas(16) Mvit64x96Smem {
  __nv_bfloat16 k[64 * 104];  // 13,312 B
  __nv_bfloat16 v[64 * 104];  // 13,312 B
};  // 26,624 B <= 48 KiB
}  // namespace

// 11. 64x64 SM80 BF16 Tensor-Core bidirectional varlen ViT FlashAttention (head_dim=96).
//     Grid: (ceil(max_seqlen / 64), num_heads, num_seqs), Block: (128, 1, 1) [4 warps x 16 rows].
//     Double-buffers K/V via cp.async.cg, register-resident P, 26 KiB SMEM, 0 spills!
extern "C" __global__ __launch_bounds__(128, 2) void mg_vit_attn_tc_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ cu_seqlens,
    int num_seqs,
    int max_seqlen,
    int num_heads,
    int head_dim,
    float scale) {
  (void)max_seqlen;
  const int seq_idx = static_cast<int>(blockIdx.z);
  const int head = static_cast<int>(blockIdx.y);
  const int t0 = static_cast<int>(blockIdx.x) * 64;
  if (seq_idx >= num_seqs || head >= num_heads || head_dim != 96) return;

  const int seq_start = __ldg(cu_seqlens + seq_idx);
  const int seq_end = __ldg(cu_seqlens + seq_idx + 1);
  const int seq_len = seq_end - seq_start;
  if (seq_len <= 0 || t0 >= seq_len) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int tg = lane & 3;
  const int ld_mat = lane >> 3;
  const int ld_row = lane & 7;
  const float sc_log2e = scale * 1.4426950408889634f;
  const size_t row_stride = static_cast<size_t>(num_heads) * 96;
  const size_t h_off = static_cast<size_t>(head) * 96;

  __shared__ Mvit64x96Smem sm;

  // 64 rows * 12 uint4s = 768 uint4s / 128 threads = 6 exact iterations!
  auto load_tile = [&](const __nv_bfloat16* src, __nv_bfloat16* dst, int local_r0) {
#pragma unroll
    for (int it = 0; it < 6; ++it) {
      const int lin = it * 128 + tid;
      const int r = lin / 12;
      const int c8 = lin - r * 12;
      __nv_bfloat16* d = dst + r * 104 + c8 * 8;
      if (local_r0 + r < seq_len) {
        mvit_cp16(d, src + static_cast<size_t>(seq_start + local_r0 + r) * row_stride + h_off + c8 * 8);
      } else {
        *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  load_tile(q, sm.k, t0);
  mvit_cp_commit();
  mvit_cp_wait0();
  __syncthreads();

  uint32_t qf[6][4];
  const int a_row = w * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
  for (int kt = 0; kt < 6; ++kt) {
    mvit_ldmatrix_x4(qf[kt][0], qf[kt][1], qf[kt][2], qf[kt][3],
        mvit_smem_u32(&sm.k[a_row * 104 + (kt * 2 + (ld_mat >> 1)) * 8]));
  }
  __syncthreads();

  load_tile(k_in, sm.k, 0);
  mvit_cp_commit();

  float o[12][4];
#pragma unroll
  for (int nt = 0; nt < 12; ++nt) { o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f; }
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

  for (int k0 = 0; k0 < seq_len; k0 += 64) {
    mvit_cp_wait0();
    __syncthreads();
    load_tile(v_in, sm.v, k0);
    mvit_cp_commit();

    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f; }
#pragma unroll
    for (int kt = 0; kt < 6; ++kt) {
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int br = np * 16 + (ld_mat >> 1) * 8 + ld_row;
        uint32_t x0, x1, x2, x3;
        mvit_ldmatrix_x4(x0, x1, x2, x3,
            mvit_smem_u32(&sm.k[br * 104 + (kt * 2 + (ld_mat & 1)) * 8]));
        mvit_mma_m16n8k16_bf16(s[np * 2], qf[kt], x0, x1);
        mvit_mma_m16n8k16_bf16(s[np * 2 + 1], qf[kt], x2, x3);
      }
    }

    const int n_rem = seq_len - k0;
    float a = m0, c = m1;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = nt * 8 + tg * 2;
      const bool c0 = (col < n_rem);
      const bool c1 = (col + 1 < n_rem);
      s[nt][0] = c0 ? s[nt][0] * sc_log2e : -INFINITY;
      s[nt][1] = c1 ? s[nt][1] * sc_log2e : -INFINITY;
      s[nt][2] = c0 ? s[nt][2] * sc_log2e : -INFINITY;
      s[nt][3] = c1 ? s[nt][3] * sc_log2e : -INFINITY;
      a = fmaxf(a, fmaxf(s[nt][0], s[nt][1]));
      c = fmaxf(c, fmaxf(s[nt][2], s[nt][3]));
    }
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    c = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    c = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 2));

    const float al0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - a);
    const float al1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - c);
    float p0 = 0.0f, p1 = 0.0f;
    uint32_t pf[4][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float w00 = exp2f(s[nt][0] - a);
      const float w01 = exp2f(s[nt][1] - a);
      const float w10 = exp2f(s[nt][2] - c);
      const float w11 = exp2f(s[nt][3] - c);
      p0 += w00 + w01;
      p1 += w10 + w11;
      pf[nt >> 1][(nt & 1) * 2] = pack_bf16x2_u32(w00, w01);
      pf[nt >> 1][(nt & 1) * 2 + 1] = pack_bf16x2_u32(w10, w11);
    }
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1); p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1); p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    l0 = fmaf(l0, al0, p0);
    l1 = fmaf(l1, al1, p1);
    m0 = a;
    m1 = c;
#pragma unroll
    for (int nt = 0; nt < 12; ++nt) {
      o[nt][0] *= al0; o[nt][1] *= al0;
      o[nt][2] *= al1; o[nt][3] *= al1;
    }

    mvit_cp_wait0();
    __syncthreads();
    if (k0 + 64 < seq_len) {
      load_tile(k_in, sm.k, k0 + 64);
    }
    mvit_cp_commit();

#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int vr = kt * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
      for (int np = 0; np < 6; ++np) {
        uint32_t x0, x1, x2, x3;
        mvit_ldmatrix_x4_trans(x0, x1, x2, x3,
            mvit_smem_u32(&sm.v[vr * 104 + (np * 2 + (ld_mat >> 1)) * 8]));
        mvit_mma_m16n8k16_bf16(o[np * 2], pf[kt], x0, x1);
        mvit_mma_m16n8k16_bf16(o[np * 2 + 1], pf[kt], x2, x3);
      }
    }
  }
  mvit_cp_wait0();

  const float i0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float i1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const int r0 = t0 + w * 16 + group;
  const int r1 = r0 + 8;
#pragma unroll
  for (int nt = 0; nt < 12; ++nt) {
    const int c = nt * 8 + tg * 2;
    if (r0 < seq_len) {
      *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(seq_start + r0) * row_stride + h_off + c) =
          pack_bf16x2_u32(o[nt][0] * i0, o[nt][1] * i0);
    }
    if (r1 < seq_len) {
      *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(seq_start + r1) * row_stride + h_off + c) =
          pack_bf16x2_u32(o[nt][2] * i1, o[nt][3] * i1);
    }
  }
}

// 12. Fused QKV split + bias add + 2D NEOX RoPE for ViT.
//     qkv: [N, 3 * D] (Q, K, V concatenated), qkv_bias: [3 * D].
//     Grid: (N, num_heads, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64) void mg_vit_qkv_bias_rope_2d_neox(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ qkv_bias,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int N,
    int num_heads,
    int head_dim) {
  const int tok = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  if (tok >= N || head >= num_heads || head_dim <= 0) return;

  const int D = num_heads * head_dim;
  const int half_d = head_dim >> 1;
  const size_t in_row = static_cast<size_t>(tok) * (3 * D);
  const size_t h_off = static_cast<size_t>(head) * head_dim;
  const size_t out_base = static_cast<size_t>(tok) * D + h_off;
  const size_t cs_base = static_cast<size_t>(tok) * half_d;

  for (int i = static_cast<int>(threadIdx.x); i < half_d; i += 64) {
    const float c = __ldg(cos_tbl + cs_base + i);
    const float s = __ldg(sin_tbl + cs_base + i);

    const float q1 = bf16_to_f32(f32_to_bf16(bf16_to_f32(qkv[in_row + h_off + i]) + ldg_bf16_to_f32(qkv_bias + h_off + i)));
    const float q2 = bf16_to_f32(f32_to_bf16(bf16_to_f32(qkv[in_row + h_off + i + half_d]) + ldg_bf16_to_f32(qkv_bias + h_off + i + half_d)));
    q_out[out_base + i] = f32_to_bf16(q1 * c - q2 * s);
    q_out[out_base + i + half_d] = f32_to_bf16(q2 * c + q1 * s);

    const float k1 = bf16_to_f32(f32_to_bf16(bf16_to_f32(qkv[in_row + D + h_off + i]) + ldg_bf16_to_f32(qkv_bias + D + h_off + i)));
    const float k2 = bf16_to_f32(f32_to_bf16(bf16_to_f32(qkv[in_row + D + h_off + i + half_d]) + ldg_bf16_to_f32(qkv_bias + D + h_off + i + half_d)));
    k_out[out_base + i] = f32_to_bf16(k1 * c - k2 * s);
    k_out[out_base + i + half_d] = f32_to_bf16(k2 * c + k1 * s);

    v_out[out_base + i] = f32_to_bf16(bf16_to_f32(qkv[in_row + 2 * D + h_off + i]) + ldg_bf16_to_f32(qkv_bias + 2 * D + h_off + i));
    v_out[out_base + i + half_d] = f32_to_bf16(bf16_to_f32(qkv[in_row + 2 * D + h_off + i + half_d]) + ldg_bf16_to_f32(qkv_bias + 2 * D + h_off + i + half_d));
  }
}

// 13. Vectorized exact GELU with optional bias (zero 64-bit modulo!).
//     Grid: (N, (D / 8 + 255) / 256, 1), Block: (256, 1, 1). Requires D % 8 == 0.
extern "C" __global__ __launch_bounds__(256) void mg_vit_bias_gelu_exact_vec(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int N,
    int D) {
  const int row = static_cast<int>(blockIdx.x);
  const int v_idx = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
  const int n_vec = D >> 3;
  if (row >= N || v_idx >= n_vec) return;

  auto gelu_pair = [](uint32_t xv, uint32_t bv, bool has_b) -> uint32_t {
    float x0 = bf16_to_f32(__ushort_as_bfloat16(static_cast<unsigned short>(xv & 0xffffu)));
    float x1 = bf16_to_f32(__ushort_as_bfloat16(static_cast<unsigned short>(xv >> 16)));
    if (has_b) {
      x0 += bf16_to_f32(__ushort_as_bfloat16(static_cast<unsigned short>(bv & 0xffffu)));
      x1 += bf16_to_f32(__ushort_as_bfloat16(static_cast<unsigned short>(bv >> 16)));
    }
    const float inv_sqrt2 = 0.70710678118654752440f;
    const float y0 = 0.5f * x0 * (1.0f + erff(x0 * inv_sqrt2));
    const float y1 = 0.5f * x1 * (1.0f + erff(x1 * inv_sqrt2));
    return pack_bf16x2_u32(y0, y1);
  };

  uint4* row_ptr = reinterpret_cast<uint4*>(x + static_cast<size_t>(row) * D);
  const uint4 xv = row_ptr[v_idx];
  const bool has_b = (bias != nullptr);
  const uint4 bv = has_b ? __ldg(reinterpret_cast<const uint4*>(bias) + v_idx) : make_uint4(0u, 0u, 0u, 0u);
  row_ptr[v_idx] = make_uint4(
      gelu_pair(xv.x, bv.x, has_b),
      gelu_pair(xv.y, bv.y, has_b),
      gelu_pair(xv.z, bv.z, has_b),
      gelu_pair(xv.w, bv.w, has_b));
}

// 14. Fused ViT bias + residual add + next LayerNorm (D <= 2048, e.g. D=1536 -> 6 elems/thread).
//     Updates `residual[row]` in-place (preserving exact BF16 residual rounding) and writes `out_norm[row]`.
//     Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void mg_vit_bias_res_layernorm_bf16(
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ ln_w,
    const __nv_bfloat16* __restrict__ ln_b,
    __nv_bfloat16* __restrict__ out_norm,
    int N,
    int D,
    float eps) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N || D <= 0) return;

  __shared__ float sh_warp1[8];
  __shared__ float sh_warp2[8];

  const __nv_bfloat16* sub_row = sub + static_cast<size_t>(row) * D;
  __nv_bfloat16* res_row = residual + static_cast<size_t>(row) * D;
  __nv_bfloat16* out_row = out_norm + static_cast<size_t>(row) * D;
  const float inv_d = __fdiv_rn(1.0f, static_cast<float>(D));

  float r_vals[8];
  float sum = 0.0f;
  int n_it = 0;
  for (int d = static_cast<int>(threadIdx.x); d < D; d += 256) {
    const float v = bf16_to_f32(res_row[d]) + bf16_to_f32(sub_row[d]) +
                    ((bias != nullptr) ? ldg_bf16_to_f32(bias + d) : 0.0f);
    const __nv_bfloat16 vb = f32_to_bf16(v);
    res_row[d] = vb;
    const float vf = bf16_to_f32(vb);
    if (n_it < 8) r_vals[n_it] = vf;
    n_it++;
    sum += vf;
  }
  const float mean = block_reduce_sum_256(sum, sh_warp1) * inv_d;

  float var_sum = 0.0f;
  if (D <= 2048) {
    int k = 0;
    for (int d = static_cast<int>(threadIdx.x); d < D; d += 256, ++k) {
      const float diff = r_vals[k] - mean;
      var_sum += diff * diff;
    }
  } else {
    for (int d = static_cast<int>(threadIdx.x); d < D; d += 256) {
      const float diff = bf16_to_f32(res_row[d]) - mean;
      var_sum += diff * diff;
    }
  }
  const float var = block_reduce_sum_256(var_sum, sh_warp2) * inv_d;
  const float inv_std = rsqrtf(var + eps);

  if (D <= 2048) {
    int k = 0;
    for (int d = static_cast<int>(threadIdx.x); d < D; d += 256, ++k) {
      const float xn = (r_vals[k] - mean) * inv_std;
      const float wv = (ln_w != nullptr) ? ldg_bf16_to_f32(ln_w + d) : 1.0f;
      const float bv = (ln_b != nullptr) ? ldg_bf16_to_f32(ln_b + d) : 0.0f;
      out_row[d] = f32_to_bf16(xn * wv + bv);
    }
  } else {
    for (int d = static_cast<int>(threadIdx.x); d < D; d += 256) {
      const float xn = (bf16_to_f32(res_row[d]) - mean) * inv_std;
      const float wv = (ln_w != nullptr) ? ldg_bf16_to_f32(ln_w + d) : 1.0f;
      const float bv = (ln_b != nullptr) ? ldg_bf16_to_f32(ln_b + d) : 0.0f;
      out_row[d] = f32_to_bf16(xn * wv + bv);
    }
  }
}
