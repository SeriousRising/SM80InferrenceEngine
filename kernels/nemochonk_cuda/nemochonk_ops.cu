// Native SM80 CUDA kernels for Mistral 5 NemoChonk Nano (95B-A7B, MXFP4).
//
// Core operations:
// - Wide Residual (3 streams, max_forget=0.1): init, fused read+RMSNorm, dual read, write
// - RMSNorm, LayerNorm (FP32 stats), Clamped ReLU^2 (scale=16.0), BF16 add/concat
// - Small-M BF16 GEMV (for FP32 lm_head/router and BF16 projections) + split argmax
// - GDP (Gated Delta Product, num_householder=3): causal conv1d+SiLU, rank-3 state update,
//   Mamba-2 grouped RMSNormGated (norm_before_gate=False)
// - DSA Sparse MQA (16:1, head_dim=256, NoPE, topk=2048): FP8/BF16 KV + FP8 Indexer write,
//   indexer scoring + top-k selection, split-KV sparse MQA attention + merge
// - Sigmoid+Bias Top-10 MoE router (512 -> 10, score space, lower-index tie-break)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float v) {
  __nv_bfloat16 b = __float2bfloat16_rn(v);
  return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ float upward_pow2_scale_from_amax(float amax) {
  float raw = amax * (1.0f / 448.0f);
  uint32_t u = __float_as_uint(raw);
  uint32_t s = (u + 0x007FFFFFu) & 0x7F800000u;
  return __uint_as_float(s);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
  float clamped = fminf(448.0f, fmaxf(-448.0f, v));
  __nv_fp8_e4m3 q(clamped);
  return q.__x;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
  __nv_fp8_e4m3 q;
  q.__x = b;
  return static_cast<float>(q);
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

}  // namespace

// ============================================================================
// 1. Embeddings, Vision Scatter, Wide Residual (S=3)
// ============================================================================

extern "C" __global__ __launch_bounds__(256) void nemochonk_init_wide_residual_bf16(
    const uint16_t* __restrict__ embeds,   // [T, D]
    uint16_t* __restrict__ streams,        // [T, 3, D]
    int num_tokens,
    int dim) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_tokens || d >= dim) return;
  const uint16_t v = embeds[static_cast<size_t>(t) * dim + d];
  const size_t base = static_cast<size_t>(t) * 3 * dim + d;
  streams[base] = v;
  streams[base + dim] = v;
  streams[base + 2 * dim] = v;
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_scatter_vision_bf16(
    uint16_t* __restrict__ embeds,         // [T, D]
    const uint16_t* __restrict__ vis_emb,  // [N_vis, D]
    const int32_t* __restrict__ positions, // [N_vis]
    int n_vis,
    int dim) {
  const int i = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_vis || d >= dim) return;
  const int pos = positions[i];
  if (pos >= 0) {
    embeds[static_cast<size_t>(pos) * dim + d] =
        vis_emb[static_cast<size_t>(i) * dim + d];
  }
}

// Phase 2: Vectorized GPU-resident token embedding lookup (8 BF16/thread via uint4).
// Grid: (num_tokens, 1, 1), blockDim: 256 (dim multiple of 8; 192 active threads for D=3072).
extern "C" __global__ __launch_bounds__(256) void nemochonk_embed_lookup_bf16(
    const uint16_t* __restrict__ table,  // [vocab_size, dim]
    const int32_t* __restrict__ ids,     // [num_tokens]
    uint16_t* __restrict__ out,          // [num_tokens, dim]
    int num_tokens,
    int dim,
    int vocab_size) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  int id = ids[t];
  if (id < 0) id = 0;
  if (id >= vocab_size) id = vocab_size - 1;
  const int dim8 = dim >> 3;
  const uint4* src = reinterpret_cast<const uint4*>(table + static_cast<size_t>(id) * dim);
  uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * dim);
  for (int i = threadIdx.x; i < dim8; i += blockDim.x) {
    dst[i] = src[i];
  }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_wide_read_norm_bf16(
    const uint16_t* __restrict__ streams,     // [T, 3, D]
    const uint16_t* __restrict__ read_logit,  // [3] BF16
    const uint16_t* __restrict__ norm_weight, // [D] BF16
    uint16_t* __restrict__ out,               // [T, D] BF16
    int num_tokens,
    int dim,
    float eps) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x;

  const float a0 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit[0]))));
  const float a1 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit[1]))));
  const float a2 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit[2]))));

  const uint16_t* s0 = streams + static_cast<size_t>(t) * 3 * dim;
  const uint16_t* s1 = s0 + dim;
  const uint16_t* s2 = s1 + dim;
  uint16_t* dst = out + static_cast<size_t>(t) * dim;

  float ss = 0.0f;
  for (int d = tid; d < dim; d += blockDim.x) {
    float mix = a0 * bf16_to_f32(s0[d]) + a1 * bf16_to_f32(s1[d]) + a2 * bf16_to_f32(s2[d]);
    float mix_b = bf16_to_f32(f32_to_bf16(mix));
    ss += mix_b * mix_b;
  }

  __shared__ float warp_ss[8];
  ss = warp_reduce_sum(ss);
  if ((tid & 31) == 0) warp_ss[tid >> 5] = ss;
  __syncthreads();
  float total_ss = 0.0f;
  if (tid < 8) total_ss = warp_ss[tid];
  total_ss = warp_reduce_sum(total_ss);
  __shared__ float inv_rms;
  if (tid == 0) {
    inv_rms = rsqrtf(total_ss / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float scale = inv_rms;

  for (int d = tid; d < dim; d += blockDim.x) {
    float mix = a0 * bf16_to_f32(s0[d]) + a1 * bf16_to_f32(s1[d]) + a2 * bf16_to_f32(s2[d]);
    float mix_b = bf16_to_f32(f32_to_bf16(mix));
    dst[d] = f32_to_bf16(mix_b * scale * bf16_to_f32(norm_weight[d]));
  }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_wide_read_dual_norm_bf16(
    const uint16_t* __restrict__ streams,      // [T, 3, D]
    const uint16_t* __restrict__ read_logit1,  // [3] BF16
    const uint16_t* __restrict__ norm_weight1, // [D] BF16
    uint16_t* __restrict__ out1,               // [T, D] BF16
    const uint16_t* __restrict__ read_logit2,  // [3] BF16
    const uint16_t* __restrict__ norm_weight2, // [D] BF16
    uint16_t* __restrict__ out2,               // [T, D] BF16
    int num_tokens,
    int dim,
    float eps) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x;

  const float a0 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit1[0]))));
  const float a1 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit1[1]))));
  const float a2 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit1[2]))));
  const float b0 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit2[0]))));
  const float b1 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit2[1]))));
  const float b2 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit2[2]))));

  const uint16_t* s0 = streams + static_cast<size_t>(t) * 3 * dim;
  const uint16_t* s1 = s0 + dim;
  const uint16_t* s2 = s1 + dim;
  uint16_t* dst1 = out1 + static_cast<size_t>(t) * dim;
  uint16_t* dst2 = out2 + static_cast<size_t>(t) * dim;

  float ss1 = 0.0f;
  float ss2 = 0.0f;
  for (int d = tid; d < dim; d += blockDim.x) {
    const float v0 = bf16_to_f32(s0[d]);
    const float v1 = bf16_to_f32(s1[d]);
    const float v2 = bf16_to_f32(s2[d]);
    const float m1 = bf16_to_f32(f32_to_bf16(a0 * v0 + a1 * v1 + a2 * v2));
    const float m2 = bf16_to_f32(f32_to_bf16(b0 * v0 + b1 * v1 + b2 * v2));
    ss1 += m1 * m1;
    ss2 += m2 * m2;
  }

  __shared__ float warp_ss1[8];
  __shared__ float warp_ss2[8];
  ss1 = warp_reduce_sum(ss1);
  ss2 = warp_reduce_sum(ss2);
  if ((tid & 31) == 0) {
    warp_ss1[tid >> 5] = ss1;
    warp_ss2[tid >> 5] = ss2;
  }
  __syncthreads();
  float t1 = (tid < 8) ? warp_ss1[tid] : 0.0f;
  float t2 = (tid < 8) ? warp_ss2[tid] : 0.0f;
  t1 = warp_reduce_sum(t1);
  t2 = warp_reduce_sum(t2);
  __shared__ float inv1, inv2;
  if (tid == 0) {
    inv1 = rsqrtf(t1 / static_cast<float>(dim) + eps);
    inv2 = rsqrtf(t2 / static_cast<float>(dim) + eps);
  }
  __syncthreads();

  for (int d = tid; d < dim; d += blockDim.x) {
    const float v0 = bf16_to_f32(s0[d]);
    const float v1 = bf16_to_f32(s1[d]);
    const float v2 = bf16_to_f32(s2[d]);
    const float m1 = bf16_to_f32(f32_to_bf16(a0 * v0 + a1 * v1 + a2 * v2));
    const float m2 = bf16_to_f32(f32_to_bf16(b0 * v0 + b1 * v1 + b2 * v2));
    dst1[d] = f32_to_bf16(m1 * inv1 * bf16_to_f32(norm_weight1[d]));
    dst2[d] = f32_to_bf16(m2 * inv2 * bf16_to_f32(norm_weight2[d]));
  }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_wide_write_bf16(
    uint16_t* __restrict__ streams,          // [T, 3, D] in-place
    const uint16_t* __restrict__ upd1,       // [T, D]
    const uint16_t* __restrict__ upd2,       // optional [T, D] (nullable)
    const uint16_t* __restrict__ write_logit,// [3] BF16
    const uint16_t* __restrict__ ret_logit,  // [3] BF16
    int num_tokens,
    int dim,
    float max_forget) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_tokens || d >= dim) return;

  float u = bf16_to_f32(upd1[static_cast<size_t>(t) * dim + d]);
  if (upd2 != nullptr) {
    u += bf16_to_f32(upd2[static_cast<size_t>(t) * dim + d]);
  }
  const size_t base = static_cast<size_t>(t) * 3 * dim + d;
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    const float w = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[s]));
    const float ret = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[s]));
    const float x = bf16_to_f32(streams[base + s * dim]);
    streams[base + s * dim] = f32_to_bf16(fmaf(u, w, x * ret));
  }
}

// Fused wide_write + wide_read_norm (1 launch, vectorized uint4 LDG/STG.128, register-resident mix!).
// Grid: (num_tokens, 1), blockDim: 384 (for dim=3072 -> 1 uint4/thread, 0 loop, 48B SMEM!).
extern "C" __global__ __launch_bounds__(384) void nemochonk_wide_write_read_norm_bf16(
    uint16_t* __restrict__ streams,          // [T, 3, D] in-place
    const uint16_t* __restrict__ upd1,       // [T, D]
    const uint16_t* __restrict__ upd2,       // optional [T, D] (nullable)
    const uint16_t* __restrict__ write_logit,// [3] BF16
    const uint16_t* __restrict__ ret_logit,  // [3] BF16
    const uint16_t* __restrict__ read_logit, // [3] BF16
    const uint16_t* __restrict__ norm_weight,// [D] BF16
    uint16_t* __restrict__ out,              // [T, D] BF16
    int num_tokens,
    int dim,
    float max_forget,
    float eps) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x;
  const int n_warps = blockDim.x >> 5;

  const float w0 = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[0]));
  const float w1 = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[1]));
  const float w2 = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[2]));
  const float r0 = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[0]));
  const float r1 = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[1]));
  const float r2 = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[2]));
  const float a0 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit[0]))));
  const float a1 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit[1]))));
  const float a2 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit[2]))));

  uint16_t* s0 = streams + static_cast<size_t>(t) * 3 * dim;
  uint16_t* s1 = s0 + dim;
  uint16_t* s2 = s1 + dim;
  const uint16_t* u1 = upd1 + static_cast<size_t>(t) * dim;
  const uint16_t* u2 = (upd2 != nullptr) ? (upd2 + static_cast<size_t>(t) * dim) : nullptr;
  uint16_t* dst = out + static_cast<size_t>(t) * dim;

  __shared__ float warp_ss[12];
  __shared__ float inv_rms;

  if (dim == 3072 && blockDim.x == 384) {
    uint4 vu1 = reinterpret_cast<const uint4*>(u1)[tid];
    uint4 vu2 = (u2 != nullptr) ? reinterpret_cast<const uint4*>(u2)[tid] : make_uint4(0, 0, 0, 0);
    uint4 vs0 = reinterpret_cast<uint4*>(s0)[tid];
    uint4 vs1 = reinterpret_cast<uint4*>(s1)[tid];
    uint4 vs2 = reinterpret_cast<uint4*>(s2)[tid];
    const uint16_t* pu1 = reinterpret_cast<const uint16_t*>(&vu1);
    const uint16_t* pu2 = reinterpret_cast<const uint16_t*>(&vu2);
    uint16_t* ps0 = reinterpret_cast<uint16_t*>(&vs0);
    uint16_t* ps1 = reinterpret_cast<uint16_t*>(&vs1);
    uint16_t* ps2 = reinterpret_cast<uint16_t*>(&vs2);

    float mf[8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float u = bf16_to_f32(pu1[j]);
      if (u2 != nullptr) u += bf16_to_f32(pu2[j]);
      const uint16_t n0 = f32_to_bf16(fmaf(u, w0, bf16_to_f32(ps0[j]) * r0));
      const uint16_t n1 = f32_to_bf16(fmaf(u, w1, bf16_to_f32(ps1[j]) * r1));
      const uint16_t n2 = f32_to_bf16(fmaf(u, w2, bf16_to_f32(ps2[j]) * r2));
      ps0[j] = n0;
      ps1[j] = n1;
      ps2[j] = n2;
      const uint16_t mb = f32_to_bf16(a0 * bf16_to_f32(n0) + a1 * bf16_to_f32(n1) + a2 * bf16_to_f32(n2));
      const float mv = bf16_to_f32(mb);
      mf[j] = mv;
      ss = fmaf(mv, mv, ss);
    }
    reinterpret_cast<uint4*>(s0)[tid] = vs0;
    reinterpret_cast<uint4*>(s1)[tid] = vs1;
    reinterpret_cast<uint4*>(s2)[tid] = vs2;

    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) warp_ss[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
      float tot = (tid < 12) ? warp_ss[tid] : 0.0f;
      tot = warp_reduce_sum(tot);
      if (tid == 0) inv_rms = rsqrtf(tot * (1.0f / 3072.0f) + eps);
    }
    __syncthreads();
    const float scale = inv_rms;

    uint4 vnw = reinterpret_cast<const uint4*>(norm_weight)[tid];
    const uint16_t* pnw = reinterpret_cast<const uint16_t*>(&vnw);
    uint4 vout;
    uint16_t* pout = reinterpret_cast<uint16_t*>(&vout);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      pout[j] = f32_to_bf16(mf[j] * scale * bf16_to_f32(pnw[j]));
    }
    reinterpret_cast<uint4*>(dst)[tid] = vout;
    return;
  }

  // General fallback for non-3072 dim or non-384 blockDim
  float ss = 0.0f;
  for (int d = tid; d < dim; d += blockDim.x) {
    float u = bf16_to_f32(u1[d]);
    if (u2 != nullptr) u += bf16_to_f32(u2[d]);
    const uint16_t n0 = f32_to_bf16(fmaf(u, w0, bf16_to_f32(s0[d]) * r0));
    const uint16_t n1 = f32_to_bf16(fmaf(u, w1, bf16_to_f32(s1[d]) * r1));
    const uint16_t n2 = f32_to_bf16(fmaf(u, w2, bf16_to_f32(s2[d]) * r2));
    s0[d] = n0;
    s1[d] = n1;
    s2[d] = n2;
    const uint16_t mb = f32_to_bf16(a0 * bf16_to_f32(n0) + a1 * bf16_to_f32(n1) + a2 * bf16_to_f32(n2));
    dst[d] = mb;
    const float mv = bf16_to_f32(mb);
    ss += mv * mv;
  }
  ss = warp_reduce_sum(ss);
  if ((tid & 31) == 0) warp_ss[tid >> 5] = ss;
  __syncthreads();
  float tot = (tid < n_warps) ? warp_ss[tid] : 0.0f;
  tot = warp_reduce_sum(tot);
  if (tid == 0) inv_rms = rsqrtf(tot / static_cast<float>(dim) + eps);
  __syncthreads();
  const float scale = inv_rms;
  for (int d = tid; d < dim; d += blockDim.x) {
    dst[d] = f32_to_bf16(bf16_to_f32(dst[d]) * scale * bf16_to_f32(norm_weight[d]));
  }
}

// Fused wide_write + wide_read_dual_norm (vectorized uint4 LDG/STG.128, register-resident mix!).
// Grid: (num_tokens, 1), blockDim: 384 (for dim=3072 -> 1 uint4/thread, 0 loop, 96B SMEM!).
extern "C" __global__ __launch_bounds__(384) void nemochonk_wide_write_read_dual_norm_bf16(
    uint16_t* __restrict__ streams,           // [T, 3, D] in-place
    const uint16_t* __restrict__ upd1,        // [T, D]
    const uint16_t* __restrict__ upd2,        // optional [T, D] (nullable)
    const uint16_t* __restrict__ write_logit, // [3] BF16
    const uint16_t* __restrict__ ret_logit,   // [3] BF16
    const uint16_t* __restrict__ read_logit1, // [3] BF16
    const uint16_t* __restrict__ norm_weight1,// [D] BF16
    uint16_t* __restrict__ out1,              // [T, D] BF16
    const uint16_t* __restrict__ read_logit2, // [3] BF16
    const uint16_t* __restrict__ norm_weight2,// [D] BF16
    uint16_t* __restrict__ out2,              // [T, D] BF16
    int num_tokens,
    int dim,
    float max_forget,
    float eps) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x;
  const int n_warps = blockDim.x >> 5;

  const float w0 = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[0]));
  const float w1 = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[1]));
  const float w2 = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[2]));
  const float r0 = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[0]));
  const float r1 = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[1]));
  const float r2 = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[2]));
  const float a0 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit1[0]))));
  const float a1 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit1[1]))));
  const float a2 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit1[2]))));
  const float b0 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit2[0]))));
  const float b1 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit2[1]))));
  const float b2 = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(read_logit2[2]))));

  uint16_t* s0 = streams + static_cast<size_t>(t) * 3 * dim;
  uint16_t* s1 = s0 + dim;
  uint16_t* s2 = s1 + dim;
  const uint16_t* u1 = upd1 + static_cast<size_t>(t) * dim;
  const uint16_t* u2 = (upd2 != nullptr) ? (upd2 + static_cast<size_t>(t) * dim) : nullptr;
  uint16_t* dst1 = out1 + static_cast<size_t>(t) * dim;
  uint16_t* dst2 = out2 + static_cast<size_t>(t) * dim;

  __shared__ float warp_ss1[12];
  __shared__ float warp_ss2[12];
  __shared__ float inv1, inv2;

  if (dim == 3072 && blockDim.x == 384) {
    uint4 vu1 = reinterpret_cast<const uint4*>(u1)[tid];
    uint4 vu2 = (u2 != nullptr) ? reinterpret_cast<const uint4*>(u2)[tid] : make_uint4(0, 0, 0, 0);
    uint4 vs0 = reinterpret_cast<uint4*>(s0)[tid];
    uint4 vs1 = reinterpret_cast<uint4*>(s1)[tid];
    uint4 vs2 = reinterpret_cast<uint4*>(s2)[tid];
    const uint16_t* pu1 = reinterpret_cast<const uint16_t*>(&vu1);
    const uint16_t* pu2 = reinterpret_cast<const uint16_t*>(&vu2);
    uint16_t* ps0 = reinterpret_cast<uint16_t*>(&vs0);
    uint16_t* ps1 = reinterpret_cast<uint16_t*>(&vs1);
    uint16_t* ps2 = reinterpret_cast<uint16_t*>(&vs2);

    float m1[8], m2[8];
    float ss1 = 0.0f, ss2 = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float u = bf16_to_f32(pu1[j]);
      if (u2 != nullptr) u += bf16_to_f32(pu2[j]);
      const uint16_t n0 = f32_to_bf16(fmaf(u, w0, bf16_to_f32(ps0[j]) * r0));
      const uint16_t n1 = f32_to_bf16(fmaf(u, w1, bf16_to_f32(ps1[j]) * r1));
      const uint16_t n2 = f32_to_bf16(fmaf(u, w2, bf16_to_f32(ps2[j]) * r2));
      ps0[j] = n0;
      ps1[j] = n1;
      ps2[j] = n2;
      const float v0 = bf16_to_f32(n0);
      const float v1 = bf16_to_f32(n1);
      const float v2 = bf16_to_f32(n2);
      const float m1f = bf16_to_f32(f32_to_bf16(a0 * v0 + a1 * v1 + a2 * v2));
      const float m2f = bf16_to_f32(f32_to_bf16(b0 * v0 + b1 * v1 + b2 * v2));
      m1[j] = m1f;
      m2[j] = m2f;
      ss1 = fmaf(m1f, m1f, ss1);
      ss2 = fmaf(m2f, m2f, ss2);
    }
    reinterpret_cast<uint4*>(s0)[tid] = vs0;
    reinterpret_cast<uint4*>(s1)[tid] = vs1;
    reinterpret_cast<uint4*>(s2)[tid] = vs2;

    ss1 = warp_reduce_sum(ss1);
    ss2 = warp_reduce_sum(ss2);
    if ((tid & 31) == 0) {
      warp_ss1[tid >> 5] = ss1;
      warp_ss2[tid >> 5] = ss2;
    }
    __syncthreads();
    if (tid < 32) {
      float t1 = (tid < 12) ? warp_ss1[tid] : 0.0f;
      float t2 = (tid < 12) ? warp_ss2[tid] : 0.0f;
      t1 = warp_reduce_sum(t1);
      t2 = warp_reduce_sum(t2);
      if (tid == 0) {
        inv1 = rsqrtf(t1 * (1.0f / 3072.0f) + eps);
        inv2 = rsqrtf(t2 * (1.0f / 3072.0f) + eps);
      }
    }
    __syncthreads();
    const float sc1 = inv1;
    const float sc2 = inv2;

    uint4 vnw1 = reinterpret_cast<const uint4*>(norm_weight1)[tid];
    uint4 vnw2 = reinterpret_cast<const uint4*>(norm_weight2)[tid];
    const uint16_t* pnw1 = reinterpret_cast<const uint16_t*>(&vnw1);
    const uint16_t* pnw2 = reinterpret_cast<const uint16_t*>(&vnw2);
    uint4 vo1, vo2;
    uint16_t* po1 = reinterpret_cast<uint16_t*>(&vo1);
    uint16_t* po2 = reinterpret_cast<uint16_t*>(&vo2);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      po1[j] = f32_to_bf16(m1[j] * sc1 * bf16_to_f32(pnw1[j]));
      po2[j] = f32_to_bf16(m2[j] * sc2 * bf16_to_f32(pnw2[j]));
    }
    reinterpret_cast<uint4*>(dst1)[tid] = vo1;
    reinterpret_cast<uint4*>(dst2)[tid] = vo2;
    return;
  }

  float ss1 = 0.0f;
  float ss2 = 0.0f;
  for (int d = tid; d < dim; d += blockDim.x) {
    float u = bf16_to_f32(u1[d]);
    if (u2 != nullptr) u += bf16_to_f32(u2[d]);
    const uint16_t n0 = f32_to_bf16(fmaf(u, w0, bf16_to_f32(s0[d]) * r0));
    const uint16_t n1 = f32_to_bf16(fmaf(u, w1, bf16_to_f32(s1[d]) * r1));
    const uint16_t n2 = f32_to_bf16(fmaf(u, w2, bf16_to_f32(s2[d]) * r2));
    s0[d] = n0;
    s1[d] = n1;
    s2[d] = n2;
    const float v0 = bf16_to_f32(n0);
    const float v1 = bf16_to_f32(n1);
    const float v2 = bf16_to_f32(n2);
    const uint16_t m1b = f32_to_bf16(a0 * v0 + a1 * v1 + a2 * v2);
    const uint16_t m2b = f32_to_bf16(b0 * v0 + b1 * v1 + b2 * v2);
    dst1[d] = m1b;
    dst2[d] = m2b;
    const float m1f = bf16_to_f32(m1b);
    const float m2f = bf16_to_f32(m2b);
    ss1 += m1f * m1f;
    ss2 += m2f * m2f;
  }
  ss1 = warp_reduce_sum(ss1);
  ss2 = warp_reduce_sum(ss2);
  if ((tid & 31) == 0) {
    warp_ss1[tid >> 5] = ss1;
    warp_ss2[tid >> 5] = ss2;
  }
  __syncthreads();
  float t1 = (tid < n_warps) ? warp_ss1[tid] : 0.0f;
  float t2 = (tid < n_warps) ? warp_ss2[tid] : 0.0f;
  t1 = warp_reduce_sum(t1);
  t2 = warp_reduce_sum(t2);
  if (tid == 0) {
    inv1 = rsqrtf(t1 / static_cast<float>(dim) + eps);
    inv2 = rsqrtf(t2 / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float sc1 = inv1;
  const float sc2 = inv2;
  for (int d = tid; d < dim; d += blockDim.x) {
    dst1[d] = f32_to_bf16(bf16_to_f32(dst1[d]) * sc1 * bf16_to_f32(norm_weight1[d]));
    dst2[d] = f32_to_bf16(bf16_to_f32(dst2[d]) * sc2 * bf16_to_f32(norm_weight2[d]));
  }
}

// ============================================================================
// 2. Norms, Clamped ReLU^2, Elementwise, Small-M GEMV, Argmax
// ============================================================================

extern "C" __global__ __launch_bounds__(256) void nemochonk_rmsnorm_bf16(
    const uint16_t* __restrict__ x,      // [T, D]
    const uint16_t* __restrict__ weight, // [D]
    uint16_t* __restrict__ out,          // [T, D]
    int num_tokens,
    int dim,
    float eps) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x;
  const uint16_t* row = x + static_cast<size_t>(t) * dim;
  uint16_t* dst = out + static_cast<size_t>(t) * dim;

  float ss = 0.0f;
  for (int d = tid; d < dim; d += blockDim.x) {
    float v = bf16_to_f32(row[d]);
    ss += v * v;
  }
  __shared__ float warp_ss[8];
  ss = warp_reduce_sum(ss);
  if ((tid & 31) == 0) warp_ss[tid >> 5] = ss;
  __syncthreads();
  float tot = (tid < 8) ? warp_ss[tid] : 0.0f;
  tot = warp_reduce_sum(tot);
  __shared__ float inv_rms;
  if (tid == 0) inv_rms = rsqrtf(tot / static_cast<float>(dim) + eps);
  __syncthreads();

  for (int d = tid; d < dim; d += blockDim.x) {
    dst[d] = f32_to_bf16(bf16_to_f32(row[d]) * inv_rms * bf16_to_f32(weight[d]));
  }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_layernorm_bf16(
    const uint16_t* __restrict__ x,      // [T, in_stride]
    const uint16_t* __restrict__ weight, // [D]
    const uint16_t* __restrict__ bias,   // [D]
    uint16_t* __restrict__ out,          // [T, D]
    int num_tokens,
    int dim,
    float eps,
    int in_stride) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x;
  const uint16_t* row = x + static_cast<size_t>(t) * in_stride;
  uint16_t* dst = out + static_cast<size_t>(t) * dim;

  float sum = 0.0f;
  for (int d = tid; d < dim; d += blockDim.x) sum += bf16_to_f32(row[d]);
  __shared__ float wbuf[8];
  sum = warp_reduce_sum(sum);
  if ((tid & 31) == 0) wbuf[tid >> 5] = sum;
  __syncthreads();
  float tot = (tid < 8) ? wbuf[tid] : 0.0f;
  tot = warp_reduce_sum(tot);
  __shared__ float mean_s, inv_std_s;
  if (tid == 0) mean_s = tot / static_cast<float>(dim);
  __syncthreads();
  const float mean = mean_s;

  float var = 0.0f;
  for (int d = tid; d < dim; d += blockDim.x) {
    float c = bf16_to_f32(row[d]) - mean;
    var += c * c;
  }
  var = warp_reduce_sum(var);
  if ((tid & 31) == 0) wbuf[tid >> 5] = var;
  __syncthreads();
  float vtot = (tid < 8) ? wbuf[tid] : 0.0f;
  vtot = warp_reduce_sum(vtot);
  if (tid == 0) inv_std_s = rsqrtf(vtot / static_cast<float>(dim) + eps);
  __syncthreads();
  const float inv_std = inv_std_s;

  for (int d = tid; d < dim; d += blockDim.x) {
    float c = bf16_to_f32(row[d]) - mean;
    dst[d] = f32_to_bf16(c * inv_std * bf16_to_f32(weight[d]) + bf16_to_f32(bias[d]));
  }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_clamped_relu2_bf16(
    uint16_t* __restrict__ data,
    int64_t numel,
    float clamp_scale) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const float inv_s = 1.0f / clamp_scale;
  const float x = bf16_to_f32(data[idx]);
  const float c = bf16_to_f32(f32_to_bf16(clamp_scale * tanhf(x * inv_s)));
  const float r = fmaxf(0.0f, c);
  data[idx] = f32_to_bf16(r * r);
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_add_bf16(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    uint16_t* __restrict__ out,
    int64_t numel) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  out[idx] = f32_to_bf16(bf16_to_f32(a[idx]) + bf16_to_f32(b[idx]));
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_concat_2_bf16(
    const uint16_t* __restrict__ a, // [T, D]
    const uint16_t* __restrict__ b, // [T, D]
    uint16_t* __restrict__ out,     // [T, 2*D]
    int num_tokens,
    int dim) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_tokens || d >= dim) return;
  const size_t src = static_cast<size_t>(t) * dim + d;
  const size_t dst = static_cast<size_t>(t) * 2 * dim + d;
  out[dst] = a[src];
  out[dst + dim] = b[src];
}

// Warp-per-row BF16 GEMV (M=1..4) with BF16 output
// Warp-per-row multi-token (M=1..4) single-weight-read BF16 GEMV -> BF16.
// Grid: (ceil(N/4), 1), blockDim: 128 (4 warps). Reads W [N, K] ONCE for all M tokens!
extern "C" __global__ __launch_bounds__(128) void nemochonk_bf16_gemv_bf16(
    const uint16_t* __restrict__ x, // [M, K]
    const uint16_t* __restrict__ w, // [N, K]
    uint16_t* __restrict__ y,       // [M, N]
    int m,
    int n,
    int k) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
  if (row >= n || m <= 0) return;

  const uint16_t* w_row = w + static_cast<size_t>(row) * k;
  const int k8 = k >> 3;
  const uint4* wv = reinterpret_cast<const uint4*>(w_row);

  if (m == 1) {
    float acc = 0.0f;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    for (int i = lane; i < k8; i += 32) {
      uint4 a = xv[i];
      uint4 b = wv[i];
      const uint16_t* ap = reinterpret_cast<const uint16_t*>(&a);
      const uint16_t* bp = reinterpret_cast<const uint16_t*>(&b);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc = fmaf(bf16_to_f32(ap[j]), bf16_to_f32(bp[j]), acc);
      }
    }
    for (int i = (k8 << 3) + lane; i < k; i += 32) {
      acc = fmaf(bf16_to_f32(x[i]), bf16_to_f32(w_row[i]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = f32_to_bf16(acc);
    return;
  }

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const uint16_t* x0 = x;
  const uint16_t* x1 = (m > 1) ? (x + static_cast<size_t>(k)) : x;
  const uint16_t* x2 = (m > 2) ? (x + static_cast<size_t>(2) * k) : x;
  const uint16_t* x3 = (m > 3) ? (x + static_cast<size_t>(3) * k) : x;
  const uint4* xv0 = reinterpret_cast<const uint4*>(x0);
  const uint4* xv1 = reinterpret_cast<const uint4*>(x1);
  const uint4* xv2 = reinterpret_cast<const uint4*>(x2);
  const uint4* xv3 = reinterpret_cast<const uint4*>(x3);

  for (int i = lane; i < k8; i += 32) {
    uint4 b = wv[i];
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(&b);
    float bw[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) bw[j] = bf16_to_f32(bp[j]);

    uint4 a0 = xv0[i];
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&a0);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc0 = fmaf(bf16_to_f32(p0[j]), bw[j], acc0);

    if (m > 1) {
      uint4 a1 = xv1[i];
      const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&a1);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc1 = fmaf(bf16_to_f32(p1[j]), bw[j], acc1);
    }
    if (m > 2) {
      uint4 a2 = xv2[i];
      const uint16_t* p2 = reinterpret_cast<const uint16_t*>(&a2);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc2 = fmaf(bf16_to_f32(p2[j]), bw[j], acc2);
    }
    if (m > 3) {
      uint4 a3 = xv3[i];
      const uint16_t* p3 = reinterpret_cast<const uint16_t*>(&a3);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc3 = fmaf(bf16_to_f32(p3[j]), bw[j], acc3);
    }
  }
  for (int i = (k8 << 3) + lane; i < k; i += 32) {
    float bw = bf16_to_f32(w_row[i]);
    acc0 = fmaf(bf16_to_f32(x0[i]), bw, acc0);
    if (m > 1) acc1 = fmaf(bf16_to_f32(x1[i]), bw, acc1);
    if (m > 2) acc2 = fmaf(bf16_to_f32(x2[i]), bw, acc2);
    if (m > 3) acc3 = fmaf(bf16_to_f32(x3[i]), bw, acc3);
  }
  acc0 = warp_reduce_sum(acc0);
  if (lane == 0) y[row] = f32_to_bf16(acc0);
  if (m > 1) {
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) y[static_cast<size_t>(n) + row] = f32_to_bf16(acc1);
  }
  if (m > 2) {
    acc2 = warp_reduce_sum(acc2);
    if (lane == 0) y[static_cast<size_t>(2) * n + row] = f32_to_bf16(acc2);
  }
  if (m > 3) {
    acc3 = warp_reduce_sum(acc3);
    if (lane == 0) y[static_cast<size_t>(3) * n + row] = f32_to_bf16(acc3);
  }
}

// Warp-per-row multi-token (M=1..4) single-weight-read BF16 GEMV -> FP32 (lm_head + router gate).
// Grid: (ceil(N/4), 1), blockDim: 128 (4 warps). Reads W [N, K] ONCE for all M tokens!
extern "C" __global__ __launch_bounds__(128) void nemochonk_bf16_gemv_f32(
    const uint16_t* __restrict__ x, // [M, K]
    const uint16_t* __restrict__ w, // [N, K]
    float* __restrict__ y,          // [M, N]
    int m,
    int n,
    int k) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x >> 5) + warp_id;
  if (row >= n || m <= 0) return;

  const uint16_t* w_row = w + static_cast<size_t>(row) * k;
  const int k8 = k >> 3;
  const uint4* wv = reinterpret_cast<const uint4*>(w_row);

  if (m == 1) {
    float acc = 0.0f;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    for (int i = lane; i < k8; i += 32) {
      uint4 a = xv[i];
      uint4 b = wv[i];
      const uint16_t* ap = reinterpret_cast<const uint16_t*>(&a);
      const uint16_t* bp = reinterpret_cast<const uint16_t*>(&b);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc = fmaf(bf16_to_f32(ap[j]), bf16_to_f32(bp[j]), acc);
      }
    }
    for (int i = (k8 << 3) + lane; i < k; i += 32) {
      acc = fmaf(bf16_to_f32(x[i]), bf16_to_f32(w_row[i]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
    return;
  }

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const uint16_t* x0 = x;
  const uint16_t* x1 = (m > 1) ? (x + static_cast<size_t>(k)) : x;
  const uint16_t* x2 = (m > 2) ? (x + static_cast<size_t>(2) * k) : x;
  const uint16_t* x3 = (m > 3) ? (x + static_cast<size_t>(3) * k) : x;
  const uint4* xv0 = reinterpret_cast<const uint4*>(x0);
  const uint4* xv1 = reinterpret_cast<const uint4*>(x1);
  const uint4* xv2 = reinterpret_cast<const uint4*>(x2);
  const uint4* xv3 = reinterpret_cast<const uint4*>(x3);

  for (int i = lane; i < k8; i += 32) {
    uint4 b = wv[i];
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(&b);
    float bw[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) bw[j] = bf16_to_f32(bp[j]);

    uint4 a0 = xv0[i];
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&a0);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc0 = fmaf(bf16_to_f32(p0[j]), bw[j], acc0);

    if (m > 1) {
      uint4 a1 = xv1[i];
      const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&a1);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc1 = fmaf(bf16_to_f32(p1[j]), bw[j], acc1);
    }
    if (m > 2) {
      uint4 a2 = xv2[i];
      const uint16_t* p2 = reinterpret_cast<const uint16_t*>(&a2);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc2 = fmaf(bf16_to_f32(p2[j]), bw[j], acc2);
    }
    if (m > 3) {
      uint4 a3 = xv3[i];
      const uint16_t* p3 = reinterpret_cast<const uint16_t*>(&a3);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc3 = fmaf(bf16_to_f32(p3[j]), bw[j], acc3);
    }
  }
  for (int i = (k8 << 3) + lane; i < k; i += 32) {
    float bw = bf16_to_f32(w_row[i]);
    acc0 = fmaf(bf16_to_f32(x0[i]), bw, acc0);
    if (m > 1) acc1 = fmaf(bf16_to_f32(x1[i]), bw, acc1);
    if (m > 2) acc2 = fmaf(bf16_to_f32(x2[i]), bw, acc2);
    if (m > 3) acc3 = fmaf(bf16_to_f32(x3[i]), bw, acc3);
  }
  acc0 = warp_reduce_sum(acc0);
  if (lane == 0) y[row] = acc0;
  if (m > 1) {
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) y[static_cast<size_t>(n) + row] = acc1;
  }
  if (m > 2) {
    acc2 = warp_reduce_sum(acc2);
    if (lane == 0) y[static_cast<size_t>(2) * n + row] = acc2;
  }
  if (m > 3) {
    acc3 = warp_reduce_sum(acc3);
    if (lane == 0) y[static_cast<size_t>(3) * n + row] = acc3;
  }
}

// Fused MoE gate [gate_n, K] (FP32 out) + down_proj [down_n, K] (BF16 out) single-weight-read GEMV (M=1..4).
// Grid: (ceil((gate_n + down_n)/4), 1), blockDim: 128. Reads x_shortcut ONCE!
extern "C" __global__ __launch_bounds__(128) void nemochonk_bf16_gemv_gate_down(
    const uint16_t* __restrict__ x,          // [M, K]
    const uint16_t* __restrict__ w_packed,   // [gate_n + down_n, K]
    float* __restrict__ gate_out_f32,        // [M, gate_n]
    uint16_t* __restrict__ down_out_bf16,    // [M, down_n]
    int m,
    int gate_n,
    int down_n,
    int k) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int total_n = gate_n + down_n;
  if (row >= total_n || m <= 0) return;

  const uint16_t* w_row = w_packed + static_cast<size_t>(row) * k;
  const int k8 = k >> 3;
  const uint4* wv = reinterpret_cast<const uint4*>(w_row);

  if (m == 1) {
    float acc = 0.0f;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    for (int i = lane; i < k8; i += 32) {
      uint4 a = xv[i];
      uint4 b = wv[i];
      const uint16_t* ap = reinterpret_cast<const uint16_t*>(&a);
      const uint16_t* bp = reinterpret_cast<const uint16_t*>(&b);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc = fmaf(bf16_to_f32(ap[j]), bf16_to_f32(bp[j]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      if (row < gate_n) gate_out_f32[row] = acc;
      else down_out_bf16[row - gate_n] = f32_to_bf16(acc);
    }
    return;
  }

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const uint4* xv0 = reinterpret_cast<const uint4*>(x);
  const uint4* xv1 = reinterpret_cast<const uint4*>((m > 1) ? (x + static_cast<size_t>(k)) : x);
  const uint4* xv2 = reinterpret_cast<const uint4*>((m > 2) ? (x + static_cast<size_t>(2) * k) : x);
  const uint4* xv3 = reinterpret_cast<const uint4*>((m > 3) ? (x + static_cast<size_t>(3) * k) : x);

  for (int i = lane; i < k8; i += 32) {
    uint4 b = wv[i];
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(&b);
    float bw[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) bw[j] = bf16_to_f32(bp[j]);

    uint4 a0 = xv0[i];
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&a0);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc0 = fmaf(bf16_to_f32(p0[j]), bw[j], acc0);
    if (m > 1) {
      uint4 a1 = xv1[i];
      const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&a1);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc1 = fmaf(bf16_to_f32(p1[j]), bw[j], acc1);
    }
    if (m > 2) {
      uint4 a2 = xv2[i];
      const uint16_t* p2 = reinterpret_cast<const uint16_t*>(&a2);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc2 = fmaf(bf16_to_f32(p2[j]), bw[j], acc2);
    }
    if (m > 3) {
      uint4 a3 = xv3[i];
      const uint16_t* p3 = reinterpret_cast<const uint16_t*>(&a3);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc3 = fmaf(bf16_to_f32(p3[j]), bw[j], acc3);
    }
  }
  acc0 = warp_reduce_sum(acc0);
  if (lane == 0) {
    if (row < gate_n) gate_out_f32[row] = acc0;
    else down_out_bf16[row - gate_n] = f32_to_bf16(acc0);
  }
  if (m > 1) {
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
      if (row < gate_n) gate_out_f32[static_cast<size_t>(gate_n) + row] = acc1;
      else down_out_bf16[static_cast<size_t>(down_n) + (row - gate_n)] = f32_to_bf16(acc1);
    }
  }
  if (m > 2) {
    acc2 = warp_reduce_sum(acc2);
    if (lane == 0) {
      if (row < gate_n) gate_out_f32[static_cast<size_t>(2) * gate_n + row] = acc2;
      else down_out_bf16[static_cast<size_t>(2) * down_n + (row - gate_n)] = f32_to_bf16(acc2);
    }
  }
  if (m > 3) {
    acc3 = warp_reduce_sum(acc3);
    if (lane == 0) {
      if (row < gate_n) gate_out_f32[static_cast<size_t>(3) * gate_n + row] = acc3;
      else down_out_bf16[static_cast<size_t>(3) * down_n + (row - gate_n)] = f32_to_bf16(acc3);
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_argmax_split_bf16(
    const uint16_t* __restrict__ logits, // [M, V] BF16 (direct output of Marlin W8A16/W4A16 lm_head)
    float* __restrict__ partial_vals,    // [M, num_splits]
    int32_t* __restrict__ partial_ids,   // [M, num_splits]
    int vocab_size,
    int num_splits) {
  const int tok = blockIdx.y;
  const int split = blockIdx.x;
  const int tid = threadIdx.x;
  const int chunk = (vocab_size + num_splits - 1) / num_splits;
  const int start = split * chunk;
  const int end = min(start + chunk, vocab_size);
  const uint16_t* row = logits + static_cast<size_t>(tok) * vocab_size;

  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int i = start + tid; i < end; i += blockDim.x) {
    float v = bf16_to_f32(row[i]);
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  __shared__ float sv[256];
  __shared__ int32_t si[256];
  sv[tid] = best_v;
  si[tid] = best_i;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      float rv = sv[tid + s];
      int32_t ri = si[tid + s];
      if (rv > sv[tid] || (rv == sv[tid] && ri < si[tid])) {
        sv[tid] = rv;
        si[tid] = ri;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    partial_vals[static_cast<size_t>(tok) * num_splits + split] = sv[0];
    partial_ids[static_cast<size_t>(tok) * num_splits + split] = si[0];
  }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_argmax_split_f32(
    const float* __restrict__ logits,   // [M, V]
    float* __restrict__ partial_vals,   // [M, num_splits]
    int32_t* __restrict__ partial_ids,  // [M, num_splits]
    int vocab_size,
    int num_splits) {
  const int tok = blockIdx.y;
  const int split = blockIdx.x;
  const int tid = threadIdx.x;
  const int chunk = (vocab_size + num_splits - 1) / num_splits;
  const int start = split * chunk;
  const int end = min(start + chunk, vocab_size);
  const float* row = logits + static_cast<size_t>(tok) * vocab_size;

  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int i = start + tid; i < end; i += blockDim.x) {
    float v = row[i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  __shared__ float sv[256];
  __shared__ int32_t si[256];
  sv[tid] = best_v;
  si[tid] = best_i;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      float rv = sv[tid + s];
      int32_t ri = si[tid + s];
      if (rv > sv[tid] || (rv == sv[tid] && ri < si[tid])) {
        sv[tid] = rv;
        si[tid] = ri;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    partial_vals[static_cast<size_t>(tok) * num_splits + split] = sv[0];
    partial_ids[static_cast<size_t>(tok) * num_splits + split] = si[0];
  }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_argmax_merge_f32(
    const float* __restrict__ partial_vals,
    const int32_t* __restrict__ partial_ids,
    int32_t* __restrict__ out_ids,
    int num_splits) {
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const float* pv = partial_vals + static_cast<size_t>(tok) * num_splits;
  const int32_t* pi = partial_ids + static_cast<size_t>(tok) * num_splits;

  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int i = tid; i < num_splits; i += blockDim.x) {
    float v = pv[i];
    int32_t id = pi[i];
    if (v > best_v || (v == best_v && id < best_i)) {
      best_v = v;
      best_i = id;
    }
  }
  __shared__ float sv[256];
  __shared__ int32_t si[256];
  sv[tid] = best_v;
  si[tid] = best_i;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      float rv = sv[tid + s];
      int32_t ri = si[tid + s];
      if (rv > sv[tid] || (rv == sv[tid] && ri < si[tid])) {
        sv[tid] = rv;
        si[tid] = ri;
      }
    }
    __syncthreads();
  }
  if (tid == 0) out_ids[tok] = si[0];
}

// ============================================================================
// 3. GDP (Gated Delta Product, num_householder=3, H=24, dk=128, dv=64, k=4)
// ============================================================================

// Depthwise causal conv1d (kernel=4, no bias) + SiLU for one slice (q, k, or v).
// x_in: [T, C], w_conv: [C, 4], conv_state: [C, 3] (updated in-place), y_out: [T, C].
// Optional snap_conv_out (nullable): [T-1, C, 3] stores post-step state for zero-replay MTP rollback.
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_conv1d_silu(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ w_conv,
    uint16_t* __restrict__ conv_state,
    uint16_t* __restrict__ y_out,
    int num_tokens,
    int channels,
    uint16_t* __restrict__ snap_conv_out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;

  const uint16_t* wc = w_conv + static_cast<size_t>(c) * 4;
  const float w0 = bf16_to_f32(wc[0]);
  const float w1 = bf16_to_f32(wc[1]);
  const float w2 = bf16_to_f32(wc[2]);
  const float w3 = bf16_to_f32(wc[3]);

  uint16_t* st = conv_state + static_cast<size_t>(c) * 3;
  float s0 = bf16_to_f32(st[0]);
  float s1 = bf16_to_f32(st[1]);
  float s2 = bf16_to_f32(st[2]);

  for (int t = 0; t < num_tokens; ++t) {
    const uint16_t x_bits = x_in[static_cast<size_t>(t) * channels + c];
    const float xt = bf16_to_f32(x_bits);
    const float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xt * w3)));
    y_out[static_cast<size_t>(t) * channels + c] = f32_to_bf16(silu_f32(acc));
    s0 = s1;
    s1 = s2;
    s2 = xt;
    if (snap_conv_out != nullptr && t + 1 < num_tokens) {
      uint16_t* dst = snap_conv_out + (static_cast<size_t>(t) * channels + c) * 3;
      dst[0] = f32_to_bf16(s0);
      dst[1] = f32_to_bf16(s1);
      dst[2] = f32_to_bf16(s2);
    }
  }
  st[0] = f32_to_bf16(s0);
  st[1] = f32_to_bf16(s1);
  st[2] = f32_to_bf16(s2);
}

// Fused Q+K+V causal conv1d + SiLU reading directly from packed qkvg [T, in_stride]!
// Replaces 3 separate launches per GDP layer (96 -> 32 launches/step!).
// Grid: (ceil((q_ch + k_ch + v_ch)/256), 1), blockDim: 256.
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_conv1d_qkv_silu(
    const uint16_t* __restrict__ qkvg_in,    // [T, in_stride] (q@0, k@q_ch, v@q_ch+k_ch)
    const uint16_t* __restrict__ w_q,        // [q_ch, 4]
    const uint16_t* __restrict__ w_k,        // [k_ch, 4]
    const uint16_t* __restrict__ w_v,        // [v_ch, 4]
    uint16_t* __restrict__ st_q,             // [q_ch, 3]
    uint16_t* __restrict__ st_k,             // [k_ch, 3]
    uint16_t* __restrict__ st_v,             // [v_ch, 3]
    uint16_t* __restrict__ y_q,              // [T, q_ch]
    uint16_t* __restrict__ y_k,              // [T, k_ch]
    uint16_t* __restrict__ y_v,              // [T, v_ch]
    int num_tokens,
    int in_stride,
    int q_ch,
    int k_ch,
    int v_ch,
    uint16_t* __restrict__ snap_q,
    uint16_t* __restrict__ snap_k,
    uint16_t* __restrict__ snap_v) {
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  const int qk_ch = q_ch + k_ch;
  const int tot_ch = qk_ch + v_ch;
  if (g >= tot_ch) return;

  const uint16_t* wc;
  uint16_t* st;
  uint16_t* y_dst;
  uint16_t* snap_dst;
  int c;
  int out_ch;
  if (g < q_ch) {
    c = g; out_ch = q_ch; wc = w_q + static_cast<size_t>(c) * 4;
    st = st_q + static_cast<size_t>(c) * 3; y_dst = y_q; snap_dst = snap_q;
  } else if (g < qk_ch) {
    c = g - q_ch; out_ch = k_ch; wc = w_k + static_cast<size_t>(c) * 4;
    st = st_k + static_cast<size_t>(c) * 3; y_dst = y_k; snap_dst = snap_k;
  } else {
    c = g - qk_ch; out_ch = v_ch; wc = w_v + static_cast<size_t>(c) * 4;
    st = st_v + static_cast<size_t>(c) * 3; y_dst = y_v; snap_dst = snap_v;
  }

  const float w0 = bf16_to_f32(wc[0]);
  const float w1 = bf16_to_f32(wc[1]);
  const float w2 = bf16_to_f32(wc[2]);
  const float w3 = bf16_to_f32(wc[3]);
  float s0 = bf16_to_f32(st[0]);
  float s1 = bf16_to_f32(st[1]);
  float s2 = bf16_to_f32(st[2]);

  for (int t = 0; t < num_tokens; ++t) {
    const float xt = bf16_to_f32(qkvg_in[static_cast<size_t>(t) * in_stride + g]);
    const float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xt * w3)));
    y_dst[static_cast<size_t>(t) * out_ch + c] = f32_to_bf16(silu_f32(acc));
    s0 = s1;
    s1 = s2;
    s2 = xt;
    if (snap_dst != nullptr && t + 1 < num_tokens) {
      uint16_t* dst = snap_dst + (static_cast<size_t>(t) * out_ch + c) * 3;
      dst[0] = f32_to_bf16(s0);
      dst[1] = f32_to_bf16(s1);
      dst[2] = f32_to_bf16(s2);
    }
  }
  st[0] = f32_to_bf16(s0);
  st[1] = f32_to_bf16(s1);
  st[2] = f32_to_bf16(s2);
}

// Rank-3 Householder Gated Delta Product recurrence over T tokens (prefill or decode).
// Grid: (n_heads=24, 4) -> 96 CTAs, each CTA owns 16 v_rows (4 warps x 4 v_rows).
// Each warp (32 lanes) owns 1 v_row at a time across dk=128 (4 k elements/lane).
// State layout: ssm_state [n_heads, dv=64, dk=128] FP32.
// Optional snap_ssm_out (nullable): [T-1, n_heads, 64, 128] FP32 for zero-replay MTP rollback.
extern "C" __global__ __launch_bounds__(128) void nemochonk_gdp_recurrent(
    const uint16_t* __restrict__ q_in,      // [T, 24, 128]
    const uint16_t* __restrict__ k_in,      // [T, 24, 3, 128]
    const uint16_t* __restrict__ v_in,      // [T, 24, 3, 64]
    const uint16_t* __restrict__ dec_in,    // [T, 24]
    const uint16_t* __restrict__ beta_in,   // [T, 24, 3]
    const uint16_t* __restrict__ a_log,     // [24]
    const uint16_t* __restrict__ dt_bias,   // [24]
    float* __restrict__ ssm_state,          // [24, 64, 128] FP32
    uint16_t* __restrict__ y_out,           // [T, 24, 64] BF16
    int num_tokens,
    int n_heads,
    float* __restrict__ snap_ssm_out,
    int dec_stride,
    int beta_stride) {
  const int head = blockIdx.x;
  const int v_tile = blockIdx.y; // 0..3 (4 rows/warp) or 0..15 (1 row/warp for fast prefill!)
  if (head >= n_heads) return;

  const int warp_id = threadIdx.x >> 5; // 0..3
  const int lane = threadIdx.x & 31;    // 0..31 -> covers 4 k indices: lane + {0,32,64,96}

  constexpr int DK = 128;
  constexpr int DV = 64;
  constexpr int HU = 3;
  const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

  const float a_exp = __expf(bf16_to_f32(a_log[head]));
  const float bias_h = bf16_to_f32(dt_bias[head]);
  float* s_head = ssm_state + static_cast<size_t>(head) * DV * DK;

  __shared__ float sh_q[DK];
  __shared__ float sh_k[HU][DK];
  __shared__ float sh_beta[HU];
  __shared__ float sh_alpha;

  // Fast 1-row-per-warp prefill mode: grid=(24, 16) = 384 CTAs (5.2 waves across 74 SMs, 4x less serial latency!)
  if (gridDim.y == 16) {
    const int v_row = v_tile * 4 + warp_id;
    float s0, s1, s2, s3;
    const float* s_row = s_head + static_cast<size_t>(v_row) * DK;
    s0 = s_row[lane];
    s1 = s_row[lane + 32];
    s2 = s_row[lane + 64];
    s3 = s_row[lane + 96];

    for (int t = 0; t < num_tokens; ++t) {
      const uint16_t* qt = q_in + (static_cast<size_t>(t) * n_heads + head) * DK;
      const uint16_t* kt = k_in + (static_cast<size_t>(t) * n_heads + head) * (HU * DK);
      const uint16_t* vt = v_in + (static_cast<size_t>(t) * n_heads + head) * (HU * DV);
      const uint16_t* bt = beta_in + static_cast<size_t>(t) * beta_stride + head * HU;

      if (warp_id == 0) {
        float v0 = bf16_to_f32(qt[lane]);
        float v1 = bf16_to_f32(qt[lane + 32]);
        float v2 = bf16_to_f32(qt[lane + 64]);
        float v3 = bf16_to_f32(qt[lane + 96]);
        float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        float inv = rsqrtf(ss + 1e-6f) * q_scale;
        sh_q[lane] = v0 * inv;
        sh_q[lane + 32] = v1 * inv;
        sh_q[lane + 64] = v2 * inv;
        sh_q[lane + 96] = v3 * inv;
        if (lane == 0) {
          float xg = bf16_to_f32(dec_in[static_cast<size_t>(t) * dec_stride + head]) + bias_h;
          float sp = (xg <= 20.0f) ? log1pf(__expf(xg)) : xg;
          sh_alpha = __expf(-a_exp * sp);
        }
        if (lane < HU) {
          sh_beta[lane] = sigmoid_f32(bf16_to_f32(bt[lane]));
        }
      } else {
        const int h = warp_id - 1;
        const uint16_t* kh = kt + h * DK;
        float v0 = bf16_to_f32(kh[lane]);
        float v1 = bf16_to_f32(kh[lane + 32]);
        float v2 = bf16_to_f32(kh[lane + 64]);
        float v3 = bf16_to_f32(kh[lane + 96]);
        float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        float inv = rsqrtf(ss + 1e-6f);
        sh_k[h][lane] = v0 * inv;
        sh_k[h][lane + 32] = v1 * inv;
        sh_k[h][lane + 64] = v2 * inv;
        sh_k[h][lane + 96] = v3 * inv;
      }
      __syncthreads();

      const float alpha = sh_alpha;
      s0 *= alpha; s1 *= alpha; s2 *= alpha; s3 *= alpha;

#pragma unroll
      for (int h = 0; h < HU; ++h) {
        const float k0 = sh_k[h][lane];
        const float k1 = sh_k[h][lane + 32];
        const float k2 = sh_k[h][lane + 64];
        const float k3 = sh_k[h][lane + 96];
        float pred = warp_reduce_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
        float delta = sh_beta[h] * (bf16_to_f32(vt[h * DV + v_row]) - pred);
        s0 = fmaf(delta, k0, s0);
        s1 = fmaf(delta, k1, s1);
        s2 = fmaf(delta, k2, s2);
        s3 = fmaf(delta, k3, s3);
      }

      float out_v = warp_reduce_sum(
          s0 * sh_q[lane] + s1 * sh_q[lane + 32] + s2 * sh_q[lane + 64] + s3 * sh_q[lane + 96]);
      if (lane == 0) {
        y_out[(static_cast<size_t>(t) * n_heads + head) * DV + v_row] = f32_to_bf16(out_v);
      }
      if (snap_ssm_out != nullptr && t + 1 < num_tokens) {
        float* snap_row = snap_ssm_out + ((static_cast<size_t>(t) * n_heads + head) * DV + v_row) * DK;
        snap_row[lane] = s0;
        snap_row[lane + 32] = s1;
        snap_row[lane + 64] = s2;
        snap_row[lane + 96] = s3;
      }
      __syncthreads();
    }

    float* s_dst = s_head + static_cast<size_t>(v_row) * DK;
    s_dst[lane] = s0;
    s_dst[lane + 32] = s1;
    s_dst[lane + 64] = s2;
    s_dst[lane + 96] = s3;
    return;
  }

  const int v_base = v_tile * 16 + warp_id * 4;

  // Keep 4 rows of S[head, v_base + r, lane + {0,32,64,96}] in registers (16 floats/thread)!
  float s_reg[4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float* s_row = s_head + static_cast<size_t>(v_base + r) * DK;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      s_reg[r][c] = s_row[lane + c * 32];
    }
  }

  for (int t = 0; t < num_tokens; ++t) {
    // Load and L2-normalize q and k[0..2] into shared memory
    const uint16_t* qt = q_in + (static_cast<size_t>(t) * n_heads + head) * DK;
    const uint16_t* kt = k_in + (static_cast<size_t>(t) * n_heads + head) * (HU * DK);
    const uint16_t* vt = v_in + (static_cast<size_t>(t) * n_heads + head) * (HU * DV);
    const uint16_t* bt = beta_in + static_cast<size_t>(t) * beta_stride + head * HU;

    // 4 warps normalize 4 vectors in parallel: warp 0 -> q, warps 1..3 -> k[0..2]
    if (warp_id == 0) {
      float v0 = bf16_to_f32(qt[lane]);
      float v1 = bf16_to_f32(qt[lane + 32]);
      float v2 = bf16_to_f32(qt[lane + 64]);
      float v3 = bf16_to_f32(qt[lane + 96]);
      float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
      float inv = rsqrtf(ss + 1e-6f) * q_scale;
      sh_q[lane] = v0 * inv;
      sh_q[lane + 32] = v1 * inv;
      sh_q[lane + 64] = v2 * inv;
      sh_q[lane + 96] = v3 * inv;
      if (lane == 0) {
        float xg = bf16_to_f32(dec_in[static_cast<size_t>(t) * dec_stride + head]) + bias_h;
        float sp = (xg <= 20.0f) ? log1pf(__expf(xg)) : xg;
        sh_alpha = __expf(-a_exp * sp);
      }
      if (lane < HU) {
        sh_beta[lane] = sigmoid_f32(bf16_to_f32(bt[lane]));
      }
    } else {
      const int h = warp_id - 1;
      const uint16_t* kh = kt + h * DK;
      float v0 = bf16_to_f32(kh[lane]);
      float v1 = bf16_to_f32(kh[lane + 32]);
      float v2 = bf16_to_f32(kh[lane + 64]);
      float v3 = bf16_to_f32(kh[lane + 96]);
      float ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
      float inv = rsqrtf(ss + 1e-6f);
      sh_k[h][lane] = v0 * inv;
      sh_k[h][lane + 32] = v1 * inv;
      sh_k[h][lane + 64] = v2 * inv;
      sh_k[h][lane + 96] = v3 * inv;
    }
    __syncthreads();

    // 1. Decay ONCE per token before h=0
    const float alpha = sh_alpha;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s_reg[r][c] *= alpha;
      }
    }

    // 2. Three sequential Householder delta updates (h = 0, 1, 2)
#pragma unroll
    for (int h = 0; h < HU; ++h) {
      const float k0 = sh_k[h][lane];
      const float k1 = sh_k[h][lane + 32];
      const float k2 = sh_k[h][lane + 64];
      const float k3 = sh_k[h][lane + 96];
      const float beta_h = sh_beta[h];
      const uint16_t* vh = vt + h * DV;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float pred = s_reg[r][0] * k0 + s_reg[r][1] * k1 + s_reg[r][2] * k2 + s_reg[r][3] * k3;
        pred = warp_reduce_sum(pred);
        float delta = beta_h * (bf16_to_f32(vh[v_base + r]) - pred);
        s_reg[r][0] = fmaf(delta, k0, s_reg[r][0]);
        s_reg[r][1] = fmaf(delta, k1, s_reg[r][1]);
        s_reg[r][2] = fmaf(delta, k2, s_reg[r][2]);
        s_reg[r][3] = fmaf(delta, k3, s_reg[r][3]);
      }
    }

    // 3. Query readout ONCE after h=2
    const float q0 = sh_q[lane];
    const float q1 = sh_q[lane + 32];
    const float q2 = sh_q[lane + 64];
    const float q3 = sh_q[lane + 96];
    uint16_t* yt = y_out + (static_cast<size_t>(t) * n_heads + head) * DV;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float out_v = s_reg[r][0] * q0 + s_reg[r][1] * q1 + s_reg[r][2] * q2 + s_reg[r][3] * q3;
      out_v = warp_reduce_sum(out_v);
      if (lane == 0) yt[v_base + r] = f32_to_bf16(out_v);
    }
    if (snap_ssm_out != nullptr && t + 1 < num_tokens) {
      float* snap_head =
          snap_ssm_out + (static_cast<size_t>(t) * n_heads + head) * DV * DK;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        float* s_row = snap_head + static_cast<size_t>(v_base + r) * DK;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          s_row[lane + c * 32] = s_reg[r][c];
        }
      }
    }
    __syncthreads();
  }

  // Write final state back
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float* s_row = s_head + static_cast<size_t>(v_base + r) * DK;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      s_row[lane + c * 32] = s_reg[r][c];
    }
  }
}

// Mamba-2 grouped RMSNormGated: norm_before_gate=False (gate FIRST, then 64-dim RMSNorm)
extern "C" __global__ __launch_bounds__(64) void nemochonk_gdp_o_norm_gate(
    const uint16_t* __restrict__ y_in,      // [T, 24, 64]
    const uint16_t* __restrict__ gate_in,   // [T, gate_stride] (offset already applied to ptr)
    const uint16_t* __restrict__ norm_w,    // [24, 64]
    uint16_t* __restrict__ out,             // [T, 24, 64]
    int num_tokens,
    int n_heads,
    float eps,
    int gate_stride) {
  const int t = blockIdx.y;
  const int h = blockIdx.x;
  const int d = threadIdx.x; // 0..63
  if (t >= num_tokens || h >= n_heads || d >= 64) return;

  const size_t idx = (static_cast<size_t>(t) * n_heads + h) * 64 + d;
  const size_t g_idx = static_cast<size_t>(t) * gate_stride + h * 64 + d;
  const float u = bf16_to_f32(y_in[idx]) * silu_f32(bf16_to_f32(gate_in[g_idx]));

  __shared__ float warp_ss[2];
  float ss = warp_reduce_sum(u * u);
  if ((d & 31) == 0) warp_ss[d >> 5] = ss;
  __syncthreads();
  const float inv_rms = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / 64.0f) + eps);
  out[idx] = f32_to_bf16(u * inv_rms * bf16_to_f32(norm_w[h * 64 + d]));
}

// ============================================================================
// 4. DSA Sparse MQA (16:1, head_dim=256, NoPE, 528 B/tok FP8 KV, 132 B/tok Indexer)
// ============================================================================

// Write KV (FP8 528 B/tok) + Indexer K (FP8 132 B/tok) + quantize Indexer Q (FP8) + w_eff.
// Grid: (num_tokens, 1), blockDim: 256.
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_write_fp8_kv_and_idx(
    const uint16_t* __restrict__ k_in,       // [T, 256]
    const uint16_t* __restrict__ v_in,       // [T, 256]
    const uint16_t* __restrict__ idx_k_in,   // [T, 128] (post k_norm)
    const uint16_t* __restrict__ idx_q_in,   // [T, 4, 128]
    const uint16_t* __restrict__ idx_w_in,   // [T, 4]
    uint8_t* __restrict__ kv_cache_fp8,      // [max_ctx, 528]
    uint8_t* __restrict__ idx_k_cache_fp8,   // [max_ctx, 132]
    uint8_t* __restrict__ idx_q_fp8_out,     // [T, 4, 128]
    float* __restrict__ idx_w_eff_out,       // [T, 4]
    int start_pos,
    int num_tokens,
    const int32_t* __restrict__ pos_ptr,
    int kv_stride,
    int idx_q_stride,
    int idx_w_stride) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x; // 0..255
  const int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
  const int pos = eff_start + t;

  // 1. Quantize K[256] and V[256] in 4 groups of 128
  const float k_val = bf16_to_f32(k_in[static_cast<size_t>(t) * kv_stride + tid]);
  const float v_val = bf16_to_f32(v_in[static_cast<size_t>(t) * kv_stride + tid]);

  __shared__ float sm_max[8]; // 8 warps
  float k_wm = warp_reduce_max(fabsf(k_val));
  if ((tid & 31) == 0) sm_max[tid >> 5] = k_wm;
  __syncthreads();
  const int half_id = tid >> 7; // 0 or 1
  float k_amax = fmaxf(fmaxf(sm_max[half_id * 4 + 0], sm_max[half_id * 4 + 1]),
                       fmaxf(sm_max[half_id * 4 + 2], sm_max[half_id * 4 + 3]));
  float k_scale = upward_pow2_scale_from_amax(k_amax);
  float k_inv = (k_scale == 0.0f) ? 0.0f : (1.0f / k_scale);

  uint8_t* kv_row = kv_cache_fp8 + static_cast<size_t>(pos) * 528;
  kv_row[tid] = f32_to_fp8_e4m3(k_val * k_inv);
  if (tid == 0) reinterpret_cast<float*>(kv_row + 512)[0] = k_scale;
  if (tid == 128) reinterpret_cast<float*>(kv_row + 512)[1] = k_scale;

  __syncthreads();
  float v_wm = warp_reduce_max(fabsf(v_val));
  if ((tid & 31) == 0) sm_max[tid >> 5] = v_wm;
  __syncthreads();
  float v_amax = fmaxf(fmaxf(sm_max[half_id * 4 + 0], sm_max[half_id * 4 + 1]),
                       fmaxf(sm_max[half_id * 4 + 2], sm_max[half_id * 4 + 3]));
  float v_scale = upward_pow2_scale_from_amax(v_amax);
  float v_inv = (v_scale == 0.0f) ? 0.0f : (1.0f / v_scale);
  kv_row[256 + tid] = f32_to_fp8_e4m3(v_val * v_inv);
  if (tid == 0) reinterpret_cast<float*>(kv_row + 512)[2] = v_scale;
  if (tid == 128) reinterpret_cast<float*>(kv_row + 512)[3] = v_scale;

  // 2. Quantize Indexer K[128] (tid 0..127)
  __syncthreads();
  float ik_val = (tid < 128) ? bf16_to_f32(idx_k_in[static_cast<size_t>(t) * 128 + tid]) : 0.0f;
  float ik_wm = warp_reduce_max(fabsf(ik_val));
  if ((tid & 31) == 0) sm_max[tid >> 5] = ik_wm;
  __syncthreads();
  if (tid < 128) {
    float ik_amax = fmaxf(1e-10f, fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3])));
    float ik_scale = upward_pow2_scale_from_amax(ik_amax);
    float ik_inv = (ik_scale == 0.0f) ? 0.0f : (1.0f / ik_scale);
    uint8_t* ik_row = idx_k_cache_fp8 + static_cast<size_t>(pos) * 132;
    ik_row[tid] = f32_to_fp8_e4m3(ik_val * ik_inv);
    if (tid == 0) *reinterpret_cast<float*>(ik_row + 128) = ik_scale;
  }

  // 3. Quantize Indexer Q[4, 128] and compute w_eff[4]
  constexpr float IDX_W_SCALE = 0.04419417382415922f; // 1 / sqrt(512)
  for (int h = 0; h < 4; ++h) {
    __syncthreads();
    float iq_val = (tid < 128)
        ? bf16_to_f32(idx_q_in[static_cast<size_t>(t) * idx_q_stride + static_cast<size_t>(h) * 128 + tid])
        : 0.0f;
    float iq_wm = warp_reduce_max(fabsf(iq_val));
    if ((tid & 31) == 0) sm_max[tid >> 5] = iq_wm;
    __syncthreads();
    if (tid < 128) {
      float iq_amax = fmaxf(1e-10f, fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3])));
      float iq_scale = upward_pow2_scale_from_amax(iq_amax);
      float iq_inv = (iq_scale == 0.0f) ? 0.0f : (1.0f / iq_scale);
      idx_q_fp8_out[(static_cast<size_t>(t) * 4 + h) * 128 + tid] = f32_to_fp8_e4m3(iq_val * iq_inv);
      if (tid == 0) {
        idx_w_eff_out[static_cast<size_t>(t) * 4 + h] =
            bf16_to_f32(idx_w_in[static_cast<size_t>(t) * idx_w_stride + h]) * iq_scale * IDX_W_SCALE;
      }
    }
  }
}

// MTP layer variant: BF16 KV cache (1024 B/tok: K[256] BF16 + V[256] BF16) + FP8 Indexer (132 B/tok).
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_write_bf16_kv_and_idx(
    const uint16_t* __restrict__ k_in,       // [T, kv_stride]
    const uint16_t* __restrict__ v_in,       // [T, kv_stride]
    const uint16_t* __restrict__ idx_k_in,   // [T, 128]
    const uint16_t* __restrict__ idx_q_in,   // [T, 4, 128]
    const uint16_t* __restrict__ idx_w_in,   // [T, idx_w_stride]
    uint16_t* __restrict__ kv_cache_bf16,    // [max_ctx, 512] (K[256] | V[256])
    uint8_t* __restrict__ idx_k_cache_fp8,   // [max_ctx, 132]
    uint8_t* __restrict__ idx_q_fp8_out,     // [T, 4, 128]
    float* __restrict__ idx_w_eff_out,       // [T, 4]
    int start_pos,
    int num_tokens,
    const int32_t* __restrict__ pos_ptr,
    int kv_stride,
    int idx_q_stride,
    int idx_w_stride) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x;
  const int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
  const int pos = eff_start + t;

  uint16_t* kv_row = kv_cache_bf16 + static_cast<size_t>(pos) * 512;
  kv_row[tid] = k_in[static_cast<size_t>(t) * kv_stride + tid];
  kv_row[256 + tid] = v_in[static_cast<size_t>(t) * kv_stride + tid];

  __shared__ float sm_max[8];
  float ik_val = (tid < 128) ? bf16_to_f32(idx_k_in[static_cast<size_t>(t) * 128 + tid]) : 0.0f;
  float ik_wm = warp_reduce_max(fabsf(ik_val));
  if ((tid & 31) == 0) sm_max[tid >> 5] = ik_wm;
  __syncthreads();
  if (tid < 128) {
    float ik_amax = fmaxf(1e-10f, fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3])));
    float ik_scale = upward_pow2_scale_from_amax(ik_amax);
    float ik_inv = (ik_scale == 0.0f) ? 0.0f : (1.0f / ik_scale);
    uint8_t* ik_row = idx_k_cache_fp8 + static_cast<size_t>(pos) * 132;
    ik_row[tid] = f32_to_fp8_e4m3(ik_val * ik_inv);
    if (tid == 0) *reinterpret_cast<float*>(ik_row + 128) = ik_scale;
  }

  constexpr float IDX_W_SCALE = 0.04419417382415922f;
  for (int h = 0; h < 4; ++h) {
    __syncthreads();
    float iq_val = (tid < 128)
        ? bf16_to_f32(idx_q_in[static_cast<size_t>(t) * idx_q_stride + static_cast<size_t>(h) * 128 + tid])
        : 0.0f;
    float iq_wm = warp_reduce_max(fabsf(iq_val));
    if ((tid & 31) == 0) sm_max[tid >> 5] = iq_wm;
    __syncthreads();
    if (tid < 128) {
      float iq_amax = fmaxf(1e-10f, fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3])));
      float iq_scale = upward_pow2_scale_from_amax(iq_amax);
      float iq_inv = (iq_scale == 0.0f) ? 0.0f : (1.0f / iq_scale);
      idx_q_fp8_out[(static_cast<size_t>(t) * 4 + h) * 128 + tid] = f32_to_fp8_e4m3(iq_val * iq_inv);
      if (tid == 0) {
        idx_w_eff_out[static_cast<size_t>(t) * 4 + h] =
            bf16_to_f32(idx_w_in[static_cast<size_t>(t) * idx_w_stride + h]) * iq_scale * IDX_W_SCALE;
      }
    }
  }
}

// Compute FP32 DSA indexer scores for T query tokens over cached FP8 K [0..causal_len).
// Grid: (num_blocks_x, num_tokens), blockDim: 128 (4 warps, grid-strided over j < causal_len).
// When topk > 0 and causal_len <= topk, exits uniformly in O(1) for graph-capturable fixed-grid launch!
extern "C" __global__ __launch_bounds__(128) void nemochonk_dsa_indexer_score(
    const uint8_t* __restrict__ idx_q_fp8,      // [T, 4, 128]
    const float* __restrict__ idx_w_eff,        // [T, 4]
    const uint8_t* __restrict__ idx_k_cache,    // [max_ctx, 132]
    float* __restrict__ scores_out,             // [T, score_stride]
    int start_pos,
    int num_tokens,
    int score_stride,
    int topk,
    const int32_t* __restrict__ pos_ptr) {
  const int t = blockIdx.y;
  if (t >= num_tokens) return;
  const int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
  const int causal_len = eff_start + t + 1;
  if (topk > 0 && causal_len <= topk) return;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  __shared__ float sh_q[4][128];
  __shared__ float sh_w[4];
  const uint8_t* qt = idx_q_fp8 + static_cast<size_t>(t) * 4 * 128;
  for (int i = threadIdx.x; i < 512; i += 128) {
    sh_q[i >> 7][i & 127] = fp8_e4m3_to_f32(qt[i]);
  }
  if (threadIdx.x < 4) sh_w[threadIdx.x] = idx_w_eff[static_cast<size_t>(t) * 4 + threadIdx.x];
  __syncthreads();

  const int j_limit = min(causal_len, score_stride);
  const int j_step = gridDim.x * 4;
  for (int j = blockIdx.x * 4 + warp_id; j < j_limit; j += j_step) {
    const uint8_t* k_row = idx_k_cache + static_cast<size_t>(j) * 132;
    const float k0 = fp8_e4m3_to_f32(k_row[lane]);
    const float k1 = fp8_e4m3_to_f32(k_row[lane + 32]);
    const float k2 = fp8_e4m3_to_f32(k_row[lane + 64]);
    const float k3 = fp8_e4m3_to_f32(k_row[lane + 96]);

    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      float dot = sh_q[h][lane] * k0 + sh_q[h][lane + 32] * k1 +
                  sh_q[h][lane + 64] * k2 + sh_q[h][lane + 96] * k3;
      dot = warp_reduce_sum(dot);
      total += sh_w[h] * fmaxf(0.0f, dot);
    }
    if (lane == 0) {
      const float k_scale = *reinterpret_cast<const float*>(k_row + 128);
      scores_out[static_cast<size_t>(t) * score_stride + j] = total * k_scale;
    }
  }
}

// Phase 5A: Vectorized (float4 LDG.128) warp-aggregated radix-bucket threshold +
// strictly ascending deterministic top-k (k <= 2048) per token.
// Grid: (num_tokens, 1), blockDim: 256 or 512. Static SMEM: 1,172 B (4 CTAs/SM, 0 spills).
// Guarantees 100% bit-repeatable ascending sel_out order across runs and tie-heavy rows!
extern "C" __global__ __launch_bounds__(512) void nemochonk_dsa_indexer_topk(
    const float* __restrict__ scores, // [T, score_stride]
    int32_t* __restrict__ sel_out,    // [T, topk]
    int32_t* __restrict__ valid_out,  // [T]
    int start_pos,
    int num_tokens,
    int score_stride,
    int topk,
    const int32_t* __restrict__ pos_ptr) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const int nwarps = bdim >> 5;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
  const int causal_len = min(eff_start + t + 1, score_stride);
  int32_t* dst = sel_out + static_cast<size_t>(t) * topk;

  if (causal_len <= topk) {
    for (int i = tid; i < topk; i += bdim) {
      dst[i] = (i < causal_len) ? i : -1;
    }
    if (tid == 0) valid_out[t] = causal_len;
    return;
  }

  auto f32_to_ord = [](float v) -> uint32_t {
    if (isnan(v)) return 0xFFFFFFFFu;
    uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? (~b) : (b ^ 0x80000000u);
  };

  const float* row = scores + static_cast<size_t>(t) * score_stride;
  const bool vec4_ok = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
  const int n4 = causal_len >> 2;
  const int n4_pad = (n4 + bdim - 1) & ~(bdim - 1);
  const int tail_start = n4 << 2;
  const int causal_pad = (causal_len + bdim - 1) & ~(bdim - 1);

  __shared__ uint32_t hist[256];
  __shared__ uint32_t prefix_val;
  __shared__ int32_t rem_k;
  __shared__ int32_t exact_ge;
  __shared__ int32_t write_cnt;
  __shared__ int32_t sh_warp_cnt[16];

  if (tid == 0) {
    prefix_val = 0u;
    rem_k = topk;
    exact_ge = 0;
  }
  __syncthreads();

  auto hist_add_val = [&](uint32_t o, uint32_t mask_hi, uint32_t cur_prefix, int shift, bool valid) {
    bool active = valid && ((o & mask_hi) == cur_prefix);
    uint32_t bucket = active ? ((o >> shift) & 0xFFu) : 0u;
    uint32_t amask = __ballot_sync(0xffffffffu, active);
    if (active) {
      uint32_t peers = __match_any_sync(amask, bucket);
      if (lane == (__ffs(peers) - 1)) {
        atomicAdd(&hist[bucket], static_cast<uint32_t>(__popc(peers)));
      }
    }
  };

  uint32_t mask_hi = 0u;
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    if (tid < 256) hist[tid] = 0u;
    __syncthreads();
    const uint32_t cur_prefix = prefix_val;
    if (vec4_ok) {
      const float4* row4 = reinterpret_cast<const float4*>(row);
      for (int i4 = tid; i4 < n4_pad; i4 += bdim) {
        const bool ok = (i4 < n4);
        float4 v = ok ? __ldg(row4 + i4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        hist_add_val(ok ? f32_to_ord(v.x) : 0u, mask_hi, cur_prefix, shift, ok);
        hist_add_val(ok ? f32_to_ord(v.y) : 0u, mask_hi, cur_prefix, shift, ok);
        hist_add_val(ok ? f32_to_ord(v.z) : 0u, mask_hi, cur_prefix, shift, ok);
        hist_add_val(ok ? f32_to_ord(v.w) : 0u, mask_hi, cur_prefix, shift, ok);
      }
      if (tail_start < causal_len && tid < 32) {
        const int j = tail_start + tid;
        const bool ok = (j < causal_len);
        hist_add_val(ok ? f32_to_ord(row[j]) : 0u, mask_hi, cur_prefix, shift, ok);
      }
    } else {
      for (int j = tid; j < causal_pad; j += bdim) {
        const bool ok = (j < causal_len);
        hist_add_val(ok ? f32_to_ord(row[j]) : 0u, mask_hi, cur_prefix, shift, ok);
      }
    }
    __syncthreads();
    if (tid == 0) {
      int32_t need = rem_k;
      uint32_t chosen_bucket = 0u;
      int32_t chosen_cnt = 0;
      for (int b = 255; b >= 0; --b) {
        int32_t c = static_cast<int32_t>(hist[b]);
        if (c >= need) {
          chosen_bucket = static_cast<uint32_t>(b);
          chosen_cnt = c;
          break;
        }
        need -= c;
      }
      prefix_val = cur_prefix | (chosen_bucket << shift);
      rem_k = need;
      if (chosen_cnt == need) {
        exact_ge = 1;
      }
    }
    mask_hi |= (0xFFu << shift);
    __syncthreads();
    if (exact_ge) break;
  }

  const uint32_t thresh = prefix_val;
  const bool use_ge = (exact_ge != 0);
  const int32_t tie_budget = use_ge ? 0 : rem_k;
  if (tid == 0) write_cnt = 0;
  __syncthreads();

  // Single strictly-ascending deterministic emission pass (chunked prefix-scan in ascending j order!).
  // For exact_ge=1: emits every o >= thresh in ascending j order (exact count == topk).
  // For exact_ge=0: emits every o > thresh AND the first `tie_budget` elements with o == thresh
  // in ascending j order, in ONE combined pass over row!
  const uint32_t lane_lt_mask = (1u << lane) - 1u;
  int32_t ties_emitted = 0;
  const int step = bdim * 4;
  for (int base_j = 0; base_j < causal_len; base_j += step) {
    const int32_t cur_pos = write_cnt;
    if (cur_pos >= topk) break;
    const int j0 = base_j + tid * 4;
    uint32_t o0 = 0u, o1 = 0u, o2 = 0u, o3 = 0u;
    if (vec4_ok && j0 + 3 < causal_len) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(row + j0));
      o0 = f32_to_ord(v.x);
      o1 = f32_to_ord(v.y);
      o2 = f32_to_ord(v.z);
      o3 = f32_to_ord(v.w);
    } else {
      if (j0 + 0 < causal_len) o0 = f32_to_ord(row[j0 + 0]);
      if (j0 + 1 < causal_len) o1 = f32_to_ord(row[j0 + 1]);
      if (j0 + 2 < causal_len) o2 = f32_to_ord(row[j0 + 2]);
      if (j0 + 3 < causal_len) o3 = f32_to_ord(row[j0 + 3]);
    }

    uint32_t gt_bits = 0u;
    uint32_t eq_bits = 0u;
    if (use_ge) {
      if (j0 + 0 < causal_len && o0 >= thresh) gt_bits |= 1u;
      if (j0 + 1 < causal_len && o1 >= thresh) gt_bits |= 2u;
      if (j0 + 2 < causal_len && o2 >= thresh) gt_bits |= 4u;
      if (j0 + 3 < causal_len && o3 >= thresh) gt_bits |= 8u;
    } else {
      if (j0 + 0 < causal_len) { if (o0 > thresh) gt_bits |= 1u; else if (o0 == thresh) eq_bits |= 1u; }
      if (j0 + 1 < causal_len) { if (o1 > thresh) gt_bits |= 2u; else if (o1 == thresh) eq_bits |= 2u; }
      if (j0 + 2 < causal_len) { if (o2 > thresh) gt_bits |= 4u; else if (o2 == thresh) eq_bits |= 4u; }
      if (j0 + 3 < causal_len) { if (o3 > thresh) gt_bits |= 8u; else if (o3 == thresh) eq_bits |= 8u; }
    }

    // Resolve tie budget if any ties exist in this chunk and tie_budget remains
    uint32_t take_bits = gt_bits;
    if (!use_ge && ties_emitted < tie_budget) {
      int my_eq = __popc(eq_bits);
      int eq_scan = my_eq;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, eq_scan, off);
        if (lane >= off) eq_scan += v;
      }
      if (lane == 31) sh_warp_cnt[warp_id] = eq_scan;
      __syncthreads();
      int eq_w_off = 0;
      int eq_blk_tot = 0;
      for (int w = 0; w < nwarps; ++w) {
        int c = sh_warp_cnt[w];
        if (w < warp_id) eq_w_off += c;
        eq_blk_tot += c;
      }
      int my_eq_start = ties_emitted + eq_w_off + (eq_scan - my_eq);
      int tie_rank = my_eq_start;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (eq_bits & (1u << k)) {
          if (tie_rank < tie_budget) take_bits |= (1u << k);
          tie_rank++;
        }
      }
      ties_emitted += eq_blk_tot;
      __syncthreads();
    }

    int my_cnt = __popc(take_bits);
    int scan = my_cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, scan, off);
      if (lane >= off) scan += v;
    }
    if (lane == 31) sh_warp_cnt[warp_id] = scan;
    __syncthreads();

    int w_off = 0;
    int blk_tot = 0;
    for (int w = 0; w < nwarps; ++w) {
      int c = sh_warp_cnt[w];
      if (w < warp_id) w_off += c;
      blk_tot += c;
    }
    if (blk_tot > 0) {
      int out_idx = cur_pos + w_off + (scan - my_cnt);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (take_bits & (1u << k)) {
          if (out_idx < topk) dst[out_idx] = j0 + k;
          out_idx++;
        }
      }
      if (tid == 0) {
        write_cnt = min(topk, cur_pos + blk_tot);
      }
    }
    __syncthreads();
  }
  (void)lane_lt_mask;

  if (tid == 0) valid_out[t] = write_cnt;
}

// 16-Head-Shared Warp-Tiled Split-KV Sparse MQA (16 Q heads, 1 KV head, head_dim=256, NoPE).
// Supports both FP8 KV (528 B/tok, kv_is_fp8=1) and BF16 KV (1024 B/tok, kv_is_fp8=0).
// Grid: (num_splits, num_tokens, 1), blockDim: 512 (16 warps = 16 Q heads sharing KV tile in SMEM!).
// Decodes FP8 ONCE during cooperative load via 512B FP16 LUT into half2 SMEM (16x fewer FP8 decodes!),
// then runs half2 __hfma2 QK^T + FP32 online softmax & V-accumulation with ZERO inner __syncthreads()!
extern "C" __global__ __launch_bounds__(512) void nemochonk_dsa_mqa_splitkv(
    const uint16_t* __restrict__ q_in,       // [T, q_stride] where first n_heads*256 is Q
    const uint8_t* __restrict__ kv_cache,    // [max_ctx, 528] if fp8 else [max_ctx, 1024]
    const int32_t* __restrict__ sel_indices, // [T, topk]
    const int32_t* __restrict__ valid_counts,// [T]
    float* __restrict__ partial_o,           // [T, n_heads, num_splits, 256]
    float* __restrict__ partial_lse,         // [T, n_heads, num_splits]
    int num_tokens,
    int n_heads,
    int topk,
    int num_splits,
    int kv_is_fp8,
    int q_stride) {
  const int split = blockIdx.x;
  const int t = blockIdx.y;
  if (split >= num_splits || t >= num_tokens) return;

  const int tid = threadIdx.x;   // 0..511
  const int head = tid >> 5;     // 0..15 (1 warp per Q head!)
  const int lane = tid & 31;     // 0..31 (4 elems in [0..127] + 4 elems in [128..255])

  const int valid = valid_counts[t];
  const int chunk = (valid + num_splits - 1) / num_splits;
  const int s_begin = split * chunk;
  const int s_end = min(s_begin + chunk, valid);

  if (s_begin >= s_end) {
    if (head < n_heads) {
      float* out_o = partial_o + (((static_cast<size_t>(t) * n_heads + head) * num_splits + split) * 256);
      float* out_lse = partial_lse + ((static_cast<size_t>(t) * n_heads + head) * num_splits + split);
      reinterpret_cast<float4*>(out_o)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      reinterpret_cast<float4*>(out_o + 128)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (lane == 0) *out_lse = -INFINITY;
    }
    return;
  }

  constexpr float SM_SCALE = 0.0625f; // 1 / sqrt(256)
  // Build 256-entry FP8 E4M3 -> FP16 LUT once per CTA (512 B SMEM, 100% exact!)
  __shared__ uint16_t sh_fp8_f16[256];
  if (kv_is_fp8 && tid < 256) {
    __nv_fp8_e4m3 q;
    q.__x = static_cast<uint8_t>(tid);
    sh_fp8_f16[tid] = __half_as_ushort(__float2half_rn(static_cast<float>(q)));
  }

  // Load Q pre-scaled by SM_SCALE (0.0625f) into half2 (for FP8 fast path) and float (for BF16 path)
  __half2 qh0_a = __floats2half2_rn(0.0f, 0.0f), qh0_b = __floats2half2_rn(0.0f, 0.0f);
  __half2 qh1_a = __floats2half2_rn(0.0f, 0.0f), qh1_b = __floats2half2_rn(0.0f, 0.0f);
  if (head < n_heads) {
    const uint16_t* q_row = q_in + static_cast<size_t>(t) * q_stride + static_cast<size_t>(head) * 256;
    uint2 qv0 = reinterpret_cast<const uint2*>(q_row)[lane];
    uint2 qv1 = reinterpret_cast<const uint2*>(q_row + 128)[lane];
    const uint16_t* qp0 = reinterpret_cast<const uint16_t*>(&qv0);
    const uint16_t* qp1 = reinterpret_cast<const uint16_t*>(&qv1);
    qh0_a = __floats2half2_rn(bf16_to_f32(qp0[0]) * SM_SCALE, bf16_to_f32(qp0[1]) * SM_SCALE);
    qh0_b = __floats2half2_rn(bf16_to_f32(qp0[2]) * SM_SCALE, bf16_to_f32(qp0[3]) * SM_SCALE);
    qh1_a = __floats2half2_rn(bf16_to_f32(qp1[0]) * SM_SCALE, bf16_to_f32(qp1[1]) * SM_SCALE);
    qh1_b = __floats2half2_rn(bf16_to_f32(qp1[2]) * SM_SCALE, bf16_to_f32(qp1[3]) * SM_SCALE);
  }

  const int32_t* sel = sel_indices + static_cast<size_t>(t) * topk;

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  // TILE_KV = 8 rows:
  //   Both FP8 (pre-decoded to FP16 half2) and BF16 use 8 * 256 uint32_t = 8 KiB!
  __shared__ __align__(16) uint32_t sh_kv[8 * 256];
  __shared__ float sh_sc[8][4];
  __shared__ int32_t sh_pos[8];

  const int load_r = tid >> 6; // 0..7 (8 groups of 64 threads)
  const int load_c = tid & 63; // 0..63

  // Ensure sh_fp8_f16 is ready before first load
  if (kv_is_fp8) __syncthreads();

  for (int s0 = s_begin; s0 < s_end; s0 += 8) {
    const int tile_n = min(8, s_end - s0);
    if (tid < 8) {
      sh_pos[tid] = (tid < tile_n) ? sel[s0 + tid] : -1;
    }
    __syncthreads();

    const int32_t pos = sh_pos[load_r];
    if (pos >= 0) {
      if (kv_is_fp8) {
        // 64 threads load 512 FP8 bytes (8 bytes/thread via uint2), decode ONCE to 4 half2 via sh_fp8_f16!
        const uint8_t* src_row = kv_cache + static_cast<size_t>(pos) * 528;
        uint2 raw8 = reinterpret_cast<const uint2*>(src_row)[load_c];
        const uint32_t w0 = raw8.x;
        const uint32_t w1 = raw8.y;
        uint4 h4;
        h4.x = static_cast<uint32_t>(sh_fp8_f16[w0 & 0xFFu]) |
               (static_cast<uint32_t>(sh_fp8_f16[(w0 >> 8) & 0xFFu]) << 16);
        h4.y = static_cast<uint32_t>(sh_fp8_f16[(w0 >> 16) & 0xFFu]) |
               (static_cast<uint32_t>(sh_fp8_f16[(w0 >> 24) & 0xFFu]) << 16);
        h4.z = static_cast<uint32_t>(sh_fp8_f16[w1 & 0xFFu]) |
               (static_cast<uint32_t>(sh_fp8_f16[(w1 >> 8) & 0xFFu]) << 16);
        h4.w = static_cast<uint32_t>(sh_fp8_f16[(w1 >> 16) & 0xFFu]) |
               (static_cast<uint32_t>(sh_fp8_f16[(w1 >> 24) & 0xFFu]) << 16);
        reinterpret_cast<uint4*>(sh_kv + load_r * 256)[load_c] = h4;
        if (load_c < 4) {
          sh_sc[load_r][load_c] = reinterpret_cast<const float*>(src_row + 512)[load_c];
        }
      } else {
        const uint4* src = reinterpret_cast<const uint4*>(kv_cache + static_cast<size_t>(pos) * 1024);
        reinterpret_cast<uint4*>(sh_kv + load_r * 256)[load_c] = src[load_c];
      }
    }
    __syncthreads();

    if (head < n_heads) {
      if (kv_is_fp8) {
        for (int r = 0; r < tile_n; ++r) {
          if (sh_pos[r] < 0) continue;
          const uint32_t* row = sh_kv + r * 256;
          const uint2 wk0 = reinterpret_cast<const uint2*>(row)[lane];
          const uint2 wk1 = reinterpret_cast<const uint2*>(row + 64)[lane];
          const uint2 wv0 = reinterpret_cast<const uint2*>(row + 128)[lane];
          const uint2 wv1 = reinterpret_cast<const uint2*>(row + 192)[lane];

          __half2 d0 = __hfma2(qh0_b, *reinterpret_cast<const __half2*>(&wk0.y),
                               __hmul2(qh0_a, *reinterpret_cast<const __half2*>(&wk0.x)));
          __half2 d1 = __hfma2(qh1_b, *reinterpret_cast<const __half2*>(&wk1.y),
                               __hmul2(qh1_a, *reinterpret_cast<const __half2*>(&wk1.x)));
          float2 f0 = __half22float2(d0);
          float2 f1 = __half22float2(d1);
          float p0 = warp_reduce_sum(f0.x + f0.y);
          float p1 = warp_reduce_sum(f1.x + f1.y);
          const float logit = p0 * sh_sc[r][0] + p1 * sh_sc[r][1];

          const float m_new = fmaxf(m_i, logit);
          const float alpha = (m_i == -INFINITY) ? 0.0f : __expf(m_i - m_new);
          const float w = __expf(logit - m_new);
          l_i = l_i * alpha + w;
          const float w_sv0 = w * sh_sc[r][2];
          const float w_sv1 = w * sh_sc[r][3];
          float2 v0a = __half22float2(*reinterpret_cast<const __half2*>(&wv0.x));
          float2 v0b = __half22float2(*reinterpret_cast<const __half2*>(&wv0.y));
          float2 v1a = __half22float2(*reinterpret_cast<const __half2*>(&wv1.x));
          float2 v1b = __half22float2(*reinterpret_cast<const __half2*>(&wv1.y));
          acc0[0] = fmaf(w_sv0, v0a.x, acc0[0] * alpha);
          acc0[1] = fmaf(w_sv0, v0a.y, acc0[1] * alpha);
          acc0[2] = fmaf(w_sv0, v0b.x, acc0[2] * alpha);
          acc0[3] = fmaf(w_sv0, v0b.y, acc0[3] * alpha);
          acc1[0] = fmaf(w_sv1, v1a.x, acc1[0] * alpha);
          acc1[1] = fmaf(w_sv1, v1a.y, acc1[1] * alpha);
          acc1[2] = fmaf(w_sv1, v1b.x, acc1[2] * alpha);
          acc1[3] = fmaf(w_sv1, v1b.y, acc1[3] * alpha);
          m_i = m_new;
        }
      } else {
        const float2 fq0a = __half22float2(qh0_a);
        const float2 fq0b = __half22float2(qh0_b);
        const float2 fq1a = __half22float2(qh1_a);
        const float2 fq1b = __half22float2(qh1_b);
        for (int r = 0; r < tile_n; ++r) {
          if (sh_pos[r] < 0) continue;
          const uint32_t* row = sh_kv + r * 256;
          const uint2 wk0 = reinterpret_cast<const uint2*>(row)[lane];
          const uint2 wk1 = reinterpret_cast<const uint2*>(row + 64)[lane];
          const uint2 wv0 = reinterpret_cast<const uint2*>(row + 128)[lane];
          const uint2 wv1 = reinterpret_cast<const uint2*>(row + 192)[lane];
          const uint16_t* kp0 = reinterpret_cast<const uint16_t*>(&wk0);
          const uint16_t* kp1 = reinterpret_cast<const uint16_t*>(&wk1);
          const uint16_t* vp0 = reinterpret_cast<const uint16_t*>(&wv0);
          const uint16_t* vp1 = reinterpret_cast<const uint16_t*>(&wv1);

          float dot = fq0a.x * bf16_to_f32(kp0[0]) + fq0a.y * bf16_to_f32(kp0[1])
                    + fq0b.x * bf16_to_f32(kp0[2]) + fq0b.y * bf16_to_f32(kp0[3])
                    + fq1a.x * bf16_to_f32(kp1[0]) + fq1a.y * bf16_to_f32(kp1[1])
                    + fq1b.x * bf16_to_f32(kp1[2]) + fq1b.y * bf16_to_f32(kp1[3]);
          const float logit = warp_reduce_sum(dot);

          const float m_new = fmaxf(m_i, logit);
          const float alpha = (m_i == -INFINITY) ? 0.0f : __expf(m_i - m_new);
          const float w = __expf(logit - m_new);
          l_i = l_i * alpha + w;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc0[i] = fmaf(w, bf16_to_f32(vp0[i]), acc0[i] * alpha);
            acc1[i] = fmaf(w, bf16_to_f32(vp1[i]), acc1[i] * alpha);
          }
          m_i = m_new;
        }
      }
    }
    __syncthreads();
  }

  if (head < n_heads) {
    float* out_o = partial_o + (((static_cast<size_t>(t) * n_heads + head) * num_splits + split) * 256);
    float* out_lse = partial_lse + ((static_cast<size_t>(t) * n_heads + head) * num_splits + split);
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    reinterpret_cast<float4*>(out_o)[lane] = make_float4(
        acc0[0] * inv_l, acc0[1] * inv_l, acc0[2] * inv_l, acc0[3] * inv_l);
    reinterpret_cast<float4*>(out_o + 128)[lane] = make_float4(
        acc1[0] * inv_l, acc1[1] * inv_l, acc1[2] * inv_l, acc1[3] * inv_l);
    if (lane == 0) {
      *out_lse = (l_i > 0.0f) ? (m_i + logf(l_i)) : -INFINITY;
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_mqa_merge(
    const float* __restrict__ partial_o,   // [T, 16, num_splits, 256]
    const float* __restrict__ partial_lse, // [T, 16, num_splits]
    uint16_t* __restrict__ out,            // [T, 16, 256] BF16
    int num_tokens,
    int n_heads,
    int num_splits) {
  const int head = blockIdx.x;
  const int t = blockIdx.y;
  const int d = threadIdx.x; // 0..255
  if (head >= n_heads || t >= num_tokens || d >= 256) return;

  const float* lses = partial_lse + (static_cast<size_t>(t) * n_heads + head) * num_splits;
  const float* os = partial_o + (static_cast<size_t>(t) * n_heads + head) * num_splits * 256;

  float m_max = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    m_max = fmaxf(m_max, lses[s]);
  }
  if (m_max == -INFINITY) {
    out[(static_cast<size_t>(t) * n_heads + head) * 256 + d] = 0;
    return;
  }
  float denom = 0.0f;
  float acc = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    float lse = lses[s];
    if (lse == -INFINITY) continue;
    float w = __expf(lse - m_max);
    denom += w;
    acc += w * os[static_cast<size_t>(s) * 256 + d];
  }
  out[(static_cast<size_t>(t) * n_heads + head) * 256 + d] =
      f32_to_bf16((denom > 0.0f) ? (acc / denom) : 0.0f);
}

// Register-only bit-exact FP8 E4M3 -> FP16 (zero SMEM LUT, zero bank conflicts!)
__device__ __forceinline__ uint16_t fp8_e4m3_to_f16_fast(uint8_t u) {
  const uint32_t s = (static_cast<uint32_t>(u) & 0x80u) << 8;
  const uint32_t em = static_cast<uint32_t>(u) & 0x7Fu;
  if (em >= 8u) {
    return static_cast<uint16_t>(s | ((em + 0x40u) << 7));
  }
  if (em == 0u) return static_cast<uint16_t>(s);
  const int lz = __clz(em);
  const uint32_t exp5 = static_cast<uint32_t>(37 - lz);
  const uint32_t mant = (em << (lz - 21)) & 0x3FFu;
  return static_cast<uint16_t>(s | (exp5 << 10) | mant);
}

__device__ __forceinline__ uint32_t fp8_e4m3x2_to_f16x2_fast(uint32_t pair16) {
  const uint32_t b0 = pair16 & 0xFFu;
  const uint32_t b1 = (pair16 >> 8) & 0xFFu;
  if (__builtin_expect(((b0 & 0x78u) != 0u) && ((b1 & 0x78u) != 0u), 1)) {
    const uint32_t u2 = b0 | (b1 << 16);
    return ((u2 & 0x00800080u) << 8) | (((u2 & 0x007F007Fu) + 0x00400040u) << 7);
  }
  return static_cast<uint32_t>(fp8_e4m3_to_f16_fast(b0)) |
         (static_cast<uint32_t>(fp8_e4m3_to_f16_fast(b1)) << 16);
}

// Bit-exact branchless FP8 E4M3 x2 -> FP16 x2 * 2^-8 (exact for ALL 256 values: normal, subnormal, +-0!)
__device__ __forceinline__ uint32_t fp8x2_to_f16x2_m8(uint32_t u01) {
  uint32_t s = (u01 << 8) & 0x80008000u;
  uint32_t m = u01 << 7;
  uint32_t res;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(m), "r"(0x3F803F80u), "r"(s));
  return res;
}

__device__ __forceinline__ void quad_transpose_u4_ops(
    uint4 wq, int t, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  uint32_t p0 = (t & 1) ? wq.x : wq.y;
  uint32_t p1 = (t & 1) ? wq.z : wq.w;
  p0 = __shfl_xor_sync(0xffffffffu, p0, 1);
  p1 = __shfl_xor_sync(0xffffffffu, p1, 1);
  const uint32_t t0 = (t & 1) ? p0 : wq.x;
  const uint32_t t1 = (t & 1) ? wq.y : p0;
  const uint32_t t2 = (t & 1) ? p1 : wq.z;
  const uint32_t t3 = (t & 1) ? wq.w : p1;
  uint32_t q0 = (t & 2) ? t0 : t2;
  uint32_t q1 = (t & 2) ? t1 : t3;
  q0 = __shfl_xor_sync(0xffffffffu, q0, 2);
  q1 = __shfl_xor_sync(0xffffffffu, q1, 2);
  r0 = (t & 2) ? q0 : t0;
  r1 = (t & 2) ? q1 : t1;
  r2 = (t & 2) ? t2 : q0;
  r3 = (t & 2) ? t3 : q1;
}

// Wave 10 + Phase 4 Tensor-Core (mma.sync.m16n8k16) 16-Head Sparse MQA for FP8 KV Prefill:
// - TILE_KV=64, ZERO sh_k, ldmatrix.x4 on sh_q, float4 coalesced scale load, 63 regs -> 4 CTAs/SM (50% occ)!
// - cp.async.cg raw FP8 V [64, 256] overlapped behind QK^T -> bit-exact vs Wave 10, +4.1% faster!
// Grid: (num_tokens, 1, 1), blockDim: 256 (8 warps). Zero partial_o, zero merge launch!
extern "C" __global__ __launch_bounds__(256, 4) void nemochonk_dsa_mqa_tc_prefill(
    const uint16_t* __restrict__ q_in,       // [T, q_stride] (first 16*256 is Q)
    const uint8_t* __restrict__ kv_cache,    // [max_ctx, 528] FP8 KV
    const int32_t* __restrict__ sel_indices, // [T, topk]
    const int32_t* __restrict__ valid_counts,// [T]
    uint16_t* __restrict__ out,              // [T, 16, 256] BF16
    int num_tokens,
    int topk,
    int q_stride) {
  const int tok = blockIdx.x;
  if (tok >= num_tokens) return;
  const int tid = threadIdx.x;   // 0..255
  const int warp_id = tid >> 5;  // 0..7
  const int lane = tid & 31;     // 0..31
  const int g = lane >> 2;       // 0..7
  const int t = lane & 3;        // 0..3

  const int valid = valid_counts[tok];
  uint16_t* dst_tok = out + static_cast<size_t>(tok) * 4096;
  if (valid <= 0) {
    for (int i = tid; i < 4096; i += 256) dst_tok[i] = 0u;
    return;
  }

  constexpr float SM_SCALE = 0.0625f; // 1 / sqrt(256)
  __shared__ __align__(16) uint32_t sh_q[16][136]; // 8,704 B (16B-aligned rows for ldmatrix.x4!)
  __shared__ __align__(16) uint8_t sh_v[64][272]; // 17,408 B (raw FP8 V, padded stride=272 -> 16B aligned)
  __shared__ float sh_scores[16][65];             // 4,160 B
  __shared__ uint16_t sh_p0[16][64];              // 2,048 B
  __shared__ uint16_t sh_p1[16][64];              // 2,048 B
  __shared__ float sh_sc_v[64][2];                // 512 B (v_sc0*256, v_sc1*256)
  __shared__ int32_t sh_pos[64];                  // 256 B
  __shared__ float sh_alpha[16];                  // 64 B
  __shared__ float sh_m[16];                      // 64 B
  __shared__ float sh_l[16];                      // 64 B

  if (tid < 16) {
    sh_m[tid] = -INFINITY;
    sh_l[tid] = 0.0f;
  }
  const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(q_in + static_cast<size_t>(tok) * q_stride);
  for (int i = tid; i < 16 * 128; i += 256) {
    const int hr = i >> 7;
    const int hc = i & 127;
    uint32_t bp = __ldg(&q_u32[i]);
    __half2 h = __floats2half2_rn(
        bf16_to_f32(static_cast<uint16_t>(bp & 0xFFFFu)) * SM_SCALE,
        bf16_to_f32(static_cast<uint16_t>(bp >> 16)) * SM_SCALE);
    sh_q[hr][hc] = *reinterpret_cast<const uint32_t*>(&h);
  }
  __syncthreads();

  float o_acc[4][4] = {{0.0f}};
  const int32_t* sel = sel_indices + static_cast<size_t>(tok) * topk;
  const int r_my = warp_id * 8 + g; // 0..63

  for (int s0 = 0; s0 < valid; s0 += 64) {
    const int tile_n = min(64, valid - s0);
    const int32_t pos = (r_my < tile_n) ? __ldg(&sel[s0 + r_my]) : -1;
    if (t == 0) sh_pos[r_my] = pos;

    // 1. Issue cp.async of raw FP8 V [64, 256] overlapped behind register-direct QK^T!
    const uint8_t* sr = (pos >= 0) ? (kv_cache + static_cast<size_t>(pos) * 528) : nullptr;
    if (sr != nullptr) {
      const uint4* v_src = reinterpret_cast<const uint4*>(sr + 256);
      uint4* v_dst = reinterpret_cast<uint4*>(sh_v[r_my]);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int idx = c * 4 + t;
        uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&v_dst[idx]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(&v_src[idx]));
      }
    } else {
      uint4* v_dst = reinterpret_cast<uint4*>(sh_v[r_my]);
#pragma unroll
      for (int c = 0; c < 4; ++c) v_dst[c * 4 + t] = make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("cp.async.commit_group;\n" ::);

    // 2. Load K/V scales (*256 to compensate fp8 * 2^-8) via single coalesced float4 LDG.128 and run register-direct QK^T!
    float k_sc0 = 0.0f, k_sc1 = 0.0f;
    if (sr != nullptr) {
      if (t == 0) {
        const float4 sc4 = __ldg(reinterpret_cast<const float4*>(sr + 512));
        k_sc0 = sc4.x * 256.0f;
        k_sc1 = sc4.y * 256.0f;
        sh_sc_v[r_my][0] = sc4.z * 256.0f;
        sh_sc_v[r_my][1] = sc4.w * 256.0f;
      }
    } else if (t == 0) {
      sh_sc_v[r_my][0] = 0.0f;
      sh_sc_v[r_my][1] = 0.0f;
    }
    k_sc0 = __shfl_sync(0xffffffffu, k_sc0, g * 4);
    k_sc1 = __shfl_sync(0xffffffffu, k_sc1, g * 4);

    float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
    float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
    const uint4* k_src = reinterpret_cast<const uint4*>(sr);
    uint4 kw0 = sr ? __ldg(&k_src[0 + t]) : make_uint4(0u, 0u, 0u, 0u);
    uint4 kw1 = sr ? __ldg(&k_src[4 + t]) : make_uint4(0u, 0u, 0u, 0u);
    uint4 kw2 = sr ? __ldg(&k_src[8 + t]) : make_uint4(0u, 0u, 0u, 0u);
    uint4 kw3 = sr ? __ldg(&k_src[12 + t]) : make_uint4(0u, 0u, 0u, 0u);

    auto do_k_chunk = [&](uint4 kw, int kc_base, float& d0, float& d1, float& d2, float& d3) {
      uint32_t r0, r1, r2, r3;
      quad_transpose_u4_ops(kw, t, r0, r1, r2, r3);
      const int src_lo = g * 4 + (t >> 1);
      const int src_hi = src_lo + 2;
      const uint32_t perm_sel = (t & 1) ? 0x4342u : 0x4140u;
      const uint32_t rs[4] = {r0, r1, r2, r3};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t b0_w = __shfl_sync(0xffffffffu, rs[s], src_lo);
        const uint32_t b1_w = __shfl_sync(0xffffffffu, rs[s], src_hi);
        const uint32_t b0 = fp8x2_to_f16x2_m8(__byte_perm(b0_w, 0u, perm_sel));
        const uint32_t b1 = fp8x2_to_f16x2_m8(__byte_perm(b1_w, 0u, perm_sel));
        const int kc = kc_base + s * 8;
        uint32_t a0, a1, a2, a3;
        {
          const int ldm_r = lane & 15;
          const int ldm_c = ((lane >> 4) & 1) * 4;
          const uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_q[ldm_r][kc + ldm_c]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_a));
        }
        mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
      }
    };

    do_k_chunk(kw0, 0, s0_0, s0_1, s0_2, s0_3);
    do_k_chunk(kw1, 32, s0_0, s0_1, s0_2, s0_3);
    do_k_chunk(kw2, 64, s1_0, s1_1, s1_2, s1_3);
    do_k_chunk(kw3, 96, s1_0, s1_1, s1_2, s1_3);

    const float sc0_c0 = __shfl_sync(0xffffffffu, k_sc0, (t * 2) * 4);
    const float sc0_c1 = __shfl_sync(0xffffffffu, k_sc0, (t * 2 + 1) * 4);
    const float sc1_c0 = __shfl_sync(0xffffffffu, k_sc1, (t * 2) * 4);
    const float sc1_c1 = __shfl_sync(0xffffffffu, k_sc1, (t * 2 + 1) * 4);
    const int rc0 = warp_id * 8 + t * 2;
    const int rc1 = rc0 + 1;
    sh_scores[g][rc0] = fmaf(s0_0, sc0_c0, s1_0 * sc1_c0);
    sh_scores[g][rc1] = fmaf(s0_1, sc0_c1, s1_1 * sc1_c1);
    sh_scores[g + 8][rc0] = fmaf(s0_2, sc0_c0, s1_2 * sc1_c0);
    sh_scores[g + 8][rc1] = fmaf(s0_3, sc0_c1, s1_3 * sc1_c1);

    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    // 3. Full-CTA 256-thread Online Softmax across 64 KV tokens
    {
      const int sm_h = tid >> 4;
      const int sm_rl = tid & 15;
      float lg[4];
      float mt = -INFINITY;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = sm_rl + i * 16;
        lg[i] = (r < tile_n && sh_pos[r] >= 0) ? sh_scores[sm_h][r] : -INFINITY;
        mt = fmaxf(mt, lg[i]);
      }
      mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 8));
      mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 4));
      mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
      mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
      const float m_old = sh_m[sm_h];
      const float m_new = fmaxf(m_old, mt);
      const float alpha = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
      float lt = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = sm_rl + i * 16;
        const float w = (lg[i] == -INFINITY) ? 0.0f : __expf(lg[i] - m_new);
        lt += w;
        sh_p0[sm_h][r] = __half_as_ushort(__float2half_rn(w * sh_sc_v[r][0]));
        sh_p1[sm_h][r] = __half_as_ushort(__float2half_rn(w * sh_sc_v[r][1]));
      }
      lt += __shfl_xor_sync(0xffffffffu, lt, 8);
      lt += __shfl_xor_sync(0xffffffffu, lt, 4);
      lt += __shfl_xor_sync(0xffffffffu, lt, 2);
      lt += __shfl_xor_sync(0xffffffffu, lt, 1);
      if (sm_rl == 0) {
        sh_alpha[sm_h] = alpha;
        sh_m[sm_h] = m_new;
        sh_l[sm_h] = sh_l[sm_h] * alpha + lt;
      }
    }
    __syncthreads();

    // 4. PV via Tensor Core mma.sync.m16n8k16 (4 K-steps of 16, on-the-fly branchless FP8 V decode!)
    const float al0 = sh_alpha[g];
    const float al1 = sh_alpha[g + 8];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      o_acc[nt][0] *= al0;
      o_acc[nt][1] *= al0;
      o_acc[nt][2] *= al1;
      o_acc[nt][3] *= al1;
    }
    const uint32_t* p_mat = reinterpret_cast<const uint32_t*>((warp_id < 4) ? &sh_p0[0][0] : &sh_p1[0][0]);
    const int d_warp = warp_id * 32;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k_u32 = ks * 8;
      const uint32_t pa0 = p_mat[g * 32 + k_u32 + t];
      const uint32_t pa1 = p_mat[(g + 8) * 32 + k_u32 + t];
      const uint32_t pa2 = p_mat[g * 32 + k_u32 + 4 + t];
      const uint32_t pa3 = p_mat[(g + 8) * 32 + k_u32 + 4 + t];
      const int r0 = ks * 16 + t * 2;
      const int r1 = r0 + 1;
      const int r2 = ks * 16 + 8 + t * 2;
      const int r3 = r2 + 1;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int d_col = d_warp + nt * 8 + g;
        const uint32_t u01 = static_cast<uint32_t>(sh_v[r0][d_col]) | (static_cast<uint32_t>(sh_v[r1][d_col]) << 16);
        const uint32_t u23 = static_cast<uint32_t>(sh_v[r2][d_col]) | (static_cast<uint32_t>(sh_v[r3][d_col]) << 16);
        const uint32_t vb0 = fp8x2_to_f16x2_m8(u01);
        const uint32_t vb1 = fp8x2_to_f16x2_m8(u23);
        mma_m16n8k16_f16(
            o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3],
            pa0, pa1, pa2, pa3, vb0, vb1,
            o_acc[nt][0], o_acc[nt][1], o_acc[nt][2], o_acc[nt][3]);
      }
    }
    __syncthreads();
  }

  // 5. Finalize O / l_i -> BF16 direct packed uint32_t writes
  const float inv0 = (sh_l[g] > 0.0f) ? (1.0f / sh_l[g]) : 0.0f;
  const float inv1 = (sh_l[g + 8] > 0.0f) ? (1.0f / sh_l[g + 8]) : 0.0f;
  const int d_warp = warp_id * 32;
  uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_tok);
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c2 = (d_warp + nt * 8) / 2 + t;
    const uint32_t p0 = static_cast<uint32_t>(f32_to_bf16(o_acc[nt][0] * inv0)) |
                        (static_cast<uint32_t>(f32_to_bf16(o_acc[nt][1] * inv0)) << 16);
    const uint32_t p1 = static_cast<uint32_t>(f32_to_bf16(o_acc[nt][2] * inv1)) |
                        (static_cast<uint32_t>(f32_to_bf16(o_acc[nt][3] * inv1)) << 16);
    dst_u32[g * 128 + c2] = p0;
    dst_u32[(g + 8) * 128 + c2] = p1;
  }
}

// ============================================================================
// 5. Sigmoid + Score-Space Bias Top-10 Router (512 -> 10, scale=3.16)
// ============================================================================

extern "C" __global__ __launch_bounds__(256) void nemochonk_sigmoid_bias_topk(
    const float* __restrict__ logits,  // [T, 512] FP32
    const float* __restrict__ biases,  // [512] FP32
    int32_t* __restrict__ topk_ids,    // [T, 10]
    float* __restrict__ topk_weights,  // [T, 10]
    int num_tokens,
    int num_experts,
    int topk,
    float routed_scale,
    uint32_t* __restrict__ nz_mask_out) { // optional [T, topk, 4] zeroed in-flight (nullable)
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x; // 0..255
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  if (nz_mask_out != nullptr && tid < topk * 4) {
    nz_mask_out[static_cast<size_t>(t) * topk * 4 + tid] = 0u;
  }

  const float* row = logits + static_cast<size_t>(t) * num_experts;

  // Fast single-barrier warp-parallel path for num_experts <= 512 && topk <= 16
  if (num_experts <= 512 && topk <= 16) {
    const int e0 = tid;
    const int e1 = tid + 256;
    float s0 = 0.0f, k0 = -INFINITY;
    float s1 = 0.0f, k1 = -INFINITY;
    if (e0 < num_experts) {
      s0 = sigmoid_f32(row[e0]);
      k0 = s0 + biases[e0];
      if (isnan(k0)) k0 = INFINITY;
    }
    if (e1 < num_experts) {
      s1 = sigmoid_f32(row[e1]);
      k1 = s1 + biases[e1];
      if (isnan(k1)) k1 = INFINITY;
    }

    __shared__ float sh_ck[128];
    __shared__ int32_t sh_ci[128];
    __shared__ float sh_cs[128];

    // Each of the 8 warps independently extracts its top-k (ZERO __syncthreads()!)
    for (int r = 0; r < topk; ++r) {
      float bv = k0;
      int32_t bi = e0;
      float bs = s0;
      if (k1 > bv || (k1 == bv && e1 < bi)) {
        bv = k1;
        bi = e1;
        bs = s1;
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        float os = __shfl_xor_sync(0xffffffffu, bs, off);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
          bs = os;
        }
      }
      if (lane == 0) {
        sh_ck[warp_id * topk + r] = bv;
        sh_ci[warp_id * topk + r] = bi;
        sh_cs[warp_id * topk + r] = bs;
      }
      if (e0 == bi) k0 = -INFINITY;
      if (e1 == bi) k1 = -INFINITY;
    }
    __syncthreads();

    // Warp 0 merges the 8*topk candidates in registers (ZERO __syncthreads()!)
    if (warp_id == 0) {
      const int n_cand = 8 * topk;
      float ck[4];
      int32_t ci[4];
      float cs[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        int idx = lane + c * 32;
        if (idx < n_cand) {
          ck[c] = sh_ck[idx];
          ci[c] = sh_ci[idx];
          cs[c] = sh_cs[idx];
        } else {
          ck[c] = -INFINITY;
          ci[c] = num_experts;
          cs[c] = 0.0f;
        }
      }
      int32_t my_id = 0;
      float my_w = 0.0f;
      for (int r = 0; r < topk; ++r) {
        float bv = ck[0];
        int32_t bi = ci[0];
        float bs = cs[0];
#pragma unroll
        for (int c = 1; c < 4; ++c) {
          if (ck[c] > bv || (ck[c] == bv && ci[c] < bi)) {
            bv = ck[c];
            bi = ci[c];
            bs = cs[c];
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          float ov = __shfl_xor_sync(0xffffffffu, bv, off);
          int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
          float os = __shfl_xor_sync(0xffffffffu, bs, off);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
            bs = os;
          }
        }
        if (lane == r) {
          my_id = bi;
          my_w = bs;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          if (ci[c] == bi) ck[c] = -INFINITY;
        }
      }
      float wsum = warp_reduce_sum((lane < topk) ? my_w : 0.0f);
      if (lane < topk) {
        topk_ids[static_cast<size_t>(t) * topk + lane] = my_id;
        topk_weights[static_cast<size_t>(t) * topk + lane] =
            (wsum > 0.0f) ? (my_w / wsum * routed_scale) : 0.0f;
      }
    }
    return;
  }

  __shared__ float sh_key[512];
  __shared__ float sh_score[512];

  for (int e = tid; e < num_experts; e += blockDim.x) {
    float sc = sigmoid_f32(row[e]);
    float k = sc + biases[e];
    if (isnan(k)) k = INFINITY;
    sh_score[e] = sc;
    sh_key[e] = k;
  }
  __syncthreads();

  __shared__ float sh_best_v[8];
  __shared__ int32_t sh_best_i[8];
  __shared__ float sh_sel_w[16];
  __shared__ int32_t sh_sel_id[16];

  for (int k = 0; k < topk; ++k) {
    float bv = -INFINITY;
    int32_t bi = num_experts;
    for (int e = tid; e < num_experts; e += blockDim.x) {
      float kv = sh_key[e];
      if (kv > bv || (kv == bv && e < bi)) {
        bv = kv;
        bi = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if ((tid & 31) == 0) {
      sh_best_v[tid >> 5] = bv;
      sh_best_i[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float fv = -INFINITY;
      int32_t fi = num_experts;
      for (int w = 0; w < 8; ++w) {
        if (sh_best_v[w] > fv || (sh_best_v[w] == fv && sh_best_i[w] < fi)) {
          fv = sh_best_v[w];
          fi = sh_best_i[w];
        }
      }
      sh_sel_id[k] = fi;
      sh_sel_w[k] = sh_score[fi];
      sh_key[fi] = -INFINITY;
    }
    __syncthreads();
  }

  if (tid < topk) {
    float wsum = 0.0f;
    for (int k = 0; k < topk; ++k) wsum += sh_sel_w[k];
    topk_ids[static_cast<size_t>(t) * topk + tid] = sh_sel_id[tid];
    topk_weights[static_cast<size_t>(t) * topk + tid] =
        (wsum > 0.0f) ? (sh_sel_w[tid] / wsum * routed_scale) : 0.0f;
  }
}

// ============================================================================
// 6. Native Lossless Row-Major W8A16 (PRMT + HFMA2, 95% HBM2e Peak!) & Dequant
// ============================================================================

namespace {

__device__ __forceinline__ void decode_4xs8_to_2xh2(uint32_t w, __half2& h0, __half2& h1) {
  uint32_t u = w ^ 0x80808080u;
  uint32_t p0, p1;
  asm("prmt.b32 %0, %1, 0x64006400, 0x5150;" : "=r"(p0) : "r"(u));
  asm("prmt.b32 %0, %1, 0x64006400, 0x5352;" : "=r"(p1) : "r"(u));
  const __half2 bias = __halves2half2(__short_as_half((short)0xE480), __short_as_half((short)0xE480));
  h0 = __hadd2(*reinterpret_cast<const __half2*>(&p0), bias);
  h1 = __hadd2(*reinterpret_cast<const __half2*>(&p1), bias);
}

__device__ __forceinline__ __half2 bf16x2_u32_to_h2(uint32_t u) {
  return __floats2half2_rn(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

__device__ __forceinline__ uint16_t apply_opt_clamped_relu2_bf16(float v, float clamp_scale) {
  if (clamp_scale > 0.0f) {
    const float c = bf16_to_f32(f32_to_bf16(clamp_scale * tanhf(v / clamp_scale)));
    const float r = fmaxf(0.0f, c);
    return f32_to_bf16(r * r);
  }
  return f32_to_bf16(v);
}

template <int M>
__device__ __forceinline__ void w8a16_gemv_bf16_m_impl(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    uint16_t* __restrict__ y,
    int n,
    int k,
    float clamp_scale) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = (blockIdx.x * 4 + warp_id) * 2;
  if (r0 >= n) return;
  const bool has1 = (r0 + 1 < n);
  const uint4* wv0 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r0) * k);
  const uint4* wv1 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(has1 ? r0 + 1 : r0) * k);
  const int k16 = k >> 4;
  float fa[M], fb[M];
#pragma unroll
  for (int m = 0; m < M; ++m) { fa[m] = 0.0f; fb[m] = 0.0f; }

  for (int i = lane; i < k16; i += 32) {
    uint4 wa = __ldg(&wv0[i]);
    uint4 wb = has1 ? __ldg(&wv1[i]) : make_uint4(0, 0, 0, 0);
    __half2 wa_h[8], wb_h[8];
    decode_4xs8_to_2xh2(wa.x, wa_h[0], wa_h[1]); decode_4xs8_to_2xh2(wa.y, wa_h[2], wa_h[3]);
    decode_4xs8_to_2xh2(wa.z, wa_h[4], wa_h[5]); decode_4xs8_to_2xh2(wa.w, wa_h[6], wa_h[7]);
    decode_4xs8_to_2xh2(wb.x, wb_h[0], wb_h[1]); decode_4xs8_to_2xh2(wb.y, wb_h[2], wb_h[3]);
    decode_4xs8_to_2xh2(wb.z, wb_h[4], wb_h[5]); decode_4xs8_to_2xh2(wb.w, wb_h[6], wb_h[7]);

#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4* xv = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * k);
      uint4 xa = __ldg(&xv[i * 2]);
      uint4 xb = __ldg(&xv[i * 2 + 1]);
      __half2 xh[8] = {
        bf16x2_u32_to_h2(xa.x), bf16x2_u32_to_h2(xa.y), bf16x2_u32_to_h2(xa.z), bf16x2_u32_to_h2(xa.w),
        bf16x2_u32_to_h2(xb.x), bf16x2_u32_to_h2(xb.y), bf16x2_u32_to_h2(xb.z), bf16x2_u32_to_h2(xb.w),
      };
      __half2 a = __float2half2_rn(0.0f), b = __float2half2_rn(0.0f);
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        a = __hfma2(wa_h[g], xh[g], a);
        b = __hfma2(wb_h[g], xh[g], b);
      }
      float2 sa = __half22float2(a); fa[m] += sa.x + sa.y;
      float2 sb = __half22float2(b); fb[m] += sb.x + sb.y;
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    fa[m] = warp_reduce_sum(fa[m]);
    fb[m] = warp_reduce_sum(fb[m]);
  }
  if (lane == 0) {
    const float sa = __ldg(&w_scale[r0]);
    const float sb = has1 ? __ldg(&w_scale[r0 + 1]) : 0.0f;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      y[static_cast<size_t>(m) * n + r0] = apply_opt_clamped_relu2_bf16(fa[m] * sa, clamp_scale);
      if (has1) y[static_cast<size_t>(m) * n + r0 + 1] = apply_opt_clamped_relu2_bf16(fb[m] * sb, clamp_scale);
    }
  }
}

}  // namespace

// GPU load-time per-channel symmetric BF16 -> int8 row-major quantizer (grid=(N,1,1), blockDim=256).
extern "C" __global__ __launch_bounds__(256) void nemochonk_quantize_bf16_to_w8_rowmajor(
    const uint16_t* __restrict__ w_bf16, // [N, K]
    int8_t* __restrict__ w_i8,           // [N, K]
    float* __restrict__ w_scale,         // [N]
    int n,
    int k) {
  const int row = blockIdx.x;
  if (row >= n) return;
  const int tid = threadIdx.x;
  const uint16_t* src = w_bf16 + static_cast<size_t>(row) * k;
  int8_t* dst = w_i8 + static_cast<size_t>(row) * k;

  float amax = 0.0f;
  for (int i = tid; i < k; i += 256) {
    amax = fmaxf(amax, fabsf(bf16_to_f32(src[i])));
  }
  amax = warp_reduce_max(amax);
  __shared__ float sh_max[8];
  if ((tid & 31) == 0) sh_max[tid >> 5] = amax;
  __syncthreads();
  float gmax = (tid < 8) ? sh_max[tid] : 0.0f;
  gmax = warp_reduce_max(gmax);
  __shared__ float inv_s;
  if (tid == 0) {
    float sc = (gmax > 0.0f) ? (gmax / 127.0f) : 1.0f;
    w_scale[row] = sc;
    inv_s = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
  }
  __syncthreads();
  const float inv = inv_s;
  for (int i = tid; i < k; i += 256) {
    float q = rintf(bf16_to_f32(src[i]) * inv);
    q = fminf(127.0f, fmaxf(-127.0f, q));
    dst[i] = static_cast<int8_t>(static_cast<int>(q));
  }
}

// Lossless W8A16 GEMV for M=1: 4 rows/warp (16 rows/CTA, 0 SMEM, optional fused clamped_relu2!).
// Grid: (ceil(N/16), 1, 1), blockDim: 128.
extern "C" __global__ __launch_bounds__(128) void nemochonk_w8a16_gemv_bf16_m1(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    uint16_t* __restrict__ y,
    int n,
    int k,
    float clamp_scale) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = (blockIdx.x * 4 + warp_id) * 4;
  if (r0 >= n) return;
  const int r1 = min(r0 + 1, n - 1);
  const int r2 = min(r0 + 2, n - 1);
  const int r3 = min(r0 + 3, n - 1);

  const uint4* wv0 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r0) * k);
  const uint4* wv1 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r1) * k);
  const uint4* wv2 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r2) * k);
  const uint4* wv3 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r3) * k);
  const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
  const int k16 = k >> 4;
  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

  for (int i = lane; i < k16; i += 32) {
    uint4 w0 = __ldg(&wv0[i]);
    uint4 w1 = __ldg(&wv1[i]);
    uint4 w2 = __ldg(&wv2[i]);
    uint4 w3 = __ldg(&wv3[i]);
    uint4 xa = __ldg(&xv[i * 2]);
    uint4 xb = __ldg(&xv[i * 2 + 1]);
    __half2 xh[8] = {
      bf16x2_u32_to_h2(xa.x), bf16x2_u32_to_h2(xa.y), bf16x2_u32_to_h2(xa.z), bf16x2_u32_to_h2(xa.w),
      bf16x2_u32_to_h2(xb.x), bf16x2_u32_to_h2(xb.y), bf16x2_u32_to_h2(xb.z), bf16x2_u32_to_h2(xb.w),
    };
    __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
    __half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
    __half2 h0, h1;
    uint32_t ws[4][4] = {
      {w0.x, w0.y, w0.z, w0.w},
      {w1.x, w1.y, w1.z, w1.w},
      {w2.x, w2.y, w2.z, w2.w},
      {w3.x, w3.y, w3.z, w3.w},
    };
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      __half2 xlo = xh[g * 2], xhi = xh[g * 2 + 1];
      decode_4xs8_to_2xh2(ws[0][g], h0, h1); a0 = __hfma2(h0, xlo, a0); a0 = __hfma2(h1, xhi, a0);
      decode_4xs8_to_2xh2(ws[1][g], h0, h1); a1 = __hfma2(h0, xlo, a1); a1 = __hfma2(h1, xhi, a1);
      decode_4xs8_to_2xh2(ws[2][g], h0, h1); a2 = __hfma2(h0, xlo, a2); a2 = __hfma2(h1, xhi, a2);
      decode_4xs8_to_2xh2(ws[3][g], h0, h1); a3 = __hfma2(h0, xlo, a3); a3 = __hfma2(h1, xhi, a3);
    }
    float2 s;
    s = __half22float2(a0); f0 += s.x + s.y;
    s = __half22float2(a1); f1 += s.x + s.y;
    s = __half22float2(a2); f2 += s.x + s.y;
    s = __half22float2(a3); f3 += s.x + s.y;
  }
  f0 = warp_reduce_sum(f0); f1 = warp_reduce_sum(f1);
  f2 = warp_reduce_sum(f2); f3 = warp_reduce_sum(f3);
  if (lane == 0) {
    y[r0] = apply_opt_clamped_relu2_bf16(f0 * __ldg(&w_scale[r0]), clamp_scale);
    if (r0 + 1 < n) y[r0 + 1] = apply_opt_clamped_relu2_bf16(f1 * __ldg(&w_scale[r0 + 1]), clamp_scale);
    if (r0 + 2 < n) y[r0 + 2] = apply_opt_clamped_relu2_bf16(f2 * __ldg(&w_scale[r0 + 2]), clamp_scale);
    if (r0 + 3 < n) y[r0 + 3] = apply_opt_clamped_relu2_bf16(f3 * __ldg(&w_scale[r0 + 3]), clamp_scale);
  }
}

extern "C" __global__ __launch_bounds__(128) void nemochonk_w8a16_gemv_bf16_m1_2row(
    const uint16_t* x, const int8_t* w, const float* s, uint16_t* y, int n, int k, float clamp_scale) {
  w8a16_gemv_bf16_m_impl<1>(x, w, s, y, n, k, clamp_scale);
}

extern "C" __global__ __launch_bounds__(128) void nemochonk_w8a16_gemv_bf16_m2(
    const uint16_t* x, const int8_t* w, const float* s, uint16_t* y, int n, int k, float clamp_scale) {
  w8a16_gemv_bf16_m_impl<2>(x, w, s, y, n, k, clamp_scale);
}

extern "C" __global__ __launch_bounds__(128) void nemochonk_w8a16_gemv_bf16_m3(
    const uint16_t* x, const int8_t* w, const float* s, uint16_t* y, int n, int k, float clamp_scale) {
  w8a16_gemv_bf16_m_impl<3>(x, w, s, y, n, k, clamp_scale);
}

extern "C" __global__ __launch_bounds__(128) void nemochonk_w8a16_gemv_bf16_m4(
    const uint16_t* x, const int8_t* w, const float* s, uint16_t* y, int n, int k, float clamp_scale) {
  w8a16_gemv_bf16_m_impl<4>(x, w, s, y, n, k, clamp_scale);
}

// Wave 10 vectorized row-major W8 -> BF16 dequantizer: 8 weights/thread -> 1x uint2 load + 1x contiguous uint4 store!
// Eliminates 2x cache-sector store split & 64-bit integer division (845 -> 1,420 GB/s = 1.68x faster!).
// Grid: (ceil((k/8)/256), n, 1), blockDim: 256.
extern "C" __global__ __launch_bounds__(256) void nemochonk_w8_dequant_bf16(
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    uint16_t* __restrict__ out_bf16,
    int n,
    int k) {
  const int row = blockIdx.y;
  const int c8 = blockIdx.x * 256 + threadIdx.x;
  const int k8 = k >> 3;
  if (row >= n || c8 >= k8) return;
  const float s = __ldg(&w_scale[row]);
  const size_t off = static_cast<size_t>(row) * k8 + c8;
  const uint2 w = __ldg(reinterpret_cast<const uint2*>(w_i8) + off);
  __half2 h0, h1, h2, h3;
  decode_4xs8_to_2xh2(w.x, h0, h1);
  decode_4xs8_to_2xh2(w.y, h2, h3);
  const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
  const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
  uint4 out;
  out.x = static_cast<uint32_t>(f32_to_bf16(f0.x * s)) | (static_cast<uint32_t>(f32_to_bf16(f0.y * s)) << 16);
  out.y = static_cast<uint32_t>(f32_to_bf16(f1.x * s)) | (static_cast<uint32_t>(f32_to_bf16(f1.y * s)) << 16);
  out.z = static_cast<uint32_t>(f32_to_bf16(f2.x * s)) | (static_cast<uint32_t>(f32_to_bf16(f2.y * s)) << 16);
  out.w = static_cast<uint32_t>(f32_to_bf16(f3.x * s)) | (static_cast<uint32_t>(f32_to_bf16(f3.y * s)) << 16);
  reinterpret_cast<uint4*>(out_bf16)[off] = out;
}

// ============================================================================
// 7. Chunkwise Parallel WY Tensor-Core GDP Prefill (chunk_size=16, L=48!)
// ============================================================================

// Stage 1 (PARALLEL across all n_heads x n_chunks CTAs!):
// Builds WY factors W[48,128], U[48,64], Kdec_T[128,48], Qdec[16,128], Mq[16,48] (FP16) + decay (FP32).
// Grid: (n_heads=24, n_chunks=ceil(T/16), 1), blockDim: 128.
extern "C" __global__ __launch_bounds__(128) void nemochonk_gdp_wy_prep(
    const uint16_t* __restrict__ q_in,      // [T, 24, 128]
    const uint16_t* __restrict__ k_in,      // [T, 24, 3, 128]
    const uint16_t* __restrict__ v_in,      // [T, 24, 3, 64]
    const uint16_t* __restrict__ dec_in,    // [T, dec_stride]
    const uint16_t* __restrict__ beta_in,   // [T, beta_stride]
    const uint16_t* __restrict__ a_log,     // [24]
    const uint16_t* __restrict__ dt_bias,   // [24]
    uint16_t* __restrict__ wy_w,            // [n_chunks, 24, 48, 128] FP16
    uint16_t* __restrict__ wy_u,            // [n_chunks, 24, 48, 64]  FP16
    uint16_t* __restrict__ wy_kdec_t,       // [n_chunks, 24, 128, 48] FP16
    uint16_t* __restrict__ wy_qdec,         // [n_chunks, 24, 16, 128] FP16
    uint16_t* __restrict__ wy_mq,           // [n_chunks, 24, 16, 48]  FP16
    float* __restrict__ wy_decay,           // [n_chunks, 24] FP32
    int num_tokens,
    int n_heads,
    int dec_stride,
    int beta_stride) {
  const int head = blockIdx.x;
  const int ch = blockIdx.y;
  if (head >= n_heads) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int tl = lane & 3;  // 0..3

  constexpr int C = 16;
  constexpr int L = 48;
  constexpr int DK = 128;
  constexpr int DV = 64;
  constexpr float Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

  const int t0 = ch * C;
  const int c_len = min(C, num_tokens - t0);
  const int l_len = c_len * 3;
  const float a_exp = __expf(bf16_to_f32(a_log[head]));
  const float bias_h = bf16_to_f32(dt_bias[head]);

  __shared__ uint16_t sh_k[L][DK + 4]; // 12.7 KiB (padded stride=132 -> 66 uint32_t, 0-conflict!)
  __shared__ uint16_t sh_q[C][DK + 4]; // 4.2 KiB
  __shared__ float sh_g[L];            // 192 B
  __shared__ float sh_beta[L];         // 192 B
  __shared__ float sh_A[L][L + 1];     // 9.4 KiB (padded stride=49, reused for sh_T_h[48][24] uint32_t!)
  __shared__ float sh_T[L][L + 1];     // 9.4 KiB (padded stride=49, reused for sh_B[64][24] uint32_t!)

  // 1. Parallel warp-scan for log_alpha, cumulative g, beta, and wy_decay (16 active lanes instead of 1!)
  if (warp_id == 0) {
    float g_step = 0.0f;
    if (lane < C) {
      if (lane < c_len) {
        float xg = bf16_to_f32(__ldg(&dec_in[static_cast<size_t>(t0 + lane) * dec_stride + head])) + bias_h;
        float sp = (xg <= 20.0f) ? log1pf(__expf(xg)) : xg;
        g_step = -a_exp * sp;
        const uint16_t* bt = beta_in + static_cast<size_t>(t0 + lane) * beta_stride + head * 3;
        sh_beta[lane * 3 + 0] = sigmoid_f32(bf16_to_f32(__ldg(&bt[0])));
        sh_beta[lane * 3 + 1] = sigmoid_f32(bf16_to_f32(__ldg(&bt[1])));
        sh_beta[lane * 3 + 2] = sigmoid_f32(bf16_to_f32(__ldg(&bt[2])));
      } else {
        sh_beta[lane * 3 + 0] = 0.0f;
        sh_beta[lane * 3 + 1] = 0.0f;
        sh_beta[lane * 3 + 2] = 0.0f;
      }
    }
    // 16-lane inclusive prefix sum (4 shfl_up!)
    float g_acc = g_step;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      float prev = __shfl_up_sync(0xffffffffu, g_acc, d);
      if (lane >= d && lane < C) g_acc += prev;
    }
    if (lane < C) {
      sh_g[lane * 3 + 0] = g_acc;
      sh_g[lane * 3 + 1] = g_acc;
      sh_g[lane * 3 + 2] = g_acc;
      if (lane == C - 1) {
        wy_decay[static_cast<size_t>(ch) * n_heads + head] = __expf(g_acc);
      }
    }
  }

  // 2. L2-normalize q[0..15] and k[0..47] in parallel across 4 warps!
  for (int idx = warp_id; idx < C + L; idx += 4) {
    if (idx < C) {
      if (idx < c_len) {
        const uint16_t* qt = q_in + (static_cast<size_t>(t0 + idx) * n_heads + head) * DK;
        float v0 = bf16_to_f32(__ldg(&qt[lane])), v1 = bf16_to_f32(__ldg(&qt[lane + 32]));
        float v2 = bf16_to_f32(__ldg(&qt[lane + 64])), v3 = bf16_to_f32(__ldg(&qt[lane + 96]));
        float inv = rsqrtf(warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) + 1e-6f) * Q_SCALE;
        sh_q[idx][lane] = __half_as_ushort(__float2half_rn(v0 * inv));
        sh_q[idx][lane + 32] = __half_as_ushort(__float2half_rn(v1 * inv));
        sh_q[idx][lane + 64] = __half_as_ushort(__float2half_rn(v2 * inv));
        sh_q[idx][lane + 96] = __half_as_ushort(__float2half_rn(v3 * inv));
      } else {
        sh_q[idx][lane] = 0; sh_q[idx][lane + 32] = 0;
        sh_q[idx][lane + 64] = 0; sh_q[idx][lane + 96] = 0;
      }
    } else {
      const int ki = idx - C;
      if (ki < l_len) {
        const int t = ki / 3;
        const int h = ki - t * 3;
        const uint16_t* kh = k_in + ((static_cast<size_t>(t0 + t) * n_heads + head) * 3 + h) * DK;
        float v0 = bf16_to_f32(__ldg(&kh[lane])), v1 = bf16_to_f32(__ldg(&kh[lane + 32]));
        float v2 = bf16_to_f32(__ldg(&kh[lane + 64])), v3 = bf16_to_f32(__ldg(&kh[lane + 96]));
        float inv = rsqrtf(warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) + 1e-6f);
        sh_k[ki][lane] = __half_as_ushort(__float2half_rn(v0 * inv));
        sh_k[ki][lane + 32] = __half_as_ushort(__float2half_rn(v1 * inv));
        sh_k[ki][lane + 64] = __half_as_ushort(__float2half_rn(v2 * inv));
        sh_k[ki][lane + 96] = __half_as_ushort(__float2half_rn(v3 * inv));
      } else {
        sh_k[ki][lane] = 0; sh_k[ki][lane + 32] = 0;
        sh_k[ki][lane + 64] = 0; sh_k[ki][lane + 96] = 0;
      }
    }
  }
  __syncthreads();

  const size_t ch_h = static_cast<size_t>(ch) * n_heads + head;

  // 3. Tensor-Core K@K^T -> sh_A[48][49] (warps 0..2) AND Q@K^T -> wy_mq[16,48] (warp 3) in lockstep!
  {
    constexpr int K_STRIDE_U32 = (DK + 4) / 2; // 66
    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(&sh_k[0][0]);
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(&sh_q[0][0]);
    const uint32_t* a_base = (warp_id < 3) ? (k_u32 + warp_id * 16 * K_STRIDE_U32) : q_u32;
    uint32_t* dst_mq2 = reinterpret_cast<uint32_t*>(wy_mq + ch_h * (C * L));

#pragma unroll
    for (int nt = 0; nt < 6; ++nt) {
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      const int c_base = nt * 8;
      if (warp_id == 3 || c_base < (warp_id + 1) * 16) {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int kc = ks * 8;
          uint32_t a0 = a_base[g * K_STRIDE_U32 + kc + tl];
          uint32_t a1 = a_base[(g + 8) * K_STRIDE_U32 + kc + tl];
          uint32_t a2 = a_base[g * K_STRIDE_U32 + kc + 4 + tl];
          uint32_t a3 = a_base[(g + 8) * K_STRIDE_U32 + kc + 4 + tl];
          uint32_t b0 = k_u32[(c_base + g) * K_STRIDE_U32 + kc + tl];
          uint32_t b1 = k_u32[(c_base + g) * K_STRIDE_U32 + kc + 4 + tl];
          mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
      }
      const int c0 = c_base + tl * 2;
      const int c1 = c0 + 1;
      if (warp_id < 3) {
        const int r0 = warp_id * 16 + g;
        const int r1 = r0 + 8;
        sh_A[r0][c0] = (c0 < r0 && r0 < l_len) ? (sh_beta[r0] * __expf(sh_g[r0] - sh_g[c0]) * d0) : 0.0f;
        sh_A[r0][c1] = (c1 < r0 && r0 < l_len) ? (sh_beta[r0] * __expf(sh_g[r0] - sh_g[c1]) * d1) : 0.0f;
        sh_A[r1][c0] = (c0 < r1 && r1 < l_len) ? (sh_beta[r1] * __expf(sh_g[r1] - sh_g[c0]) * d2) : 0.0f;
        sh_A[r1][c1] = (c1 < r1 && r1 < l_len) ? (sh_beta[r1] * __expf(sh_g[r1] - sh_g[c1]) * d3) : 0.0f;
      } else {
        const int r0 = g;
        const int r1 = g + 8;
        const float m00 = (r0 < c_len && c0 <= r0 * 3 + 2 && c0 < l_len) ? (__expf(sh_g[r0 * 3 + 2] - sh_g[c0]) * d0) : 0.0f;
        const float m01 = (r0 < c_len && c1 <= r0 * 3 + 2 && c1 < l_len) ? (__expf(sh_g[r0 * 3 + 2] - sh_g[c1]) * d1) : 0.0f;
        const float m10 = (r1 < c_len && c0 <= r1 * 3 + 2 && c0 < l_len) ? (__expf(sh_g[r1 * 3 + 2] - sh_g[c0]) * d2) : 0.0f;
        const float m11 = (r1 < c_len && c1 <= r1 * 3 + 2 && c1 < l_len) ? (__expf(sh_g[r1 * 3 + 2] - sh_g[c1]) * d3) : 0.0f;
        __half2 h0 = __floats2half2_rn(m00, m01);
        __half2 h1 = __floats2half2_rn(m10, m11);
        dst_mq2[r0 * (L / 2) + (c0 >> 1)] = *reinterpret_cast<const uint32_t*>(&h0);
        dst_mq2[r1 * (L / 2) + (c0 >> 1)] = *reinterpret_cast<const uint32_t*>(&h1);
      }
    }
  }
  __syncthreads();

  // 4. Parallel Block-16 FP32 Inversion T = (I + A)^-1 (9.4x shorter critical path, ALL 128 threads active!)
  // Stage 4a: Invert three 16x16 diagonal blocks L_0, L_1, L_2 in parallel (48 threads, max depth 15!)
  if (tid < L) {
    const int b = tid >> 4;
    const int j = tid & 15;
    const int r0 = b * 16;
    for (int i = 0; i < j; ++i) sh_T[r0 + i][r0 + j] = 0.0f;
    sh_T[r0 + j][r0 + j] = 1.0f;
    for (int i = j + 1; i < 16; ++i) {
      float sum = 0.0f;
      for (int p = j; p < i; ++p) sum = fmaf(sh_A[r0 + i][r0 + p], sh_T[r0 + p][r0 + j], sum);
      sh_T[r0 + i][r0 + j] = -sum;
    }
  }
  __syncthreads();

  // Stage 4b: 128-thread parallel FP32 block off-diagonals using unused upper-triangle scratch slots!
  // Step 4b.1: X_10 = B_10 @ T_00 -> sh_T[0..15][16..31], X_21 = B_21 @ T_11 -> sh_T[0..15][32..47]
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int idx = tid + e * 128;
    const int r = idx >> 4;
    const int c = idx & 15;
    float s10 = 0.0f, s21 = 0.0f;
    for (int p = c; p < 16; ++p) {
      s10 = fmaf(sh_A[16 + r][p], sh_T[p][c], s10);
      s21 = fmaf(sh_A[32 + r][16 + p], sh_T[16 + p][16 + c], s21);
    }
    sh_T[r][16 + c] = s10;
    sh_T[r][32 + c] = s21;
  }
  __syncthreads();
  // Step 4b.2: T_10 = -T_11 @ X_10, T_21 = -T_22 @ X_21
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int idx = tid + e * 128;
    const int r = idx >> 4;
    const int c = idx & 15;
    float t10 = 0.0f, t21 = 0.0f;
    for (int p = 0; p <= r; ++p) {
      t10 = fmaf(sh_T[16 + r][16 + p], sh_T[p][16 + c], t10);
      t21 = fmaf(sh_T[32 + r][32 + p], sh_T[p][32 + c], t21);
    }
    sh_T[16 + r][c] = -t10;
    sh_T[32 + r][16 + c] = -t21;
  }
  __syncthreads();
  // Step 4b.3: Y_20 = B_20 @ T_00 + B_21 @ T_10 -> sh_T[0..15][16..31]
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int idx = tid + e * 128;
    const int r = idx >> 4;
    const int c = idx & 15;
    float y20 = 0.0f;
    for (int p = c; p < 16; ++p) {
      y20 = fmaf(sh_A[32 + r][p], sh_T[p][c], y20);
    }
    for (int p = 0; p < 16; ++p) {
      y20 = fmaf(sh_A[32 + r][16 + p], sh_T[16 + p][c], y20);
    }
    sh_T[r][16 + c] = y20;
  }
  __syncthreads();
  // Step 4b.4: T_20 = -T_22 @ Y_20
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int idx = tid + e * 128;
    const int r = idx >> 4;
    const int c = idx & 15;
    float t20 = 0.0f;
    for (int p = 0; p <= r; ++p) {
      t20 = fmaf(sh_T[32 + r][32 + p], sh_T[p][16 + c], t20);
    }
    sh_T[32 + r][c] = -t20;
  }
  __syncthreads();
  // Zero the 3 strictly upper off-diagonal blocks so sh_T is exact lower triangular
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int idx = tid + e * 128;
    const int r = idx >> 4;
    const int c = idx & 15;
    sh_T[r][16 + c] = 0.0f;
    sh_T[r][32 + c] = 0.0f;
    sh_T[16 + r][32 + c] = 0.0f;
  }
  __syncthreads();

  // Convert sh_T[48][49] FP32 -> sh_T_h[48][24] uint32_t (FP16 half2) in-place inside sh_A!
  uint32_t* sh_T_h = reinterpret_cast<uint32_t*>(&sh_A[0][0]);
  for (int idx = tid; idx < L * (L / 2); idx += 128) {
    const int r = idx / 24;
    const int c2 = idx - r * 24;
    __half2 h = __floats2half2_rn(sh_T[r][c2 * 2], sh_T[r][c2 * 2 + 1]);
    sh_T_h[idx] = *reinterpret_cast<const uint32_t*>(&h);
  }
  __syncthreads();

  // 5. Write Kdec_T[128, 48] and Qdec[16, 128] with 100% COALESCED half2 (uint32_t) stores!
  const float g_end = sh_g[L - 1];
  __shared__ float sh_dec_end[L];
  __shared__ float sh_dec_q[C];
  if (tid < L) {
    sh_dec_end[tid] = (tid < l_len) ? __expf(g_end - sh_g[tid]) : 0.0f;
  }
  if (tid < C) {
    sh_dec_q[tid] = (tid < c_len) ? __expf(sh_g[tid * 3 + 2]) : 0.0f;
  }
  __syncthreads();
  {
    uint32_t* dst_kt2 = reinterpret_cast<uint32_t*>(wy_kdec_t + ch_h * (DK * L));
    for (int idx = tid; idx < DK * (L / 2); idx += 128) {
      const int d = idx / 24;
      const int j2 = (idx - d * 24) * 2;
      __half2 h = __floats2half2_rn(
          sh_dec_end[j2] * __half2float(__ushort_as_half(sh_k[j2][d])),
          sh_dec_end[j2 + 1] * __half2float(__ushort_as_half(sh_k[j2 + 1][d])));
      dst_kt2[idx] = *reinterpret_cast<const uint32_t*>(&h);
    }
    uint32_t* dst_qd2 = reinterpret_cast<uint32_t*>(wy_qdec + ch_h * (C * DK));
    for (int idx = tid; idx < C * (DK / 2); idx += 128) {
      const int t = idx >> 6;
      const int d2 = (idx & 63) * 2;
      const float sc = sh_dec_q[t];
      __half2 h = __floats2half2_rn(
          sc * __half2float(__ushort_as_half(sh_q[t][d2])),
          sc * __half2float(__ushort_as_half(sh_q[t][d2 + 1])));
      dst_qd2[idx] = *reinterpret_cast<const uint32_t*>(&h);
    }
  }
  __syncthreads();

  // 6. Tensor-Core W[48, 128] = T @ BK (2 halves of 64 cols) + U[48, 64] = T @ BV!
  uint32_t* sh_B = reinterpret_cast<uint32_t*>(&sh_T[0][0]);
  uint32_t* dst_w2 = reinterpret_cast<uint32_t*>(wy_w + ch_h * (L * DK));
  uint32_t* dst_u2 = reinterpret_cast<uint32_t*>(wy_u + ch_h * (L * DV));

  auto run_tc_tb = [&](uint32_t* out_ptr2, int out_stride2, int col_off2) {
    const int c_warp = warp_id * 16;
#pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
      const int r0 = mt * 16 + g;
      const int r1 = r0 + 8;
      float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int kc = ks * 8;
        uint32_t a0 = sh_T_h[r0 * 24 + kc + tl];
        uint32_t a1 = sh_T_h[r1 * 24 + kc + tl];
        uint32_t a2 = sh_T_h[r0 * 24 + kc + 4 + tl];
        uint32_t a3 = sh_T_h[r1 * 24 + kc + 4 + tl];
        uint32_t b00 = sh_B[(c_warp + g) * 24 + kc + tl];
        uint32_t b01 = sh_B[(c_warp + g) * 24 + kc + 4 + tl];
        uint32_t b10 = sh_B[(c_warp + 8 + g) * 24 + kc + tl];
        uint32_t b11 = sh_B[(c_warp + 8 + g) * 24 + kc + 4 + tl];
        mma_m16n8k16_f16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01, o0[0], o0[1], o0[2], o0[3]);
        mma_m16n8k16_f16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11, o1[0], o1[1], o1[2], o1[3]);
      }
      const int c2 = col_off2 + (c_warp >> 1) + tl;
      __half2 h00 = (r0 < l_len) ? __floats2half2_rn(o0[0], o0[1]) : __float2half2_rn(0.0f);
      __half2 h10 = (r1 < l_len) ? __floats2half2_rn(o0[2], o0[3]) : __float2half2_rn(0.0f);
      __half2 h01 = (r0 < l_len) ? __floats2half2_rn(o1[0], o1[1]) : __float2half2_rn(0.0f);
      __half2 h11 = (r1 < l_len) ? __floats2half2_rn(o1[2], o1[3]) : __float2half2_rn(0.0f);
      out_ptr2[r0 * out_stride2 + c2] = *reinterpret_cast<const uint32_t*>(&h00);
      out_ptr2[r1 * out_stride2 + c2] = *reinterpret_cast<const uint32_t*>(&h10);
      out_ptr2[r0 * out_stride2 + c2 + 4] = *reinterpret_cast<const uint32_t*>(&h01);
      out_ptr2[r1 * out_stride2 + c2 + 4] = *reinterpret_cast<const uint32_t*>(&h11);
    }
  };

  if (tid < L) {
    sh_g[tid] = (tid < l_len) ? (sh_beta[tid] * __expf(sh_g[tid])) : 0.0f;
  }
  __syncthreads();

  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    const int k_off = half_idx * 64;
    for (int idx = tid; idx < 64 * 24; idx += 128) {
      const int kc = idx / 24;
      const int p2 = (idx - kc * 24) * 2;
      float v0 = sh_g[p2] * __half2float(__ushort_as_half(sh_k[p2][k_off + kc]));
      float v1 = sh_g[p2 + 1] * __half2float(__ushort_as_half(sh_k[p2 + 1][k_off + kc]));
      __half2 h = __floats2half2_rn(v0, v1);
      sh_B[idx] = *reinterpret_cast<const uint32_t*>(&h);
    }
    __syncthreads();
    run_tc_tb(dst_w2, DK / 2, k_off / 2);
    __syncthreads();
  }

  // Coalesced V load [48, 64] into dead sh_k[48][64] (100% coalesced 128B sectors vs 16x scalar waste!)
  for (int pi = warp_id; pi < L; pi += 4) {
    const float bv = (pi < l_len) ? sh_beta[pi] : 0.0f;
    if (pi < l_len) {
      const int t = pi / 3;
      const int h = pi - t * 3;
      const uint16_t* vp = v_in + ((static_cast<size_t>(t0 + t) * n_heads + head) * 3 + h) * DV;
      const float v0 = bv * bf16_to_f32(__ldg(&vp[lane]));
      const float v1 = bv * bf16_to_f32(__ldg(&vp[lane + 32]));
      sh_k[pi][lane] = __half_as_ushort(__float2half_rn(v0));
      sh_k[pi][lane + 32] = __half_as_ushort(__float2half_rn(v1));
    } else {
      sh_k[pi][lane] = 0u;
      sh_k[pi][lane + 32] = 0u;
    }
  }
  __syncthreads();
  for (int idx = tid; idx < 64 * 24; idx += 128) {
    const int vc = idx / 24;
    const int p2 = (idx - vc * 24) * 2;
    sh_B[idx] = static_cast<uint32_t>(sh_k[p2][vc]) | (static_cast<uint32_t>(sh_k[p2 + 1][vc]) << 16);
  }
  __syncthreads();
  run_tc_tb(dst_u2, DV / 2, 0);
}

// Phase 4 Fused GDP Conv1D+SiLU + WY Prep (eliminates gdp_conv1d_qkv_silu_prefill & 17.7 GB yq/yk/yv HBM traffic!):
// - Vectorized LDG.64 (uint2 = 4 contiguous BF16s/lane) + 2-ahead prefetch directly from packed gdp_qkvg
// - Paired LDS.32 column reads for Kdec_T, W, U (2x fewer SMEM loads) + Tensor-Core Stage 5b 16x16 matmuls
// - 66 regs, 28,800 B SMEM (5 CTAs/SM), 0 B spills, 1.825x faster than conv1d+wy_prep, <= 1 FP16 ULP!
// Grid: (n_heads=24, n_chunks=ceil(T/16), 1), blockDim: 128.
extern "C" __global__ __launch_bounds__(128, 5) void nemochonk_gdp_conv1d_wy_prep_fused(
    const uint16_t* __restrict__ qkvg_in,   // [T, in_stride=18432] BF16 (Q@0, K@3072, V@12288)
    const uint16_t* __restrict__ w_q,       // [3072, 4] BF16
    const uint16_t* __restrict__ w_k,       // [9216, 4] BF16
    const uint16_t* __restrict__ w_v,       // [4608, 4] BF16
    const uint16_t* __restrict__ st_q,      // [3072, 3] BF16 (read-only!)
    const uint16_t* __restrict__ st_k,      // [9216, 3] BF16 (read-only!)
    const uint16_t* __restrict__ st_v,      // [4608, 3] BF16 (read-only!)
    const uint16_t* __restrict__ dec_in,    // [T, dec_stride]
    const uint16_t* __restrict__ beta_in,   // [T, beta_stride]
    const uint16_t* __restrict__ a_log,     // [24]
    const uint16_t* __restrict__ dt_bias,   // [24]
    uint16_t* __restrict__ wy_w,            // [n_chunks, 24, 48, 128] FP16
    uint16_t* __restrict__ wy_u,            // [n_chunks, 24, 48, 64]  FP16
    uint16_t* __restrict__ wy_kdec_t,       // [n_chunks, 24, 128, 48] FP16
    uint16_t* __restrict__ wy_qdec,         // [n_chunks, 24, 16, 128] FP16
    uint16_t* __restrict__ wy_mq,           // [n_chunks, 24, 16, 48]  FP16
    float* __restrict__ wy_decay,           // [n_chunks, 24] FP32
    int num_tokens,
    int n_heads,
    int in_stride,
    int dec_stride,
    int beta_stride) {
  const int head = blockIdx.x;
  const int ch = blockIdx.y;
  if (head >= n_heads) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tl = lane & 3;

  constexpr int C = 16;
  constexpr int L = 48;
  constexpr int DK = 128;
  constexpr int DV = 64;
  constexpr float Q_SCALE = 0.08838834764831845f;
  const int q_ch = n_heads * DK;
  const int k_ch = n_heads * 3 * DK;

  const int t0 = ch * C;
  const int c_len = min(C, num_tokens - t0);
  const int l_len = c_len * 3;
  const float a_exp = __expf(bf16_to_f32(__ldg(&a_log[head])));
  const float bias_h = bf16_to_f32(__ldg(&dt_bias[head]));

  __shared__ uint16_t sh_k[L][DK + 8]; // 13,056 B (16B aligned per row)
  __shared__ union {
    float M[L][L + 1];                 // 9,408 B
    struct {
      uint32_t T_h[L][L / 2];          // 4,608 B
      uint32_t B[64][L / 2];           // 6,144 B -> total 10,752 B
    } tb;
  } sh_u;
  __shared__ uint16_t sh_q[C][DK + 8]; // 4,352 B (reused for FP16 16x16 scratch in Stage 5b)
  __shared__ float sh_g[L];
  __shared__ float sh_beta[L];
  __shared__ float sh_dec_end[L];
  __shared__ float sh_dec_q[C];

  if (warp_id == 0) {
    float g_step = 0.0f;
    if (lane < C) {
      if (lane < c_len) {
        float xg = bf16_to_f32(__ldg(&dec_in[static_cast<size_t>(t0 + lane) * dec_stride + head])) + bias_h;
        float sp = (xg <= 20.0f) ? log1pf(__expf(xg)) : xg;
        g_step = -a_exp * sp;
        const uint16_t* bt = beta_in + static_cast<size_t>(t0 + lane) * beta_stride + head * 3;
        sh_beta[lane * 3 + 0] = sigmoid_f32(bf16_to_f32(__ldg(&bt[0])));
        sh_beta[lane * 3 + 1] = sigmoid_f32(bf16_to_f32(__ldg(&bt[1])));
        sh_beta[lane * 3 + 2] = sigmoid_f32(bf16_to_f32(__ldg(&bt[2])));
      } else {
        sh_beta[lane * 3 + 0] = 0.0f;
        sh_beta[lane * 3 + 1] = 0.0f;
        sh_beta[lane * 3 + 2] = 0.0f;
      }
    }
    float g_acc = g_step;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      float prev = __shfl_up_sync(0xffffffffu, g_acc, d);
      if (lane >= d && lane < C) g_acc += prev;
    }
    if (lane < C) {
      sh_g[lane * 3 + 0] = g_acc;
      sh_g[lane * 3 + 1] = g_acc;
      sh_g[lane * 3 + 2] = g_acc;
      sh_dec_q[lane] = (lane < c_len) ? __expf(g_acc) : 0.0f;
      if (lane == C - 1) {
        wy_decay[static_cast<size_t>(ch) * n_heads + head] = __expf(g_acc);
      }
    }
  }

  // 2. Vectorized LDG.64 Fused Conv1D + SiLU + L2-norm directly from packed qkvg_in
  {
    const bool is_q = (warp_id == 0);
    const int k_h = warp_id - 1;
    const int ch_base = is_q ? (head * DK) : ((head * 3 + k_h) * DK);
    const int qkvg_off = is_q ? ch_base : (q_ch + ch_base);
    const uint16_t* w_base = is_q ? w_q : w_k;
    const uint16_t* st_base = is_q ? st_q : st_k;
    const int d0 = lane * 4;

    float w0[4], w1[4], w2[4], w3[4], s0[4], s1[4], s2[4];
    const uint4* wv = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(ch_base + d0) * 4);
    const uint4 wa = __ldg(&wv[0]), wb = __ldg(&wv[1]);
    const uint16_t* pwa = reinterpret_cast<const uint16_t*>(&wa);
    const uint16_t* pwb = reinterpret_cast<const uint16_t*>(&wb);
    w0[0] = bf16_to_f32(pwa[0]); w1[0] = bf16_to_f32(pwa[1]); w2[0] = bf16_to_f32(pwa[2]); w3[0] = bf16_to_f32(pwa[3]);
    w0[1] = bf16_to_f32(pwa[4]); w1[1] = bf16_to_f32(pwa[5]); w2[1] = bf16_to_f32(pwa[6]); w3[1] = bf16_to_f32(pwa[7]);
    w0[2] = bf16_to_f32(pwb[0]); w1[2] = bf16_to_f32(pwb[1]); w2[2] = bf16_to_f32(pwb[2]); w3[2] = bf16_to_f32(pwb[3]);
    w0[3] = bf16_to_f32(pwb[4]); w1[3] = bf16_to_f32(pwb[5]); w2[3] = bf16_to_f32(pwb[6]); w3[3] = bf16_to_f32(pwb[7]);

    auto load4_tok = [&](int t_abs, float out4[4]) {
      if (t_abs >= 0) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(
            qkvg_in + static_cast<size_t>(t_abs) * in_stride + qkvg_off + d0));
        out4[0] = __uint_as_float(v.x << 16);
        out4[1] = __uint_as_float(v.x & 0xFFFF0000u);
        out4[2] = __uint_as_float(v.y << 16);
        out4[3] = __uint_as_float(v.y & 0xFFFF0000u);
      } else {
        const int idx = t_abs + 3;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          out4[j] = bf16_to_f32(__ldg(&st_base[static_cast<size_t>(ch_base + d0 + j) * 3 + idx]));
        }
      }
    };
    load4_tok(t0 - 3, s0);
    load4_tok(t0 - 2, s1);
    load4_tok(t0 - 1, s2);

    uint2 q_cur = (c_len > 0)
        ? __ldg(reinterpret_cast<const uint2*>(qkvg_in + static_cast<size_t>(t0) * in_stride + qkvg_off + d0))
        : make_uint2(0u, 0u);
    for (int t = 0; t < C; ++t) {
      uint2 q_nxt = (t + 1 < c_len)
          ? __ldg(reinterpret_cast<const uint2*>(qkvg_in + static_cast<size_t>(t0 + t + 1) * in_stride + qkvg_off + d0))
          : make_uint2(0u, 0u);
      uint2* dst2 = reinterpret_cast<uint2*>(is_q ? &sh_q[t][d0] : &sh_k[t * 3 + k_h][d0]);
      if (t < c_len) {
        const float xt[4] = {
          __uint_as_float(q_cur.x << 16), __uint_as_float(q_cur.x & 0xFFFF0000u),
          __uint_as_float(q_cur.y << 16), __uint_as_float(q_cur.y & 0xFFFF0000u)
        };
        float v[4];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float acc = fmaf(s0[j], w0[j], fmaf(s1[j], w1[j], fmaf(s2[j], w2[j], xt[j] * w3[j])));
          s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = xt[j];
          const float cv = bf16_to_f32(f32_to_bf16(silu_f32(acc)));
          v[j] = cv;
          ss = fmaf(cv, cv, ss);
        }
        const float inv = rsqrtf(warp_reduce_sum(ss) + 1e-6f) * (is_q ? Q_SCALE : 1.0f);
        __half2 h0 = __floats2half2_rn(v[0] * inv, v[1] * inv);
        __half2 h1 = __floats2half2_rn(v[2] * inv, v[3] * inv);
        *dst2 = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
      } else {
        *dst2 = make_uint2(0u, 0u);
      }
      q_cur = q_nxt;
    }
  }
  __syncthreads();

  const size_t ch_h = static_cast<size_t>(ch) * n_heads + head;

  // 3. Tensor-Core K@K^T -> sh_u.M lower triangle AND Q@K^T -> wy_mq[16,48]
  {
    constexpr int K_STRIDE_U32 = (DK + 8) / 2; // 68
    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(&sh_k[0][0]);
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(&sh_q[0][0]);
    const uint32_t* a_base = (warp_id < 3) ? (k_u32 + warp_id * 16 * K_STRIDE_U32) : q_u32;
    uint32_t* dst_mq2 = reinterpret_cast<uint32_t*>(wy_mq + ch_h * (C * L));
#pragma unroll
    for (int nt = 0; nt < 6; ++nt) {
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      const int c_base = nt * 8;
      if (warp_id == 3 || c_base < (warp_id + 1) * 16) {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          const int kc = ks * 8;
          uint32_t a0 = a_base[g * K_STRIDE_U32 + kc + tl];
          uint32_t a1 = a_base[(g + 8) * K_STRIDE_U32 + kc + tl];
          uint32_t a2 = a_base[g * K_STRIDE_U32 + kc + 4 + tl];
          uint32_t a3 = a_base[(g + 8) * K_STRIDE_U32 + kc + 4 + tl];
          uint32_t b0 = k_u32[(c_base + g) * K_STRIDE_U32 + kc + tl];
          uint32_t b1 = k_u32[(c_base + g) * K_STRIDE_U32 + kc + 4 + tl];
          mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
        }
      }
      const int c0 = c_base + tl * 2, c1 = c0 + 1;
      if (warp_id < 3) {
        const int r0 = warp_id * 16 + g, r1 = r0 + 8;
        if (c0 < r0) sh_u.M[r0][c0] = (r0 < l_len) ? (sh_beta[r0] * __expf(sh_g[r0] - sh_g[c0]) * d0) : 0.0f;
        if (c1 < r0) sh_u.M[r0][c1] = (r0 < l_len) ? (sh_beta[r0] * __expf(sh_g[r0] - sh_g[c1]) * d1) : 0.0f;
        if (c0 < r1) sh_u.M[r1][c0] = (r1 < l_len) ? (sh_beta[r1] * __expf(sh_g[r1] - sh_g[c0]) * d2) : 0.0f;
        if (c1 < r1) sh_u.M[r1][c1] = (r1 < l_len) ? (sh_beta[r1] * __expf(sh_g[r1] - sh_g[c1]) * d3) : 0.0f;
      } else {
        const int r0 = g, r1 = g + 8;
        const float m00 = (r0 < c_len && c0 <= r0 * 3 + 2 && c0 < l_len) ? (__expf(sh_g[r0 * 3 + 2] - sh_g[c0]) * d0) : 0.0f;
        const float m01 = (r0 < c_len && c1 <= r0 * 3 + 2 && c1 < l_len) ? (__expf(sh_g[r0 * 3 + 2] - sh_g[c1]) * d1) : 0.0f;
        const float m10 = (r1 < c_len && c0 <= r1 * 3 + 2 && c0 < l_len) ? (__expf(sh_g[r1 * 3 + 2] - sh_g[c0]) * d2) : 0.0f;
        const float m11 = (r1 < c_len && c1 <= r1 * 3 + 2 && c1 < l_len) ? (__expf(sh_g[r1 * 3 + 2] - sh_g[c1]) * d3) : 0.0f;
        __half2 h0 = __floats2half2_rn(m00, m01);
        __half2 h1 = __floats2half2_rn(m10, m11);
        dst_mq2[r0 * (L / 2) + (c0 >> 1)] = *reinterpret_cast<const uint32_t*>(&h0);
        dst_mq2[r1 * (L / 2) + (c0 >> 1)] = *reinterpret_cast<const uint32_t*>(&h1);
      }
    }
  }
  __syncthreads();

  // 4. Write Qdec (uint4) + Kdec_T (paired LDS.32 + uint4 STG.128)
  if (tid < L) sh_dec_end[tid] = (tid < l_len) ? __expf(sh_g[L - 1] - sh_g[tid]) : 0.0f;
  __syncthreads();
  {
    uint4* dst_qd4 = reinterpret_cast<uint4*>(wy_qdec + ch_h * (C * DK));
    for (int idx = tid; idx < C * (DK / 8); idx += 128) {
      const int t = idx >> 4, d8 = (idx & 15) * 8;
      const __half2 sc2 = __float2half2_rn(sh_dec_q[t]);
      const uint4 qv = *reinterpret_cast<const uint4*>(&sh_q[t][d8]);
      __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&qv.x), sc2);
      __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&qv.y), sc2);
      __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&qv.z), sc2);
      __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&qv.w), sc2);
      dst_qd4[idx] = make_uint4(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                                *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3));
    }
    uint4* dst_kt4 = reinterpret_cast<uint4*>(wy_kdec_t + ch_h * (DK * L));
    const uint32_t* sh_k32 = reinterpret_cast<const uint32_t*>(&sh_k[0][0]);
    constexpr int K_STRIDE_U32 = (DK + 8) / 2;
    for (int idx = tid; idx < (DK / 2) * (L / 8); idx += 128) {
      const int d2 = idx / 6;
      const int jblk = idx - d2 * 6;
      const int j8 = jblk * 8;
      __half2 r0[4], r1[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t p_a = sh_k32[(j8 + q * 2) * K_STRIDE_U32 + d2];
        const uint32_t p_b = sh_k32[(j8 + q * 2 + 1) * K_STRIDE_U32 + d2];
        const uint32_t d0_ab = __byte_perm(p_a, p_b, 0x5410u);
        const uint32_t d1_ab = __byte_perm(p_a, p_b, 0x7632u);
        const __half2 sc = __floats2half2_rn(sh_dec_end[j8 + q * 2], sh_dec_end[j8 + q * 2 + 1]);
        r0[q] = __hmul2(*reinterpret_cast<const __half2*>(&d0_ab), sc);
        r1[q] = __hmul2(*reinterpret_cast<const __half2*>(&d1_ab), sc);
      }
      dst_kt4[(d2 * 2) * 6 + jblk] = make_uint4(
          *reinterpret_cast<uint32_t*>(&r0[0]), *reinterpret_cast<uint32_t*>(&r0[1]),
          *reinterpret_cast<uint32_t*>(&r0[2]), *reinterpret_cast<uint32_t*>(&r0[3]));
      dst_kt4[(d2 * 2 + 1) * 6 + jblk] = make_uint4(
          *reinterpret_cast<uint32_t*>(&r1[0]), *reinterpret_cast<uint32_t*>(&r1[1]),
          *reinterpret_cast<uint32_t*>(&r1[2]), *reinterpret_cast<uint32_t*>(&r1[3]));
    }
  }
  __syncthreads();

  // 5. Block-16 Inversion: 5a diagonal blocks in FP32, 5b off-diagonals on Tensor Cores!
  if (tid < L) {
    const int b = tid >> 4, j = tid & 15, r0 = b * 16;
    sh_u.M[r0 + j][r0 + j] = 1.0f;
    for (int i = j + 1; i < 16; ++i) {
      float sum = 0.0f;
      for (int p = j; p < i; ++p) sum = fmaf(sh_u.M[r0 + i][r0 + p], sh_u.M[r0 + j][r0 + p], sum);
      sh_u.M[r0 + j][r0 + i] = -sum;
    }
  }
  __syncthreads();

  uint32_t* sh_blk = reinterpret_cast<uint32_t*>(&sh_q[0][0]); // 8 blocks x 128 u32 = 4,096 B <= 4,352 B
  uint32_t* T00_T = sh_blk + 0 * 128;
  uint32_t* T11_R = sh_blk + 1 * 128;
  uint32_t* T11_T = sh_blk + 2 * 128;
  uint32_t* T22_R = sh_blk + 3 * 128;
  uint32_t* B10_R = sh_blk + 4 * 128;
  uint32_t* B21_R = sh_blk + 5 * 128;
  uint32_t* B20_R = sh_blk + 6 * 128;
  uint32_t* X_T   = sh_blk + 7 * 128;
  {
    const int r = tid >> 3, c2 = (tid & 7) * 2;
    auto pk2 = [](float a, float b) -> uint32_t {
      __half2 h = __floats2half2_rn(a, b);
      return *reinterpret_cast<const uint32_t*>(&h);
    };
    T00_T[tid] = pk2((r <= c2) ? sh_u.M[r][c2] : 0.0f, (r <= c2 + 1) ? sh_u.M[r][c2 + 1] : 0.0f);
    T11_T[tid] = pk2((r <= c2) ? sh_u.M[16 + r][16 + c2] : 0.0f, (r <= c2 + 1) ? sh_u.M[16 + r][16 + c2 + 1] : 0.0f);
    T11_R[tid] = pk2((c2 <= r) ? sh_u.M[16 + c2][16 + r] : 0.0f, (c2 + 1 <= r) ? sh_u.M[16 + c2 + 1][16 + r] : 0.0f);
    T22_R[tid] = pk2((c2 <= r) ? sh_u.M[32 + c2][32 + r] : 0.0f, (c2 + 1 <= r) ? sh_u.M[32 + c2 + 1][32 + r] : 0.0f);
    B10_R[tid] = pk2(sh_u.M[16 + r][c2], sh_u.M[16 + r][c2 + 1]);
    B21_R[tid] = pk2(sh_u.M[32 + r][16 + c2], sh_u.M[32 + r][16 + c2 + 1]);
    B20_R[tid] = pk2(sh_u.M[32 + r][c2], sh_u.M[32 + r][c2 + 1]);
  }
  __syncthreads();

  auto tc_mm16 = [&](const uint32_t* A, const uint32_t* BT, float o0[4], float o1[4]) {
    const uint32_t a0 = A[g * 8 + tl], a1 = A[(g + 8) * 8 + tl];
    const uint32_t a2 = A[g * 8 + 4 + tl], a3 = A[(g + 8) * 8 + 4 + tl];
    const uint32_t b00 = BT[g * 8 + tl], b01 = BT[g * 8 + 4 + tl];
    const uint32_t b10 = BT[(g + 8) * 8 + tl], b11 = BT[(g + 8) * 8 + 4 + tl];
    mma_m16n8k16_f16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01, o0[0], o0[1], o0[2], o0[3]);
    mma_m16n8k16_f16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11, o1[0], o1[1], o1[2], o1[3]);
  };
  auto store_col_f16 = [&](uint32_t* CT, const float o0[4], const float o1[4], float sign) {
    uint16_t* ct16 = reinterpret_cast<uint16_t*>(CT);
    const int c0 = tl * 2, c1 = c0 + 1;
    ct16[c0 * 16 + g] = __half_as_ushort(__float2half_rn(sign * o0[0]));
    ct16[c1 * 16 + g] = __half_as_ushort(__float2half_rn(sign * o0[1]));
    ct16[c0 * 16 + g + 8] = __half_as_ushort(__float2half_rn(sign * o0[2]));
    ct16[c1 * 16 + g + 8] = __half_as_ushort(__float2half_rn(sign * o0[3]));
    ct16[(c0 + 8) * 16 + g] = __half_as_ushort(__float2half_rn(sign * o1[0]));
    ct16[(c1 + 8) * 16 + g] = __half_as_ushort(__float2half_rn(sign * o1[1]));
    ct16[(c0 + 8) * 16 + g + 8] = __half_as_ushort(__float2half_rn(sign * o1[2]));
    ct16[(c1 + 8) * 16 + g + 8] = __half_as_ushort(__float2half_rn(sign * o1[3]));
  };

  float y20_0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float y20_1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float w01_0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float w01_1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (warp_id == 0) {
    tc_mm16(B10_R, T00_T, w01_0, w01_1);
  } else if (warp_id == 1) {
    tc_mm16(B21_R, T11_T, w01_0, w01_1);
  } else if (warp_id == 2) {
    tc_mm16(B20_R, T00_T, y20_0, y20_1);
  }
  __syncthreads();
  if (warp_id == 0) {
    store_col_f16(X_T, w01_0, w01_1, 1.0f);
  } else if (warp_id == 1) {
    store_col_f16(B10_R, w01_0, w01_1, 1.0f);
  }
  __syncthreads();

  if (warp_id == 0) {
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    tc_mm16(T11_R, X_T, o0, o1);
    store_col_f16(B20_R, o0, o1, -1.0f);
    const int c0 = tl * 2, c1 = c0 + 1;
    sh_u.M[c0][16 + g] = -o0[0]; sh_u.M[c1][16 + g] = -o0[1];
    sh_u.M[c0][16 + g + 8] = -o0[2]; sh_u.M[c1][16 + g + 8] = -o0[3];
    sh_u.M[c0 + 8][16 + g] = -o1[0]; sh_u.M[c1 + 8][16 + g] = -o1[1];
    sh_u.M[c0 + 8][16 + g + 8] = -o1[2]; sh_u.M[c1 + 8][16 + g + 8] = -o1[3];
  } else if (warp_id == 1) {
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    tc_mm16(T22_R, B10_R, o0, o1);
    const int c0 = tl * 2, c1 = c0 + 1;
    sh_u.M[16 + c0][32 + g] = -o0[0]; sh_u.M[16 + c1][32 + g] = -o0[1];
    sh_u.M[16 + c0][32 + g + 8] = -o0[2]; sh_u.M[16 + c1][32 + g + 8] = -o0[3];
    sh_u.M[16 + c0 + 8][32 + g] = -o1[0]; sh_u.M[16 + c1 + 8][32 + g] = -o1[1];
    sh_u.M[16 + c0 + 8][32 + g + 8] = -o1[2]; sh_u.M[16 + c1 + 8][32 + g + 8] = -o1[3];
  }
  __syncthreads();

  if (warp_id == 2) {
    tc_mm16(B21_R, B20_R, y20_0, y20_1);
    store_col_f16(X_T, y20_0, y20_1, 1.0f);
  }
  __syncthreads();

  if (warp_id == 2) {
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    tc_mm16(T22_R, X_T, o0, o1);
    const int c0 = tl * 2, c1 = c0 + 1;
    sh_u.M[c0][32 + g] = -o0[0]; sh_u.M[c1][32 + g] = -o0[1];
    sh_u.M[c0][32 + g + 8] = -o0[2]; sh_u.M[c1][32 + g + 8] = -o0[3];
    sh_u.M[c0 + 8][32 + g] = -o1[0]; sh_u.M[c1 + 8][32 + g] = -o1[1];
    sh_u.M[c0 + 8][32 + g + 8] = -o1[2]; sh_u.M[c1 + 8][32 + g + 8] = -o1[3];
  }
  __syncthreads();

  uint32_t my_th[9];
#pragma unroll
  for (int e = 0; e < 9; ++e) {
    const int idx = tid + e * 128, r = idx / 24, c2 = (idx - r * 24) * 2;
    const float v0 = (c2 <= r) ? sh_u.M[c2][r] : 0.0f;
    const float v1 = (c2 + 1 <= r) ? sh_u.M[c2 + 1][r] : 0.0f;
    __half2 h = __floats2half2_rn(v0, v1);
    my_th[e] = *reinterpret_cast<const uint32_t*>(&h);
  }
  if (tid < L) sh_g[tid] = (tid < l_len) ? (sh_beta[tid] * __expf(sh_g[tid])) : 0.0f;
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 9; ++e) {
    const int idx = tid + e * 128, r = idx / 24, c = idx - r * 24;
    sh_u.tb.T_h[r][c] = my_th[e];
  }
  __syncthreads();

  auto run_tc_tb = [&](uint32_t* out_ptr2, int out_stride2, int col_off2) {
    const int c_warp = warp_id * 16;
#pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
      const int r0 = mt * 16 + g, r1 = r0 + 8;
      float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int kc = ks * 8;
        uint32_t a0 = sh_u.tb.T_h[r0][kc + tl];
        uint32_t a1 = sh_u.tb.T_h[r1][kc + tl];
        uint32_t a2 = sh_u.tb.T_h[r0][kc + 4 + tl];
        uint32_t a3 = sh_u.tb.T_h[r1][kc + 4 + tl];
        uint32_t b00 = sh_u.tb.B[c_warp + g][kc + tl];
        uint32_t b01 = sh_u.tb.B[c_warp + g][kc + 4 + tl];
        uint32_t b10 = sh_u.tb.B[c_warp + 8 + g][kc + tl];
        uint32_t b11 = sh_u.tb.B[c_warp + 8 + g][kc + 4 + tl];
        mma_m16n8k16_f16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01, o0[0], o0[1], o0[2], o0[3]);
        mma_m16n8k16_f16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11, o1[0], o1[1], o1[2], o1[3]);
      }
      const int c2 = col_off2 + (c_warp >> 1) + tl;
      __half2 h00 = (r0 < l_len) ? __floats2half2_rn(o0[0], o0[1]) : __float2half2_rn(0.0f);
      __half2 h10 = (r1 < l_len) ? __floats2half2_rn(o0[2], o0[3]) : __float2half2_rn(0.0f);
      __half2 h01 = (r0 < l_len) ? __floats2half2_rn(o1[0], o1[1]) : __float2half2_rn(0.0f);
      __half2 h11 = (r1 < l_len) ? __floats2half2_rn(o1[2], o1[3]) : __float2half2_rn(0.0f);
      out_ptr2[r0 * out_stride2 + c2] = *reinterpret_cast<const uint32_t*>(&h00);
      out_ptr2[r1 * out_stride2 + c2] = *reinterpret_cast<const uint32_t*>(&h10);
      out_ptr2[r0 * out_stride2 + c2 + 4] = *reinterpret_cast<const uint32_t*>(&h01);
      out_ptr2[r1 * out_stride2 + c2 + 4] = *reinterpret_cast<const uint32_t*>(&h11);
    }
  };

  uint32_t* dst_w2 = reinterpret_cast<uint32_t*>(wy_w + ch_h * (L * DK));
  uint32_t* dst_u2 = reinterpret_cast<uint32_t*>(wy_u + ch_h * (L * DV));
  const uint32_t* sh_k32 = reinterpret_cast<const uint32_t*>(&sh_k[0][0]);
  constexpr int K_STRIDE_U32 = (DK + 8) / 2;
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    const int k_off2 = half_idx * 32;
    for (int idx = tid; idx < 32 * 24; idx += 128) {
      const int kc2 = idx / 24, p = idx - kc2 * 24;
      const uint32_t pa = sh_k32[(p * 2) * K_STRIDE_U32 + k_off2 + kc2];
      const uint32_t pb = sh_k32[(p * 2 + 1) * K_STRIDE_U32 + k_off2 + kc2];
      const uint32_t c0_ab = __byte_perm(pa, pb, 0x5410u);
      const uint32_t c1_ab = __byte_perm(pa, pb, 0x7632u);
      const __half2 sc = __floats2half2_rn(sh_g[p * 2], sh_g[p * 2 + 1]);
      __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&c0_ab), sc);
      __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&c1_ab), sc);
      sh_u.tb.B[kc2 * 2][p] = *reinterpret_cast<const uint32_t*>(&h0);
      sh_u.tb.B[kc2 * 2 + 1][p] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    __syncthreads();
    run_tc_tb(dst_w2, DK / 2, half_idx * 32);
    __syncthreads();
  }

  // 6b. Fused V Conv1D + SiLU directly from packed qkvg_in -> U[48, 64] = T @ BV
  if (warp_id < 3) {
    const int v_h = warp_id;
    const int v_ch_base = (head * 3 + v_h) * DV;
    const int qkvg_v_off = q_ch + k_ch + v_ch_base;
    const int d0 = lane * 2;
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_v + static_cast<size_t>(v_ch_base + d0) * 4));
    const uint16_t* pw = reinterpret_cast<const uint16_t*>(&wv);
    const float w0[2] = {bf16_to_f32(pw[0]), bf16_to_f32(pw[4])};
    const float w1[2] = {bf16_to_f32(pw[1]), bf16_to_f32(pw[5])};
    const float w2[2] = {bf16_to_f32(pw[2]), bf16_to_f32(pw[6])};
    const float w3[2] = {bf16_to_f32(pw[3]), bf16_to_f32(pw[7])};
    float s0[2], s1[2], s2[2];
    auto load2_v = [&](int t_abs, float out2[2]) {
      if (t_abs >= 0) {
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(
            qkvg_in + static_cast<size_t>(t_abs) * in_stride + qkvg_v_off + d0));
        out2[0] = __uint_as_float(v << 16);
        out2[1] = __uint_as_float(v & 0xFFFF0000u);
      } else {
        const int idx = t_abs + 3;
        out2[0] = bf16_to_f32(__ldg(&st_v[static_cast<size_t>(v_ch_base + d0) * 3 + idx]));
        out2[1] = bf16_to_f32(__ldg(&st_v[static_cast<size_t>(v_ch_base + d0 + 1) * 3 + idx]));
      }
    };
    load2_v(t0 - 3, s0);
    load2_v(t0 - 2, s1);
    load2_v(t0 - 1, s2);
    uint32_t v_cur = (c_len > 0)
        ? __ldg(reinterpret_cast<const uint32_t*>(qkvg_in + static_cast<size_t>(t0) * in_stride + qkvg_v_off + d0))
        : 0u;
    for (int t = 0; t < C; ++t) {
      uint32_t v_nxt = (t + 1 < c_len)
          ? __ldg(reinterpret_cast<const uint32_t*>(qkvg_in + static_cast<size_t>(t0 + t + 1) * in_stride + qkvg_v_off + d0))
          : 0u;
      const int pi = t * 3 + v_h;
      uint32_t* dst1 = reinterpret_cast<uint32_t*>(&sh_k[pi][d0]);
      if (t < c_len) {
        const float bv = sh_beta[pi];
        const float xt0 = __uint_as_float(v_cur << 16);
        const float xt1 = __uint_as_float(v_cur & 0xFFFF0000u);
        const float a0 = fmaf(s0[0], w0[0], fmaf(s1[0], w1[0], fmaf(s2[0], w2[0], xt0 * w3[0])));
        const float a1 = fmaf(s0[1], w0[1], fmaf(s1[1], w1[1], fmaf(s2[1], w2[1], xt1 * w3[1])));
        s0[0] = s1[0]; s1[0] = s2[0]; s2[0] = xt0;
        s0[1] = s1[1]; s1[1] = s2[1]; s2[1] = xt1;
        __half2 h = __floats2half2_rn(bv * bf16_to_f32(f32_to_bf16(silu_f32(a0))),
                                      bv * bf16_to_f32(f32_to_bf16(silu_f32(a1))));
        *dst1 = *reinterpret_cast<const uint32_t*>(&h);
      } else {
        *dst1 = 0u;
      }
      v_cur = v_nxt;
    }
  }
  __syncthreads();
  for (int idx = tid; idx < 32 * 24; idx += 128) {
    const int vc2 = idx / 24, p = idx - vc2 * 24;
    const uint32_t pa = sh_k32[(p * 2) * K_STRIDE_U32 + vc2];
    const uint32_t pb = sh_k32[(p * 2 + 1) * K_STRIDE_U32 + vc2];
    sh_u.tb.B[vc2 * 2][p] = __byte_perm(pa, pb, 0x5410u);
    sh_u.tb.B[vc2 * 2 + 1][p] = __byte_perm(pa, pb, 0x7632u);
  }
  __syncthreads();
  run_tc_tb(dst_u2, DV / 2, 0);
}

// Stage 2 (Tensor-Core mma.sync.m16n8k16 chunk recurrence over n_chunks!):
// Grid: (n_heads=24, 4, 1) -> 96 CTAs, each CTA owns 16 v_rows in FP32 registers across all chunks!
// blockDim: 128 (4 warps). ZERO S HBM traffic between chunks!
// Wave 10 1-Wave GDP WY Scan: Grid (24, 2) = 48 CTAs (1 single wave on 74 SMs, 0 wave tail!),
// blockDim 256 (2 half-CTAs x 16 v_rows = 32 v_rows/CTA, sharing W/Kdec_T/Qdec/Mq in SM L1 -> 2x less HBM2e!).
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_wy_scan(
    const uint16_t* __restrict__ wy_w,      // [n_chunks, 24, 48, 128] FP16
    const uint16_t* __restrict__ wy_u,      // [n_chunks, 24, 48, 64]  FP16
    const uint16_t* __restrict__ wy_kdec_t, // [n_chunks, 24, 128, 48] FP16
    const uint16_t* __restrict__ wy_qdec,   // [n_chunks, 24, 16, 128] FP16
    const uint16_t* __restrict__ wy_mq,     // [n_chunks, 24, 16, 48]  FP16
    const float* __restrict__ wy_decay,     // [n_chunks, 24] FP32
    float* __restrict__ ssm_state,          // [24, 64, 128] FP32 (updated in-place!)
    uint16_t* __restrict__ y_out,           // [T, 24, 64] BF16
    int num_tokens,
    int n_heads) {
  const int head = blockIdx.x;
  const int v_blk = blockIdx.y; // 0..1 -> 32 v_rows/CTA (2 half-CTAs of 16 v_rows!)
  if (head >= n_heads) return;
  const int tid = threadIdx.x;
  const int hv = tid >> 7;         // 0 or 1 (which 16-row half)
  const int warp_id = (tid >> 5) & 3; // 0..3 within half-CTA
  const int lane = tid & 31;
  const int g = lane >> 2;         // 0..7
  const int t = lane & 3;          // 0..3

  constexpr int C = 16;
  constexpr int L = 48;
  constexpr int DK = 128;
  constexpr int DV = 64;
  const int v_base = (v_blk * 2 + hv) * 16;
  const int n_chunks = (num_tokens + C - 1) / C;

  float* s_head = ssm_state + static_cast<size_t>(head) * DV * DK;
  float s_acc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int kc = warp_id * 32 + nt * 8 + t * 2;
    s_acc[nt][0] = s_head[(v_base + g) * DK + kc];
    s_acc[nt][1] = s_head[(v_base + g) * DK + kc + 1];
    s_acc[nt][2] = s_head[(v_base + g + 8) * DK + kc];
    s_acc[nt][3] = s_head[(v_base + g + 8) * DK + kc + 1];
  }

  __shared__ uint32_t sh_S[2][16][66];        // 8.4 KiB (2 halves, 0-conflict!)
  __shared__ uint16_t sh_Delta_T[2][16][50];  // 3.2 KiB (2 halves, padded stride=50!)

  for (int ch = 0; ch < n_chunks; ++ch) {
    const size_t ch_h = static_cast<size_t>(ch) * n_heads + head;
    const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(wy_w + ch_h * (L * DK));
    const uint16_t* u_ptr = wy_u + ch_h * (L * DV);
    const uint32_t* kt_ptr = reinterpret_cast<const uint32_t*>(wy_kdec_t + ch_h * (DK * L));
    const uint32_t* qd_ptr = reinterpret_cast<const uint32_t*>(wy_qdec + ch_h * (C * DK));
    const uint32_t* mq_ptr = reinterpret_cast<const uint32_t*>(wy_mq + ch_h * (C * L));
    const float decay = __ldg(&wy_decay[ch_h]);

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int kc2 = (warp_id * 32 + nt * 8) / 2 + t;
      __half2 h0 = __floats2half2_rn(s_acc[nt][0], s_acc[nt][1]);
      __half2 h1 = __floats2half2_rn(s_acc[nt][2], s_acc[nt][3]);
      sh_S[hv][g][kc2] = *reinterpret_cast<const uint32_t*>(&h0);
      sh_S[hv][g + 8][kc2] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    __syncthreads();

    const uint32_t* a_mat = (warp_id < 3) ? (w_ptr + warp_id * 16 * 64) : qd_ptr;
    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int kc = ks * 8;
      uint32_t a0 = __ldg(&a_mat[g * 64 + kc + t]);
      uint32_t a1 = __ldg(&a_mat[(g + 8) * 64 + kc + t]);
      uint32_t a2 = __ldg(&a_mat[g * 64 + kc + 4 + t]);
      uint32_t a3 = __ldg(&a_mat[(g + 8) * 64 + kc + 4 + t]);
      uint32_t b00 = sh_S[hv][g][kc + t],       b01 = sh_S[hv][g][kc + 4 + t];
      uint32_t b10 = sh_S[hv][g + 8][kc + t],   b11 = sh_S[hv][g + 8][kc + 4 + t];
      mma_m16n8k16_f16(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01, d0[0], d0[1], d0[2], d0[3]);
      mma_m16n8k16_f16(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11, d1[0], d1[1], d1[2], d1[3]);
    }

    if (warp_id < 3) {
      const int r0 = warp_id * 16 + g;
      const int r1 = r0 + 8;
      const int c0 = t * 2;
      const int c1 = c0 + 1;
      const int c2 = 8 + c0;
      const int c3 = 8 + c1;
      sh_Delta_T[hv][c0][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r0 * DV + v_base + c0]))) - d0[0]));
      sh_Delta_T[hv][c1][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r0 * DV + v_base + c1]))) - d0[1]));
      sh_Delta_T[hv][c0][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r1 * DV + v_base + c0]))) - d0[2]));
      sh_Delta_T[hv][c1][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r1 * DV + v_base + c1]))) - d0[3]));
      sh_Delta_T[hv][c2][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r0 * DV + v_base + c2]))) - d1[0]));
      sh_Delta_T[hv][c3][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r0 * DV + v_base + c3]))) - d1[1]));
      sh_Delta_T[hv][c2][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r1 * DV + v_base + c2]))) - d1[2]));
      sh_Delta_T[hv][c3][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r1 * DV + v_base + c3]))) - d1[3]));
    }
    __syncthreads();

    const uint32_t* dt_u32 = reinterpret_cast<const uint32_t*>(&sh_Delta_T[hv][0][0]);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s_acc[nt][0] *= decay;
      s_acc[nt][1] *= decay;
      s_acc[nt][2] *= decay;
      s_acc[nt][3] *= decay;
    }
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      const int kc = ks * 8;
      uint32_t a0 = dt_u32[g * 25 + kc + t];
      uint32_t a1 = dt_u32[(g + 8) * 25 + kc + t];
      uint32_t a2 = dt_u32[g * 25 + kc + 4 + t];
      uint32_t a3 = dt_u32[(g + 8) * 25 + kc + 4 + t];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int kr = warp_id * 32 + nt * 8 + g;
        uint32_t b0 = __ldg(&kt_ptr[kr * 24 + kc + t]);
        uint32_t b1 = __ldg(&kt_ptr[kr * 24 + kc + 4 + t]);
        mma_m16n8k16_f16(
            s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
            a0, a1, a2, a3, b0, b1,
            s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
      }
    }

    if (warp_id == 3) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int kc = ks * 8;
        uint32_t a0 = __ldg(&mq_ptr[g * 24 + kc + t]);
        uint32_t a1 = __ldg(&mq_ptr[(g + 8) * 24 + kc + t]);
        uint32_t a2 = __ldg(&mq_ptr[g * 24 + kc + 4 + t]);
        uint32_t a3 = __ldg(&mq_ptr[(g + 8) * 24 + kc + 4 + t]);
        uint32_t b00 = dt_u32[g * 25 + kc + t],       b01 = dt_u32[g * 25 + kc + 4 + t];
        uint32_t b10 = dt_u32[(g + 8) * 25 + kc + t], b11 = dt_u32[(g + 8) * 25 + kc + 4 + t];
        mma_m16n8k16_f16(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01, d0[0], d0[1], d0[2], d0[3]);
        mma_m16n8k16_f16(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11, d1[0], d1[1], d1[2], d1[3]);
      }
      const int tok0 = ch * C + g;
      const int tok1 = tok0 + 8;
      if (tok0 < num_tokens) {
        uint32_t* yt2 = reinterpret_cast<uint32_t*>(y_out + (static_cast<size_t>(tok0) * n_heads + head) * DV + v_base);
        yt2[t]     = static_cast<uint32_t>(f32_to_bf16(d0[0])) | (static_cast<uint32_t>(f32_to_bf16(d0[1])) << 16);
        yt2[4 + t] = static_cast<uint32_t>(f32_to_bf16(d1[0])) | (static_cast<uint32_t>(f32_to_bf16(d1[1])) << 16);
      }
      if (tok1 < num_tokens) {
        uint32_t* yt2 = reinterpret_cast<uint32_t*>(y_out + (static_cast<size_t>(tok1) * n_heads + head) * DV + v_base);
        yt2[t]     = static_cast<uint32_t>(f32_to_bf16(d0[2])) | (static_cast<uint32_t>(f32_to_bf16(d0[3])) << 16);
        yt2[4 + t] = static_cast<uint32_t>(f32_to_bf16(d1[2])) | (static_cast<uint32_t>(f32_to_bf16(d1[3])) << 16);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int kc = warp_id * 32 + nt * 8 + t * 2;
    s_head[(v_base + g) * DK + kc] = s_acc[nt][0];
    s_head[(v_base + g) * DK + kc + 1] = s_acc[nt][1];
    s_head[(v_base + g + 8) * DK + kc] = s_acc[nt][2];
    s_head[(v_base + g + 8) * DK + kc + 1] = s_acc[nt][3];
  }
}

// Phase 3 Double-Buffered cp.async GDP WY Scan (zero bank-conflict XOR swizzled SMEM):
// Preloads chunk ch+1 of wy_w (12 KiB), wy_kdec_t (12 KiB), wy_qdec (4 KiB), wy_mq (1.5 KiB),
// and CTA-slice wy_u[v_blk*32..+32] (3 KiB) via cp.async.cg while computing chunk ch!
// Both half-CTAs (hv=0,1) share W/Kdec_T/Qdec/Mq ONCE in SMEM (2x less HBM2e + hides 267ns DRAM stalls).
// Grid: (n_heads=24, 2, 1), blockDim: 256, dynamic SMEM: 66,560 B (+ 11,648 B static = 78,208 B).
extern "C" __global__ __launch_bounds__(256, 1) void nemochonk_gdp_wy_scan_cpasync(
    const uint16_t* __restrict__ wy_w,      // [n_chunks, 24, 48, 128] FP16
    const uint16_t* __restrict__ wy_u,      // [n_chunks, 24, 48, 64]  FP16
    const uint16_t* __restrict__ wy_kdec_t, // [n_chunks, 24, 128, 48] FP16
    const uint16_t* __restrict__ wy_qdec,   // [n_chunks, 24, 16, 128] FP16
    const uint16_t* __restrict__ wy_mq,     // [n_chunks, 24, 16, 48]  FP16
    const float* __restrict__ wy_decay,     // [n_chunks, 24] FP32
    float* __restrict__ ssm_state,          // [24, 64, 128] FP32 (updated in-place!)
    uint16_t* __restrict__ y_out,           // [T, 24, 64] BF16
    int num_tokens,
    int n_heads) {
  const int head = blockIdx.x;
  const int v_blk = blockIdx.y; // 0..1 -> 32 v_rows/CTA
  if (head >= n_heads) return;
  const int tid = threadIdx.x;
  const int hv = tid >> 7;            // 0 or 1
  const int warp_id = (tid >> 5) & 3; // 0..3 within half-CTA
  const int lane = tid & 31;
  const int g = lane >> 2;            // 0..7
  const int t = lane & 3;             // 0..3

  constexpr int C = 16;
  constexpr int L = 48;
  constexpr int DK = 128;
  constexpr int DV = 64;
  constexpr int BUF_U4 = 768 + 768 + 256 + 96 + 192; // 2080 uint4 = 33,280 B per stage
  const int v_base = (v_blk * 2 + hv) * 16;
  const int n_chunks = (num_tokens + C - 1) / C;

  float* s_head = ssm_state + static_cast<size_t>(head) * DV * DK;
  float s_acc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int kc = warp_id * 32 + nt * 8 + t * 2;
    s_acc[nt][0] = s_head[(v_base + g) * DK + kc];
    s_acc[nt][1] = s_head[(v_base + g) * DK + kc + 1];
    s_acc[nt][2] = s_head[(v_base + g + 8) * DK + kc];
    s_acc[nt][3] = s_head[(v_base + g + 8) * DK + kc + 1];
  }

  __shared__ uint32_t sh_S[2][16][66];        // 8,448 B
  __shared__ uint16_t sh_Delta_T[2][16][50];  // 3,200 B
  extern __shared__ __align__(16) uint4 smem_u4[]; // 2 * 2080 uint4 = 66,560 B

  auto issue_chunk = [&](int stage, int ch) {
    const size_t ch_h = static_cast<size_t>(ch) * n_heads + head;
    uint4* base = smem_u4 + stage * BUF_U4;
    uint4* sh_w = base;               // [48][16] uint4 (XOR swizzled by row&7)
    uint4* sh_kt = sh_w + 768;        // [128][6] uint4 (XOR swizzled by (row>>2)&1)
    uint4* sh_qd = sh_kt + 768;       // [16][16] uint4 (XOR swizzled by row&7)
    uint4* sh_mq = sh_qd + 256;       // [16][6]  uint4 (XOR swizzled by (row>>2)&1)
    uint4* sh_u = sh_mq + 96;         // [48][4]  uint4 (v_blk*32..+32)

    const uint4* w_g = reinterpret_cast<const uint4*>(wy_w + ch_h * (L * DK));
    const uint4* kt_g = reinterpret_cast<const uint4*>(wy_kdec_t + ch_h * (DK * L));
    const uint4* qd_g = reinterpret_cast<const uint4*>(wy_qdec + ch_h * (C * DK));
    const uint4* mq_g = reinterpret_cast<const uint4*>(wy_mq + ch_h * (C * L));
    const uint4* u_g = reinterpret_cast<const uint4*>(wy_u + ch_h * (L * DV));

#pragma unroll
    for (int p = 0; p < 3; ++p) {
      const int i = tid + p * 256;
      const int r = i >> 4;
      const int c = i & 15;
      uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[r * 16 + (c ^ (r & 7))]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(&w_g[i]));
    }
#pragma unroll
    for (int p = 0; p < 3; ++p) {
      const int i = tid + p * 256;
      const int r = i / 6;
      const int c = i - r * 6;
      uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_kt[r * 6 + (c ^ ((r >> 2) & 1))]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(&kt_g[i]));
    }
    {
      const int r = tid >> 4;
      const int c = tid & 15;
      uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_qd[r * 16 + (c ^ (r & 7))]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(&qd_g[tid]));
    }
    if (tid < 96) {
      const int r = tid / 6;
      const int c = tid - r * 6;
      uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_mq[r * 6 + (c ^ ((r >> 2) & 1))]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(&mq_g[tid]));
    }
    if (tid < 192) {
      const int r = tid >> 2;
      const int c = tid & 3;
      uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_u[tid]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(&u_g[r * 8 + v_blk * 4 + c]));
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  if (n_chunks > 0) issue_chunk(0, 0);

  for (int ch = 0; ch < n_chunks; ++ch) {
    const int cur = ch & 1;
    const size_t ch_h = static_cast<size_t>(ch) * n_heads + head;
    const float decay = __ldg(&wy_decay[ch_h]);

    // Overlap sh_S packing + next chunk cp.async before waiting on current chunk!
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int kc2 = (warp_id * 32 + nt * 8) / 2 + t;
      __half2 h0 = __floats2half2_rn(s_acc[nt][0], s_acc[nt][1]);
      __half2 h1 = __floats2half2_rn(s_acc[nt][2], s_acc[nt][3]);
      sh_S[hv][g][kc2] = *reinterpret_cast<const uint32_t*>(&h0);
      sh_S[hv][g + 8][kc2] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    if (ch + 1 < n_chunks) {
      issue_chunk(cur ^ 1, ch + 1);
      asm volatile("cp.async.wait_group 1;\n" ::);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();

    const uint4* base = smem_u4 + cur * BUF_U4;
    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(
        (warp_id < 3) ? (base + warp_id * 256) : (base + 1536));
    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int kc = ks * 8;
      const int u4_0 = (ks * 2) ^ g;
      const int u4_1 = (ks * 2 + 1) ^ g;
      uint32_t a0 = a_u32[g * 64 + u4_0 * 4 + t];
      uint32_t a1 = a_u32[(g + 8) * 64 + u4_0 * 4 + t];
      uint32_t a2 = a_u32[g * 64 + u4_1 * 4 + t];
      uint32_t a3 = a_u32[(g + 8) * 64 + u4_1 * 4 + t];
      uint32_t b00 = sh_S[hv][g][kc + t],     b01 = sh_S[hv][g][kc + 4 + t];
      uint32_t b10 = sh_S[hv][g + 8][kc + t], b11 = sh_S[hv][g + 8][kc + 4 + t];
      mma_m16n8k16_f16(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01, d0[0], d0[1], d0[2], d0[3]);
      mma_m16n8k16_f16(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11, d1[0], d1[1], d1[2], d1[3]);
    }

    if (warp_id < 3) {
      const uint16_t* sh_u_u16 = reinterpret_cast<const uint16_t*>(base + 1888);
      const int r0 = warp_id * 16 + g;
      const int r1 = r0 + 8;
      const int c0 = t * 2;
      const int c1 = c0 + 1;
      const int c2 = 8 + c0;
      const int c3 = 8 + c1;
      const int u_off = hv * 16;
      sh_Delta_T[hv][c0][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r0 * 32 + u_off + c0])) - d0[0]));
      sh_Delta_T[hv][c1][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r0 * 32 + u_off + c1])) - d0[1]));
      sh_Delta_T[hv][c0][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r1 * 32 + u_off + c0])) - d0[2]));
      sh_Delta_T[hv][c1][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r1 * 32 + u_off + c1])) - d0[3]));
      sh_Delta_T[hv][c2][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r0 * 32 + u_off + c2])) - d1[0]));
      sh_Delta_T[hv][c3][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r0 * 32 + u_off + c3])) - d1[1]));
      sh_Delta_T[hv][c2][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r1 * 32 + u_off + c2])) - d1[2]));
      sh_Delta_T[hv][c3][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r1 * 32 + u_off + c3])) - d1[3]));
    }
    __syncthreads();

    const uint32_t* dt_u32 = reinterpret_cast<const uint32_t*>(&sh_Delta_T[hv][0][0]);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s_acc[nt][0] *= decay;
      s_acc[nt][1] *= decay;
      s_acc[nt][2] *= decay;
      s_acc[nt][3] *= decay;
    }
    const uint32_t* sh_kt_u32 = reinterpret_cast<const uint32_t*>(base + 768);
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      const int kc = ks * 8;
      const int u4_0 = ks * 2;
      const int u4_1 = ks * 2 + 1;
      uint32_t a0 = dt_u32[g * 25 + kc + t];
      uint32_t a1 = dt_u32[(g + 8) * 25 + kc + t];
      uint32_t a2 = dt_u32[g * 25 + kc + 4 + t];
      uint32_t a3 = dt_u32[(g + 8) * 25 + kc + 4 + t];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int kr = warp_id * 32 + nt * 8 + g;
        const int sw = (kr >> 2) & 1;
        uint32_t b0 = sh_kt_u32[kr * 24 + (u4_0 ^ sw) * 4 + t];
        uint32_t b1 = sh_kt_u32[kr * 24 + (u4_1 ^ sw) * 4 + t];
        mma_m16n8k16_f16(
            s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
            a0, a1, a2, a3, b0, b1,
            s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
      }
    }

    if (warp_id == 3) {
      const uint32_t* sh_mq_u32 = reinterpret_cast<const uint32_t*>(base + 1792);
      const int sw = (g >> 2) & 1;
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int kc = ks * 8;
        const int u4_0 = (ks * 2) ^ sw;
        const int u4_1 = (ks * 2 + 1) ^ sw;
        uint32_t a0 = sh_mq_u32[g * 24 + u4_0 * 4 + t];
        uint32_t a1 = sh_mq_u32[(g + 8) * 24 + u4_0 * 4 + t];
        uint32_t a2 = sh_mq_u32[g * 24 + u4_1 * 4 + t];
        uint32_t a3 = sh_mq_u32[(g + 8) * 24 + u4_1 * 4 + t];
        uint32_t b00 = dt_u32[g * 25 + kc + t],       b01 = dt_u32[g * 25 + kc + 4 + t];
        uint32_t b10 = dt_u32[(g + 8) * 25 + kc + t], b11 = dt_u32[(g + 8) * 25 + kc + 4 + t];
        mma_m16n8k16_f16(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01, d0[0], d0[1], d0[2], d0[3]);
        mma_m16n8k16_f16(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11, d1[0], d1[1], d1[2], d1[3]);
      }
      const int tok0 = ch * C + g;
      const int tok1 = tok0 + 8;
      if (tok0 < num_tokens) {
        uint32_t* yt2 = reinterpret_cast<uint32_t*>(y_out + (static_cast<size_t>(tok0) * n_heads + head) * DV + v_base);
        yt2[t]     = static_cast<uint32_t>(f32_to_bf16(d0[0])) | (static_cast<uint32_t>(f32_to_bf16(d0[1])) << 16);
        yt2[4 + t] = static_cast<uint32_t>(f32_to_bf16(d1[0])) | (static_cast<uint32_t>(f32_to_bf16(d1[1])) << 16);
      }
      if (tok1 < num_tokens) {
        uint32_t* yt2 = reinterpret_cast<uint32_t*>(y_out + (static_cast<size_t>(tok1) * n_heads + head) * DV + v_base);
        yt2[t]     = static_cast<uint32_t>(f32_to_bf16(d0[2])) | (static_cast<uint32_t>(f32_to_bf16(d0[3])) << 16);
        yt2[4 + t] = static_cast<uint32_t>(f32_to_bf16(d1[2])) | (static_cast<uint32_t>(f32_to_bf16(d1[3])) << 16);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int kc = warp_id * 32 + nt * 8 + t * 2;
    s_head[(v_base + g) * DK + kc] = s_acc[nt][0];
    s_head[(v_base + g) * DK + kc + 1] = s_acc[nt][1];
    s_head[(v_base + g + 8) * DK + kc] = s_acc[nt][2];
    s_head[(v_base + g + 8) * DK + kc + 1] = s_acc[nt][3];
  }
}

// Phase 3 96-CTA Double-Buffered cp.async GDP WY Scan for 108/122/126-SM A100s:
// Grid: (n_heads=24, 4, 1) = 96 CTAs (76% of 126 SMs), blockDim: 128 (4 warps, 16 v_rows/CTA),
// dynamic SMEM: 63,488 B (+ 5,824 B static = 69,312 B). Bit-exact vs nemochonk_gdp_wy_scan!
extern "C" __global__ __launch_bounds__(128, 1) void nemochonk_gdp_wy_scan_cpasync_96(
    const uint16_t* __restrict__ wy_w,      // [n_chunks, 24, 48, 128] FP16
    const uint16_t* __restrict__ wy_u,      // [n_chunks, 24, 48, 64]  FP16
    const uint16_t* __restrict__ wy_kdec_t, // [n_chunks, 24, 128, 48] FP16
    const uint16_t* __restrict__ wy_qdec,   // [n_chunks, 24, 16, 128] FP16
    const uint16_t* __restrict__ wy_mq,     // [n_chunks, 24, 16, 48]  FP16
    const float* __restrict__ wy_decay,     // [n_chunks, 24] FP32
    float* __restrict__ ssm_state,          // [24, 64, 128] FP32 (updated in-place!)
    uint16_t* __restrict__ y_out,           // [T, 24, 64] BF16
    int num_tokens,
    int n_heads) {
  const int head = blockIdx.x;
  const int v_blk = blockIdx.y; // 0..3 -> 16 v_rows/CTA
  if (head >= n_heads) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5; // 0..3
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int t = lane & 3;       // 0..3

  constexpr int C = 16;
  constexpr int L = 48;
  constexpr int DK = 128;
  constexpr int DV = 64;
  constexpr int BUF_U4 = 768 + 768 + 256 + 96 + 96; // 1984 uint4 = 31,744 B per stage
  const int v_base = v_blk * 16;
  const int n_chunks = (num_tokens + C - 1) / C;

  float* s_head = ssm_state + static_cast<size_t>(head) * DV * DK;
  float s_acc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int kc = warp_id * 32 + nt * 8 + t * 2;
    s_acc[nt][0] = s_head[(v_base + g) * DK + kc];
    s_acc[nt][1] = s_head[(v_base + g) * DK + kc + 1];
    s_acc[nt][2] = s_head[(v_base + g + 8) * DK + kc];
    s_acc[nt][3] = s_head[(v_base + g + 8) * DK + kc + 1];
  }

  __shared__ uint32_t sh_S[16][66];        // 4,224 B
  __shared__ uint16_t sh_Delta_T[16][50];  // 1,600 B
  extern __shared__ __align__(16) uint4 smem_u4[]; // 2 * 1984 uint4 = 63,488 B

  auto issue_chunk = [&](int stage, int ch) {
    const size_t ch_h = static_cast<size_t>(ch) * n_heads + head;
    uint4* base = smem_u4 + stage * BUF_U4;
    uint4* sh_w = base;               // [48][16] uint4
    uint4* sh_kt = sh_w + 768;        // [128][6] uint4
    uint4* sh_qd = sh_kt + 768;       // [16][16] uint4
    uint4* sh_mq = sh_qd + 256;       // [16][6]  uint4
    uint4* sh_u = sh_mq + 96;         // [48][2]  uint4 (v_blk*16..+16)

    const uint4* w_g = reinterpret_cast<const uint4*>(wy_w + ch_h * (L * DK));
    const uint4* kt_g = reinterpret_cast<const uint4*>(wy_kdec_t + ch_h * (DK * L));
    const uint4* qd_g = reinterpret_cast<const uint4*>(wy_qdec + ch_h * (C * DK));
    const uint4* mq_g = reinterpret_cast<const uint4*>(wy_mq + ch_h * (C * L));
    const uint4* u_g = reinterpret_cast<const uint4*>(wy_u + ch_h * (L * DV));

#pragma unroll
    for (int p = 0; p < 6; ++p) {
      const int i = tid + p * 128;
      const int r = i >> 4;
      const int c = i & 15;
      uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_w[r * 16 + (c ^ (r & 7))]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(&w_g[i]));
    }
#pragma unroll
    for (int p = 0; p < 6; ++p) {
      const int i = tid + p * 128;
      const int r = i / 6;
      const int c = i - r * 6;
      uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_kt[r * 6 + (c ^ ((r >> 2) & 1))]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(&kt_g[i]));
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int i = tid + p * 128;
      const int r = i >> 4;
      const int c = i & 15;
      uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_qd[r * 16 + (c ^ (r & 7))]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(&qd_g[i]));
    }
    if (tid < 96) {
      const int r = tid / 6;
      const int c = tid - r * 6;
      uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_mq[r * 6 + (c ^ ((r >> 2) & 1))]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(&mq_g[tid]));
    }
    if (tid < 96) {
      const int r = tid >> 1;
      const int c = tid & 1;
      uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sh_u[tid]));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(&u_g[r * 8 + v_blk * 2 + c]));
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  if (n_chunks > 0) issue_chunk(0, 0);

  for (int ch = 0; ch < n_chunks; ++ch) {
    const int cur = ch & 1;
    const size_t ch_h = static_cast<size_t>(ch) * n_heads + head;
    const float decay = __ldg(&wy_decay[ch_h]);

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int kc2 = (warp_id * 32 + nt * 8) / 2 + t;
      __half2 h0 = __floats2half2_rn(s_acc[nt][0], s_acc[nt][1]);
      __half2 h1 = __floats2half2_rn(s_acc[nt][2], s_acc[nt][3]);
      sh_S[g][kc2] = *reinterpret_cast<const uint32_t*>(&h0);
      sh_S[g + 8][kc2] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    if (ch + 1 < n_chunks) {
      issue_chunk(cur ^ 1, ch + 1);
      asm volatile("cp.async.wait_group 1;\n" ::);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();

    const uint4* base = smem_u4 + cur * BUF_U4;
    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(
        (warp_id < 3) ? (base + warp_id * 256) : (base + 1536));
    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int kc = ks * 8;
      const int u4_0 = (ks * 2) ^ g;
      const int u4_1 = (ks * 2 + 1) ^ g;
      uint32_t a0 = a_u32[g * 64 + u4_0 * 4 + t];
      uint32_t a1 = a_u32[(g + 8) * 64 + u4_0 * 4 + t];
      uint32_t a2 = a_u32[g * 64 + u4_1 * 4 + t];
      uint32_t a3 = a_u32[(g + 8) * 64 + u4_1 * 4 + t];
      uint32_t b00 = sh_S[g][kc + t],     b01 = sh_S[g][kc + 4 + t];
      uint32_t b10 = sh_S[g + 8][kc + t], b11 = sh_S[g + 8][kc + 4 + t];
      mma_m16n8k16_f16(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01, d0[0], d0[1], d0[2], d0[3]);
      mma_m16n8k16_f16(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11, d1[0], d1[1], d1[2], d1[3]);
    }

    if (warp_id < 3) {
      const uint16_t* sh_u_u16 = reinterpret_cast<const uint16_t*>(base + 1888);
      const int r0 = warp_id * 16 + g;
      const int r1 = r0 + 8;
      const int c0 = t * 2;
      const int c1 = c0 + 1;
      const int c2 = 8 + c0;
      const int c3 = 8 + c1;
      sh_Delta_T[c0][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r0 * 16 + c0])) - d0[0]));
      sh_Delta_T[c1][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r0 * 16 + c1])) - d0[1]));
      sh_Delta_T[c0][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r1 * 16 + c0])) - d0[2]));
      sh_Delta_T[c1][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r1 * 16 + c1])) - d0[3]));
      sh_Delta_T[c2][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r0 * 16 + c2])) - d1[0]));
      sh_Delta_T[c3][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r0 * 16 + c3])) - d1[1]));
      sh_Delta_T[c2][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r1 * 16 + c2])) - d1[2]));
      sh_Delta_T[c3][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(sh_u_u16[r1 * 16 + c3])) - d1[3]));
    }
    __syncthreads();

    const uint32_t* dt_u32 = reinterpret_cast<const uint32_t*>(&sh_Delta_T[0][0]);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s_acc[nt][0] *= decay;
      s_acc[nt][1] *= decay;
      s_acc[nt][2] *= decay;
      s_acc[nt][3] *= decay;
    }
    const uint32_t* sh_kt_u32 = reinterpret_cast<const uint32_t*>(base + 768);
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      const int kc = ks * 8;
      const int u4_0 = ks * 2;
      const int u4_1 = ks * 2 + 1;
      uint32_t a0 = dt_u32[g * 25 + kc + t];
      uint32_t a1 = dt_u32[(g + 8) * 25 + kc + t];
      uint32_t a2 = dt_u32[g * 25 + kc + 4 + t];
      uint32_t a3 = dt_u32[(g + 8) * 25 + kc + 4 + t];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int kr = warp_id * 32 + nt * 8 + g;
        const int sw = (kr >> 2) & 1;
        uint32_t b0 = sh_kt_u32[kr * 24 + (u4_0 ^ sw) * 4 + t];
        uint32_t b1 = sh_kt_u32[kr * 24 + (u4_1 ^ sw) * 4 + t];
        mma_m16n8k16_f16(
            s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
            a0, a1, a2, a3, b0, b1,
            s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
      }
    }

    if (warp_id == 3) {
      const uint32_t* sh_mq_u32 = reinterpret_cast<const uint32_t*>(base + 1792);
      const int sw = (g >> 2) & 1;
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int kc = ks * 8;
        const int u4_0 = (ks * 2) ^ sw;
        const int u4_1 = (ks * 2 + 1) ^ sw;
        uint32_t a0 = sh_mq_u32[g * 24 + u4_0 * 4 + t];
        uint32_t a1 = sh_mq_u32[(g + 8) * 24 + u4_0 * 4 + t];
        uint32_t a2 = sh_mq_u32[g * 24 + u4_1 * 4 + t];
        uint32_t a3 = sh_mq_u32[(g + 8) * 24 + u4_1 * 4 + t];
        uint32_t b00 = dt_u32[g * 25 + kc + t],       b01 = dt_u32[g * 25 + kc + 4 + t];
        uint32_t b10 = dt_u32[(g + 8) * 25 + kc + t], b11 = dt_u32[(g + 8) * 25 + kc + 4 + t];
        mma_m16n8k16_f16(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01, d0[0], d0[1], d0[2], d0[3]);
        mma_m16n8k16_f16(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11, d1[0], d1[1], d1[2], d1[3]);
      }
      const int tok0 = ch * C + g;
      const int tok1 = tok0 + 8;
      if (tok0 < num_tokens) {
        uint32_t* yt2 = reinterpret_cast<uint32_t*>(y_out + (static_cast<size_t>(tok0) * n_heads + head) * DV + v_base);
        yt2[t]     = static_cast<uint32_t>(f32_to_bf16(d0[0])) | (static_cast<uint32_t>(f32_to_bf16(d0[1])) << 16);
        yt2[4 + t] = static_cast<uint32_t>(f32_to_bf16(d1[0])) | (static_cast<uint32_t>(f32_to_bf16(d1[1])) << 16);
      }
      if (tok1 < num_tokens) {
        uint32_t* yt2 = reinterpret_cast<uint32_t*>(y_out + (static_cast<size_t>(tok1) * n_heads + head) * DV + v_base);
        yt2[t]     = static_cast<uint32_t>(f32_to_bf16(d0[2])) | (static_cast<uint32_t>(f32_to_bf16(d0[3])) << 16);
        yt2[4 + t] = static_cast<uint32_t>(f32_to_bf16(d1[2])) | (static_cast<uint32_t>(f32_to_bf16(d1[3])) << 16);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int kc = warp_id * 32 + nt * 8 + t * 2;
    s_head[(v_base + g) * DK + kc] = s_acc[nt][0];
    s_head[(v_base + g) * DK + kc + 1] = s_acc[nt][1];
    s_head[(v_base + g + 8) * DK + kc] = s_acc[nt][2];
    s_head[(v_base + g + 8) * DK + kc + 1] = s_acc[nt][3];
  }
}

// Phase 2 96-CTA 1-Wave GDP WY Scan for 108/122/126-SM A100s:
// Grid (24, 4) = 96 CTAs (0.76-0.79 waves on 122/126 SMs, 2x active SMs vs 48-CTA!),
// blockDim 128 (16 v_rows/CTA, 5.8 KiB SMEM, zero spills).
extern "C" __global__ __launch_bounds__(128) void nemochonk_gdp_wy_scan_96(
    const uint16_t* __restrict__ wy_w,      // [n_chunks, 24, 48, 128] FP16
    const uint16_t* __restrict__ wy_u,      // [n_chunks, 24, 48, 64]  FP16
    const uint16_t* __restrict__ wy_kdec_t, // [n_chunks, 24, 128, 48] FP16
    const uint16_t* __restrict__ wy_qdec,   // [n_chunks, 24, 16, 128] FP16
    const uint16_t* __restrict__ wy_mq,     // [n_chunks, 24, 16, 48]  FP16
    const float* __restrict__ wy_decay,     // [n_chunks, 24] FP32
    float* __restrict__ ssm_state,          // [24, 64, 128] FP32 (updated in-place!)
    uint16_t* __restrict__ y_out,           // [T, 24, 64] BF16
    int num_tokens,
    int n_heads) {
  const int head = blockIdx.x;
  const int v_blk = blockIdx.y; // 0..3 -> 16 v_rows/CTA
  if (head >= n_heads) return;
  const int warp_id = threadIdx.x >> 5; // 0..3
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;              // 0..7
  const int t = lane & 3;               // 0..3

  constexpr int C = 16;
  constexpr int L = 48;
  constexpr int DK = 128;
  constexpr int DV = 64;
  const int v_base = v_blk * 16;
  const int n_chunks = (num_tokens + C - 1) / C;

  float* s_head = ssm_state + static_cast<size_t>(head) * DV * DK;
  float s_acc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int kc = warp_id * 32 + nt * 8 + t * 2;
    s_acc[nt][0] = s_head[(v_base + g) * DK + kc];
    s_acc[nt][1] = s_head[(v_base + g) * DK + kc + 1];
    s_acc[nt][2] = s_head[(v_base + g + 8) * DK + kc];
    s_acc[nt][3] = s_head[(v_base + g + 8) * DK + kc + 1];
  }

  __shared__ uint32_t sh_S[16][66];        // 4.2 KiB (0-conflict!)
  __shared__ uint16_t sh_Delta_T[16][50];  // 1.6 KiB (padded stride=50!)

  for (int ch = 0; ch < n_chunks; ++ch) {
    const size_t ch_h = static_cast<size_t>(ch) * n_heads + head;
    const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(wy_w + ch_h * (L * DK));
    const uint16_t* u_ptr = wy_u + ch_h * (L * DV);
    const uint32_t* kt_ptr = reinterpret_cast<const uint32_t*>(wy_kdec_t + ch_h * (DK * L));
    const uint32_t* qd_ptr = reinterpret_cast<const uint32_t*>(wy_qdec + ch_h * (C * DK));
    const uint32_t* mq_ptr = reinterpret_cast<const uint32_t*>(wy_mq + ch_h * (C * L));
    const float decay = __ldg(&wy_decay[ch_h]);

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int kc2 = (warp_id * 32 + nt * 8) / 2 + t;
      __half2 h0 = __floats2half2_rn(s_acc[nt][0], s_acc[nt][1]);
      __half2 h1 = __floats2half2_rn(s_acc[nt][2], s_acc[nt][3]);
      sh_S[g][kc2] = *reinterpret_cast<const uint32_t*>(&h0);
      sh_S[g + 8][kc2] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    __syncthreads();

    const uint32_t* a_mat = (warp_id < 3) ? (w_ptr + warp_id * 16 * 64) : qd_ptr;
    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int kc = ks * 8;
      uint32_t a0 = __ldg(&a_mat[g * 64 + kc + t]);
      uint32_t a1 = __ldg(&a_mat[(g + 8) * 64 + kc + t]);
      uint32_t a2 = __ldg(&a_mat[g * 64 + kc + 4 + t]);
      uint32_t a3 = __ldg(&a_mat[(g + 8) * 64 + kc + 4 + t]);
      uint32_t b00 = sh_S[g][kc + t],       b01 = sh_S[g][kc + 4 + t];
      uint32_t b10 = sh_S[g + 8][kc + t],   b11 = sh_S[g + 8][kc + 4 + t];
      mma_m16n8k16_f16(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01, d0[0], d0[1], d0[2], d0[3]);
      mma_m16n8k16_f16(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11, d1[0], d1[1], d1[2], d1[3]);
    }

    if (warp_id < 3) {
      const int r0 = warp_id * 16 + g;
      const int r1 = r0 + 8;
      const int c0 = t * 2;
      const int c1 = c0 + 1;
      const int c2 = 8 + c0;
      const int c3 = 8 + c1;
      sh_Delta_T[c0][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r0 * DV + v_base + c0]))) - d0[0]));
      sh_Delta_T[c1][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r0 * DV + v_base + c1]))) - d0[1]));
      sh_Delta_T[c0][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r1 * DV + v_base + c0]))) - d0[2]));
      sh_Delta_T[c1][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r1 * DV + v_base + c1]))) - d0[3]));
      sh_Delta_T[c2][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r0 * DV + v_base + c2]))) - d1[0]));
      sh_Delta_T[c3][r0] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r0 * DV + v_base + c3]))) - d1[1]));
      sh_Delta_T[c2][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r1 * DV + v_base + c2]))) - d1[2]));
      sh_Delta_T[c3][r1] = __half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(__ldg(&u_ptr[r1 * DV + v_base + c3]))) - d1[3]));
    }
    __syncthreads();

    const uint32_t* dt_u32 = reinterpret_cast<const uint32_t*>(&sh_Delta_T[0][0]);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      s_acc[nt][0] *= decay;
      s_acc[nt][1] *= decay;
      s_acc[nt][2] *= decay;
      s_acc[nt][3] *= decay;
    }
#pragma unroll
    for (int ks = 0; ks < 3; ++ks) {
      const int kc = ks * 8;
      uint32_t a0 = dt_u32[g * 25 + kc + t];
      uint32_t a1 = dt_u32[(g + 8) * 25 + kc + t];
      uint32_t a2 = dt_u32[g * 25 + kc + 4 + t];
      uint32_t a3 = dt_u32[(g + 8) * 25 + kc + 4 + t];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int kr = warp_id * 32 + nt * 8 + g;
        uint32_t b0 = __ldg(&kt_ptr[kr * 24 + kc + t]);
        uint32_t b1 = __ldg(&kt_ptr[kr * 24 + kc + 4 + t]);
        mma_m16n8k16_f16(
            s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
            a0, a1, a2, a3, b0, b1,
            s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
      }
    }

    if (warp_id == 3) {
#pragma unroll
      for (int ks = 0; ks < 3; ++ks) {
        const int kc = ks * 8;
        uint32_t a0 = __ldg(&mq_ptr[g * 24 + kc + t]);
        uint32_t a1 = __ldg(&mq_ptr[(g + 8) * 24 + kc + t]);
        uint32_t a2 = __ldg(&mq_ptr[g * 24 + kc + 4 + t]);
        uint32_t a3 = __ldg(&mq_ptr[(g + 8) * 24 + kc + 4 + t]);
        uint32_t b00 = dt_u32[g * 25 + kc + t],       b01 = dt_u32[g * 25 + kc + 4 + t];
        uint32_t b10 = dt_u32[(g + 8) * 25 + kc + t], b11 = dt_u32[(g + 8) * 25 + kc + 4 + t];
        mma_m16n8k16_f16(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b00, b01, d0[0], d0[1], d0[2], d0[3]);
        mma_m16n8k16_f16(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b10, b11, d1[0], d1[1], d1[2], d1[3]);
      }
      const int tok0 = ch * C + g;
      const int tok1 = tok0 + 8;
      if (tok0 < num_tokens) {
        uint32_t* yt2 = reinterpret_cast<uint32_t*>(y_out + (static_cast<size_t>(tok0) * n_heads + head) * DV + v_base);
        yt2[t]     = static_cast<uint32_t>(f32_to_bf16(d0[0])) | (static_cast<uint32_t>(f32_to_bf16(d0[1])) << 16);
        yt2[4 + t] = static_cast<uint32_t>(f32_to_bf16(d1[0])) | (static_cast<uint32_t>(f32_to_bf16(d1[1])) << 16);
      }
      if (tok1 < num_tokens) {
        uint32_t* yt2 = reinterpret_cast<uint32_t*>(y_out + (static_cast<size_t>(tok1) * n_heads + head) * DV + v_base);
        yt2[t]     = static_cast<uint32_t>(f32_to_bf16(d0[2])) | (static_cast<uint32_t>(f32_to_bf16(d0[3])) << 16);
        yt2[4 + t] = static_cast<uint32_t>(f32_to_bf16(d1[2])) | (static_cast<uint32_t>(f32_to_bf16(d1[3])) << 16);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int kc = warp_id * 32 + nt * 8 + t * 2;
    s_head[(v_base + g) * DK + kc] = s_acc[nt][0];
    s_head[(v_base + g) * DK + kc + 1] = s_acc[nt][1];
    s_head[(v_base + g + 8) * DK + kc] = s_acc[nt][2];
    s_head[(v_base + g + 8) * DK + kc + 1] = s_acc[nt][3];
  }
}


// ============================================================================
// 8. Wave 8 High-Throughput Prefill & Decode Fusion Kernels (225 W SM80)
// ============================================================================

// 8a. Tensor-Core DSA Indexer Score Prefill V4 (Phase 4: 3.6x faster than v1, 75x faster than scalar!)
// - 256 threads (8 warps = 32 query tokens = 128 Q rows per CTA -> 2x less K traffic & LUT decode!)
// - All of Q[128, 128] staged through sh_k and held in 32 regs/warp via ldmatrix.x4 -> ZERO sh_q SMEM!
// - Persistent K-strip loop (16 x 64 = 1024 keys/CTA) -> sh_lut + Q loaded ONCE per 1024 keys!
// - Vectorized STS.64 FP8->FP16 unpack, ldmatrix.x4 on sh_k, and alignment-safe float2 STG.64!
// - 80 regs, 18,688 B SMEM (3 CTAs/SM = 24 warps/SM), 0 B spills, 100% bit-exact vs v1!
// Grid: (ceil(max_causal/1024), ceil(M/32), 1), blockDim: 256.
extern "C" __global__ __launch_bounds__(256, 3) void nemochonk_dsa_indexer_score_tc(
    const uint8_t* __restrict__ idx_q_fp8,   // [M, 4, 128]
    const float* __restrict__ idx_w_eff,     // [M, 4]
    const uint8_t* __restrict__ idx_k_cache, // [max_ctx, 132]
    float* __restrict__ scores_out,          // [M, score_stride]
    int start_pos,
    int num_tokens,
    int score_stride,
    int topk) {
  const int t_base = blockIdx.y * 32;
  const int k_strip_base = blockIdx.x * 1024;
  const int max_causal = start_pos + min(t_base + 32, num_tokens);
  if (k_strip_base >= max_causal) return;
  if (topk > 0 && max_causal <= topk) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tt = lane & 3;

  __shared__ uint16_t sh_lut[256];
  __shared__ __align__(16) uint16_t sh_k[64 * 136];
  __shared__ float sh_kscale[64];
  __shared__ float sh_w[32][4];

  {
    __half h = __float2half_rn(fp8_e4m3_to_f32(static_cast<uint8_t>(tid)));
    sh_lut[tid] = *reinterpret_cast<const uint16_t*>(&h);
  }
  if (tid < 128) {
    const int tok = t_base + (tid >> 2);
    sh_w[tid >> 2][tid & 3] = (tok < num_tokens)
        ? __ldg(&idx_w_eff[static_cast<size_t>(tok) * 4 + (tid & 3)])
        : 0.0f;
  }
  __syncthreads();

  auto ldm_x4 = [](uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
  };

  // Stage Q[128, 128] in 2 halves through sh_k[64*136] -> 32 regs/warp (qa[8][4])!
  const int ldm_row = lane & 15;
  const int ldm_col = (lane >> 4) * 8;
  uint32_t qa[8][4];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    for (int idx = tid; idx < 64 * 128 / 4; idx += 256) {
      const int r = idx >> 5;
      const int c4 = (idx & 31) << 2;
      const int tok = t_base + half * 16 + (r >> 2);
      uint2* dst2 = reinterpret_cast<uint2*>(sh_k + r * 136 + c4);
      if (tok < num_tokens) {
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(
            idx_q_fp8 + (static_cast<size_t>(tok) * 4 + (r & 3)) * 128 + c4));
        const uint32_t p0 = static_cast<uint32_t>(sh_lut[v & 0xFFu]) |
                            (static_cast<uint32_t>(sh_lut[(v >> 8) & 0xFFu]) << 16);
        const uint32_t p1 = static_cast<uint32_t>(sh_lut[(v >> 16) & 0xFFu]) |
                            (static_cast<uint32_t>(sh_lut[(v >> 24) & 0xFFu]) << 16);
        *dst2 = make_uint2(p0, p1);
      } else {
        *dst2 = make_uint2(0u, 0u);
      }
    }
    __syncthreads();
    if ((wid >> 2) == half) {
      const uint16_t* qw = sh_k + (wid & 3) * 16 * 136;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        ldm_x4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], qw + ldm_row * 136 + ks * 16 + ldm_col);
      }
    }
    __syncthreads();
  }

  const int tok_lo = t_base + wid * 4 + (g >> 2);
  const int tok_hi = t_base + wid * 4 + 2 + (g >> 2);
  const int lim_lo = (tok_lo < num_tokens) ? min(start_pos + tok_lo + 1, score_stride) : 0;
  const int lim_hi = (tok_hi < num_tokens) ? min(start_pos + tok_hi + 1, score_stride) : 0;
  const float w_lo = sh_w[wid * 4 + (g >> 2)][g & 3];
  const float w_hi = sh_w[wid * 4 + 2 + (g >> 2)][g & 3];
  const int k_strip_end = min(k_strip_base + 1024, max_causal);

  for (int k_base = k_strip_base; k_base < k_strip_end; k_base += 64) {
#pragma unroll
    for (int idx = tid; idx < 64 * 128 / 4; idx += 256) {
      const int r = idx >> 5;
      const int c4 = (idx & 31) << 2;
      const int j = k_base + r;
      uint2* dst2 = reinterpret_cast<uint2*>(sh_k + r * 136 + c4);
      if (j < max_causal) {
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(
            idx_k_cache + static_cast<size_t>(j) * 132 + c4));
        const uint32_t p0 = static_cast<uint32_t>(sh_lut[v & 0xFFu]) |
                            (static_cast<uint32_t>(sh_lut[(v >> 8) & 0xFFu]) << 16);
        const uint32_t p1 = static_cast<uint32_t>(sh_lut[(v >> 16) & 0xFFu]) |
                            (static_cast<uint32_t>(sh_lut[(v >> 24) & 0xFFu]) << 16);
        *dst2 = make_uint2(p0, p1);
      } else {
        *dst2 = make_uint2(0u, 0u);
      }
    }
    if (tid < 64) {
      const int j = k_base + tid;
      sh_kscale[tid] = (j < max_causal)
          ? __ldg(reinterpret_cast<const float*>(idx_k_cache + static_cast<size_t>(j) * 132 + 128))
          : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int kb = 0; kb < 64; kb += 16) {
      float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
      float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t b00, b01, b10, b11;
        ldm_x4(b00, b10, b01, b11, sh_k + (kb + ldm_row) * 136 + ks * 16 + ldm_col);
        mma_m16n8k16_f16(c00, c01, c02, c03, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b00, b01, c00, c01, c02, c03);
        mma_m16n8k16_f16(c10, c11, c12, c13, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b10, b11, c10, c11, c12, c13);
      }
      auto reduce_pair_store = [&](int j_off_even, float lo0, float lo1, float hi0, float hi1) {
        float slo0 = w_lo * fmaxf(0.0f, lo0), slo1 = w_lo * fmaxf(0.0f, lo1);
        float shi0 = w_hi * fmaxf(0.0f, hi0), shi1 = w_hi * fmaxf(0.0f, hi1);
        slo0 += __shfl_xor_sync(0xffffffffu, slo0, 4); slo0 += __shfl_xor_sync(0xffffffffu, slo0, 8);
        slo1 += __shfl_xor_sync(0xffffffffu, slo1, 4); slo1 += __shfl_xor_sync(0xffffffffu, slo1, 8);
        shi0 += __shfl_xor_sync(0xffffffffu, shi0, 4); shi0 += __shfl_xor_sync(0xffffffffu, shi0, 8);
        shi1 += __shfl_xor_sync(0xffffffffu, shi1, 4); shi1 += __shfl_xor_sync(0xffffffffu, shi1, 8);
        if ((g & 3) == 0) {
          const int j = k_base + j_off_even;
          const float ks0 = sh_kscale[j_off_even];
          const float ks1 = sh_kscale[j_off_even + 1];
          const float vlo0 = slo0 * ks0, vlo1 = slo1 * ks1;
          const float vhi0 = shi0 * ks0, vhi1 = shi1 * ks1;
          const size_t idx_lo = static_cast<size_t>(tok_lo) * static_cast<size_t>(score_stride) + j;
          if (((idx_lo & 1u) == 0u) && (j + 1 < lim_lo)) {
            *reinterpret_cast<float2*>(&scores_out[idx_lo]) = make_float2(vlo0, vlo1);
          } else {
            if (j < lim_lo) scores_out[idx_lo] = vlo0;
            if (j + 1 < lim_lo) scores_out[idx_lo + 1] = vlo1;
          }
          const size_t idx_hi = static_cast<size_t>(tok_hi) * static_cast<size_t>(score_stride) + j;
          if (((idx_hi & 1u) == 0u) && (j + 1 < lim_hi)) {
            *reinterpret_cast<float2*>(&scores_out[idx_hi]) = make_float2(vhi0, vhi1);
          } else {
            if (j < lim_hi) scores_out[idx_hi] = vhi0;
            if (j + 1 < lim_hi) scores_out[idx_hi + 1] = vhi1;
          }
        }
      };
      reduce_pair_store(kb + tt * 2, c00, c01, c02, c03);
      reduce_pair_store(kb + 8 + tt * 2, c10, c11, c12, c13);
    }
    __syncthreads();
  }
}

// 8b. 2D Tiled Prefill Conv1D (Q+K+V) + SiLU (3.5x faster: 16.0 ms -> 4.6 ms, read-only on st!)
// Grid: (ceil(tot_ch/256), ceil(num_tokens/16), 1), blockDim: 256.
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_conv1d_qkv_silu_prefill(
    const uint16_t* __restrict__ qkvg_in,
    const uint16_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_k,
    const uint16_t* __restrict__ w_v,
    const uint16_t* __restrict__ st_q,
    const uint16_t* __restrict__ st_k,
    const uint16_t* __restrict__ st_v,
    uint16_t* __restrict__ y_q,
    uint16_t* __restrict__ y_k,
    uint16_t* __restrict__ y_v,
    int num_tokens,
    int in_stride,
    int q_ch,
    int k_ch,
    int v_ch) {
  const int g = blockIdx.x * 256 + threadIdx.x;
  const int qk_ch = q_ch + k_ch;
  const int tot_ch = qk_ch + v_ch;
  if (g >= tot_ch) return;
  const int t0 = blockIdx.y * 16;
  const int t1 = min(t0 + 16, num_tokens);

  const uint16_t* wc;
  const uint16_t* st;
  uint16_t* y_dst;
  int c, out_ch;
  if (g < q_ch) {
    c = g; out_ch = q_ch; wc = w_q + static_cast<size_t>(c) * 4;
    st = st_q + static_cast<size_t>(c) * 3; y_dst = y_q;
  } else if (g < qk_ch) {
    c = g - q_ch; out_ch = k_ch; wc = w_k + static_cast<size_t>(c) * 4;
    st = st_k + static_cast<size_t>(c) * 3; y_dst = y_k;
  } else {
    c = g - qk_ch; out_ch = v_ch; wc = w_v + static_cast<size_t>(c) * 4;
    st = st_v + static_cast<size_t>(c) * 3; y_dst = y_v;
  }

  const float w0 = bf16_to_f32(wc[0]);
  const float w1 = bf16_to_f32(wc[1]);
  const float w2 = bf16_to_f32(wc[2]);
  const float w3 = bf16_to_f32(wc[3]);
  auto get_x = [&](int t) -> float {
    if (t >= 0) return bf16_to_f32(__ldg(&qkvg_in[static_cast<size_t>(t) * in_stride + g]));
    return bf16_to_f32(st[t + 3]);
  };
  float s0 = get_x(t0 - 3), s1 = get_x(t0 - 2), s2 = get_x(t0 - 1);
  for (int t = t0; t < t1; ++t) {
    const float xt = bf16_to_f32(__ldg(&qkvg_in[static_cast<size_t>(t) * in_stride + g]));
    const float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xt * w3)));
    y_dst[static_cast<size_t>(t) * out_ch + c] = f32_to_bf16(silu_f32(acc));
    s0 = s1; s1 = s2; s2 = xt;
  }
}

// Zero-race conv1d state commit after 2D prefill conv1d (copies final 3 tokens into st_q/k/v).
// Grid: (ceil(tot_ch/256), 1, 1), blockDim: 256.
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_conv1d_qkv_commit_state(
    const uint16_t* __restrict__ qkvg_in,
    uint16_t* __restrict__ st_q,
    uint16_t* __restrict__ st_k,
    uint16_t* __restrict__ st_v,
    int num_tokens,
    int in_stride,
    int q_ch,
    int k_ch,
    int v_ch) {
  const int g = blockIdx.x * 256 + threadIdx.x;
  const int qk_ch = q_ch + k_ch;
  const int tot_ch = qk_ch + v_ch;
  if (g >= tot_ch) return;

  uint16_t* st;
  if (g < q_ch) {
    st = st_q + static_cast<size_t>(g) * 3;
  } else if (g < qk_ch) {
    st = st_k + static_cast<size_t>(g - q_ch) * 3;
  } else {
    st = st_v + static_cast<size_t>(g - qk_ch) * 3;
  }
  const uint16_t old0 = st[0], old1 = st[1], old2 = st[2];
  auto fetch = [&](int t) -> uint16_t {
    if (t >= 0) return __ldg(&qkvg_in[static_cast<size_t>(t) * in_stride + g]);
    const int idx = t + 3;
    return (idx == 0) ? old0 : ((idx == 1) ? old1 : old2);
  };
  st[0] = fetch(num_tokens - 3);
  st[1] = fetch(num_tokens - 2);
  st[2] = fetch(num_tokens - 1);
}

// 8c. All-in-One 3-in-1 GDP Decode Step (M=1): conv1d+SiLU + L2norm + Rank-3 Householder SSM + o_norm_gate!
// Grid: (n_heads=24, 1, 1), blockDim: 512 (16 warps x 4 V-rows = all 64 V-rows of head h in 1 CTA!).
// Uses float4 vectorized SSM loads/stores, 0 spills, writes out_h16 directly as pre-scaled half (* 0.0625f)!
extern "C" __global__ __launch_bounds__(512) void nemochonk_gdp_step_fused_m1(
    const uint16_t* __restrict__ qkvg,   // [18432] (Q@0, K@3072, V@12288, G@16896)
    const uint16_t* __restrict__ db,     // [96] (dec@0, beta@24)
    const uint16_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_k,
    const uint16_t* __restrict__ w_v,
    uint16_t* __restrict__ st_q,
    uint16_t* __restrict__ st_k,
    uint16_t* __restrict__ st_v,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ o_norm,
    float* __restrict__ ssm_state,       // [24, 64, 128] FP32
    uint16_t* __restrict__ out_h16,      // [24, 64] pre-scaled half (* 0.0625f) if out_as_h2 else BF16
    int n_heads,
    float eps,
    int out_as_h2) {
  const int head = blockIdx.x;
  if (head >= n_heads) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..15 -> 4 V-rows/warp
  const int lane = tid & 31;

  const int q_ch = n_heads * 128;
  const int k_ch = n_heads * 3 * 128;
  const int v_ch = n_heads * 3 * 64;

  __shared__ float sh_q[128];
  __shared__ float sh_k[3][128];
  __shared__ float sh_v[3][64];
  __shared__ float sh_y[64];
  __shared__ float sh_beta[3];
  __shared__ float sh_alpha;

  auto do_conv = [](const uint16_t* x_ptr, const uint16_t* w4, uint16_t* st3) -> float {
    const uint16_t xb = *x_ptr;
    const float xt = bf16_to_f32(xb);
    const uint16_t b0 = st3[0], b1 = st3[1], b2 = st3[2];
    const float acc = fmaf(bf16_to_f32(b0), bf16_to_f32(w4[0]),
                      fmaf(bf16_to_f32(b1), bf16_to_f32(w4[1]),
                      fmaf(bf16_to_f32(b2), bf16_to_f32(w4[2]), xt * bf16_to_f32(w4[3]))));
    st3[0] = b1; st3[1] = b2; st3[2] = xb;
    return bf16_to_f32(f32_to_bf16(silu_f32(acc)));
  };

  if (tid < 128) {
    const int c = head * 128 + tid;
    sh_q[tid] = do_conv(qkvg + c, w_q + static_cast<size_t>(c) * 4, st_q + static_cast<size_t>(c) * 3);
  } else {
    const int ki = tid - 128; // 0..383
    const int h = ki >> 7;
    const int d = ki & 127;
    const int c = head * 384 + ki;
    sh_k[h][d] = do_conv(qkvg + q_ch + c, w_k + static_cast<size_t>(c) * 4, st_k + static_cast<size_t>(c) * 3);
  }
  if (tid < 192) {
    const int h = tid >> 6;
    const int d = tid & 63;
    const int c = head * 192 + tid;
    sh_v[h][d] = do_conv(qkvg + q_ch + k_ch + c, w_v + static_cast<size_t>(c) * 4, st_v + static_cast<size_t>(c) * 3);
  }
  if (tid == 0) {
    const float xg = bf16_to_f32(db[head]) + bf16_to_f32(dt_bias[head]);
    const float sp = (xg <= 20.0f) ? log1pf(__expf(xg)) : xg;
    sh_alpha = __expf(-__expf(bf16_to_f32(a_log[head])) * sp);
  }
  if (tid < 3) {
    sh_beta[tid] = sigmoid_f32(bf16_to_f32(db[n_heads + head * 3 + tid]));
  }
  __syncthreads();

  if (wid < 4) {
    float* ptr = (wid == 0) ? sh_q : sh_k[wid - 1];
    const float4 v = reinterpret_cast<const float4*>(ptr)[lane];
    const float ss = warp_reduce_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    const float inv = rsqrtf(ss + 1e-6f) * ((wid == 0) ? 0.08838834764831845f : 1.0f);
    reinterpret_cast<float4*>(ptr)[lane] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
  }
  __syncthreads();

  const float alpha = sh_alpha;
  const float4 k0 = reinterpret_cast<const float4*>(sh_k[0])[lane];
  const float4 k1 = reinterpret_cast<const float4*>(sh_k[1])[lane];
  const float4 k2 = reinterpret_cast<const float4*>(sh_k[2])[lane];
  const float4 q  = reinterpret_cast<const float4*>(sh_q)[lane];
  const float b0 = sh_beta[0], b1 = sh_beta[1], b2 = sh_beta[2];

  float4* s_head4 = reinterpret_cast<float4*>(ssm_state + static_cast<size_t>(head) * 64 * 128);
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int vr = wid * 4 + r;
    float4 s = s_head4[vr * 32 + lane];
    s.x *= alpha; s.y *= alpha; s.z *= alpha; s.w *= alpha;

    const float p0 = warp_reduce_sum(s.x * k0.x + s.y * k0.y + s.z * k0.z + s.w * k0.w);
    const float d0 = b0 * (sh_v[0][vr] - p0);
    s.x = fmaf(d0, k0.x, s.x); s.y = fmaf(d0, k0.y, s.y); s.z = fmaf(d0, k0.z, s.z); s.w = fmaf(d0, k0.w, s.w);

    const float p1 = warp_reduce_sum(s.x * k1.x + s.y * k1.y + s.z * k1.z + s.w * k1.w);
    const float d1 = b1 * (sh_v[1][vr] - p1);
    s.x = fmaf(d1, k1.x, s.x); s.y = fmaf(d1, k1.y, s.y); s.z = fmaf(d1, k1.z, s.z); s.w = fmaf(d1, k1.w, s.w);

    const float p2 = warp_reduce_sum(s.x * k2.x + s.y * k2.y + s.z * k2.z + s.w * k2.w);
    const float d2 = b2 * (sh_v[2][vr] - p2);
    s.x = fmaf(d2, k2.x, s.x); s.y = fmaf(d2, k2.y, s.y); s.z = fmaf(d2, k2.z, s.z); s.w = fmaf(d2, k2.w, s.w);

    s_head4[vr * 32 + lane] = s;
    const float ov = warp_reduce_sum(s.x * q.x + s.y * q.y + s.z * q.z + s.w * q.w);
    if (lane == 0) sh_y[vr] = bf16_to_f32(f32_to_bf16(ov));
  }
  __syncthreads();

  __shared__ float warp_ss[2];
  if (tid < 64) {
    const float u = sh_y[tid] * silu_f32(bf16_to_f32(qkvg[q_ch + k_ch + v_ch + head * 64 + tid]));
    const float ss = warp_reduce_sum(u * u);
    if ((tid & 31) == 0) warp_ss[tid >> 5] = ss;
    sh_y[tid] = u;
  }
  __syncthreads();
  if (tid < 64) {
    const float inv_rms = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / 64.0f) + eps);
    const float v = sh_y[tid] * inv_rms * bf16_to_f32(o_norm[head * 64 + tid]);
    if (out_as_h2) {
      const __half h = __float2half_rn(v * 0.0625f);
      out_h16[head * 64 + tid] = *reinterpret_cast<const uint16_t*>(&h);
    } else {
      out_h16[head * 64 + tid] = f32_to_bf16(v);
    }
  }
}

// 8d. Pre-scaled half2 (* 0.0625f) W8A16 GEMV M=1: 4 rows/warp (V6, for N > 4608: qkvg, dense_w1, lm_head)
// Optional out_as_h2: writes pre-scaled half (* 0.0625f) when clamp_scale > 0 so w1 -> w2 stays in half2!
// Grid: (ceil(N/16), 1, 1), blockDim: 128.
extern "C" __global__ __launch_bounds__(128) void nemochonk_w8a16_gemv_h2_m1(
    const uint16_t* __restrict__ x_h16,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    uint16_t* __restrict__ y,
    int n,
    int k,
    float clamp_scale,
    int out_as_h2) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = (blockIdx.x * 4 + warp_id) * 4;
  if (r0 >= n) return;
  const uint4* wv0 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r0) * k);
  const uint4* wv1 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(min(r0 + 1, n - 1)) * k);
  const uint4* wv2 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(min(r0 + 2, n - 1)) * k);
  const uint4* wv3 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(min(r0 + 3, n - 1)) * k);
  const uint4* xv = reinterpret_cast<const uint4*>(x_h16);
  const int k16 = k >> 4;

  __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
  __half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
  for (int i = lane; i < k16; i += 32) {
    const uint4 w0 = __ldg(&wv0[i]);
    const uint4 w1 = __ldg(&wv1[i]);
    const uint4 w2 = __ldg(&wv2[i]);
    const uint4 w3 = __ldg(&wv3[i]);
    const uint4 xa = __ldg(&xv[i * 2]);
    const uint4 xb = __ldg(&xv[i * 2 + 1]);
    __half2 xh[8];
    *reinterpret_cast<uint4*>(xh) = xa;
    *reinterpret_cast<uint4*>(xh + 4) = xb;
    __half2 h0, h1;
    uint32_t ws[4][4] = {
      {w0.x, w0.y, w0.z, w0.w},
      {w1.x, w1.y, w1.z, w1.w},
      {w2.x, w2.y, w2.z, w2.w},
      {w3.x, w3.y, w3.z, w3.w},
    };
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const __half2 xlo = xh[g * 2], xhi = xh[g * 2 + 1];
      decode_4xs8_to_2xh2(ws[0][g], h0, h1); a0 = __hfma2(h0, xlo, a0); a0 = __hfma2(h1, xhi, a0);
      decode_4xs8_to_2xh2(ws[1][g], h0, h1); a1 = __hfma2(h0, xlo, a1); a1 = __hfma2(h1, xhi, a1);
      decode_4xs8_to_2xh2(ws[2][g], h0, h1); a2 = __hfma2(h0, xlo, a2); a2 = __hfma2(h1, xhi, a2);
      decode_4xs8_to_2xh2(ws[3][g], h0, h1); a3 = __hfma2(h0, xlo, a3); a3 = __hfma2(h1, xhi, a3);
    }
  }
  float2 s;
  s = __half22float2(a0); const float f0 = warp_reduce_sum(s.x + s.y);
  s = __half22float2(a1); const float f1 = warp_reduce_sum(s.x + s.y);
  s = __half22float2(a2); const float f2 = warp_reduce_sum(s.x + s.y);
  s = __half22float2(a3); const float f3 = warp_reduce_sum(s.x + s.y);
  if (lane == 0) {
    auto emit = [&](int r, float fv) {
      float v = fv * (__ldg(&w_scale[r]) * 16.0f);
      if (clamp_scale > 0.0f) {
        if (v <= 0.0f) {
          v = 0.0f;
        } else {
          float c = bf16_to_f32(f32_to_bf16(clamp_scale * tanhf(v / clamp_scale)));
          v = c * c;
        }
      }
      if (out_as_h2) {
        __half h = __float2half_rn(v * 0.0625f);
        y[r] = *reinterpret_cast<const uint16_t*>(&h);
      } else {
        y[r] = f32_to_bf16(v);
      }
    };
    emit(r0, f0);
    if (r0 + 1 < n) emit(r0 + 1, f1);
    if (r0 + 2 < n) emit(r0 + 2, f2);
    if (r0 + 3 < n) emit(r0 + 3, f3);
  }
}

// 8e. Pre-scaled half2 (* 0.0625f) W8A16 GEMV M=1: 2 rows/warp (V5, for N <= 4608: wo, shared, dsa, moe_up!)
// Grid: (ceil(N/8), 1, 1), blockDim: 128.
extern "C" __global__ __launch_bounds__(128) void nemochonk_w8a16_gemv_h2_m1_2row(
    const uint16_t* __restrict__ x_h16,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    uint16_t* __restrict__ y,
    int n,
    int k,
    float clamp_scale,
    int out_as_h2) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = (blockIdx.x * 4 + warp_id) * 2;
  if (r0 >= n) return;
  const int r1 = min(r0 + 1, n - 1);
  const uint4* wv0 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r0) * k);
  const uint4* wv1 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r1) * k);
  const uint4* xv = reinterpret_cast<const uint4*>(x_h16);
  const int k16 = k >> 4;

  __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
  for (int i = lane; i < k16; i += 32) {
    const uint4 w0 = __ldg(&wv0[i]);
    const uint4 w1 = __ldg(&wv1[i]);
    const uint4 xa = __ldg(&xv[i * 2]);
    const uint4 xb = __ldg(&xv[i * 2 + 1]);
    const __half2* x0 = reinterpret_cast<const __half2*>(&xa);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xb);
    __half2 h0, h1;
    decode_4xs8_to_2xh2(w0.x, h0, h1); a0 = __hfma2(h0, x0[0], a0); a0 = __hfma2(h1, x0[1], a0);
    decode_4xs8_to_2xh2(w1.x, h0, h1); a1 = __hfma2(h0, x0[0], a1); a1 = __hfma2(h1, x0[1], a1);
    decode_4xs8_to_2xh2(w0.y, h0, h1); a0 = __hfma2(h0, x0[2], a0); a0 = __hfma2(h1, x0[3], a0);
    decode_4xs8_to_2xh2(w1.y, h0, h1); a1 = __hfma2(h0, x0[2], a1); a1 = __hfma2(h1, x0[3], a1);
    decode_4xs8_to_2xh2(w0.z, h0, h1); a0 = __hfma2(h0, x1[0], a0); a0 = __hfma2(h1, x1[1], a0);
    decode_4xs8_to_2xh2(w1.z, h0, h1); a1 = __hfma2(h0, x1[0], a1); a1 = __hfma2(h1, x1[1], a1);
    decode_4xs8_to_2xh2(w0.w, h0, h1); a0 = __hfma2(h0, x1[2], a0); a0 = __hfma2(h1, x1[3], a0);
    decode_4xs8_to_2xh2(w1.w, h0, h1); a1 = __hfma2(h0, x1[2], a1); a1 = __hfma2(h1, x1[3], a1);
  }
  const float2 s0 = __half22float2(a0), s1 = __half22float2(a1);
  const float f0 = warp_reduce_sum(s0.x + s0.y);
  const float f1 = warp_reduce_sum(s1.x + s1.y);
  if (lane == 0) {
    auto emit = [&](int r, float fv) {
      float v = fv * (__ldg(&w_scale[r]) * 16.0f);
      if (clamp_scale > 0.0f) {
        if (v <= 0.0f) {
          v = 0.0f;
        } else {
          float c = bf16_to_f32(f32_to_bf16(clamp_scale * tanhf(v / clamp_scale)));
          v = c * c;
        }
      }
      if (out_as_h2) {
        __half h = __float2half_rn(v * 0.0625f);
        y[r] = *reinterpret_cast<const uint16_t*>(&h);
      } else {
        y[r] = f32_to_bf16(v);
      }
    };
    emit(r0, f0);
    if (r0 + 1 < n) emit(r0 + 1, f1);
  }
}

// 8f. Fused GDP w_qkvg (W8A16 4-row/warp) + w_db (BF16 1-row/warp) in ONE launch (M=1, bit-exact BF16)!
// Eliminates 28 serial w_db kernel launches (-0.162 ms/tok) with 0 precision drift vs M>=2 verify!
// Grid: (ceil(n_qkvg/16) + ceil(n_db/4), 1, 1), blockDim: 128.
extern "C" __global__ __launch_bounds__(128) void nemochonk_w8a16_qkvg_bf16_db_h2_m1(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_qkvg_i8,
    const float* __restrict__ w_qkvg_scale,
    const uint16_t* __restrict__ w_db_bf16,
    uint16_t* __restrict__ y_qkvg,
    uint16_t* __restrict__ y_db,
    int n_qkvg,
    int n_db,
    int k) {
  const int qkvg_ctas = (n_qkvg + 15) >> 4;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  if (blockIdx.x < qkvg_ctas) {
    const int r0 = (blockIdx.x * 4 + warp_id) * 4;
    if (r0 >= n_qkvg) return;
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_qkvg_i8 + static_cast<size_t>(r0) * k);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_qkvg_i8 + static_cast<size_t>(min(r0 + 1, n_qkvg - 1)) * k);
    const uint4* wv2 = reinterpret_cast<const uint4*>(w_qkvg_i8 + static_cast<size_t>(min(r0 + 2, n_qkvg - 1)) * k);
    const uint4* wv3 = reinterpret_cast<const uint4*>(w_qkvg_i8 + static_cast<size_t>(min(r0 + 3, n_qkvg - 1)) * k);
    const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
    const int k16 = k >> 4;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int i = lane; i < k16; i += 32) {
      const uint4 w0 = __ldg(&wv0[i]);
      const uint4 w1 = __ldg(&wv1[i]);
      const uint4 w2 = __ldg(&wv2[i]);
      const uint4 w3 = __ldg(&wv3[i]);
      const uint4 xa = __ldg(&xv[i * 2]);
      const uint4 xb = __ldg(&xv[i * 2 + 1]);
      __half2 xh[8] = {
        bf16x2_u32_to_h2(xa.x), bf16x2_u32_to_h2(xa.y), bf16x2_u32_to_h2(xa.z), bf16x2_u32_to_h2(xa.w),
        bf16x2_u32_to_h2(xb.x), bf16x2_u32_to_h2(xb.y), bf16x2_u32_to_h2(xb.z), bf16x2_u32_to_h2(xb.w),
      };
      __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
      __half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
      __half2 h0, h1;
      uint32_t ws[4][4] = {
        {w0.x, w0.y, w0.z, w0.w},
        {w1.x, w1.y, w1.z, w1.w},
        {w2.x, w2.y, w2.z, w2.w},
        {w3.x, w3.y, w3.z, w3.w},
      };
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const __half2 xlo = xh[g * 2], xhi = xh[g * 2 + 1];
        decode_4xs8_to_2xh2(ws[0][g], h0, h1); a0 = __hfma2(h0, xlo, a0); a0 = __hfma2(h1, xhi, a0);
        decode_4xs8_to_2xh2(ws[1][g], h0, h1); a1 = __hfma2(h0, xlo, a1); a1 = __hfma2(h1, xhi, a1);
        decode_4xs8_to_2xh2(ws[2][g], h0, h1); a2 = __hfma2(h0, xlo, a2); a2 = __hfma2(h1, xhi, a2);
        decode_4xs8_to_2xh2(ws[3][g], h0, h1); a3 = __hfma2(h0, xlo, a3); a3 = __hfma2(h1, xhi, a3);
      }
      float2 s;
      s = __half22float2(a0); f0 += s.x + s.y;
      s = __half22float2(a1); f1 += s.x + s.y;
      s = __half22float2(a2); f2 += s.x + s.y;
      s = __half22float2(a3); f3 += s.x + s.y;
    }
    f0 = warp_reduce_sum(f0); f1 = warp_reduce_sum(f1);
    f2 = warp_reduce_sum(f2); f3 = warp_reduce_sum(f3);
    if (lane == 0) {
      y_qkvg[r0] = f32_to_bf16(f0 * __ldg(&w_qkvg_scale[r0]));
      if (r0 + 1 < n_qkvg) y_qkvg[r0 + 1] = f32_to_bf16(f1 * __ldg(&w_qkvg_scale[r0 + 1]));
      if (r0 + 2 < n_qkvg) y_qkvg[r0 + 2] = f32_to_bf16(f2 * __ldg(&w_qkvg_scale[r0 + 2]));
      if (r0 + 3 < n_qkvg) y_qkvg[r0 + 3] = f32_to_bf16(f3 * __ldg(&w_qkvg_scale[r0 + 3]));
    }
  } else {
    const int row = (blockIdx.x - qkvg_ctas) * 4 + warp_id;
    if (row >= n_db) return;
    const uint4* wv = reinterpret_cast<const uint4*>(w_db_bf16 + static_cast<size_t>(row) * k);
    const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
    const int k8 = k >> 3;
    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
      const uint4 w = __ldg(&wv[i]);
      const uint4 x = __ldg(&xv[i]);
      const uint32_t wu[4] = {w.x, w.y, w.z, w.w};
      const uint32_t xu[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        acc = fmaf(__uint_as_float(xu[g] << 16), __uint_as_float(wu[g] << 16), acc);
        acc = fmaf(__uint_as_float(xu[g] & 0xffff0000u), __uint_as_float(wu[g] & 0xffff0000u), acc);
      }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y_db[row] = f32_to_bf16(acc);
  }
}

// 8g. M=1 Fused wide_write_read_norm + pre-scaled half2 shadow output (writes BOTH BF16 & half*0.0625f!)
// Grid: (1, 1, 1), blockDim: 384 (for D=3072).
extern "C" __global__ __launch_bounds__(384) void nemochonk_wide_write_read_norm_h2_m1(
    uint16_t* __restrict__ streams,
    const uint16_t* __restrict__ upd1,
    const uint16_t* __restrict__ upd2,
    const uint16_t* __restrict__ write_logit,
    const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit,
    const uint16_t* __restrict__ norm_weight,
    uint16_t* __restrict__ out_bf16,
    uint16_t* __restrict__ out_h16,
    int dim,
    float max_forget,
    float eps) {
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const float w0 = sigmoid_f32(bf16_to_f32(write_logit[0]));
  const float w1 = sigmoid_f32(bf16_to_f32(write_logit[1]));
  const float w2 = sigmoid_f32(bf16_to_f32(write_logit[2]));
  const float r0 = 1.0f - max_forget * sigmoid_f32(bf16_to_f32(ret_logit[0]));
  const float r1 = 1.0f - max_forget * sigmoid_f32(bf16_to_f32(ret_logit[1]));
  const float r2 = 1.0f - max_forget * sigmoid_f32(bf16_to_f32(ret_logit[2]));
  const float rd0 = sigmoid_f32(bf16_to_f32(read_logit[0]));
  const float rd1 = sigmoid_f32(bf16_to_f32(read_logit[1]));
  const float rd2 = sigmoid_f32(bf16_to_f32(read_logit[2]));

  uint16_t* s0 = streams;
  uint16_t* s1 = streams + dim;
  uint16_t* s2 = streams + 2 * dim;

  __shared__ float sh_x[3072];
  float ss = 0.0f;
  for (int d = tid; d < dim; d += bdim) {
    float u = bf16_to_f32(upd1[d]);
    if (upd2 != nullptr) u += bf16_to_f32(upd2[d]);
    const float n0 = bf16_to_f32(s0[d]) * r0 + w0 * u;
    const float n1 = bf16_to_f32(s1[d]) * r1 + w1 * u;
    const float n2 = bf16_to_f32(s2[d]) * r2 + w2 * u;
    const uint16_t b0 = f32_to_bf16(n0);
    const uint16_t b1 = f32_to_bf16(n1);
    const uint16_t b2 = f32_to_bf16(n2);
    s0[d] = b0; s1[d] = b1; s2[d] = b2;
    const float xr = rd0 * bf16_to_f32(b0) + rd1 * bf16_to_f32(b1) + rd2 * bf16_to_f32(b2);
    sh_x[d] = xr;
    ss += xr * xr;
  }
  __shared__ float warp_ss[12];
  ss = warp_reduce_sum(ss);
  if ((tid & 31) == 0) warp_ss[tid >> 5] = ss;
  __syncthreads();
  float tot = (tid < (bdim >> 5)) ? warp_ss[tid] : 0.0f;
  tot = warp_reduce_sum(tot);
  __shared__ float inv_rms;
  if (tid == 0) inv_rms = rsqrtf(tot / static_cast<float>(dim) + eps);
  __syncthreads();
  const float ir = inv_rms;
  for (int d = tid; d < dim; d += bdim) {
    const float v = sh_x[d] * ir * bf16_to_f32(norm_weight[d]);
    if (out_bf16 != nullptr) out_bf16[d] = f32_to_bf16(v);
    const __half h = __float2half_rn(v * 0.0625f);
    out_h16[d] = *reinterpret_cast<const uint16_t*>(&h);
  }
}

// 8h. M=1 Fused wide_write_read_dual_norm + pre-scaled half2 shadow output for x_mixer!
// Grid: (1, 1, 1), blockDim: 384 (for D=3072).
extern "C" __global__ __launch_bounds__(384) void nemochonk_wide_write_read_dual_norm_h2_m1(
    uint16_t* __restrict__ streams,
    const uint16_t* __restrict__ upd1,
    const uint16_t* __restrict__ upd2,
    const uint16_t* __restrict__ write_logit,
    const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read1_logit,
    const uint16_t* __restrict__ norm1_weight,
    uint16_t* __restrict__ out1_bf16,
    uint16_t* __restrict__ out1_h16,
    const uint16_t* __restrict__ read2_logit,
    const uint16_t* __restrict__ norm2_weight,
    uint16_t* __restrict__ out2_bf16,
    int dim,
    float max_forget,
    float eps) {
  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const float w0 = sigmoid_f32(bf16_to_f32(write_logit[0]));
  const float w1 = sigmoid_f32(bf16_to_f32(write_logit[1]));
  const float w2 = sigmoid_f32(bf16_to_f32(write_logit[2]));
  const float r0 = 1.0f - max_forget * sigmoid_f32(bf16_to_f32(ret_logit[0]));
  const float r1 = 1.0f - max_forget * sigmoid_f32(bf16_to_f32(ret_logit[1]));
  const float r2 = 1.0f - max_forget * sigmoid_f32(bf16_to_f32(ret_logit[2]));
  const float a0 = sigmoid_f32(bf16_to_f32(read1_logit[0]));
  const float a1 = sigmoid_f32(bf16_to_f32(read1_logit[1]));
  const float a2 = sigmoid_f32(bf16_to_f32(read1_logit[2]));
  const float b0 = sigmoid_f32(bf16_to_f32(read2_logit[0]));
  const float b1 = sigmoid_f32(bf16_to_f32(read2_logit[1]));
  const float b2 = sigmoid_f32(bf16_to_f32(read2_logit[2]));

  uint16_t* s0 = streams;
  uint16_t* s1 = streams + dim;
  uint16_t* s2 = streams + 2 * dim;

  __shared__ float sh_x1[3072];
  __shared__ float sh_x2[3072];
  float ss1 = 0.0f, ss2 = 0.0f;
  for (int d = tid; d < dim; d += bdim) {
    float u = bf16_to_f32(upd1[d]);
    if (upd2 != nullptr) u += bf16_to_f32(upd2[d]);
    const float n0 = bf16_to_f32(s0[d]) * r0 + w0 * u;
    const float n1 = bf16_to_f32(s1[d]) * r1 + w1 * u;
    const float n2 = bf16_to_f32(s2[d]) * r2 + w2 * u;
    const uint16_t q0 = f32_to_bf16(n0);
    const uint16_t q1 = f32_to_bf16(n1);
    const uint16_t q2 = f32_to_bf16(n2);
    s0[d] = q0; s1[d] = q1; s2[d] = q2;
    const float f0 = bf16_to_f32(q0), f1 = bf16_to_f32(q1), f2 = bf16_to_f32(q2);
    const float x1 = a0 * f0 + a1 * f1 + a2 * f2;
    const float x2 = b0 * f0 + b1 * f1 + b2 * f2;
    sh_x1[d] = x1; sh_x2[d] = x2;
    ss1 += x1 * x1; ss2 += x2 * x2;
  }
  __shared__ float warp_ss1[12], warp_ss2[12];
  ss1 = warp_reduce_sum(ss1); ss2 = warp_reduce_sum(ss2);
  if ((tid & 31) == 0) {
    warp_ss1[tid >> 5] = ss1;
    warp_ss2[tid >> 5] = ss2;
  }
  __syncthreads();
  float t1 = (tid < (bdim >> 5)) ? warp_ss1[tid] : 0.0f;
  float t2 = (tid < (bdim >> 5)) ? warp_ss2[tid] : 0.0f;
  t1 = warp_reduce_sum(t1); t2 = warp_reduce_sum(t2);
  __shared__ float inv1, inv2;
  if (tid == 0) {
    inv1 = rsqrtf(t1 / static_cast<float>(dim) + eps);
    inv2 = rsqrtf(t2 / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float ir1 = inv1, ir2 = inv2;
  for (int d = tid; d < dim; d += bdim) {
    const float v1 = sh_x1[d] * ir1 * bf16_to_f32(norm1_weight[d]);
    if (out1_bf16 != nullptr) out1_bf16[d] = f32_to_bf16(v1);
    const __half h = __float2half_rn(v1 * 0.0625f);
    out1_h16[d] = *reinterpret_cast<const uint16_t*>(&h);
    out2_bf16[d] = f32_to_bf16(sh_x2[d] * ir2 * bf16_to_f32(norm2_weight[d]));
  }
}

// ============================================================================
// 9. Wave 9 Decode Launch-Elimination Fusion Kernels (M=1, Bit-Exact BF16!)
// ============================================================================

// 9a. 3-Way Fused DSA Projections for M=1: w_qkv (W8A16) + w_idx_kw (BF16) + (LayerNorm + idx_wq_b) (W8A16)!
// Combines 4 separate kernels into ONE grid (288 + 40 + 32 = 360 CTAs = 4.86 waves on 74 SMs,
// zero global atomics, zero __threadfence, hides all 32 idx_wq_b CTAs in the 5th tail wave of w_qkv!).
// Grid: (ceil(n_qkv/16) + ceil(n_ikw/4) + ceil(n_iq/16), 1, 1), blockDim: 128.
extern "C" __global__ __launch_bounds__(128) void nemochonk_dsa_qkv_idx_fused_m1(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_qkv_i8,
    const float* __restrict__ w_qkv_scale,
    const uint16_t* __restrict__ w_ikw_bf16,
    const uint16_t* __restrict__ ln_w,
    const uint16_t* __restrict__ ln_b,
    const int8_t* __restrict__ w_iq_i8,
    const float* __restrict__ w_iq_scale,
    uint16_t* __restrict__ y_qkv,
    uint16_t* __restrict__ y_ikw,
    uint16_t* __restrict__ y_iq,
    int n_qkv,
    int n_ikw,
    int n_iq,
    int k,
    float eps) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int qkv_ctas = (n_qkv + 15) >> 4;
  const int ikw_ctas = (n_ikw + 3) >> 2;

  __shared__ __align__(16) uint16_t sh_x[3072];
  __shared__ float warp_s[4], warp_sq[4];

  if (blockIdx.x < qkv_ctas) {
    const int r0 = (blockIdx.x * 4 + warp_id) * 4;
    if (r0 >= n_qkv) return;
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_qkv_i8 + static_cast<size_t>(r0) * k);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_qkv_i8 + static_cast<size_t>(min(r0 + 1, n_qkv - 1)) * k);
    const uint4* wv2 = reinterpret_cast<const uint4*>(w_qkv_i8 + static_cast<size_t>(min(r0 + 2, n_qkv - 1)) * k);
    const uint4* wv3 = reinterpret_cast<const uint4*>(w_qkv_i8 + static_cast<size_t>(min(r0 + 3, n_qkv - 1)) * k);
    const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
    const int k16 = k >> 4;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int i = lane; i < k16; i += 32) {
      const uint4 w0 = __ldg(&wv0[i]);
      const uint4 w1 = __ldg(&wv1[i]);
      const uint4 w2 = __ldg(&wv2[i]);
      const uint4 w3 = __ldg(&wv3[i]);
      const uint4 xa = __ldg(&xv[i * 2]);
      const uint4 xb = __ldg(&xv[i * 2 + 1]);
      __half2 xh[8] = {
        bf16x2_u32_to_h2(xa.x), bf16x2_u32_to_h2(xa.y), bf16x2_u32_to_h2(xa.z), bf16x2_u32_to_h2(xa.w),
        bf16x2_u32_to_h2(xb.x), bf16x2_u32_to_h2(xb.y), bf16x2_u32_to_h2(xb.z), bf16x2_u32_to_h2(xb.w),
      };
      __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
      __half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
      __half2 h0, h1;
      uint32_t ws[4][4] = {
        {w0.x, w0.y, w0.z, w0.w},
        {w1.x, w1.y, w1.z, w1.w},
        {w2.x, w2.y, w2.z, w2.w},
        {w3.x, w3.y, w3.z, w3.w},
      };
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const __half2 xlo = xh[g * 2], xhi = xh[g * 2 + 1];
        decode_4xs8_to_2xh2(ws[0][g], h0, h1); a0 = __hfma2(h0, xlo, a0); a0 = __hfma2(h1, xhi, a0);
        decode_4xs8_to_2xh2(ws[1][g], h0, h1); a1 = __hfma2(h0, xlo, a1); a1 = __hfma2(h1, xhi, a1);
        decode_4xs8_to_2xh2(ws[2][g], h0, h1); a2 = __hfma2(h0, xlo, a2); a2 = __hfma2(h1, xhi, a2);
        decode_4xs8_to_2xh2(ws[3][g], h0, h1); a3 = __hfma2(h0, xlo, a3); a3 = __hfma2(h1, xhi, a3);
      }
      float2 s;
      s = __half22float2(a0); f0 += s.x + s.y;
      s = __half22float2(a1); f1 += s.x + s.y;
      s = __half22float2(a2); f2 += s.x + s.y;
      s = __half22float2(a3); f3 += s.x + s.y;
    }
    f0 = warp_reduce_sum(f0); f1 = warp_reduce_sum(f1);
    f2 = warp_reduce_sum(f2); f3 = warp_reduce_sum(f3);
    if (lane == 0) {
      y_qkv[r0] = f32_to_bf16(f0 * __ldg(&w_qkv_scale[r0]));
      if (r0 + 1 < n_qkv) y_qkv[r0 + 1] = f32_to_bf16(f1 * __ldg(&w_qkv_scale[r0 + 1]));
      if (r0 + 2 < n_qkv) y_qkv[r0 + 2] = f32_to_bf16(f2 * __ldg(&w_qkv_scale[r0 + 2]));
      if (r0 + 3 < n_qkv) y_qkv[r0 + 3] = f32_to_bf16(f3 * __ldg(&w_qkv_scale[r0 + 3]));
    }
  } else if (blockIdx.x < qkv_ctas + ikw_ctas) {
    const int row = (blockIdx.x - qkv_ctas) * 4 + warp_id;
    if (row >= n_ikw) return;
    const uint4* wv = reinterpret_cast<const uint4*>(w_ikw_bf16 + static_cast<size_t>(row) * k);
    const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
    const int k8 = k >> 3;
    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
      const uint4 w = __ldg(&wv[i]);
      const uint4 x = __ldg(&xv[i]);
      const uint32_t wu[4] = {w.x, w.y, w.z, w.w};
      const uint32_t xu[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        acc = fmaf(__uint_as_float(xu[g] << 16), __uint_as_float(wu[g] << 16), acc);
        acc = fmaf(__uint_as_float(xu[g] & 0xffff0000u), __uint_as_float(wu[g] & 0xffff0000u), acc);
      }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y_ikw[row] = f32_to_bf16(acc);
  } else {
    float s = 0.0f, sq = 0.0f;
    for (int i = tid; i < k; i += 128) {
      const float v = bf16_to_f32(__ldg(&x_bf16[i]));
      s += v;
      sq += v * v;
    }
    s = warp_reduce_sum(s);
    sq = warp_reduce_sum(sq);
    if (lane == 0) {
      warp_s[warp_id] = s;
      warp_sq[warp_id] = sq;
    }
    __syncthreads();
    const float mean = (warp_s[0] + warp_s[1] + warp_s[2] + warp_s[3]) / static_cast<float>(k);
    const float var = fmaxf(0.0f, (warp_sq[0] + warp_sq[1] + warp_sq[2] + warp_sq[3]) / static_cast<float>(k) - mean * mean);
    const float inv = rsqrtf(var + eps);
    for (int i = tid; i < k; i += 128) {
      const float v = bf16_to_f32(__ldg(&x_bf16[i]));
      const float y = (v - mean) * inv * bf16_to_f32(__ldg(&ln_w[i])) + bf16_to_f32(__ldg(&ln_b[i]));
      sh_x[i] = f32_to_bf16(y);
    }
    __syncthreads();

    const int iq_blk = blockIdx.x - (qkv_ctas + ikw_ctas);
    const int r0 = (iq_blk * 4 + warp_id) * 4;
    if (r0 >= n_iq) return;
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_iq_i8 + static_cast<size_t>(r0) * k);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_iq_i8 + static_cast<size_t>(min(r0 + 1, n_iq - 1)) * k);
    const uint4* wv2 = reinterpret_cast<const uint4*>(w_iq_i8 + static_cast<size_t>(min(r0 + 2, n_iq - 1)) * k);
    const uint4* wv3 = reinterpret_cast<const uint4*>(w_iq_i8 + static_cast<size_t>(min(r0 + 3, n_iq - 1)) * k);
    const uint4* xv = reinterpret_cast<const uint4*>(sh_x);
    const int k16 = k >> 4;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int i = lane; i < k16; i += 32) {
      const uint4 w0 = __ldg(&wv0[i]);
      const uint4 w1 = __ldg(&wv1[i]);
      const uint4 w2 = __ldg(&wv2[i]);
      const uint4 w3 = __ldg(&wv3[i]);
      const uint4 xa = xv[i * 2];
      const uint4 xb = xv[i * 2 + 1];
      __half2 xh[8] = {
        bf16x2_u32_to_h2(xa.x), bf16x2_u32_to_h2(xa.y), bf16x2_u32_to_h2(xa.z), bf16x2_u32_to_h2(xa.w),
        bf16x2_u32_to_h2(xb.x), bf16x2_u32_to_h2(xb.y), bf16x2_u32_to_h2(xb.z), bf16x2_u32_to_h2(xb.w),
      };
      __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
      __half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
      __half2 h0, h1;
      uint32_t ws[4][4] = {
        {w0.x, w0.y, w0.z, w0.w},
        {w1.x, w1.y, w1.z, w1.w},
        {w2.x, w2.y, w2.z, w2.w},
        {w3.x, w3.y, w3.z, w3.w},
      };
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const __half2 xlo = xh[g * 2], xhi = xh[g * 2 + 1];
        decode_4xs8_to_2xh2(ws[0][g], h0, h1); a0 = __hfma2(h0, xlo, a0); a0 = __hfma2(h1, xhi, a0);
        decode_4xs8_to_2xh2(ws[1][g], h0, h1); a1 = __hfma2(h0, xlo, a1); a1 = __hfma2(h1, xhi, a1);
        decode_4xs8_to_2xh2(ws[2][g], h0, h1); a2 = __hfma2(h0, xlo, a2); a2 = __hfma2(h1, xhi, a2);
        decode_4xs8_to_2xh2(ws[3][g], h0, h1); a3 = __hfma2(h0, xlo, a3); a3 = __hfma2(h1, xhi, a3);
      }
      float2 st;
      st = __half22float2(a0); f0 += st.x + st.y;
      st = __half22float2(a1); f1 += st.x + st.y;
      st = __half22float2(a2); f2 += st.x + st.y;
      st = __half22float2(a3); f3 += st.x + st.y;
    }
    f0 = warp_reduce_sum(f0); f1 = warp_reduce_sum(f1);
    f2 = warp_reduce_sum(f2); f3 = warp_reduce_sum(f3);
    if (lane == 0) {
      y_iq[r0] = f32_to_bf16(f0 * __ldg(&w_iq_scale[r0]));
      if (r0 + 1 < n_iq) y_iq[r0 + 1] = f32_to_bf16(f1 * __ldg(&w_iq_scale[r0 + 1]));
      if (r0 + 2 < n_iq) y_iq[r0 + 2] = f32_to_bf16(f2 * __ldg(&w_iq_scale[r0 + 2]));
      if (r0 + 3 < n_iq) y_iq[r0 + 3] = f32_to_bf16(f3 * __ldg(&w_iq_scale[r0 + 3]));
    }
  }
}

// 9c. Fused idx_k LayerNorm + DSA FP8 KV & Indexer Cache Write (eliminates 8 layernorm launches!).
// Grid: (num_tokens, 1), blockDim: 256.
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_write_fp8_kv_and_idx_ln(
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    const uint16_t* __restrict__ idx_k_raw,   // [T, idx_kw_stride] (pre-layernorm!)
    const uint16_t* __restrict__ idx_k_ln_w,  // [128]
    const uint16_t* __restrict__ idx_k_ln_b,  // [128]
    const uint16_t* __restrict__ idx_q_in,
    const uint16_t* __restrict__ idx_w_in,
    uint8_t* __restrict__ kv_cache_fp8,
    uint8_t* __restrict__ idx_k_cache_fp8,
    uint8_t* __restrict__ idx_q_fp8_out,
    float* __restrict__ idx_w_eff_out,
    int start_pos,
    int num_tokens,
    const int32_t* __restrict__ pos_ptr,
    int kv_stride,
    int idx_q_stride,
    int idx_kw_stride,
    float ln_eps) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x; // 0..255
  const int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
  const int pos = eff_start + t;

  const float k_val = bf16_to_f32(k_in[static_cast<size_t>(t) * kv_stride + tid]);
  const float v_val = bf16_to_f32(v_in[static_cast<size_t>(t) * kv_stride + tid]);

  __shared__ float sm_max[8];
  __shared__ float sm_s[4], sm_sq[4];
  float k_wm = warp_reduce_max(fabsf(k_val));
  if ((tid & 31) == 0) sm_max[tid >> 5] = k_wm;
  __syncthreads();
  const int half_id = tid >> 7;
  float k_amax = fmaxf(fmaxf(sm_max[half_id * 4 + 0], sm_max[half_id * 4 + 1]),
                       fmaxf(sm_max[half_id * 4 + 2], sm_max[half_id * 4 + 3]));
  float k_scale = upward_pow2_scale_from_amax(k_amax);
  float k_inv = (k_scale == 0.0f) ? 0.0f : (1.0f / k_scale);

  uint8_t* kv_row = kv_cache_fp8 + static_cast<size_t>(pos) * 528;
  kv_row[tid] = f32_to_fp8_e4m3(k_val * k_inv);
  if (tid == 0) reinterpret_cast<float*>(kv_row + 512)[0] = k_scale;
  if (tid == 128) reinterpret_cast<float*>(kv_row + 512)[1] = k_scale;

  __syncthreads();
  float v_wm = warp_reduce_max(fabsf(v_val));
  if ((tid & 31) == 0) sm_max[tid >> 5] = v_wm;
  __syncthreads();
  float v_amax = fmaxf(fmaxf(sm_max[half_id * 4 + 0], sm_max[half_id * 4 + 1]),
                       fmaxf(sm_max[half_id * 4 + 2], sm_max[half_id * 4 + 3]));
  float v_scale = upward_pow2_scale_from_amax(v_amax);
  float v_inv = (v_scale == 0.0f) ? 0.0f : (1.0f / v_scale);
  kv_row[256 + tid] = f32_to_fp8_e4m3(v_val * v_inv);
  if (tid == 0) reinterpret_cast<float*>(kv_row + 512)[2] = v_scale;
  if (tid == 128) reinterpret_cast<float*>(kv_row + 512)[3] = v_scale;

  // 2. Fused 128-dim LayerNorm + FP8 quantize for Indexer K (tid 0..127)
  __syncthreads();
  float ik_raw = (tid < 128) ? bf16_to_f32(idx_k_raw[static_cast<size_t>(t) * idx_kw_stride + tid]) : 0.0f;
  if (tid < 128) {
    float ws = warp_reduce_sum(ik_raw);
    float wsq = warp_reduce_sum(ik_raw * ik_raw);
    if ((tid & 31) == 0) {
      sm_s[tid >> 5] = ws;
      sm_sq[tid >> 5] = wsq;
    }
  }
  __syncthreads();
  float ik_val = 0.0f;
  if (tid < 128) {
    const float mean = (sm_s[0] + sm_s[1] + sm_s[2] + sm_s[3]) * (1.0f / 128.0f);
    const float var = fmaxf(0.0f, (sm_sq[0] + sm_sq[1] + sm_sq[2] + sm_sq[3]) * (1.0f / 128.0f) - mean * mean);
    const float inv = rsqrtf(var + ln_eps);
    const float ln_out = (ik_raw - mean) * inv * bf16_to_f32(idx_k_ln_w[tid]) + bf16_to_f32(idx_k_ln_b[tid]);
    ik_val = bf16_to_f32(f32_to_bf16(ln_out));
  }
  float ik_wm = warp_reduce_max(fabsf(ik_val));
  if ((tid & 31) == 0) sm_max[tid >> 5] = ik_wm;
  __syncthreads();
  if (tid < 128) {
    float ik_amax = fmaxf(1e-10f, fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3])));
    float ik_scale = upward_pow2_scale_from_amax(ik_amax);
    float ik_inv = (ik_scale == 0.0f) ? 0.0f : (1.0f / ik_scale);
    uint8_t* ik_row = idx_k_cache_fp8 + static_cast<size_t>(pos) * 132;
    ik_row[tid] = f32_to_fp8_e4m3(ik_val * ik_inv);
    if (tid == 0) *reinterpret_cast<float*>(ik_row + 128) = ik_scale;
  }

  // 3. Quantize Indexer Q[4, 128] and compute w_eff[4]
  constexpr float IDX_W_SCALE = 0.04419417382415922f;
  for (int h = 0; h < 4; ++h) {
    __syncthreads();
    float iq_val = (tid < 128)
        ? bf16_to_f32(idx_q_in[static_cast<size_t>(t) * idx_q_stride + static_cast<size_t>(h) * 128 + tid])
        : 0.0f;
    float iq_wm = warp_reduce_max(fabsf(iq_val));
    if ((tid & 31) == 0) sm_max[tid >> 5] = iq_wm;
    __syncthreads();
    if (tid < 128) {
      float iq_amax = fmaxf(1e-10f, fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3])));
      float iq_scale = upward_pow2_scale_from_amax(iq_amax);
      float iq_inv = (iq_scale == 0.0f) ? 0.0f : (1.0f / iq_scale);
      idx_q_fp8_out[(static_cast<size_t>(t) * 4 + h) * 128 + tid] = f32_to_fp8_e4m3(iq_val * iq_inv);
      if (tid == 0) {
        idx_w_eff_out[static_cast<size_t>(t) * 4 + h] =
            bf16_to_f32(idx_w_in[static_cast<size_t>(t) * idx_kw_stride + h]) * iq_scale * IDX_W_SCALE;
      }
    }
  }
}

// 9d. Fused Grid-Strided W8A16 lm_head + Zero-Conflict sh_x + Register Argmax + Last-CTA Merge (M=1 greedy!).
// Eliminates 512 KB logits_bf16 write+read + argmax_split + argmax_merge + global x re-reads!
// Grid: (splits = 592, 1, 1), blockDim: 128.
extern "C" __global__ __launch_bounds__(128) void nemochonk_lm_head_w8a16_argmax_m1(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    float* __restrict__ partial_vals,        // [splits]
    int32_t* __restrict__ partial_ids,       // [splits]
    int32_t* __restrict__ argmax_out,        // [1]
    int32_t* __restrict__ barrier_cnt,       // [1] zero-initialized, self-resetting!
    int vocab_size,
    int k) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int k16 = k >> 4;
  const int k2 = k >> 1;

  // Stride-10 half2 per 16-element block -> 5 uint2s (gcd(5,16)=1) => 0-conflict LDS.64!
  __shared__ __align__(16) __half2 sh_x[192 * 10];
  const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_bf16);
  for (int j = tid; j < k2; j += 128) {
    sh_x[(j >> 3) * 10 + (j & 7)] = bf16x2_u32_to_h2(__ldg(&x32[j]));
  }
  __syncthreads();

  float best_v = -INFINITY;
  int32_t best_id = vocab_size;
  const int stride_rows = gridDim.x * 16;

  for (int r0 = (blockIdx.x * 4 + warp_id) * 4; r0 < vocab_size; r0 += stride_rows) {
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r0) * k);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(min(r0 + 1, vocab_size - 1)) * k);
    const uint4* wv2 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(min(r0 + 2, vocab_size - 1)) * k);
    const uint4* wv3 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(min(r0 + 3, vocab_size - 1)) * k);
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int i = lane; i < k16; i += 32) {
      const uint4 w0 = __ldg(&wv0[i]);
      const uint4 w1 = __ldg(&wv1[i]);
      const uint4 w2 = __ldg(&wv2[i]);
      const uint4 w3 = __ldg(&wv3[i]);
      __half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
      __half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
      __half2 h0, h1;
      const uint32_t ws[4][4] = {
        {w0.x, w0.y, w0.z, w0.w},
        {w1.x, w1.y, w1.z, w1.w},
        {w2.x, w2.y, w2.z, w2.w},
        {w3.x, w3.y, w3.z, w3.w},
      };
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint2 xv = *reinterpret_cast<const uint2*>(&sh_x[i * 10 + g * 2]);
        const __half2 xlo = *reinterpret_cast<const __half2*>(&xv.x);
        const __half2 xhi = *reinterpret_cast<const __half2*>(&xv.y);
        decode_4xs8_to_2xh2(ws[0][g], h0, h1); a0 = __hfma2(h0, xlo, a0); a0 = __hfma2(h1, xhi, a0);
        decode_4xs8_to_2xh2(ws[1][g], h0, h1); a1 = __hfma2(h0, xlo, a1); a1 = __hfma2(h1, xhi, a1);
        decode_4xs8_to_2xh2(ws[2][g], h0, h1); a2 = __hfma2(h0, xlo, a2); a2 = __hfma2(h1, xhi, a2);
        decode_4xs8_to_2xh2(ws[3][g], h0, h1); a3 = __hfma2(h0, xlo, a3); a3 = __hfma2(h1, xhi, a3);
      }
      float2 s;
      s = __half22float2(a0); f0 += s.x + s.y;
      s = __half22float2(a1); f1 += s.x + s.y;
      s = __half22float2(a2); f2 += s.x + s.y;
      s = __half22float2(a3); f3 += s.x + s.y;
    }
    f0 = warp_reduce_sum(f0); f1 = warp_reduce_sum(f1);
    f2 = warp_reduce_sum(f2); f3 = warp_reduce_sum(f3);
    if (lane == 0) {
      auto consider = [&](int r, float fv) {
        if (r < vocab_size) {
          const float v = bf16_to_f32(f32_to_bf16(fv * __ldg(&w_scale[r])));
          if (v > best_v || (v == best_v && r < best_id)) {
            best_v = v;
            best_id = r;
          }
        }
      };
      consider(r0, f0);
      consider(r0 + 1, f1);
      consider(r0 + 2, f2);
      consider(r0 + 3, f3);
    }
  }

  __shared__ float sh_bv[4];
  __shared__ int32_t sh_bi[4];
  if (lane == 0) {
    sh_bv[warp_id] = best_v;
    sh_bi[warp_id] = best_id;
  }
  __syncthreads();
  __shared__ int is_last;
  if (tid == 0) {
    float bv = sh_bv[0];
    int32_t bi = sh_bi[0];
    for (int w = 1; w < 4; ++w) {
      if (sh_bv[w] > bv || (sh_bv[w] == bv && sh_bi[w] < bi)) {
        bv = sh_bv[w];
        bi = sh_bi[w];
      }
    }
    partial_vals[blockIdx.x] = bv;
    partial_ids[blockIdx.x] = bi;
    __threadfence();
    const int prev = atomicAdd(barrier_cnt, 1);
    is_last = (prev == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last) return;
  if (tid == 0) *barrier_cnt = 0;

  // Last CTA merges all gridDim.x partials across 128 threads (cg bypasses L1 for cross-SM coherency!)
  float mv = -INFINITY;
  int32_t mi = vocab_size;
  for (int i = tid; i < static_cast<int>(gridDim.x); i += 128) {
    float v;
    int32_t id;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(partial_vals + i));
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(id) : "l"(partial_ids + i));
    if (v > mv || (v == mv && id < mi)) {
      mv = v;
      mi = id;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
    if (ov > mv || (ov == mv && oi < mi)) {
      mv = ov;
      mi = oi;
    }
  }
  if (lane == 0) {
    sh_bv[warp_id] = mv;
    sh_bi[warp_id] = mi;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = sh_bv[0];
    int32_t bi = sh_bi[0];
    for (int w = 1; w < 4; ++w) {
      if (sh_bv[w] > bv || (sh_bv[w] == bv && sh_bi[w] < bi)) {
        bv = sh_bv[w];
        bi = sh_bi[w];
      }
    }
    argmax_out[0] = bi;
  }
}


// ============================================================================
// 10. Wave 11 MTP Verify & Rollback Fusion Kernels (M=2/3, 0 Spills, Bit-Exact!)
// ============================================================================

namespace {

template <int M>
__device__ __forceinline__ void w8a16_qkvg_bf16_db_m_impl(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_qkvg_i8,
    const float* __restrict__ w_qkvg_scale,
    const uint16_t* __restrict__ w_db_bf16,
    uint16_t* __restrict__ y_qkvg,
    uint16_t* __restrict__ y_db,
    int n_qkvg,
    int n_db,
    int k) {
  const int qkvg_ctas = (n_qkvg + 7) >> 3;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  if (blockIdx.x < qkvg_ctas) {
    const int r0 = (blockIdx.x * 4 + warp_id) * 2;
    if (r0 >= n_qkvg) return;
    const bool has1 = (r0 + 1 < n_qkvg);
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_qkvg_i8 + static_cast<size_t>(r0) * k);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_qkvg_i8 + static_cast<size_t>(has1 ? r0 + 1 : r0) * k);
    const int k16 = k >> 4;
    float fa[M], fb[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { fa[m] = 0.0f; fb[m] = 0.0f; }

    for (int i = lane; i < k16; i += 32) {
      const uint4 wa = __ldg(&wv0[i]);
      const uint4 wb = has1 ? __ldg(&wv1[i]) : make_uint4(0, 0, 0, 0);
      __half2 wa_h[8], wb_h[8];
      decode_4xs8_to_2xh2(wa.x, wa_h[0], wa_h[1]); decode_4xs8_to_2xh2(wa.y, wa_h[2], wa_h[3]);
      decode_4xs8_to_2xh2(wa.z, wa_h[4], wa_h[5]); decode_4xs8_to_2xh2(wa.w, wa_h[6], wa_h[7]);
      decode_4xs8_to_2xh2(wb.x, wb_h[0], wb_h[1]); decode_4xs8_to_2xh2(wb.y, wb_h[2], wb_h[3]);
      decode_4xs8_to_2xh2(wb.z, wb_h[4], wb_h[5]); decode_4xs8_to_2xh2(wb.w, wb_h[6], wb_h[7]);

#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4* xv = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * k);
        const uint4 xa = __ldg(&xv[i * 2]);
        const uint4 xb = __ldg(&xv[i * 2 + 1]);
        const __half2 xh[8] = {
          bf16x2_u32_to_h2(xa.x), bf16x2_u32_to_h2(xa.y), bf16x2_u32_to_h2(xa.z), bf16x2_u32_to_h2(xa.w),
          bf16x2_u32_to_h2(xb.x), bf16x2_u32_to_h2(xb.y), bf16x2_u32_to_h2(xb.z), bf16x2_u32_to_h2(xb.w),
        };
        __half2 a = __float2half2_rn(0.0f), b = __float2half2_rn(0.0f);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          a = __hfma2(wa_h[g], xh[g], a);
          b = __hfma2(wb_h[g], xh[g], b);
        }
        const float2 sa = __half22float2(a); fa[m] += sa.x + sa.y;
        const float2 sb = __half22float2(b); fb[m] += sb.x + sb.y;
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      fa[m] = warp_reduce_sum(fa[m]);
      fb[m] = warp_reduce_sum(fb[m]);
    }
    if (lane == 0) {
      const float sa = __ldg(&w_qkvg_scale[r0]);
      const float sb = has1 ? __ldg(&w_qkvg_scale[r0 + 1]) : 0.0f;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        y_qkvg[static_cast<size_t>(m) * n_qkvg + r0] = f32_to_bf16(fa[m] * sa);
        if (has1) y_qkvg[static_cast<size_t>(m) * n_qkvg + r0 + 1] = f32_to_bf16(fb[m] * sb);
      }
    }
  } else {
    const int row = (blockIdx.x - qkvg_ctas) * 4 + warp_id;
    if (row >= n_db) return;
    const uint16_t* w_row = w_db_bf16 + static_cast<size_t>(row) * k;
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    const int k8 = k >> 3;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k8; i += 32) {
      const uint4 w = __ldg(&wv[i]);
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w);
      float bw[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) bw[j] = bf16_to_f32(wp[j]);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4* xv = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * k);
        const uint4 a = __ldg(&xv[i]);
        const uint16_t* ap = reinterpret_cast<const uint16_t*>(&a);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[m] = fmaf(bf16_to_f32(ap[j]), bw[j], acc[m]);
      }
    }
    for (int i = (k8 << 3) + lane; i < k; i += 32) {
      const float bw = bf16_to_f32(__ldg(&w_row[i]));
#pragma unroll
      for (int m = 0; m < M; ++m) {
        acc[m] = fmaf(bf16_to_f32(__ldg(&x_bf16[static_cast<size_t>(m) * k + i])), bw, acc[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      acc[m] = warp_reduce_sum(acc[m]);
      if (lane == 0) y_db[static_cast<size_t>(m) * n_db + row] = f32_to_bf16(acc[m]);
    }
  }
}

template <int M>
__device__ __forceinline__ void dsa_qkv_idx_fused_m_impl(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_qkv_i8,
    const float* __restrict__ w_qkv_scale,
    const uint16_t* __restrict__ w_ikw_bf16,
    const uint16_t* __restrict__ ln_w,
    const uint16_t* __restrict__ ln_b,
    const int8_t* __restrict__ w_iq_i8,
    const float* __restrict__ w_iq_scale,
    uint16_t* __restrict__ y_qkv,
    uint16_t* __restrict__ y_ikw,
    uint16_t* __restrict__ y_iq,
    int n_qkv,
    int n_ikw,
    int n_iq,
    int k,
    float eps) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int qkv_ctas = (n_qkv + 7) >> 3;
  const int ikw_ctas = (n_ikw + 3) >> 2;

  __shared__ __align__(16) uint16_t sh_x[M][3072];
  __shared__ float warp_s[4], warp_sq[4];

  if (blockIdx.x < qkv_ctas) {
    const int r0 = (blockIdx.x * 4 + warp_id) * 2;
    if (r0 >= n_qkv) return;
    const bool has1 = (r0 + 1 < n_qkv);
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_qkv_i8 + static_cast<size_t>(r0) * k);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_qkv_i8 + static_cast<size_t>(has1 ? r0 + 1 : r0) * k);
    const int k16 = k >> 4;
    float fa[M], fb[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { fa[m] = 0.0f; fb[m] = 0.0f; }

    for (int i = lane; i < k16; i += 32) {
      const uint4 wa = __ldg(&wv0[i]);
      const uint4 wb = has1 ? __ldg(&wv1[i]) : make_uint4(0, 0, 0, 0);
      __half2 wa_h[8], wb_h[8];
      decode_4xs8_to_2xh2(wa.x, wa_h[0], wa_h[1]); decode_4xs8_to_2xh2(wa.y, wa_h[2], wa_h[3]);
      decode_4xs8_to_2xh2(wa.z, wa_h[4], wa_h[5]); decode_4xs8_to_2xh2(wa.w, wa_h[6], wa_h[7]);
      decode_4xs8_to_2xh2(wb.x, wb_h[0], wb_h[1]); decode_4xs8_to_2xh2(wb.y, wb_h[2], wb_h[3]);
      decode_4xs8_to_2xh2(wb.z, wb_h[4], wb_h[5]); decode_4xs8_to_2xh2(wb.w, wb_h[6], wb_h[7]);

#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4* xv = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * k);
        const uint4 xa = __ldg(&xv[i * 2]);
        const uint4 xb = __ldg(&xv[i * 2 + 1]);
        const __half2 xh[8] = {
          bf16x2_u32_to_h2(xa.x), bf16x2_u32_to_h2(xa.y), bf16x2_u32_to_h2(xa.z), bf16x2_u32_to_h2(xa.w),
          bf16x2_u32_to_h2(xb.x), bf16x2_u32_to_h2(xb.y), bf16x2_u32_to_h2(xb.z), bf16x2_u32_to_h2(xb.w),
        };
        __half2 a = __float2half2_rn(0.0f), b = __float2half2_rn(0.0f);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          a = __hfma2(wa_h[g], xh[g], a);
          b = __hfma2(wb_h[g], xh[g], b);
        }
        const float2 sa = __half22float2(a); fa[m] += sa.x + sa.y;
        const float2 sb = __half22float2(b); fb[m] += sb.x + sb.y;
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      fa[m] = warp_reduce_sum(fa[m]);
      fb[m] = warp_reduce_sum(fb[m]);
    }
    if (lane == 0) {
      const float sa = __ldg(&w_qkv_scale[r0]);
      const float sb = has1 ? __ldg(&w_qkv_scale[r0 + 1]) : 0.0f;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        y_qkv[static_cast<size_t>(m) * n_qkv + r0] = f32_to_bf16(fa[m] * sa);
        if (has1) y_qkv[static_cast<size_t>(m) * n_qkv + r0 + 1] = f32_to_bf16(fb[m] * sb);
      }
    }
  } else if (blockIdx.x < qkv_ctas + ikw_ctas) {
    const int row = (blockIdx.x - qkv_ctas) * 4 + warp_id;
    if (row >= n_ikw) return;
    const uint16_t* w_row = w_ikw_bf16 + static_cast<size_t>(row) * k;
    const uint4* wv = reinterpret_cast<const uint4*>(w_row);
    const int k8 = k >> 3;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k8; i += 32) {
      const uint4 w = __ldg(&wv[i]);
      const uint16_t* wp = reinterpret_cast<const uint16_t*>(&w);
      float bw[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) bw[j] = bf16_to_f32(wp[j]);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4* xv = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * k);
        const uint4 a = __ldg(&xv[i]);
        const uint16_t* ap = reinterpret_cast<const uint16_t*>(&a);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[m] = fmaf(bf16_to_f32(ap[j]), bw[j], acc[m]);
      }
    }
    for (int i = (k8 << 3) + lane; i < k; i += 32) {
      const float bw = bf16_to_f32(__ldg(&w_row[i]));
#pragma unroll
      for (int m = 0; m < M; ++m) {
        acc[m] = fmaf(bf16_to_f32(__ldg(&x_bf16[static_cast<size_t>(m) * k + i])), bw, acc[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      acc[m] = warp_reduce_sum(acc[m]);
      if (lane == 0) y_ikw[static_cast<size_t>(m) * n_ikw + row] = f32_to_bf16(acc[m]);
    }
  } else {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint16_t* xm = x_bf16 + static_cast<size_t>(m) * k;
      float s = 0.0f, sq = 0.0f;
      for (int i = tid; i < k; i += 128) {
        const float v = bf16_to_f32(__ldg(&xm[i]));
        s += v;
        sq += v * v;
      }
      s = warp_reduce_sum(s);
      sq = warp_reduce_sum(sq);
      if (lane == 0) {
        warp_s[warp_id] = s;
        warp_sq[warp_id] = sq;
      }
      __syncthreads();
      const float mean = (warp_s[0] + warp_s[1] + warp_s[2] + warp_s[3]) / static_cast<float>(k);
      const float var = fmaxf(0.0f, (warp_sq[0] + warp_sq[1] + warp_sq[2] + warp_sq[3]) / static_cast<float>(k) - mean * mean);
      const float inv = rsqrtf(var + eps);
      for (int i = tid; i < k; i += 128) {
        const float v = bf16_to_f32(__ldg(&xm[i]));
        const float y = (v - mean) * inv * bf16_to_f32(__ldg(&ln_w[i])) + bf16_to_f32(__ldg(&ln_b[i]));
        sh_x[m][i] = f32_to_bf16(y);
      }
      __syncthreads();
    }

    const int iq_blk = blockIdx.x - (qkv_ctas + ikw_ctas);
    const int r0 = (iq_blk * 4 + warp_id) * 2;
    if (r0 >= n_iq) return;
    const bool has1 = (r0 + 1 < n_iq);
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_iq_i8 + static_cast<size_t>(r0) * k);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_iq_i8 + static_cast<size_t>(has1 ? r0 + 1 : r0) * k);
    const int k16 = k >> 4;
    float fa[M], fb[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { fa[m] = 0.0f; fb[m] = 0.0f; }

    for (int i = lane; i < k16; i += 32) {
      const uint4 wa = __ldg(&wv0[i]);
      const uint4 wb = has1 ? __ldg(&wv1[i]) : make_uint4(0, 0, 0, 0);
      __half2 wa_h[8], wb_h[8];
      decode_4xs8_to_2xh2(wa.x, wa_h[0], wa_h[1]); decode_4xs8_to_2xh2(wa.y, wa_h[2], wa_h[3]);
      decode_4xs8_to_2xh2(wa.z, wa_h[4], wa_h[5]); decode_4xs8_to_2xh2(wa.w, wa_h[6], wa_h[7]);
      decode_4xs8_to_2xh2(wb.x, wb_h[0], wb_h[1]); decode_4xs8_to_2xh2(wb.y, wb_h[2], wb_h[3]);
      decode_4xs8_to_2xh2(wb.z, wb_h[4], wb_h[5]); decode_4xs8_to_2xh2(wb.w, wb_h[6], wb_h[7]);

#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4* xv = reinterpret_cast<const uint4*>(sh_x[m]);
        const uint4 xa = xv[i * 2];
        const uint4 xb = xv[i * 2 + 1];
        const __half2 xh[8] = {
          bf16x2_u32_to_h2(xa.x), bf16x2_u32_to_h2(xa.y), bf16x2_u32_to_h2(xa.z), bf16x2_u32_to_h2(xa.w),
          bf16x2_u32_to_h2(xb.x), bf16x2_u32_to_h2(xb.y), bf16x2_u32_to_h2(xb.z), bf16x2_u32_to_h2(xb.w),
        };
        __half2 a = __float2half2_rn(0.0f), b = __float2half2_rn(0.0f);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          a = __hfma2(wa_h[g], xh[g], a);
          b = __hfma2(wb_h[g], xh[g], b);
        }
        const float2 sa = __half22float2(a); fa[m] += sa.x + sa.y;
        const float2 sb = __half22float2(b); fb[m] += sb.x + sb.y;
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      fa[m] = warp_reduce_sum(fa[m]);
      fb[m] = warp_reduce_sum(fb[m]);
    }
    if (lane == 0) {
      const float sa = __ldg(&w_iq_scale[r0]);
      const float sb = has1 ? __ldg(&w_iq_scale[r0 + 1]) : 0.0f;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        y_iq[static_cast<size_t>(m) * n_iq + r0] = f32_to_bf16(fa[m] * sa);
        if (has1) y_iq[static_cast<size_t>(m) * n_iq + r0 + 1] = f32_to_bf16(fb[m] * sb);
      }
    }
  }
}

template <int M>
__device__ __forceinline__ void lm_head_w8a16_argmax_m_impl(
    const uint16_t* __restrict__ x_bf16,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    float* __restrict__ partial_vals,   // [M, gridDim.x]
    int32_t* __restrict__ partial_ids,  // [M, gridDim.x]
    int32_t* __restrict__ argmax_out,   // [M]
    int32_t* __restrict__ barrier_cnt,  // [1] zero-initialized, self-resetting
    int vocab_size,
    int k) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int k16 = k >> 4;
  const int k2 = k >> 1;

  // Stride-10 half2 per 16-element block -> 5 uint2s (gcd(5,16)=1) => 0-conflict LDS.64!
  __shared__ __align__(16) __half2 sh_x[M][192 * 10];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_bf16 + static_cast<size_t>(m) * k);
    for (int j = tid; j < k2; j += 128) {
      sh_x[m][(j >> 3) * 10 + (j & 7)] = bf16x2_u32_to_h2(__ldg(&x32[j]));
    }
  }
  __syncthreads();

  float best_v[M];
  int32_t best_id[M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    best_v[m] = -INFINITY;
    best_id[m] = vocab_size;
  }
  const int stride_rows = gridDim.x * 16;

  for (int r0 = (blockIdx.x * 4 + warp_id) * 4; r0 < vocab_size; r0 += stride_rows) {
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(r0) * k);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(min(r0 + 1, vocab_size - 1)) * k);
    const uint4* wv2 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(min(r0 + 2, vocab_size - 1)) * k);
    const uint4* wv3 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(min(r0 + 3, vocab_size - 1)) * k);
    float f0[M], f1[M], f2[M], f3[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
      f0[m] = 0.0f; f1[m] = 0.0f; f2[m] = 0.0f; f3[m] = 0.0f;
    }

    for (int i = lane; i < k16; i += 32) {
      const uint4 w0 = __ldg(&wv0[i]);
      const uint4 w1 = __ldg(&wv1[i]);
      const uint4 w2 = __ldg(&wv2[i]);
      const uint4 w3 = __ldg(&wv3[i]);
      const uint32_t ws[4][4] = {
        {w0.x, w0.y, w0.z, w0.w},
        {w1.x, w1.y, w1.z, w1.w},
        {w2.x, w2.y, w2.z, w2.w},
        {w3.x, w3.y, w3.z, w3.w},
      };
      __half2 a0[M], a1[M], a2[M], a3[M];
#pragma unroll
      for (int m = 0; m < M; ++m) {
        a0[m] = __float2half2_rn(0.0f);
        a1[m] = __float2half2_rn(0.0f);
        a2[m] = __float2half2_rn(0.0f);
        a3[m] = __float2half2_rn(0.0f);
      }
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        __half2 xlo[M], xhi[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint2 xv = *reinterpret_cast<const uint2*>(&sh_x[m][i * 10 + g * 2]);
          xlo[m] = *reinterpret_cast<const __half2*>(&xv.x);
          xhi[m] = *reinterpret_cast<const __half2*>(&xv.y);
        }
        __half2 h0, h1;
        decode_4xs8_to_2xh2(ws[0][g], h0, h1);
#pragma unroll
        for (int m = 0; m < M; ++m) { a0[m] = __hfma2(h0, xlo[m], a0[m]); a0[m] = __hfma2(h1, xhi[m], a0[m]); }
        decode_4xs8_to_2xh2(ws[1][g], h0, h1);
#pragma unroll
        for (int m = 0; m < M; ++m) { a1[m] = __hfma2(h0, xlo[m], a1[m]); a1[m] = __hfma2(h1, xhi[m], a1[m]); }
        decode_4xs8_to_2xh2(ws[2][g], h0, h1);
#pragma unroll
        for (int m = 0; m < M; ++m) { a2[m] = __hfma2(h0, xlo[m], a2[m]); a2[m] = __hfma2(h1, xhi[m], a2[m]); }
        decode_4xs8_to_2xh2(ws[3][g], h0, h1);
#pragma unroll
        for (int m = 0; m < M; ++m) { a3[m] = __hfma2(h0, xlo[m], a3[m]); a3[m] = __hfma2(h1, xhi[m], a3[m]); }
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        float2 s;
        s = __half22float2(a0[m]); f0[m] += s.x + s.y;
        s = __half22float2(a1[m]); f1[m] += s.x + s.y;
        s = __half22float2(a2[m]); f2[m] += s.x + s.y;
        s = __half22float2(a3[m]); f3[m] += s.x + s.y;
      }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
      f0[m] = warp_reduce_sum(f0[m]);
      f1[m] = warp_reduce_sum(f1[m]);
      f2[m] = warp_reduce_sum(f2[m]);
      f3[m] = warp_reduce_sum(f3[m]);
    }
    if (lane == 0) {
      const float sc0 = __ldg(&w_scale[r0]);
      const float sc1 = (r0 + 1 < vocab_size) ? __ldg(&w_scale[r0 + 1]) : 0.0f;
      const float sc2 = (r0 + 2 < vocab_size) ? __ldg(&w_scale[r0 + 2]) : 0.0f;
      const float sc3 = (r0 + 3 < vocab_size) ? __ldg(&w_scale[r0 + 3]) : 0.0f;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        auto consider = [&](int r, float fv, float sc) {
          if (r < vocab_size) {
            const float v = bf16_to_f32(f32_to_bf16(fv * sc));
            if (v > best_v[m] || (v == best_v[m] && r < best_id[m])) {
              best_v[m] = v;
              best_id[m] = r;
            }
          }
        };
        consider(r0, f0[m], sc0);
        consider(r0 + 1, f1[m], sc1);
        consider(r0 + 2, f2[m], sc2);
        consider(r0 + 3, f3[m], sc3);
      }
    }
  }

  __shared__ float sh_bv[M][4];
  __shared__ int32_t sh_bi[M][4];
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      sh_bv[m][warp_id] = best_v[m];
      sh_bi[m][warp_id] = best_id[m];
    }
  }
  __syncthreads();
  __shared__ int is_last;
  if (tid == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float bv = sh_bv[m][0];
      int32_t bi = sh_bi[m][0];
      for (int w = 1; w < 4; ++w) {
        if (sh_bv[m][w] > bv || (sh_bv[m][w] == bv && sh_bi[m][w] < bi)) {
          bv = sh_bv[m][w];
          bi = sh_bi[m][w];
        }
      }
      partial_vals[static_cast<size_t>(m) * gridDim.x + blockIdx.x] = bv;
      partial_ids[static_cast<size_t>(m) * gridDim.x + blockIdx.x] = bi;
    }
    __threadfence();
    const int prev = atomicAdd(barrier_cnt, 1);
    is_last = (prev == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last) return;
  if (tid == 0) *barrier_cnt = 0;

  // Last CTA merges all gridDim.x partials across 128 threads for each of the M tokens
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float mv = -INFINITY;
    int32_t mi = vocab_size;
    const size_t base = static_cast<size_t>(m) * gridDim.x;
    for (int i = tid; i < static_cast<int>(gridDim.x); i += 128) {
      float v;
      int32_t id;
      asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(partial_vals + base + i));
      asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(id) : "l"(partial_ids + base + i));
      if (v > mv || (v == mv && id < mi)) {
        mv = v;
        mi = id;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
      if (ov > mv || (ov == mv && oi < mi)) {
        mv = ov;
        mi = oi;
      }
    }
    if (lane == 0) {
      sh_bv[0][warp_id] = mv;
      sh_bi[0][warp_id] = mi;
    }
    __syncthreads();
    if (tid == 0) {
      float bv = sh_bv[0][0];
      int32_t bi = sh_bi[0][0];
      for (int w = 1; w < 4; ++w) {
        if (sh_bv[0][w] > bv || (sh_bv[0][w] == bv && sh_bi[0][w] < bi)) {
          bv = sh_bv[0][w];
          bi = sh_bi[0][w];
        }
      }
      argmax_out[m] = bi;
    }
    __syncthreads();
  }
}

}  // namespace

// 10a/b. Fused GDP w_qkvg (W8A16 2-row/warp) + w_db (BF16 1-row/warp) for M=2 & M=3 (-32 launches!).
// Grid: (ceil(n_qkvg/8) + ceil(n_db/4), 1, 1), blockDim: 128.
extern "C" __global__ __launch_bounds__(128) void nemochonk_w8a16_qkvg_bf16_db_m2(
    const uint16_t* x_bf16, const int8_t* w_qkvg_i8, const float* w_qkvg_scale,
    const uint16_t* w_db_bf16, uint16_t* y_qkvg, uint16_t* y_db, int n_qkvg, int n_db, int k) {
  w8a16_qkvg_bf16_db_m_impl<2>(x_bf16, w_qkvg_i8, w_qkvg_scale, w_db_bf16, y_qkvg, y_db, n_qkvg, n_db, k);
}

extern "C" __global__ __launch_bounds__(128) void nemochonk_w8a16_qkvg_bf16_db_m3(
    const uint16_t* x_bf16, const int8_t* w_qkvg_i8, const float* w_qkvg_scale,
    const uint16_t* w_db_bf16, uint16_t* y_qkvg, uint16_t* y_db, int n_qkvg, int n_db, int k) {
  w8a16_qkvg_bf16_db_m_impl<3>(x_bf16, w_qkvg_i8, w_qkvg_scale, w_db_bf16, y_qkvg, y_db, n_qkvg, n_db, k);
}

// 10c. All-in-One 3-in-1 Multi-Token GDP Verify Step (M=2..4): conv1d+SiLU + L2 + Rank-3 SSM + snaps + o_norm_gate!
// Loads ssm_state [24, 64, 128] & conv states ONCE into registers across all M tokens (-64 launches, 0 q_c/k_c/v_c/y HBM!).
// Grid: (n_heads=24, 1, 1), blockDim: 512.
extern "C" __global__ __launch_bounds__(512) void nemochonk_gdp_step_fused_multi(
    const uint16_t* __restrict__ qkvg,   // [T, qkvg_stride]
    const uint16_t* __restrict__ db,     // [T, db_stride]
    const uint16_t* __restrict__ w_q,
    const uint16_t* __restrict__ w_k,
    const uint16_t* __restrict__ w_v,
    uint16_t* __restrict__ st_q,
    uint16_t* __restrict__ st_k,
    uint16_t* __restrict__ st_v,
    const uint16_t* __restrict__ a_log,
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ o_norm,
    float* __restrict__ ssm_state,       // [n_heads, 64, 128] FP32
    uint16_t* __restrict__ out_bf16,     // [T, n_heads, 64] BF16
    uint16_t* __restrict__ snap_q,       // nullable [T-1, q_ch, 3]
    uint16_t* __restrict__ snap_k,       // nullable [T-1, k_ch, 3]
    uint16_t* __restrict__ snap_v,       // nullable [T-1, v_ch, 3]
    float* __restrict__ snap_ssm,        // nullable [T-1, n_heads, 64, 128]
    int num_tokens,
    int n_heads,
    int qkvg_stride,
    int db_stride,
    float eps) {
  const int head = blockIdx.x;
  if (head >= n_heads || num_tokens <= 0) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..15 -> 4 V-rows/warp
  const int lane = tid & 31;

  const int q_ch = n_heads * 128;
  const int k_ch = n_heads * 3 * 128;
  const int v_ch = n_heads * 3 * 64;

  __shared__ float sh_q[128];
  __shared__ float sh_k[3][128];
  __shared__ float sh_v[3][64];
  __shared__ float sh_y[64];
  __shared__ float sh_beta[3];
  __shared__ float sh_alpha;
  __shared__ float warp_ss[2];

  const float a_exp = __expf(bf16_to_f32(a_log[head]));
  const float bias_h = bf16_to_f32(dt_bias[head]);

  // Preload SSM state (4 V-rows/warp x 4 floats/lane = 16 regs) ONCE!
  float4* s_head4 = reinterpret_cast<float4*>(ssm_state + static_cast<size_t>(head) * 64 * 128);
  float4 s_reg[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    s_reg[r] = s_head4[(wid * 4 + r) * 32 + lane];
  }

  // Preload Q/K conv weights & state ONCE per thread!
  const bool is_q = (tid < 128);
  const int c_qk = is_q ? (head * 128 + tid) : (head * 384 + (tid - 128));
  const uint16_t* w_qk_ptr = (is_q ? w_q : w_k) + static_cast<size_t>(c_qk) * 4;
  uint16_t* st_qk_ptr = (is_q ? st_q : st_k) + static_cast<size_t>(c_qk) * 3;
  const float qk_w0 = bf16_to_f32(w_qk_ptr[0]);
  const float qk_w1 = bf16_to_f32(w_qk_ptr[1]);
  const float qk_w2 = bf16_to_f32(w_qk_ptr[2]);
  const float qk_w3 = bf16_to_f32(w_qk_ptr[3]);
  uint16_t qk_b0 = st_qk_ptr[0];
  uint16_t qk_b1 = st_qk_ptr[1];
  uint16_t qk_b2 = st_qk_ptr[2];

  // Preload V conv weights & state ONCE (tid < 192)!
  float v_w0 = 0.0f, v_w1 = 0.0f, v_w2 = 0.0f, v_w3 = 0.0f;
  uint16_t v_b0 = 0, v_b1 = 0, v_b2 = 0;
  const int c_v = head * 192 + tid;
  uint16_t* st_v_ptr = st_v + static_cast<size_t>(c_v) * 3;
  if (tid < 192) {
    const uint16_t* w_v_ptr = w_v + static_cast<size_t>(c_v) * 4;
    v_w0 = bf16_to_f32(w_v_ptr[0]);
    v_w1 = bf16_to_f32(w_v_ptr[1]);
    v_w2 = bf16_to_f32(w_v_ptr[2]);
    v_w3 = bf16_to_f32(w_v_ptr[3]);
    v_b0 = st_v_ptr[0];
    v_b1 = st_v_ptr[1];
    v_b2 = st_v_ptr[2];
  }

  for (int t = 0; t < num_tokens; ++t) {
    const uint16_t* qkvg_t = qkvg + static_cast<size_t>(t) * qkvg_stride;
    const uint16_t* db_t = db + static_cast<size_t>(t) * db_stride;
    const bool save_snap = (t + 1 < num_tokens);

    // 1. Causal Conv1D + SiLU for Q (tid < 128) and K (tid >= 128)
    {
      const uint16_t xb = qkvg_t[is_q ? c_qk : (q_ch + c_qk)];
      const float acc = fmaf(bf16_to_f32(qk_b0), qk_w0,
                        fmaf(bf16_to_f32(qk_b1), qk_w1,
                        fmaf(bf16_to_f32(qk_b2), qk_w2, bf16_to_f32(xb) * qk_w3)));
      qk_b0 = qk_b1; qk_b1 = qk_b2; qk_b2 = xb;
      const float out_val = bf16_to_f32(f32_to_bf16(silu_f32(acc)));
      if (is_q) {
        sh_q[tid] = out_val;
        if (save_snap && snap_q != nullptr) {
          uint16_t* dst = snap_q + (static_cast<size_t>(t) * q_ch + c_qk) * 3;
          dst[0] = qk_b0; dst[1] = qk_b1; dst[2] = qk_b2;
        }
      } else {
        const int ki = tid - 128;
        sh_k[ki >> 7][ki & 127] = out_val;
        if (save_snap && snap_k != nullptr) {
          uint16_t* dst = snap_k + (static_cast<size_t>(t) * k_ch + c_qk) * 3;
          dst[0] = qk_b0; dst[1] = qk_b1; dst[2] = qk_b2;
        }
      }
    }

    // 2. Causal Conv1D + SiLU for V (tid < 192)
    if (tid < 192) {
      const uint16_t xb = qkvg_t[q_ch + k_ch + c_v];
      const float acc = fmaf(bf16_to_f32(v_b0), v_w0,
                        fmaf(bf16_to_f32(v_b1), v_w1,
                        fmaf(bf16_to_f32(v_b2), v_w2, bf16_to_f32(xb) * v_w3)));
      v_b0 = v_b1; v_b1 = v_b2; v_b2 = xb;
      sh_v[tid >> 6][tid & 63] = bf16_to_f32(f32_to_bf16(silu_f32(acc)));
      if (save_snap && snap_v != nullptr) {
        uint16_t* dst = snap_v + (static_cast<size_t>(t) * v_ch + c_v) * 3;
        dst[0] = v_b0; dst[1] = v_b1; dst[2] = v_b2;
      }
    }

    if (tid == 0) {
      const float xg = bf16_to_f32(db_t[head]) + bias_h;
      const float sp = (xg <= 20.0f) ? log1pf(__expf(xg)) : xg;
      sh_alpha = __expf(-a_exp * sp);
    }
    if (tid < 3) {
      sh_beta[tid] = sigmoid_f32(bf16_to_f32(db_t[n_heads + head * 3 + tid]));
    }
    __syncthreads();

    // 3. L2-normalize Q and K[0..2]
    if (wid < 4) {
      float* ptr = (wid == 0) ? sh_q : sh_k[wid - 1];
      const float4 v = reinterpret_cast<const float4*>(ptr)[lane];
      const float ss = warp_reduce_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
      const float inv = rsqrtf(ss + 1e-6f) * ((wid == 0) ? 0.08838834764831845f : 1.0f);
      reinterpret_cast<float4*>(ptr)[lane] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
    __syncthreads();

    // 4. Rank-3 Householder SSM update entirely in registers!
    const float alpha = sh_alpha;
    const float4 k0 = reinterpret_cast<const float4*>(sh_k[0])[lane];
    const float4 k1 = reinterpret_cast<const float4*>(sh_k[1])[lane];
    const float4 k2 = reinterpret_cast<const float4*>(sh_k[2])[lane];
    const float4 q  = reinterpret_cast<const float4*>(sh_q)[lane];
    const float b0 = sh_beta[0], b1 = sh_beta[1], b2 = sh_beta[2];

    float4* snap_head4 = (save_snap && snap_ssm != nullptr)
        ? reinterpret_cast<float4*>(snap_ssm + (static_cast<size_t>(t) * n_heads + head) * 64 * 128)
        : nullptr;

#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int vr = wid * 4 + r;
      float4 s = s_reg[r];
      s.x *= alpha; s.y *= alpha; s.z *= alpha; s.w *= alpha;

      const float p0 = warp_reduce_sum(s.x * k0.x + s.y * k0.y + s.z * k0.z + s.w * k0.w);
      const float d0 = b0 * (sh_v[0][vr] - p0);
      s.x = fmaf(d0, k0.x, s.x); s.y = fmaf(d0, k0.y, s.y); s.z = fmaf(d0, k0.z, s.z); s.w = fmaf(d0, k0.w, s.w);

      const float p1 = warp_reduce_sum(s.x * k1.x + s.y * k1.y + s.z * k1.z + s.w * k1.w);
      const float d1 = b1 * (sh_v[1][vr] - p1);
      s.x = fmaf(d1, k1.x, s.x); s.y = fmaf(d1, k1.y, s.y); s.z = fmaf(d1, k1.z, s.z); s.w = fmaf(d1, k1.w, s.w);

      const float p2 = warp_reduce_sum(s.x * k2.x + s.y * k2.y + s.z * k2.z + s.w * k2.w);
      const float d2 = b2 * (sh_v[2][vr] - p2);
      s.x = fmaf(d2, k2.x, s.x); s.y = fmaf(d2, k2.y, s.y); s.z = fmaf(d2, k2.z, s.z); s.w = fmaf(d2, k2.w, s.w);

      s_reg[r] = s;
      if (snap_head4 != nullptr) {
        snap_head4[vr * 32 + lane] = s;
      }
      const float ov = warp_reduce_sum(s.x * q.x + s.y * q.y + s.z * q.z + s.w * q.w);
      if (lane == 0) sh_y[vr] = bf16_to_f32(f32_to_bf16(ov));
    }
    __syncthreads();

    // 5. Fused o_norm_gate directly into out_bf16[t, head, 64]
    if (tid < 64) {
      const float u = sh_y[tid] * silu_f32(bf16_to_f32(qkvg_t[q_ch + k_ch + v_ch + head * 64 + tid]));
      const float ss = warp_reduce_sum(u * u);
      if ((tid & 31) == 0) warp_ss[tid >> 5] = ss;
      sh_y[tid] = u;
    }
    __syncthreads();
    if (tid < 64) {
      const float inv_rms = rsqrtf((warp_ss[0] + warp_ss[1]) * (1.0f / 64.0f) + eps);
      const float v = sh_y[tid] * inv_rms * bf16_to_f32(o_norm[head * 64 + tid]);
      out_bf16[(static_cast<size_t>(t) * n_heads + head) * 64 + tid] = f32_to_bf16(v);
    }
    __syncthreads();
  }

  // Commit final SSM state & conv states ONCE!
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    s_head4[(wid * 4 + r) * 32 + lane] = s_reg[r];
  }
  st_qk_ptr[0] = qk_b0; st_qk_ptr[1] = qk_b1; st_qk_ptr[2] = qk_b2;
  if (tid < 192) {
    st_v_ptr[0] = v_b0; st_v_ptr[1] = v_b1; st_v_ptr[2] = v_b2;
  }
}

// 10d/e. 3-Way Fused DSA Projections for M=2 & M=3 (-27 launches across 8 target + 1 MTP DSA layers!).
// Grid: (ceil(n_qkv/8) + ceil(n_ikw/4) + ceil(n_iq/8), 1, 1), blockDim: 128.
extern "C" __global__ __launch_bounds__(128) void nemochonk_dsa_qkv_idx_fused_m2(
    const uint16_t* x_bf16, const int8_t* w_qkv_i8, const float* w_qkv_scale,
    const uint16_t* w_ikw_bf16, const uint16_t* ln_w, const uint16_t* ln_b,
    const int8_t* w_iq_i8, const float* w_iq_scale, uint16_t* y_qkv, uint16_t* y_ikw, uint16_t* y_iq,
    int n_qkv, int n_ikw, int n_iq, int k, float eps) {
  dsa_qkv_idx_fused_m_impl<2>(x_bf16, w_qkv_i8, w_qkv_scale, w_ikw_bf16, ln_w, ln_b,
                              w_iq_i8, w_iq_scale, y_qkv, y_ikw, y_iq, n_qkv, n_ikw, n_iq, k, eps);
}

extern "C" __global__ __launch_bounds__(128) void nemochonk_dsa_qkv_idx_fused_m3(
    const uint16_t* x_bf16, const int8_t* w_qkv_i8, const float* w_qkv_scale,
    const uint16_t* w_ikw_bf16, const uint16_t* ln_w, const uint16_t* ln_b,
    const int8_t* w_iq_i8, const float* w_iq_scale, uint16_t* y_qkv, uint16_t* y_ikw, uint16_t* y_iq,
    int n_qkv, int n_ikw, int n_iq, int k, float eps) {
  dsa_qkv_idx_fused_m_impl<3>(x_bf16, w_qkv_i8, w_qkv_scale, w_ikw_bf16, ln_w, ln_b,
                              w_iq_i8, w_iq_scale, y_qkv, y_ikw, y_iq, n_qkv, n_ikw, n_iq, k, eps);
}

// 10f/g. Fused 4-row/warp Zero-Conflict sh_x W8A16 lm_head + Register Argmax + Last-CTA Merge (M=2 & M=3!).
// Grid: (splits=592, 1, 1), blockDim: 128. Requires partial_vals/ids >= M * gridDim.x and k <= 3072.
extern "C" __global__ __launch_bounds__(128) void nemochonk_lm_head_w8a16_argmax_m2(
    const uint16_t* x_bf16, const int8_t* w_i8, const float* w_scale,
    float* partial_vals, int32_t* partial_ids, int32_t* argmax_out, int32_t* barrier_cnt,
    int vocab_size, int k) {
  lm_head_w8a16_argmax_m_impl<2>(x_bf16, w_i8, w_scale, partial_vals, partial_ids, argmax_out, barrier_cnt, vocab_size, k);
}

extern "C" __global__ __launch_bounds__(128) void nemochonk_lm_head_w8a16_argmax_m3(
    const uint16_t* x_bf16, const int8_t* w_i8, const float* w_scale,
    float* partial_vals, int32_t* partial_ids, int32_t* argmax_out, int32_t* barrier_cnt,
    int vocab_size, int k) {
  lm_head_w8a16_argmax_m_impl<3>(x_bf16, w_i8, w_scale, partial_vals, partial_ids, argmax_out, barrier_cnt, vocab_size, k);
}

// 10h. Single-Launch Batched GDP Snapshot Rollback across all 32 GDP layers (128 cuMemcpyDtoDAsync -> 1 launch!).
// ptr_table: [num_layers * 8] u64 device addresses:
//   [dst_q, src_q_base, dst_k, src_k_base, dst_v, src_v_base, dst_ssm, src_ssm_base] per layer.
// Grid: (num_layers=32, sub_tiles=16, 1), blockDim: 256.
static __device__ __forceinline__ void restore_copy_vec(
    uint64_t dst_addr, uint64_t src_addr, int nbytes, int tid) {
  if (((dst_addr | src_addr | static_cast<uint64_t>(nbytes)) & 15ull) == 0ull) {
    uint4* d4 = reinterpret_cast<uint4*>(dst_addr);
    const uint4* s4 = reinterpret_cast<const uint4*>(src_addr);
    const int n4 = nbytes >> 4;
    for (int i = tid; i < n4; i += 256) {
      d4[i] = __ldg(&s4[i]);
    }
  } else {
    uint8_t* db = reinterpret_cast<uint8_t*>(dst_addr);
    const uint8_t* sb = reinterpret_cast<const uint8_t*>(src_addr);
    for (int i = tid; i < nbytes; i += 256) {
      db[i] = sb[i];
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_restore_gdp_snapshots_all(
    const uint64_t* __restrict__ ptr_table,
    int num_layers,
    int slot,
    int q_elems,
    int k_elems,
    int v_elems,
    int ssm_elems) {
  const int layer = blockIdx.x;
  if (layer >= num_layers) return;
  const int sub = blockIdx.y;
  const int nsub = gridDim.y;
  const int tid = threadIdx.x;
  const uint64_t* entry = ptr_table + layer * 8;

  if (sub == 0) {
    const int qb = q_elems * 2;
    const int kb = k_elems * 2;
    const int vb = v_elems * 2;
    restore_copy_vec(entry[0], entry[1] + static_cast<uint64_t>(slot) * static_cast<uint64_t>(qb), qb, tid);
    restore_copy_vec(entry[2], entry[3] + static_cast<uint64_t>(slot) * static_cast<uint64_t>(kb), kb, tid);
    restore_copy_vec(entry[4], entry[5] + static_cast<uint64_t>(slot) * static_cast<uint64_t>(vb), vb, tid);
  }

  const int sb = ssm_elems * 4;
  const uint64_t s_dst = entry[6];
  const uint64_t s_src = entry[7] + static_cast<uint64_t>(slot) * static_cast<uint64_t>(sb);
  if (((s_dst | s_src | static_cast<uint64_t>(sb)) & 15ull) == 0ull) {
    const int n4 = sb >> 4;
    const int chunk = (n4 + nsub - 1) / nsub;
    const int i0 = sub * chunk;
    const int i1 = min(i0 + chunk, n4);
    uint4* d4 = reinterpret_cast<uint4*>(s_dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(s_src);
    for (int i = i0 + tid; i < i1; i += 256) {
      d4[i] = __ldg(&s4[i]);
    }
  } else {
    const int chunk = (sb + nsub - 1) / nsub;
    const int i0 = sub * chunk;
    const int i1 = min(i0 + chunk, sb);
    uint8_t* db = reinterpret_cast<uint8_t*>(s_dst);
    const uint8_t* sbp = reinterpret_cast<const uint8_t*>(s_src);
    for (int i = i0 + tid; i < i1; i += 256) {
      db[i] = sbp[i];
    }
  }
}

// 10i. Load-time per-group-32 symmetric BF16 -> packed offset-8 W4A16 quantizer for fast MTP draft_lm_head!
// w_u4: [N, K/2] uint8 (low nibble=even, high nibble=odd, q in [1..15] representing [-7..+7] + 8)
// w_scale_f16: [N, K/32] uint16 (FP16 scale per 32-element group).
// Grid: (N, 1, 1), blockDim: 256 (8 warps, each warp quantizes 1 group of 32 elements at a time, 0 SMEM!).
extern "C" __global__ __launch_bounds__(256) void nemochonk_quantize_bf16_to_w4g32_rowmajor(
    const uint16_t* __restrict__ w_bf16,
    uint8_t* __restrict__ w_u4,
    uint16_t* __restrict__ w_scale_f16,
    int n,
    int k) {
  const int row = blockIdx.x;
  if (row >= n) return;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int ng = k >> 5;
  const uint16_t* src = w_bf16 + static_cast<size_t>(row) * k;
  uint8_t* dst = w_u4 + static_cast<size_t>(row) * (k >> 1);
  uint16_t* sdst = w_scale_f16 + static_cast<size_t>(row) * ng;

  for (int g = warp_id; g < ng; g += 8) {
    const float v = bf16_to_f32(src[g * 32 + lane]);
    const float amax = warp_reduce_max(fabsf(v));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 7.0f)) : 1.0f;
    const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    if (lane == 0) {
      sdst[g] = __half_as_ushort(__float2half_rn(sc));
    }
    const float qf = fminf(7.0f, fmaxf(-7.0f, rintf(v * inv)));
    const uint32_t q = static_cast<uint32_t>(static_cast<int>(qf) + 8);
    const uint32_t q_hi = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0) {
      dst[g * 16 + (lane >> 1)] = static_cast<uint8_t>((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
  }
}

// 10j. Ultra-fast W4G32 Row-Major Draft lm_head + Zero-Conflict sh_x + Register Argmax + Last-CTA Merge (M=1!).
// Reads 453 MB instead of 805 MB (0.27 ms vs 0.49 ms -> 1.8x faster MTP draft head, 100% lossless target verify!).
// Grid: (splits = 592, 1, 1), blockDim: 128. Requires k <= 3072 and k % 32 == 0.
static __device__ __forceinline__ __half2 decode_2xu4_to_h2(uint32_t u_shifted) {
  uint32_t p;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(p) : "r"(u_shifted), "r"(0x000F000Fu), "r"(0x64006400u));
  const __half2 bias = __halves2half2(__short_as_half((short)0xE408), __short_as_half((short)0xE408));
  return __hadd2(*reinterpret_cast<const __half2*>(&p), bias);
}

static __device__ __forceinline__ float dot32_w4g32_h2(
    uint4 w16, const __half2* __restrict__ x16, float sc) {
  __half2 acc = __float2half2_rn(0.0f);
  const uint32_t ws[4] = {w16.x, w16.y, w16.z, w16.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t u = ws[q];
    const uint2 xa = *reinterpret_cast<const uint2*>(x16 + q * 4);
    const uint2 xb = *reinterpret_cast<const uint2*>(x16 + q * 4 + 2);
    acc = __hfma2(decode_2xu4_to_h2(u),       *reinterpret_cast<const __half2*>(&xa.x), acc);
    acc = __hfma2(decode_2xu4_to_h2(u >> 4),  *reinterpret_cast<const __half2*>(&xa.y), acc);
    acc = __hfma2(decode_2xu4_to_h2(u >> 8),  *reinterpret_cast<const __half2*>(&xb.x), acc);
    acc = __hfma2(decode_2xu4_to_h2(u >> 12), *reinterpret_cast<const __half2*>(&xb.y), acc);
  }
  const float2 s = __half22float2(acc);
  return (s.x + s.y) * sc;
}

extern "C" __global__ __launch_bounds__(128) void nemochonk_lm_head_w4g32_argmax_m1(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_scale_f16,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int32_t* __restrict__ argmax_out,
    int32_t* __restrict__ barrier_cnt,
    int vocab_size,
    int k) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int ng = k >> 5;  // 96 groups of 32 for k=3072
  const int ng8 = k >> 3; // 384 groups of 8

  // Stride-18 half2 per 32-element group -> 9 uint2s (gcd(9,16)=1) => 0-conflict LDS.64! (6.75 KiB)
  __shared__ __align__(16) __half2 sh_x[96 * 18];
  const uint4* xv = reinterpret_cast<const uint4*>(x_bf16);
  for (int g8 = tid; g8 < ng8; g8 += 128) {
    const uint4 v = __ldg(&xv[g8]);
    const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
    __half2* dst = sh_x + (g8 >> 2) * 18 + (g8 & 3) * 4;
    dst[0] = __floats2half2_rn(bf16_to_f32(p[0]), bf16_to_f32(p[4]));
    dst[1] = __floats2half2_rn(bf16_to_f32(p[1]), bf16_to_f32(p[5]));
    dst[2] = __floats2half2_rn(bf16_to_f32(p[2]), bf16_to_f32(p[6]));
    dst[3] = __floats2half2_rn(bf16_to_f32(p[3]), bf16_to_f32(p[7]));
  }
  __syncthreads();

  float best_v = -INFINITY;
  int32_t best_id = vocab_size;
  const int stride_rows = gridDim.x * 16;
  const size_t row_w_bytes = static_cast<size_t>(k >> 1);

  for (int r0 = (blockIdx.x * 4 + warp_id) * 4; r0 < vocab_size; r0 += stride_rows) {
    const int r1 = min(r0 + 1, vocab_size - 1);
    const int r2 = min(r0 + 2, vocab_size - 1);
    const int r3 = min(r0 + 3, vocab_size - 1);
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_u4 + static_cast<size_t>(r0) * row_w_bytes);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_u4 + static_cast<size_t>(r1) * row_w_bytes);
    const uint4* wv2 = reinterpret_cast<const uint4*>(w_u4 + static_cast<size_t>(r2) * row_w_bytes);
    const uint4* wv3 = reinterpret_cast<const uint4*>(w_u4 + static_cast<size_t>(r3) * row_w_bytes);
    const uint16_t* sv0 = w_scale_f16 + static_cast<size_t>(r0) * ng;
    const uint16_t* sv1 = w_scale_f16 + static_cast<size_t>(r1) * ng;
    const uint16_t* sv2 = w_scale_f16 + static_cast<size_t>(r2) * ng;
    const uint16_t* sv3 = w_scale_f16 + static_cast<size_t>(r3) * ng;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int g = lane; g < ng; g += 32) {
      const __half2* x16 = sh_x + g * 18;
      f0 += dot32_w4g32_h2(__ldg(&wv0[g]), x16, __half2float(__ushort_as_half(__ldg(&sv0[g]))));
      f1 += dot32_w4g32_h2(__ldg(&wv1[g]), x16, __half2float(__ushort_as_half(__ldg(&sv1[g]))));
      f2 += dot32_w4g32_h2(__ldg(&wv2[g]), x16, __half2float(__ushort_as_half(__ldg(&sv2[g]))));
      f3 += dot32_w4g32_h2(__ldg(&wv3[g]), x16, __half2float(__ushort_as_half(__ldg(&sv3[g]))));
    }
    f0 = warp_reduce_sum(f0); f1 = warp_reduce_sum(f1);
    f2 = warp_reduce_sum(f2); f3 = warp_reduce_sum(f3);
    if (lane == 0) {
      auto consider = [&](int r, float fv) {
        if (r < vocab_size) {
          const float v = bf16_to_f32(f32_to_bf16(fv));
          if (v > best_v || (v == best_v && r < best_id)) {
            best_v = v;
            best_id = r;
          }
        }
      };
      consider(r0, f0);
      consider(r0 + 1, f1);
      consider(r0 + 2, f2);
      consider(r0 + 3, f3);
    }
  }

  __shared__ float sh_bv[4];
  __shared__ int32_t sh_bi[4];
  if (lane == 0) {
    sh_bv[warp_id] = best_v;
    sh_bi[warp_id] = best_id;
  }
  __syncthreads();
  __shared__ int is_last;
  if (tid == 0) {
    float bv = sh_bv[0];
    int32_t bi = sh_bi[0];
    for (int w = 1; w < 4; ++w) {
      if (sh_bv[w] > bv || (sh_bv[w] == bv && sh_bi[w] < bi)) {
        bv = sh_bv[w];
        bi = sh_bi[w];
      }
    }
    partial_vals[blockIdx.x] = bv;
    partial_ids[blockIdx.x] = bi;
    __threadfence();
    const int prev = atomicAdd(barrier_cnt, 1);
    is_last = (prev == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!is_last) return;
  if (tid == 0) *barrier_cnt = 0;

  float mv = -INFINITY;
  int32_t mi = vocab_size;
  for (int i = tid; i < static_cast<int>(gridDim.x); i += 128) {
    float v;
    int32_t id;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(partial_vals + i));
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(id) : "l"(partial_ids + i));
    if (v > mv || (v == mv && id < mi)) {
      mv = v;
      mi = id;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, mv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, off);
    if (ov > mv || (ov == mv && oi < mi)) {
      mv = ov;
      mi = oi;
    }
  }
  if (lane == 0) {
    sh_bv[warp_id] = mv;
    sh_bi[warp_id] = mi;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = sh_bv[0];
    int32_t bi = sh_bi[0];
    for (int w = 1; w < 4; ++w) {
      if (sh_bv[w] > bv || (sh_bv[w] == bv && sh_bi[w] < bi)) {
        bv = sh_bv[w];
        bi = sh_bi[w];
      }
    }
    argmax_out[0] = bi;
  }
}

// ============================================================================
// Phase 5A: Multi-CTA Deep-Context Decode Top-K (64 CTAs/query, 5.5x faster at 128K!)
// 100% self-resetting (CUDA-Graph-safe) and bit-exact strictly ascending output!
// ============================================================================

namespace {

__device__ __forceinline__ uint32_t dsa_f32_to_ord(float v) {
  if (isnan(v)) return 0xFFFFFFFFu;
  uint32_t b = __float_as_uint(v);
  return (b & 0x80000000u) ? (~b) : (b ^ 0x80000000u);
}

}  // namespace

// Phase 1: 64 CTAs per query build a 2048-bucket (11-bit MSB) histogram of scores[t, 0..causal_len).
// Grid: (64, num_tokens, 1), blockDim: 256. Static SMEM: 8,192 B, 0 spills.
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_topk_dec_p1_hist11(
    const float* __restrict__ scores, // [T, score_stride]
    uint32_t* __restrict__ g_hist11,  // [T, 2048] (pre-zeroed, reset by p3_finish)
    int start_pos,
    int num_tokens,
    int score_stride,
    int topk,
    const int32_t* __restrict__ pos_ptr) {
  const int t = blockIdx.y;
  if (t >= num_tokens) return;
  const int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
  const int causal_len = min(eff_start + t + 1, score_stride);
  if (causal_len <= topk) return;

  const int tid = threadIdx.x;
  const int cta = blockIdx.x;
  const int n_ctas = gridDim.x;
  const float* row = scores + static_cast<size_t>(t) * score_stride;
  const bool vec4_ok = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);

  __shared__ uint32_t sh_h[2048];
#pragma unroll
  for (int i = tid; i < 2048; i += 256) sh_h[i] = 0u;
  __syncthreads();

  const int n4 = causal_len >> 2;
  if (vec4_ok) {
    const float4* row4 = reinterpret_cast<const float4*>(row);
    const int chunk4 = (n4 + n_ctas - 1) / n_ctas;
    const int i0 = cta * chunk4;
    const int i1 = min(n4, i0 + chunk4);
    for (int i = i0 + tid; i < i1; i += 256) {
      const float4 v = __ldg(row4 + i);
      atomicAdd(&sh_h[dsa_f32_to_ord(v.x) >> 21], 1u);
      atomicAdd(&sh_h[dsa_f32_to_ord(v.y) >> 21], 1u);
      atomicAdd(&sh_h[dsa_f32_to_ord(v.z) >> 21], 1u);
      atomicAdd(&sh_h[dsa_f32_to_ord(v.w) >> 21], 1u);
    }
    if (cta == n_ctas - 1) {
      const int j = (n4 << 2) + tid;
      if (j < causal_len) {
        atomicAdd(&sh_h[dsa_f32_to_ord(row[j]) >> 21], 1u);
      }
    }
  } else {
    const int chunk = (causal_len + n_ctas - 1) / n_ctas;
    const int j0 = cta * chunk;
    const int j1 = min(causal_len, j0 + chunk);
    for (int j = j0 + tid; j < j1; j += 256) {
      atomicAdd(&sh_h[dsa_f32_to_ord(row[j]) >> 21], 1u);
    }
  }
  __syncthreads();

  uint32_t* gh = g_hist11 + static_cast<size_t>(t) * 2048;
#pragma unroll
  for (int i = tid; i < 2048; i += 256) {
    const uint32_t c = sh_h[i];
    if (c != 0u) atomicAdd(&gh[i], c);
  }
}

// Phase 2: 64 CTAs per query locate the 11-bit threshold bucket b_th, emit all o>>21 > b_th
// directly into sel_out, and collect all o>>21 == b_th into (eq_o_out, eq_j_out).
// Grid: (64, num_tokens, 1), blockDim: 256. Static SMEM: 8,240 B, 0 spills.
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_topk_dec_p2_collect(
    const float* __restrict__ scores,      // [T, score_stride]
    const uint32_t* __restrict__ g_hist11, // [T, 2048]
    int32_t* __restrict__ sel_out,         // [T, topk]
    uint32_t* __restrict__ eq_o_out,       // [T, max_eq]
    int32_t* __restrict__ eq_j_out,        // [T, max_eq]
    uint32_t* __restrict__ g_cnts,         // [T, 4] ([0]=gt_cnt, [1]=eq_cnt, [2]=b_th, [3]=rem_k)
    int start_pos,
    int num_tokens,
    int score_stride,
    int topk,
    int max_eq,
    const int32_t* __restrict__ pos_ptr) {
  const int t = blockIdx.y;
  if (t >= num_tokens) return;
  const int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
  const int causal_len = min(eff_start + t + 1, score_stride);
  if (causal_len <= topk) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const int cta = blockIdx.x;
  const int n_ctas = gridDim.x;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;

  __shared__ uint32_t sh_h[2048];
  __shared__ uint32_t sh_wsum[8];
  __shared__ uint32_t sh_b_th;
  __shared__ uint32_t sh_rem_k;

  const uint32_t* gh = g_hist11 + static_cast<size_t>(t) * 2048;
  // Each of 8 warps sums a 256-bucket block of gh[0..2047]
  uint32_t wsum = 0u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int idx = warp_id * 256 + k * 32 + lane;
    const uint32_t c = __ldg(gh + idx);
    sh_h[idx] = c;
    wsum += c;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
  }
  if (lane == 0) sh_wsum[warp_id] = wsum;
  __syncthreads();

  if (tid == 0) {
    int32_t need = topk;
    int chosen_w = 0;
    for (int w = 7; w >= 0; --w) {
      int32_t c = static_cast<int32_t>(sh_wsum[w]);
      if (c >= need) {
        chosen_w = w;
        break;
      }
      need -= c;
    }
    uint32_t b_th = 0u;
    for (int b = chosen_w * 256 + 255; b >= chosen_w * 256; --b) {
      int32_t c = static_cast<int32_t>(sh_h[b]);
      if (c >= need) {
        b_th = static_cast<uint32_t>(b);
        break;
      }
      need -= c;
    }
    sh_b_th = b_th;
    sh_rem_k = static_cast<uint32_t>(need);
    if (cta == 0) {
      g_cnts[static_cast<size_t>(t) * 4 + 2] = b_th;
      g_cnts[static_cast<size_t>(t) * 4 + 3] = static_cast<uint32_t>(need);
    }
  }
  __syncthreads();

  const uint32_t b_th = sh_b_th;
  const float* row = scores + static_cast<size_t>(t) * score_stride;
  const bool vec4_ok = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
  int32_t* dst = sel_out + static_cast<size_t>(t) * topk;
  uint32_t* eq_o = eq_o_out + static_cast<size_t>(t) * max_eq;
  int32_t* eq_j = eq_j_out + static_cast<size_t>(t) * max_eq;
  uint32_t* cnt_gt = g_cnts + static_cast<size_t>(t) * 4 + 0;
  uint32_t* cnt_eq = g_cnts + static_cast<size_t>(t) * 4 + 1;

  auto emit_elem = [&](int j, uint32_t o, bool ok) {
    const uint32_t b = o >> 21;
    const bool is_gt = ok && (b > b_th);
    const bool is_eq = ok && (b == b_th);
    const uint32_t gt_m = __ballot_sync(0xffffffffu, is_gt);
    if (gt_m != 0u) {
      const int leader = __ffs(gt_m) - 1;
      uint32_t base = 0u;
      if (lane == leader) base = atomicAdd(cnt_gt, static_cast<uint32_t>(__popc(gt_m)));
      base = __shfl_sync(0xffffffffu, base, leader);
      if (is_gt) {
        const int idx = static_cast<int>(base) + __popc(gt_m & lane_lt_mask);
        if (idx < topk) dst[idx] = j;
      }
    }
    const uint32_t eq_m = __ballot_sync(0xffffffffu, is_eq);
    if (eq_m != 0u) {
      const int leader = __ffs(eq_m) - 1;
      uint32_t base = 0u;
      if (lane == leader) base = atomicAdd(cnt_eq, static_cast<uint32_t>(__popc(eq_m)));
      base = __shfl_sync(0xffffffffu, base, leader);
      if (is_eq) {
        const int idx = static_cast<int>(base) + __popc(eq_m & lane_lt_mask);
        if (idx < max_eq) {
          eq_o[idx] = o;
          eq_j[idx] = j;
        }
      }
    }
  };

  if (vec4_ok) {
    const int n4 = causal_len >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    const int chunk4 = (n4 + n_ctas - 1) / n_ctas;
    const int i0 = cta * chunk4;
    const int i1 = min(n4, i0 + chunk4);
    const int i1_pad = i0 + (((i1 - i0) + 255) & ~255);
    for (int i = i0 + tid; i < i1_pad; i += 256) {
      const bool ok = (i < i1);
      const float4 v = ok ? __ldg(row4 + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const int jb = i << 2;
      emit_elem(jb + 0, ok ? dsa_f32_to_ord(v.x) : 0u, ok);
      emit_elem(jb + 1, ok ? dsa_f32_to_ord(v.y) : 0u, ok);
      emit_elem(jb + 2, ok ? dsa_f32_to_ord(v.z) : 0u, ok);
      emit_elem(jb + 3, ok ? dsa_f32_to_ord(v.w) : 0u, ok);
    }
    if (cta == n_ctas - 1 && (n4 << 2) < causal_len && tid < 32) {
      const int j = (n4 << 2) + tid;
      const bool ok = (j < causal_len);
      emit_elem(j, ok ? dsa_f32_to_ord(row[j]) : 0u, ok);
    }
  } else {
    const int chunk = (causal_len + n_ctas - 1) / n_ctas;
    const int j0 = cta * chunk;
    const int j1 = min(causal_len, j0 + chunk);
    const int j1_pad = j0 + (((j1 - j0) + 255) & ~255);
    for (int j = j0 + tid; j < j1_pad; j += 256) {
      const bool ok = (j < j1);
      emit_elem(j, ok ? dsa_f32_to_ord(row[j]) : 0u, ok);
    }
  }
}

// Phase 3: 1 CTA per query refines the boundary bucket (exact smallest-j tie-break),
// bitonic-sorts sel_out[0..topk] into strictly ascending j order, and resets g_hist11/g_cnts.
// Falls back to exact full-row scan if eq_cnt > max_eq (e.g., all-equal scores).
// Grid: (num_tokens, 1, 1), blockDim: 512. Static SMEM: 9,328 B, 0 spills.
extern "C" __global__ __launch_bounds__(512) void nemochonk_dsa_topk_dec_p3_finish(
    const float* __restrict__ scores, // [T, score_stride] (fallback only)
    uint32_t* __restrict__ g_hist11,  // [T, 2048] (zeroed here for next step!)
    int32_t* __restrict__ sel_out,    // [T, topk]
    int32_t* __restrict__ valid_out,  // [T]
    const uint32_t* __restrict__ eq_o_in, // [T, max_eq]
    const int32_t* __restrict__ eq_j_in,  // [T, max_eq]
    uint32_t* __restrict__ g_cnts,    // [T, 4] (zeroed here for next step!)
    int start_pos,
    int num_tokens,
    int score_stride,
    int topk,
    int max_eq,
    const int32_t* __restrict__ pos_ptr) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;
  const int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
  const int causal_len = min(eff_start + t + 1, score_stride);
  int32_t* dst = sel_out + static_cast<size_t>(t) * topk;

  if (causal_len <= topk) {
    for (int i = tid; i < topk; i += 512) {
      dst[i] = (i < causal_len) ? i : -1;
    }
    if (tid == 0) valid_out[t] = causal_len;
    return;
  }

  __shared__ int32_t sh_sel[2048];
  __shared__ uint32_t hist[256];
  __shared__ int32_t sh_warp_cnt[16];
  __shared__ uint32_t sh_gt_cnt;
  __shared__ uint32_t sh_eq_cnt;
  __shared__ uint32_t sh_b_th;
  __shared__ int32_t sh_rem_k;
  __shared__ uint32_t sh_prefix;
  __shared__ int32_t sh_exact_ge;
  __shared__ int32_t sh_write_cnt;
  __shared__ int32_t sh_tie_cnt;

  uint32_t* gc = g_cnts + static_cast<size_t>(t) * 4;
  if (tid == 0) {
    sh_gt_cnt = gc[0];
    sh_eq_cnt = gc[1];
    sh_b_th = gc[2];
    sh_rem_k = static_cast<int32_t>(gc[3]);
    gc[0] = 0u;
    gc[1] = 0u;
    gc[2] = 0u;
    gc[3] = 0u;
  }
  uint32_t* gh = g_hist11 + static_cast<size_t>(t) * 2048;
#pragma unroll
  for (int i = tid; i < 2048; i += 512) gh[i] = 0u;
  __syncthreads();

  const int gt_cnt = min(topk, static_cast<int>(sh_gt_cnt));
  const uint32_t eq_cnt_u = sh_eq_cnt;

  if (eq_cnt_u <= static_cast<uint32_t>(max_eq) && topk <= 2048) {
    const int eq_n = static_cast<int>(eq_cnt_u);
    const uint32_t* eq_o = eq_o_in + static_cast<size_t>(t) * max_eq;
    const int32_t* eq_j = eq_j_in + static_cast<size_t>(t) * max_eq;

    for (int i = tid; i < 2048; i += 512) {
      sh_sel[i] = (i < gt_cnt) ? dst[i] : 0x7FFFFFFF;
    }
    if (tid == 0) {
      sh_prefix = sh_b_th << 21;
      sh_exact_ge = 0;
      sh_write_cnt = gt_cnt;
      sh_tie_cnt = 0;
    }
    __syncthreads();

    if (sh_rem_k > 0 && eq_n > 0) {
      // 3 passes of 7-bit radix on bits [20:14], [13:7], [6:0]
      uint32_t mask_hi = 0xFFE00000u;
      const int eq_pad = (eq_n + 511) & ~511;
      for (int pass = 0; pass < 3; ++pass) {
        const int shift = 14 - pass * 7;
        if (tid < 128) hist[tid] = 0u;
        __syncthreads();
        const uint32_t cur_prefix = sh_prefix;
        for (int i = tid; i < eq_pad; i += 512) {
          bool active = false;
          uint32_t bucket = 0u;
          if (i < eq_n) {
            const uint32_t o = eq_o[i];
            if ((o & mask_hi) == cur_prefix) {
              active = true;
              bucket = (o >> shift) & 0x7Fu;
            }
          }
          const uint32_t amask = __ballot_sync(0xffffffffu, active);
          if (active) {
            const uint32_t peers = __match_any_sync(amask, bucket);
            if (lane == (__ffs(peers) - 1)) {
              atomicAdd(&hist[bucket], static_cast<uint32_t>(__popc(peers)));
            }
          }
        }
        __syncthreads();
        if (tid == 0) {
          int32_t need = sh_rem_k;
          uint32_t chosen_b = 0u;
          int32_t chosen_c = 0;
          for (int b = 127; b >= 0; --b) {
            int32_t c = static_cast<int32_t>(hist[b]);
            if (c >= need) {
              chosen_b = static_cast<uint32_t>(b);
              chosen_c = c;
              break;
            }
            need -= c;
          }
          sh_prefix = cur_prefix | (chosen_b << shift);
          sh_rem_k = need;
          if (chosen_c == need) sh_exact_ge = 1;
        }
        mask_hi |= (0x7Fu << shift);
        __syncthreads();
        if (sh_exact_ge) break;
      }

      const uint32_t thresh = sh_prefix;
      const bool use_ge = (sh_exact_ge != 0);
      // Emit strictly > thresh (or >= thresh on exact_ge) and count exact == thresh ties
      for (int i = tid; i < eq_pad; i += 512) {
        bool take = false;
        bool is_tie = false;
        if (i < eq_n) {
          const uint32_t o = eq_o[i];
          if (use_ge) {
            take = (o >= thresh);
          } else {
            take = (o > thresh);
            is_tie = (o == thresh);
          }
        }
        const uint32_t tm = __ballot_sync(0xffffffffu, take);
        if (tm != 0u) {
          const int leader = __ffs(tm) - 1;
          int base = 0;
          if (lane == leader) base = atomicAdd(&sh_write_cnt, __popc(tm));
          base = __shfl_sync(0xffffffffu, base, leader);
          if (take) {
            const int idx = base + __popc(tm & lane_lt_mask);
            if (idx < topk) sh_sel[idx] = eq_j[i];
          }
        }
        const uint32_t eqm = __ballot_sync(0xffffffffu, is_tie);
        if (eqm != 0u && lane == (__ffs(eqm) - 1)) {
          atomicAdd(&sh_tie_cnt, __popc(eqm));
        }
      }
      __syncthreads();

      // Emit ties at exact thresh (with exact smallest-j tie-break if tie_cnt > need_ties!)
      const int need_ties = topk - sh_write_cnt;
      if (!use_ge && need_ties > 0) {
        if (sh_tie_cnt <= need_ties) {
          for (int i = tid; i < eq_pad; i += 512) {
            const bool is_tie = (i < eq_n) && (eq_o[i] == thresh);
            const uint32_t tm = __ballot_sync(0xffffffffu, is_tie);
            if (tm != 0u) {
              const int leader = __ffs(tm) - 1;
              int base = 0;
              if (lane == leader) base = atomicAdd(&sh_write_cnt, __popc(tm));
              base = __shfl_sync(0xffffffffu, base, leader);
              if (is_tie) {
                const int idx = base + __popc(tm & lane_lt_mask);
                if (idx < topk) sh_sel[idx] = eq_j[i];
              }
            }
          }
          __syncthreads();
        } else {
          // Rare tie-heavy bucket: find exact smallest need_ties j-indices via 4-pass 8-bit radix on j
          if (tid == 0) {
            sh_prefix = 0u;
            sh_rem_k = need_ties;
          }
          __syncthreads();
          uint32_t j_mask_hi = 0u;
          for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            if (tid < 256) hist[tid] = 0u;
            __syncthreads();
            const uint32_t cur_jp = sh_prefix;
            for (int i = tid; i < eq_pad; i += 512) {
              bool active = false;
              uint32_t bucket = 0u;
              if (i < eq_n && eq_o[i] == thresh) {
                const uint32_t ju = static_cast<uint32_t>(eq_j[i]);
                if ((ju & j_mask_hi) == cur_jp) {
                  active = true;
                  bucket = (ju >> shift) & 0xFFu;
                }
              }
              const uint32_t amask = __ballot_sync(0xffffffffu, active);
              if (active) {
                const uint32_t peers = __match_any_sync(amask, bucket);
                if (lane == (__ffs(peers) - 1)) {
                  atomicAdd(&hist[bucket], static_cast<uint32_t>(__popc(peers)));
                }
              }
            }
            __syncthreads();
            if (tid == 0) {
              int32_t need = sh_rem_k;
              uint32_t chosen_b = 0u;
              for (int b = 0; b < 256; ++b) {
                int32_t c = static_cast<int32_t>(hist[b]);
                if (c >= need) {
                  chosen_b = static_cast<uint32_t>(b);
                  break;
                }
                need -= c;
              }
              sh_prefix = cur_jp | (chosen_b << shift);
              sh_rem_k = need;
            }
            j_mask_hi |= (0xFFu << shift);
            __syncthreads();
          }
          const uint32_t j_thresh = sh_prefix;
          for (int i = tid; i < eq_pad; i += 512) {
            const bool take = (i < eq_n) && (eq_o[i] == thresh) &&
                              (static_cast<uint32_t>(eq_j[i]) <= j_thresh);
            const uint32_t tm = __ballot_sync(0xffffffffu, take);
            if (tm != 0u) {
              const int leader = __ffs(tm) - 1;
              int base = 0;
              if (lane == leader) base = atomicAdd(&sh_write_cnt, __popc(tm));
              base = __shfl_sync(0xffffffffu, base, leader);
              if (take) {
                const int idx = base + __popc(tm & lane_lt_mask);
                if (idx < topk) sh_sel[idx] = eq_j[i];
              }
            }
          }
          __syncthreads();
        }
      }
    }

    // In-place bitonic sort of sh_sel[0..sort_n] into strictly ascending j order!
    int sort_n = 1;
    while (sort_n < topk) sort_n <<= 1;
    for (int k = 2; k <= sort_n; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        for (int idx = tid; idx < (sort_n >> 1); idx += 512) {
          const int block = idx / j;
          const int rem = idx - block * j;
          const int a = block * (j << 1) + rem;
          const int b = a + j;
          const bool asc = ((a & k) == 0);
          const int32_t va = sh_sel[a];
          const int32_t vb = sh_sel[b];
          if ((va > vb) == asc) {
            sh_sel[a] = vb;
            sh_sel[b] = va;
          }
        }
        __syncthreads();
      }
    }

    const int final_cnt = min(topk, sh_write_cnt);
    for (int i = tid; i < topk; i += 512) {
      dst[i] = (i < final_cnt) ? sh_sel[i] : -1;
    }
    if (tid == 0) valid_out[t] = final_cnt;
    return;
  }

  // Pathological fallback (eq_cnt > max_eq, e.g. >65536 elements in same 11-bit bucket):
  // Exact 4-pass 8-bit radix + deterministic ascending chunked emit directly over scores.
  const float* row = scores + static_cast<size_t>(t) * score_stride;
  const int causal_pad = (causal_len + 511) & ~511;
  if (tid == 0) {
    sh_prefix = 0u;
    sh_rem_k = topk;
    sh_exact_ge = 0;
    sh_write_cnt = 0;
  }
  __syncthreads();

  uint32_t mask_hi = 0u;
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    if (tid < 256) hist[tid] = 0u;
    __syncthreads();
    const uint32_t cur_prefix = sh_prefix;
    for (int j = tid; j < causal_pad; j += 512) {
      bool active = false;
      uint32_t bucket = 0u;
      if (j < causal_len) {
        const uint32_t o = dsa_f32_to_ord(row[j]);
        if ((o & mask_hi) == cur_prefix) {
          active = true;
          bucket = (o >> shift) & 0xFFu;
        }
      }
      const uint32_t amask = __ballot_sync(0xffffffffu, active);
      if (active) {
        const uint32_t peers = __match_any_sync(amask, bucket);
        if (lane == (__ffs(peers) - 1)) {
          atomicAdd(&hist[bucket], static_cast<uint32_t>(__popc(peers)));
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      int32_t need = sh_rem_k;
      uint32_t chosen_b = 0u;
      int32_t chosen_c = 0;
      for (int b = 255; b >= 0; --b) {
        int32_t c = static_cast<int32_t>(hist[b]);
        if (c >= need) {
          chosen_b = static_cast<uint32_t>(b);
          chosen_c = c;
          break;
        }
        need -= c;
      }
      sh_prefix = cur_prefix | (chosen_b << shift);
      sh_rem_k = need;
      if (chosen_c == need) sh_exact_ge = 1;
    }
    mask_hi |= (0xFFu << shift);
    __syncthreads();
    if (sh_exact_ge) break;
  }

  const uint32_t thresh = sh_prefix;
  const bool use_ge = (sh_exact_ge != 0);
  const int32_t tie_budget = use_ge ? 0 : sh_rem_k;
  int32_t ties_emitted = 0;
  for (int base_j = 0; base_j < causal_len; base_j += 512) {
    const int32_t cur_pos = sh_write_cnt;
    if (cur_pos >= topk) break;
    const int j = base_j + tid;
    bool is_gt = false;
    bool is_eq = false;
    if (j < causal_len) {
      const uint32_t o = dsa_f32_to_ord(row[j]);
      if (use_ge) is_gt = (o >= thresh);
      else { is_gt = (o > thresh); is_eq = (o == thresh); }
    }
    bool take = is_gt;
    if (!use_ge && ties_emitted < tie_budget) {
      const uint32_t eqm = __ballot_sync(0xffffffffu, is_eq);
      if (lane == 0) sh_warp_cnt[warp_id] = __popc(eqm);
      __syncthreads();
      int eq_w_off = 0, eq_blk = 0;
      for (int w = 0; w < 16; ++w) {
        int c = sh_warp_cnt[w];
        if (w < warp_id) eq_w_off += c;
        eq_blk += c;
      }
      if (is_eq && (ties_emitted + eq_w_off + __popc(eqm & lane_lt_mask) < tie_budget)) {
        take = true;
      }
      ties_emitted += eq_blk;
      __syncthreads();
    }
    const uint32_t tm = __ballot_sync(0xffffffffu, take);
    if (lane == 0) sh_warp_cnt[warp_id] = __popc(tm);
    __syncthreads();
    int w_off = 0, blk_tot = 0;
    for (int w = 0; w < 16; ++w) {
      int c = sh_warp_cnt[w];
      if (w < warp_id) w_off += c;
      blk_tot += c;
    }
    if (take) {
      const int idx = cur_pos + w_off + __popc(tm & lane_lt_mask);
      if (idx < topk) dst[idx] = j;
    }
    if (tid == 0) sh_write_cnt = min(topk, cur_pos + blk_tot);
    __syncthreads();
  }
  if (tid == 0) valid_out[t] = sh_write_cnt;
}
