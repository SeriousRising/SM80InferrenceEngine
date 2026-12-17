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
    const uint16_t* __restrict__ x,      // [T, D]
    const uint16_t* __restrict__ weight, // [D]
    const uint16_t* __restrict__ bias,   // [D]
    uint16_t* __restrict__ out,          // [T, D]
    int num_tokens,
    int dim,
    float eps) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x;
  const uint16_t* row = x + static_cast<size_t>(t) * dim;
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
  const int row = blockIdx.x * 4 + warp_id;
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
  const int row = blockIdx.x * 4 + warp_id;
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
    float* __restrict__ snap_ssm_out) {
  const int head = blockIdx.x;
  const int v_tile = blockIdx.y; // 0..3 -> 16 v_rows per CTA
  if (head >= n_heads) return;

  const int warp_id = threadIdx.x >> 5; // 0..3
  const int lane = threadIdx.x & 31;    // 0..31 -> covers 4 k indices: lane + {0,32,64,96}
  const int v_base = v_tile * 16 + warp_id * 4;

  constexpr int DK = 128;
  constexpr int DV = 64;
  constexpr int HU = 3;
  const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

  const float a_exp = __expf(bf16_to_f32(a_log[head]));
  const float bias_h = bf16_to_f32(dt_bias[head]);

  // Keep 4 rows of S[head, v_base + r, lane + {0,32,64,96}] in registers (16 floats/thread)!
  float s_reg[4][4];
  float* s_head = ssm_state + static_cast<size_t>(head) * DV * DK;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float* s_row = s_head + static_cast<size_t>(v_base + r) * DK;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      s_reg[r][c] = s_row[lane + c * 32];
    }
  }

  __shared__ float sh_q[DK];
  __shared__ float sh_k[HU][DK];
  __shared__ float sh_beta[HU];
  __shared__ float sh_alpha;

  for (int t = 0; t < num_tokens; ++t) {
    // Load and L2-normalize q and k[0..2] into shared memory
    const uint16_t* qt = q_in + (static_cast<size_t>(t) * n_heads + head) * DK;
    const uint16_t* kt = k_in + (static_cast<size_t>(t) * n_heads + head) * (HU * DK);
    const uint16_t* vt = v_in + (static_cast<size_t>(t) * n_heads + head) * (HU * DV);
    const uint16_t* bt = beta_in + (static_cast<size_t>(t) * n_heads + head) * HU;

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
        float xg = bf16_to_f32(dec_in[static_cast<size_t>(t) * n_heads + head]) + bias_h;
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
    const uint16_t* __restrict__ gate_in,   // [T, 24, 64]
    const uint16_t* __restrict__ norm_w,    // [24, 64]
    uint16_t* __restrict__ out,             // [T, 24, 64]
    int num_tokens,
    int n_heads,
    float eps) {
  const int t = blockIdx.y;
  const int h = blockIdx.x;
  const int d = threadIdx.x; // 0..63
  if (t >= num_tokens || h >= n_heads || d >= 64) return;

  const size_t idx = (static_cast<size_t>(t) * n_heads + h) * 64 + d;
  const float u = bf16_to_f32(y_in[idx]) * silu_f32(bf16_to_f32(gate_in[idx]));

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
    const int32_t* __restrict__ pos_ptr) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x; // 0..255
  const int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
  const int pos = eff_start + t;

  // 1. Quantize K[256] and V[256] in 4 groups of 128 (2 warps each = 4 warps total? Actually tid 0..127 and 128..255)
  // Group 0: K[0..127] (tid 0..127), Group 1: K[128..255] (tid 128..255)
  const float k_val = bf16_to_f32(k_in[static_cast<size_t>(t) * 256 + tid]);
  const float v_val = bf16_to_f32(v_in[static_cast<size_t>(t) * 256 + tid]);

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
        ? bf16_to_f32(idx_q_in[(static_cast<size_t>(t) * 4 + h) * 128 + tid])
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
            bf16_to_f32(idx_w_in[static_cast<size_t>(t) * 4 + h]) * iq_scale * IDX_W_SCALE;
      }
    }
  }
}

// MTP layer variant: BF16 KV cache (1024 B/tok: K[256] BF16 + V[256] BF16) + FP8 Indexer (132 B/tok).
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_write_bf16_kv_and_idx(
    const uint16_t* __restrict__ k_in,       // [T, 256]
    const uint16_t* __restrict__ v_in,       // [T, 256]
    const uint16_t* __restrict__ idx_k_in,   // [T, 128]
    const uint16_t* __restrict__ idx_q_in,   // [T, 4, 128]
    const uint16_t* __restrict__ idx_w_in,   // [T, 4]
    uint16_t* __restrict__ kv_cache_bf16,    // [max_ctx, 512] (K[256] | V[256])
    uint8_t* __restrict__ idx_k_cache_fp8,   // [max_ctx, 132]
    uint8_t* __restrict__ idx_q_fp8_out,     // [T, 4, 128]
    float* __restrict__ idx_w_eff_out,       // [T, 4]
    int start_pos,
    int num_tokens,
    const int32_t* __restrict__ pos_ptr) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x;
  const int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
  const int pos = eff_start + t;

  uint16_t* kv_row = kv_cache_bf16 + static_cast<size_t>(pos) * 512;
  kv_row[tid] = k_in[static_cast<size_t>(t) * 256 + tid];
  kv_row[256 + tid] = v_in[static_cast<size_t>(t) * 256 + tid];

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
        ? bf16_to_f32(idx_q_in[(static_cast<size_t>(t) * 4 + h) * 128 + tid])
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
            bf16_to_f32(idx_w_in[static_cast<size_t>(t) * 4 + h]) * iq_scale * IDX_W_SCALE;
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

// Fast radix-bucket threshold + exact deterministic top-k (k <= 2048) selection per token.
// Grid: (num_tokens, 1), blockDim: 256.
// When causal_len <= topk: directly emits [0..causal_len-1] and pads with -1 in O(topk/256).
// When causal_len > topk: 4-pass IEEE-ordered uint32 histogram finds exact kth threshold in O(causal_len/256).
extern "C" __global__ __launch_bounds__(256) void nemochonk_dsa_indexer_topk(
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
  const int eff_start = (pos_ptr != nullptr) ? *pos_ptr : start_pos;
  const int causal_len = eff_start + t + 1;
  int32_t* dst = sel_out + static_cast<size_t>(t) * topk;

  if (causal_len <= topk) {
    for (int i = tid; i < topk; i += blockDim.x) {
      dst[i] = (i < causal_len) ? i : -1;
    }
    if (tid == 0) valid_out[t] = causal_len;
    return;
  }

  // Convert FP32 score to order-preserving uint32 (higher score -> higher uint32)
  auto f32_to_ord = [](float v) -> uint32_t {
    if (isnan(v)) return 0xFFFFFFFFu;
    uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? (~b) : (b ^ 0x80000000u);
  };

  const float* row = scores + static_cast<size_t>(t) * score_stride;
  // 4 passes of 8-bit radix histogram (256 buckets = 1 KiB SMEM!) to find exact 32-bit threshold!
  __shared__ uint32_t hist[256];
  __shared__ uint32_t prefix_val;
  __shared__ int32_t rem_k;
  __shared__ int32_t write_cnt;

  if (tid == 0) {
    prefix_val = 0u;
    rem_k = topk;
  }
  __syncthreads();

  uint32_t mask_hi = 0u;
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    hist[tid] = 0u;
    __syncthreads();
    const uint32_t cur_prefix = prefix_val;
    for (int j = tid; j < causal_len; j += blockDim.x) {
      uint32_t o = f32_to_ord(row[j]);
      if ((o & mask_hi) == cur_prefix) {
        atomicAdd(&hist[(o >> shift) & 0xFFu], 1u);
      }
    }
    __syncthreads();
    if (tid == 0) {
      int32_t need = rem_k;
      uint32_t chosen_bucket = 0u;
      for (int b = 255; b >= 0; --b) {
        int32_t c = static_cast<int32_t>(hist[b]);
        if (c >= need) {
          chosen_bucket = static_cast<uint32_t>(b);
          break;
        }
        need -= c;
      }
      prefix_val = cur_prefix | (chosen_bucket << shift);
      rem_k = need;
    }
    mask_hi |= (0xFFu << shift);
    __syncthreads();
  }

  const uint32_t thresh = prefix_val;
  if (tid == 0) write_cnt = 0;
  __syncthreads();

  // Pass 1: emit all strictly greater than thresh
  for (int j = tid; j < causal_len; j += blockDim.x) {
    if (f32_to_ord(row[j]) > thresh) {
      int32_t idx = atomicAdd(&write_cnt, 1);
      if (idx < topk) dst[idx] = j;
    }
  }
  __syncthreads();

  // Pass 2: emit exact ties (== thresh) deterministically in ascending index order via warp/block scan
  // Since write_cnt <= topk and we need (topk - write_cnt) ties:
  if (tid == 0) {
    int32_t pos = write_cnt;
    for (int j = 0; j < causal_len && pos < topk; ++j) {
      if (f32_to_ord(row[j]) == thresh) {
        dst[pos++] = j;
      }
    }
    valid_out[t] = pos;
  }
}

// Split-KV Sparse MQA (16 Q heads, 1 KV head, head_dim=256, NoPE).
// Supports both FP8 KV (528 B/tok, kv_is_fp8=1) and BF16 KV (1024 B/tok, kv_is_fp8=0).
// Grid: (n_heads=16, num_splits, num_tokens), blockDim: 128 (4 warps).
// Each CTA handles 1 (token, head, split): 128 threads hold 2 elements each of head_dim=256!
extern "C" __global__ __launch_bounds__(128) void nemochonk_dsa_mqa_splitkv(
    const uint16_t* __restrict__ q_in,       // [T, 16, 256]
    const uint8_t* __restrict__ kv_cache,    // [max_ctx, 528] if fp8 else [max_ctx, 1024]
    const int32_t* __restrict__ sel_indices, // [T, topk]
    const int32_t* __restrict__ valid_counts,// [T]
    float* __restrict__ partial_o,           // [T, 16, num_splits, 256]
    float* __restrict__ partial_lse,         // [T, 16, num_splits]
    int num_tokens,
    int n_heads,
    int topk,
    int num_splits,
    int kv_is_fp8) {
  const int head = blockIdx.x;
  const int split = blockIdx.y;
  const int t = blockIdx.z;
  if (head >= n_heads || split >= num_splits || t >= num_tokens) return;

  const int tid = threadIdx.x; // 0..127 -> handles d0 = tid (in 0..127) and d1 = tid + 128 (in 128..255)
  const int valid = valid_counts[t];
  const int chunk = (valid + num_splits - 1) / num_splits;
  const int s_begin = split * chunk;
  const int s_end = min(s_begin + chunk, valid);

  float* out_o = partial_o + (((static_cast<size_t>(t) * n_heads + head) * num_splits + split) * 256);
  float* out_lse = partial_lse + ((static_cast<size_t>(t) * n_heads + head) * num_splits + split);

  if (s_begin >= s_end) {
    out_o[tid] = 0.0f;
    out_o[tid + 128] = 0.0f;
    if (tid == 0) *out_lse = -INFINITY;
    return;
  }

  const uint16_t* q_row = q_in + (static_cast<size_t>(t) * n_heads + head) * 256;
  const float q0 = bf16_to_f32(q_row[tid]);
  const float q1 = bf16_to_f32(q_row[tid + 128]);
  constexpr float SM_SCALE = 0.0625f; // 1 / sqrt(256)

  const int32_t* sel = sel_indices + static_cast<size_t>(t) * topk;

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;

  __shared__ float w_sum0[4];
  __shared__ float w_sum1[4];

  for (int s = s_begin; s < s_end; ++s) {
    const int32_t pos = sel[s];
    if (pos < 0) continue;

    float k0, k1, v0, v1, sk0, sk1, sv0, sv1;
    if (kv_is_fp8) {
      const uint8_t* row = kv_cache + static_cast<size_t>(pos) * 528;
      const float* sc = reinterpret_cast<const float*>(row + 512);
      k0 = fp8_e4m3_to_f32(row[tid]);
      k1 = fp8_e4m3_to_f32(row[tid + 128]);
      v0 = fp8_e4m3_to_f32(row[256 + tid]);
      v1 = fp8_e4m3_to_f32(row[256 + tid + 128]);
      sk0 = sc[0];
      sk1 = sc[1];
      sv0 = sc[2];
      sv1 = sc[3];
    } else {
      const uint16_t* row = reinterpret_cast<const uint16_t*>(kv_cache) + static_cast<size_t>(pos) * 512;
      k0 = bf16_to_f32(row[tid]);
      k1 = bf16_to_f32(row[tid + 128]);
      v0 = bf16_to_f32(row[256 + tid]);
      v1 = bf16_to_f32(row[256 + tid + 128]);
      sk0 = 1.0f;
      sk1 = 1.0f;
      sv0 = 1.0f;
      sv1 = 1.0f;
    }

    float p0 = warp_reduce_sum(q0 * k0);
    float p1 = warp_reduce_sum(q1 * k1);
    if ((tid & 31) == 0) {
      w_sum0[tid >> 5] = p0;
      w_sum1[tid >> 5] = p1;
    }
    __syncthreads();
    const float dot0 = (w_sum0[0] + w_sum0[1] + w_sum0[2] + w_sum0[3]) * sk0;
    const float dot1 = (w_sum1[0] + w_sum1[1] + w_sum1[2] + w_sum1[3]) * sk1;
    const float logit = (dot0 + dot1) * SM_SCALE;

    const float m_new = fmaxf(m_i, logit);
    const float alpha = (m_i == -INFINITY) ? 0.0f : __expf(m_i - m_new);
    const float w = __expf(logit - m_new);
    l_i = l_i * alpha + w;
    acc0 = acc0 * alpha + w * sv0 * v0;
    acc1 = acc1 * alpha + w * sv1 * v1;
    m_i = m_new;
    __syncthreads();
  }

  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  out_o[tid] = acc0 * inv_l;
  out_o[tid + 128] = acc1 * inv_l;
  if (tid == 0) {
    *out_lse = (l_i > 0.0f) ? (m_i + logf(l_i)) : -INFINITY;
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
    float routed_scale) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x; // 0..255 -> 2 experts per thread for 512

  __shared__ float sh_key[512];
  __shared__ float sh_score[512];
  const float* row = logits + static_cast<size_t>(t) * num_experts;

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
    // Warp reduce max with lower-index tie-break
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
