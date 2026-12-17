// Native SM80 CUDA Pixtral Vision Encoder kernels for Mistral 5 NemoChonk Nano.
//
// Specs:
// - 30 layers, hidden_size=2048, intermediate_size=6144, 16 heads (head_dim=128)
// - patch_size=14, spatial_merge_size=2, max_image_size=1540 (max 110x110 patches)
// - Mistral-native INTERLEAVED 2D RoPE with asymmetric even/odd frequency split:
//     omega_h = freqs[0::2] on head channels 0..63, omega_w = freqs[1::2] on 64..127
// - Channel-major (F.unfold) 2x2 spatial patch_merger: [H_p*W_p, 2048] -> [(H_p/2)*(W_p/2), 8192]
// - GELU(approximate="tanh") in vision_language_adapter

#include <cuda_bf16.h>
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

}  // namespace

// Extract 14x14 patches from CHW float32 image [3, H_px, W_px] -> [H_p*W_p, 588] BF16
extern "C" __global__ __launch_bounds__(256) void nemochonk_vit_patchify_bf16(
    const float* __restrict__ img_chw, // [3, H_px, W_px]
    uint16_t* __restrict__ patches,    // [H_p * W_p, 588]
    int h_p,
    int w_p,
    int patch_size) {
  const int p_idx = blockIdx.y; // 0..H_p*W_p-1
  const int f_idx = blockIdx.x * blockDim.x + threadIdx.x; // 0..3*P*P-1
  const int feat_dim = 3 * patch_size * patch_size;
  if (p_idx >= h_p * w_p || f_idx >= feat_dim) return;

  const int pr = p_idx / w_p;
  const int pc = p_idx % w_p;
  const int pp = patch_size * patch_size;
  const int c = f_idx / pp;
  const int rem = f_idx % pp;
  const int kh = rem / patch_size;
  const int kw = rem % patch_size;

  const int h_px = h_p * patch_size;
  const int w_px = w_p * patch_size;
  const int y = pr * patch_size + kh;
  const int x = pc * patch_size + kw;
  const float val = img_chw[(static_cast<size_t>(c) * h_px + y) * w_px + x];
  patches[static_cast<size_t>(p_idx) * feat_dim + f_idx] = f32_to_bf16(val);
}

// Mistral-native INTERLEAVED 2D RoPE with asymmetric even/odd freq split (head_dim=128).
// Applies in-place to q [N, 16, 128] and k [N, 16, 128].
// Grid: (num_patches, n_heads=16), blockDim: 64 (1 pair (2p, 2p+1) per thread).
extern "C" __global__ __launch_bounds__(64) void nemochonk_vit_rope_interleaved_bf16(
    uint16_t* __restrict__ q,
    uint16_t* __restrict__ k,
    int h_p,
    int w_p,
    int n_heads,
    float rope_theta) {
  const int idx = blockIdx.x; // 0..h_p*w_p-1
  const int head = blockIdx.y;
  const int p = threadIdx.x; // 0..63 (pair index)
  if (idx >= h_p * w_p || head >= n_heads || p >= 64) return;

  const int r = idx / w_p;
  const int c = idx % w_p;
  float phi;
  if (p < 32) {
    // Even frequencies: omega_h[j] = theta^(-4j / 128)
    float freq = powf(rope_theta, -static_cast<float>(4 * p) * (1.0f / 128.0f));
    phi = static_cast<float>(r) * freq;
  } else {
    // Odd frequencies: omega_w[j] = theta^(-(4j + 2) / 128)
    int j = p - 32;
    float freq = powf(rope_theta, -static_cast<float>(4 * j + 2) * (1.0f / 128.0f));
    phi = static_cast<float>(c) * freq;
  }
  float cs, sn;
  __sincosf(phi, &sn, &cs);

  const size_t base = (static_cast<size_t>(idx) * n_heads + head) * 128 + 2 * p;
  const float q0 = bf16_to_f32(q[base]);
  const float q1 = bf16_to_f32(q[base + 1]);
  q[base] = f32_to_bf16(q0 * cs - q1 * sn);
  q[base + 1] = f32_to_bf16(q0 * sn + q1 * cs);

  const float k0 = bf16_to_f32(k[base]);
  const float k1 = bf16_to_f32(k[base + 1]);
  k[base] = f32_to_bf16(k0 * cs - k1 * sn);
  k[base + 1] = f32_to_bf16(k0 * sn + k1 * cs);
}

// Bidirectional single-image ViT Flash-style attention (16 heads, head_dim=128).
// Grid: (ceil(N/4), n_heads=16), blockDim: 128 (4 warps, 1 query token per warp).
// Each warp (32 lanes) owns 4 elements of head_dim=128 in registers -> 0 spills!
extern "C" __global__ __launch_bounds__(128) void nemochonk_vit_attn_bf16(
    const uint16_t* __restrict__ q, // [N, 16, 128]
    const uint16_t* __restrict__ k, // [N, 16, 128]
    const uint16_t* __restrict__ v, // [N, 16, 128]
    uint16_t* __restrict__ out,     // [N, 16, 128]
    int num_tokens,
    int n_heads) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qi = blockIdx.x * 4 + warp_id;
  const int head = blockIdx.y;
  if (head >= n_heads) return;

  constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)
  constexpr int TILE_K = 32;

  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
  if (qi < num_tokens) {
    const uint16_t* qr = q + (static_cast<size_t>(qi) * n_heads + head) * 128;
    q0 = bf16_to_f32(qr[lane]);
    q1 = bf16_to_f32(qr[lane + 32]);
    q2 = bf16_to_f32(qr[lane + 64]);
    q3 = bf16_to_f32(qr[lane + 96]);
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  // Tile K and V in SMEM: 32 tokens x 128 BF16 x 2 = 16 KiB
  __shared__ uint16_t sh_k[TILE_K][128];
  __shared__ uint16_t sh_v[TILE_K][128];

  for (int kb = 0; kb < num_tokens; kb += TILE_K) {
    const int tile_len = min(TILE_K, num_tokens - kb);
    // Cooperative load of K and V tiles (4096 uint16s / 128 threads = 32 elements/thread)
    for (int idx = threadIdx.x; idx < tile_len * 128; idx += 128) {
      int tk = idx >> 7;
      int d = idx & 127;
      size_t off = (static_cast<size_t>(kb + tk) * n_heads + head) * 128 + d;
      sh_k[tk][d] = k[off];
      sh_v[tk][d] = v[off];
    }
    __syncthreads();

    if (qi < num_tokens) {
      for (int tk = 0; tk < tile_len; ++tk) {
        float dot = q0 * bf16_to_f32(sh_k[tk][lane]) +
                    q1 * bf16_to_f32(sh_k[tk][lane + 32]) +
                    q2 * bf16_to_f32(sh_k[tk][lane + 64]) +
                    q3 * bf16_to_f32(sh_k[tk][lane + 96]);
        dot = warp_reduce_sum(dot) * SCALE;

        float m_new = fmaxf(m_i, dot);
        float alpha = (m_i == -INFINITY) ? 0.0f : __expf(m_i - m_new);
        float w = __expf(dot - m_new);
        l_i = l_i * alpha + w;
        o0 = o0 * alpha + w * bf16_to_f32(sh_v[tk][lane]);
        o1 = o1 * alpha + w * bf16_to_f32(sh_v[tk][lane + 32]);
        o2 = o2 * alpha + w * bf16_to_f32(sh_v[tk][lane + 64]);
        o3 = o3 * alpha + w * bf16_to_f32(sh_v[tk][lane + 96]);
        m_i = m_new;
      }
    }
    __syncthreads();
  }

  if (qi < num_tokens) {
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint16_t* dst = out + (static_cast<size_t>(qi) * n_heads + head) * 128;
    dst[lane] = f32_to_bf16(o0 * inv_l);
    dst[lane + 32] = f32_to_bf16(o1 * inv_l);
    dst[lane + 64] = f32_to_bf16(o2 * inv_l);
    dst[lane + 96] = f32_to_bf16(o3 * inv_l);
  }
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_vit_swiglu_bf16(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    uint16_t* __restrict__ out,
    int64_t numel) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= numel) return;
  out[i] = f32_to_bf16(silu_f32(bf16_to_f32(gate[i])) * bf16_to_f32(up[i]));
}

// Channel-major (F.unfold) 2x2 spatial patch merger:
// x_in: [H_p * W_p, D=2048] -> u_out: [(H_p/2)*(W_p/2), 4*D=8192]
// u_out[b, 4*d + {0,1,2,3}] = x_in[(2*br+{0,0,1,1})*W_p + (2*bc+{0,1,0,1}), d]
extern "C" __global__ __launch_bounds__(256) void nemochonk_vit_patch_merge_bf16(
    const uint16_t* __restrict__ x_in,
    uint16_t* __restrict__ u_out,
    int h_p,
    int w_p,
    int dim) {
  const int nrows = h_p >> 1;
  const int ncols = w_p >> 1;
  const int b = blockIdx.y; // 0..nrows*ncols-1
  const int d = blockIdx.x * blockDim.x + threadIdx.x; // 0..dim-1
  if (b >= nrows * ncols || d >= dim) return;

  const int br = b / ncols;
  const int bc = b % ncols;
  const size_t i00 = static_cast<size_t>((2 * br + 0) * w_p + (2 * bc + 0)) * dim + d;
  const size_t i01 = static_cast<size_t>((2 * br + 0) * w_p + (2 * bc + 1)) * dim + d;
  const size_t i10 = static_cast<size_t>((2 * br + 1) * w_p + (2 * bc + 0)) * dim + d;
  const size_t i11 = static_cast<size_t>((2 * br + 1) * w_p + (2 * bc + 1)) * dim + d;

  const size_t dst = static_cast<size_t>(b) * (dim * 4) + static_cast<size_t>(d) * 4;
  u_out[dst + 0] = x_in[i00];
  u_out[dst + 1] = x_in[i01];
  u_out[dst + 2] = x_in[i10];
  u_out[dst + 3] = x_in[i11];
}

extern "C" __global__ __launch_bounds__(256) void nemochonk_vit_gelu_tanh_bf16(
    uint16_t* __restrict__ data, int64_t numel) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= numel) return;
  const float x = bf16_to_f32(data[i]);
  constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
  const float inner = SQRT_2_OVER_PI * (x + 0.044715f * x * x * x);
  data[i] = f32_to_bf16(0.5f * x * (1.0f + tanhf(inner)));
}
