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

__device__ __forceinline__ uint32_t vit_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int vit_swz128_bf16_c8(int row, int c8) {
  return c8 ^ (row & 7);
}

__device__ __forceinline__ void vit_cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(vit_smem_u32(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void vit_cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void vit_cp_wait0() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void vit_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void vit_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void vit_mma_m16n8k16_bf16(
    float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

__device__ __forceinline__ uint32_t vit_pack_bf16x2_rn(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}

struct alignas(16) Vit64Smem {
  __nv_bfloat16 k[64 * 128];
  __nv_bfloat16 v[64 * 128];
};

// Bidirectional single-image ViT Tensor-Core FlashAttention (64x64 tiles, 16 heads, head_dim=128).
// Grid: (ceil(N/64), n_heads=16), blockDim: 128 (4 warps x 16 Q rows, 2 CTAs/SM, 32 KiB SMEM, 0 spills).
// Double-buffers K and V tiles via cp.async.cg while P stays in registers (no P SMEM round-trip).
extern "C" __global__ __launch_bounds__(128, 2) void nemochonk_vit_attn_bf16(
    const uint16_t* __restrict__ q_u16, // [N, 16, 128]
    const uint16_t* __restrict__ k_u16, // [N, 16, 128]
    const uint16_t* __restrict__ v_u16, // [N, 16, 128]
    uint16_t* __restrict__ out_u16,     // [N, 16, 128]
    int num_tokens,
    int n_heads) {
  const int t0 = blockIdx.x * 64;
  const int h = blockIdx.y;
  if (t0 >= num_tokens || h >= n_heads) return;

  const __nv_bfloat16* q = reinterpret_cast<const __nv_bfloat16*>(q_u16);
  const __nv_bfloat16* k_in = reinterpret_cast<const __nv_bfloat16*>(k_u16);
  const __nv_bfloat16* v_in = reinterpret_cast<const __nv_bfloat16*>(v_u16);
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(out_u16);

  const int tid = threadIdx.x;
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int tg = lane & 3;
  const int ld_mat = lane >> 3;
  const int ld_row = lane & 7;
  // (1 / sqrt(128)) * log2(e)
  constexpr float SC_LOG2E = 0.08838834764831845f * 1.4426950408889634f;
  const size_t row_stride = static_cast<size_t>(n_heads) * 128;

  __shared__ Vit64Smem sm;

  auto load_tile = [&](const __nv_bfloat16* src, __nv_bfloat16* dst, int k0) {
    const __nv_bfloat16* base = src + static_cast<size_t>(k0) * row_stride + static_cast<size_t>(h) * 128;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = it * 8 + (tid >> 4);
      const int c8 = tid & 15;
      __nv_bfloat16* d = dst + r * 128 + vit_swz128_bf16_c8(r, c8) * 8;
      if (k0 + r < num_tokens) {
        vit_cp16(d, base + static_cast<size_t>(r) * row_stride + c8 * 8);
      } else {
        *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
      }
    }
  };

  // Stage Q tile into sm.k temporarily, load into warp fragments, then prefetch K[0]
  load_tile(q, sm.k, t0);
  vit_cp_commit();
  vit_cp_wait0();
  __syncthreads();

  uint32_t qf[8][4];
  const int a_row = w * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    vit_ldmatrix_x4(
        qf[kt][0], qf[kt][1], qf[kt][2], qf[kt][3],
        vit_smem_u32(&sm.k[a_row * 128 + vit_swz128_bf16_c8(a_row, kt * 2 + (ld_mat >> 1)) * 8]));
  }
  __syncthreads();

  load_tile(k_in, sm.k, 0);
  vit_cp_commit();

  float o[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    o[nt][0] = 0.0f;
    o[nt][1] = 0.0f;
    o[nt][2] = 0.0f;
    o[nt][3] = 0.0f;
  }
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

  for (int k0 = 0; k0 < num_tokens; k0 += 64) {
    vit_cp_wait0();
    __syncthreads();
    load_tile(v_in, sm.v, k0);
    vit_cp_commit();

    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s[nt][0] = 0.0f;
      s[nt][1] = 0.0f;
      s[nt][2] = 0.0f;
      s[nt][3] = 0.0f;
    }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int br = np * 16 + (ld_mat >> 1) * 8 + ld_row;
        uint32_t x0, x1, x2, x3;
        vit_ldmatrix_x4(
            x0, x1, x2, x3,
            vit_smem_u32(&sm.k[br * 128 + vit_swz128_bf16_c8(br, kt * 2 + (ld_mat & 1)) * 8]));
        vit_mma_m16n8k16_bf16(s[np * 2], qf[kt], x0, x1);
        vit_mma_m16n8k16_bf16(s[np * 2 + 1], qf[kt], x2, x3);
      }
    }

    const int n_rem = num_tokens - k0;
    float a = m0, c = m1;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int col = nt * 8 + tg * 2;
      const bool c0 = col < n_rem;
      const bool c1 = col + 1 < n_rem;
      s[nt][0] = c0 ? s[nt][0] * SC_LOG2E : -INFINITY;
      s[nt][1] = c1 ? s[nt][1] * SC_LOG2E : -INFINITY;
      s[nt][2] = c0 ? s[nt][2] * SC_LOG2E : -INFINITY;
      s[nt][3] = c1 ? s[nt][3] * SC_LOG2E : -INFINITY;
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
      pf[nt >> 1][(nt & 1) * 2] = vit_pack_bf16x2_rn(w00, w01);
      pf[nt >> 1][(nt & 1) * 2 + 1] = vit_pack_bf16x2_rn(w10, w11);
    }
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
    p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    l0 = fmaf(l0, al0, p0);
    l1 = fmaf(l1, al1, p1);
    m0 = a;
    m1 = c;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      o[nt][0] *= al0;
      o[nt][1] *= al0;
      o[nt][2] *= al1;
      o[nt][3] *= al1;
    }

    vit_cp_wait0();
    __syncthreads();
    if (k0 + 64 < num_tokens) {
      load_tile(k_in, sm.k, k0 + 64);
    }
    vit_cp_commit();

#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int vr = kt * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t x0, x1, x2, x3;
        vit_ldmatrix_x4_trans(
            x0, x1, x2, x3,
            vit_smem_u32(&sm.v[vr * 128 + vit_swz128_bf16_c8(vr, np * 2 + (ld_mat >> 1)) * 8]));
        vit_mma_m16n8k16_bf16(o[np * 2], pf[kt], x0, x1);
        vit_mma_m16n8k16_bf16(o[np * 2 + 1], pf[kt], x2, x3);
      }
    }
  }

  const float i0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float i1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const int r = t0 + w * 16 + group;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int c = nt * 8 + tg * 2;
    if (r < num_tokens) {
      *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(r) * row_stride + static_cast<size_t>(h) * 128 + c) =
          vit_pack_bf16x2_rn(o[nt][0] * i0, o[nt][1] * i0);
    }
    if (r + 8 < num_tokens) {
      *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(r + 8) * row_stride + static_cast<size_t>(h) * 128 + c) =
          vit_pack_bf16x2_rn(o[nt][2] * i1, o[nt][3] * i1);
    }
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
