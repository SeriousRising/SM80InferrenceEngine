// Native SM80 MXFP4 (FP4 E2M1 + UE8M0 block-32) MoE kernels for Mistral 5 NemoChonk Nano.
//
// Operates directly on the checkpoint's linear packed MXFP4 layout (zero weight repack memory):
//   w1.weight:       [num_experts, 4096, 384] uint8  (K=768, 2 nibbles/byte, low=even, high=odd)
//   w1.weight_scale: [num_experts, 4096,  24] uint8  (UE8M0, block size 32 along K)
//   w2.weight:       [num_experts,  768, 2048] uint8 (K=4096, 2 nibbles/byte)
//   w2.weight_scale: [num_experts,  768,  128] uint8 (UE8M0, block size 32 along K)
//
// Features:
// - 16-byte uint4 coalesced loads: 1 uint4 = 32 FP4 nibbles = EXACTLY 1 MXFP4 block!
// - Zero-branch 16-entry SMEM E2M1 LUT + pre-converted FP32 SMEM activations (0 local mem, 0 spills)
// - Fused clamped_relu2(16.0) epilogue in w1 + 128-bit non-zero block mask for w2 zero-block skip
// - Full-GPU parallel w2_exp_gemv (parallel across all m*topk experts, 8 warps/CTA sharing sh_a)
//   + fused deterministic moe_reduce_rmsnorm_bf16 epilogue
// - General dequant kernel for large-M prefill cuBLASLt Tensor Core path

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

__device__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
  return (u == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(u) << 23);
}

__device__ __forceinline__ float fast_tanhf(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// Ultra-fast SM80 LOP3-SHIFT FP4 E2M1 -> half2 * 2^-14 (2 nibbles at bits 0..3 and 16..19).
// Because FP16 exp=0 is subnormal 0.M * 2^-14, shifting E2M1 mag<<9 and sign<<12 maps ALL 16
// FP4 E2M1 values to EXACT FP16 * 2^-14 with 0.0 error and only 3 INT32 instructions per pair!
__device__ __forceinline__ uint32_t lop3_e2m1_u32(uint32_t a_mag, uint32_t b_sign) {
  uint32_t s = b_sign & 0x80008000u;
  uint32_t res;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(res) : "r"(a_mag), "r"(0x0E000E00u), "r"(s));
  return res;
}

__device__ __forceinline__ __half2 lop3_e2m1_pair(uint32_t a_mag, uint32_t b_sign) {
  uint32_t res = lop3_e2m1_u32(a_mag, b_sign);
  return *reinterpret_cast<const __half2*>(&res);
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

// Helper: 1 MXFP4 block (wl0 for row0, wl1 for row1) across up to 4 N=8 token groups (TILE_M=32!)
// Decodes LOP3-SHIFT weights ONCE and reuses across up to 32 tokens (cuts HBM2e & INT32 2x at M=1024!).
__device__ __forceinline__ void mma_mxfp4_block_m16n32(
    uint32_t wl0, uint32_t wl1, float sc0, float sc1,
    const uint32_t* b_tok0, const uint32_t* b_tok1,
    const uint32_t* b_tok2, const uint32_t* b_tok3,
    int b_off, int t, int n_groups,
    float& acc00, float& acc01, float& acc02, float& acc03,
    float& acc10, float& acc11, float& acc12, float& acc13,
    float& acc20, float& acc21, float& acc22, float& acc23,
    float& acc30, float& acc31, float& acc32, float& acc33) {
  uint32_t a0 = lop3_e2m1_u32(wl0 << 9, wl0 << 12);
  uint32_t a1 = lop3_e2m1_u32(wl1 << 9, wl1 << 12);
  uint32_t a2 = lop3_e2m1_u32(wl0 << 5, wl0 << 8);
  uint32_t a3 = lop3_e2m1_u32(wl1 << 5, wl1 << 8);

  float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
  mma_m16n8k16_f16(d00, d01, d02, d03, a0, a1, a2, a3,
                   b_tok0[b_off + t], b_tok0[b_off + 4 + t], d00, d01, d02, d03);
  float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
  if (n_groups > 1) {
    mma_m16n8k16_f16(d10, d11, d12, d13, a0, a1, a2, a3,
                     b_tok1[b_off + t], b_tok1[b_off + 4 + t], d10, d11, d12, d13);
  }
  float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
  if (n_groups > 2) {
    mma_m16n8k16_f16(d20, d21, d22, d23, a0, a1, a2, a3,
                     b_tok2[b_off + t], b_tok2[b_off + 4 + t], d20, d21, d22, d23);
  }
  float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
  if (n_groups > 3) {
    mma_m16n8k16_f16(d30, d31, d32, d33, a0, a1, a2, a3,
                     b_tok3[b_off + t], b_tok3[b_off + 4 + t], d30, d31, d32, d33);
  }

  a0 = lop3_e2m1_u32(wl0 << 1, wl0 << 4);
  a1 = lop3_e2m1_u32(wl1 << 1, wl1 << 4);
  a2 = lop3_e2m1_u32(wl0 >> 3, wl0);
  a3 = lop3_e2m1_u32(wl1 >> 3, wl1);

  mma_m16n8k16_f16(d00, d01, d02, d03, a0, a1, a2, a3,
                   b_tok0[b_off + 8 + t], b_tok0[b_off + 12 + t], d00, d01, d02, d03);
  acc00 = fmaf(d00, sc0, acc00); acc01 = fmaf(d01, sc0, acc01);
  acc02 = fmaf(d02, sc1, acc02); acc03 = fmaf(d03, sc1, acc03);
  if (n_groups > 1) {
    mma_m16n8k16_f16(d10, d11, d12, d13, a0, a1, a2, a3,
                     b_tok1[b_off + 8 + t], b_tok1[b_off + 12 + t], d10, d11, d12, d13);
    acc10 = fmaf(d10, sc0, acc10); acc11 = fmaf(d11, sc0, acc11);
    acc12 = fmaf(d12, sc1, acc12); acc13 = fmaf(d13, sc1, acc13);
  }
  if (n_groups > 2) {
    mma_m16n8k16_f16(d20, d21, d22, d23, a0, a1, a2, a3,
                     b_tok2[b_off + 8 + t], b_tok2[b_off + 12 + t], d20, d21, d22, d23);
    acc20 = fmaf(d20, sc0, acc20); acc21 = fmaf(d21, sc0, acc21);
    acc22 = fmaf(d22, sc1, acc22); acc23 = fmaf(d23, sc1, acc23);
  }
  if (n_groups > 3) {
    mma_m16n8k16_f16(d30, d31, d32, d33, a0, a1, a2, a3,
                     b_tok3[b_off + 8 + t], b_tok3[b_off + 12 + t], d30, d31, d32, d33);
    acc30 = fmaf(d30, sc0, acc30); acc31 = fmaf(d31, sc0, acc31);
    acc32 = fmaf(d32, sc1, acc32); acc33 = fmaf(d33, sc1, acc33);
  }
}

// Scalar fallback for dequant kernel (exact zero-I2F bit decode).
__device__ __forceinline__ float decode_e2m1_fast(uint32_t nib) {
  const uint32_t m = nib & 7u;
  uint32_t bits = (m == 0u) ? 0u : ((m == 1u) ? 0x3F000000u : (0x3F000000u + (m << 22)));
  bits |= (nib & 8u) << 28;
  return __uint_as_float(bits);
}

// Dot product of 8 FP4 nibbles (1 uint32_t) against 4 pre-permuted half2 activations
// x4_perm = [(x0,x4), (x1,x5), (x2,x6), (x3,x7)] (pre-scaled by 64.0f).
__device__ __forceinline__ __half2 dot8_e2m1_lop3(
    uint32_t w_u32, const __half2* __restrict__ x4_perm, __half2 acc) {
  acc = __hfma2(lop3_e2m1_pair(w_u32 << 9, w_u32 << 12), x4_perm[0], acc);
  acc = __hfma2(lop3_e2m1_pair(w_u32 << 5, w_u32 << 8),  x4_perm[1], acc);
  acc = __hfma2(lop3_e2m1_pair(w_u32 << 1, w_u32 << 4),  x4_perm[2], acc);
  acc = __hfma2(lop3_e2m1_pair(w_u32 >> 3, w_u32),       x4_perm[3], acc);
  return acc;
}

// Dot product of one 32-element MXFP4 block (1 uint4 = 16 bytes) against 16 pre-permuted half2s.
// Since activations are pre-scaled by 64.0f and LOP3-SHIFT has implicit 2^-14, post_scale = 256.0f (64*256 = 2^14).
__device__ __forceinline__ float dot32_mxfp4_block_lop3(
    uint4 w16, uint8_t scale_u8, const __half2* __restrict__ x16_perm) {
  __half2 acc = __float2half2_rn(0.0f);
  acc = dot8_e2m1_lop3(w16.x, x16_perm, acc);
  acc = dot8_e2m1_lop3(w16.y, x16_perm + 4, acc);
  acc = dot8_e2m1_lop3(w16.z, x16_perm + 8, acc);
  acc = dot8_e2m1_lop3(w16.w, x16_perm + 12, acc);
  const float2 f2 = __half22float2(acc);
  return (f2.x + f2.y) * (ue8m0_to_f32(scale_u8) * 256.0f);
}

// Grouped multi-token dot32: decodes w16 ONCE (4 half2s at a time -> 0 spills) and accumulates across t_len<=8 tokens!
__device__ __forceinline__ void dot32_mxfp4_grouped_lop3(
    uint4 w16,
    uint8_t scale_u8,
    const __half2* __restrict__ sh_x_base, // stride = tok_stride half2s between tokens
    int tok_stride,
    int blk_off,
    int t_len,
    float* __restrict__ acc_out) {
  __half2 h_acc[8];
#pragma unroll
  for (int u = 0; u < 8; ++u) h_acc[u] = __float2half2_rn(0.0f);

  const uint32_t words[4] = {w16.x, w16.y, w16.z, w16.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t w = words[q];
    const __half2 hw0 = lop3_e2m1_pair(w << 9, w << 12);
    const __half2 hw1 = lop3_e2m1_pair(w << 5, w << 8);
    const __half2 hw2 = lop3_e2m1_pair(w << 1, w << 4);
    const __half2 hw3 = lop3_e2m1_pair(w >> 3, w);
    const int x_off = blk_off + q * 4;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      if (u < t_len) {
        const __half2* xp = sh_x_base + u * tok_stride + x_off;
        __half2 a = h_acc[u];
        a = __hfma2(hw0, xp[0], a);
        a = __hfma2(hw1, xp[1], a);
        a = __hfma2(hw2, xp[2], a);
        a = __hfma2(hw3, xp[3], a);
        h_acc[u] = a;
      }
    }
  }
  const float sc = ue8m0_to_f32(scale_u8) * 256.0f;
#pragma unroll
  for (int u = 0; u < 8; ++u) {
    if (u < t_len) {
      float2 f2 = __half22float2(h_acc[u]);
      acc_out[u] += (f2.x + f2.y) * sc;
    }
  }
}

}  // namespace

// ============================================================================
// 1. MXFP4 w1 (K=768 -> N=4096) + Fused Clamped ReLU^2 + Non-Zero Block Bitmask
// ============================================================================
// Grid: (N / 32 = 128, num_tokens * topk), blockDim: 256 (32 rows x 8 lanes/row = 1 exact output block!).
// 3-way parallel __ldg preload + LOP3-SHIFT half2 + 1 atomicOr/CTA (32x fewer atomics!).
extern "C" __global__ __launch_bounds__(256) void nemochonk_mxfp4_w1_relu2_gemv(
    const uint16_t* __restrict__ z_in,       // [T, 768] BF16 (latent input)
    const uint8_t* __restrict__ w1_all,      // [E, 4096, 384] uint8
    const uint8_t* __restrict__ s1_all,      // [E, 4096,  24] uint8
    const int32_t* __restrict__ topk_ids,    // [T, topk]
    uint16_t* __restrict__ act_out,          // [T, topk, 4096] BF16 (post clamped_relu2)
    uint32_t* __restrict__ nz_mask_out,      // [T, topk, 4] uint32 (128 bits, 1 per 32-elem block)
    int num_tokens,
    int topk,
    int hidden_inter,   // 4096
    int latent_dim,     // 768 (24 blocks of 32)
    float clamp_scale) {
  const int pair = blockIdx.y; // t * topk + k
  if (pair >= num_tokens * topk) return;
  const int t = pair / topk;
  const int eid = topk_ids[pair];
  if (eid < 0) return;

  const int tid = threadIdx.x;
  const int row_local = tid >> 3; // 0..31
  const int lane8 = tid & 7;      // 0..7
  const int row = blockIdx.x * 32 + row_local;

  // 24 blocks x 17 half2 pre-permuted [(x0,x4),(x1,x5),(x2,x6),(x3,x7)] * 64.0f (1.63 KiB SMEM!)
  __shared__ __half2 sh_z[24 * 17];
  const uint4* z_v = reinterpret_cast<const uint4*>(z_in + static_cast<size_t>(t) * latent_dim);
  const int n_groups = latent_dim >> 3; // 96 groups of 8 elements
  for (int g = tid; g < n_groups; g += 256) {
    uint4 v = z_v[g];
    const uint16_t* zp = reinterpret_cast<const uint16_t*>(&v);
    __half2* dst = sh_z + (g >> 2) * 17 + (g & 3) * 4;
    dst[0] = __floats2half2_rn(bf16_to_f32(zp[0]) * 64.0f, bf16_to_f32(zp[4]) * 64.0f);
    dst[1] = __floats2half2_rn(bf16_to_f32(zp[1]) * 64.0f, bf16_to_f32(zp[5]) * 64.0f);
    dst[2] = __floats2half2_rn(bf16_to_f32(zp[2]) * 64.0f, bf16_to_f32(zp[6]) * 64.0f);
    dst[3] = __floats2half2_rn(bf16_to_f32(zp[3]) * 64.0f, bf16_to_f32(zp[7]) * 64.0f);
  }
  __syncthreads();

  bool nz = false;
  if (row < hidden_inter) {
    const int num_blocks = latent_dim >> 5; // 24
    const size_t w_stride_e = static_cast<size_t>(hidden_inter) * (latent_dim >> 1);
    const size_t s_stride_e = static_cast<size_t>(hidden_inter) * num_blocks;
    const uint4* w_row = reinterpret_cast<const uint4*>(
        w1_all + static_cast<size_t>(eid) * w_stride_e + static_cast<size_t>(row) * (latent_dim >> 1));
    const uint8_t* s_row =
        s1_all + static_cast<size_t>(eid) * s_stride_e + static_cast<size_t>(row) * num_blocks;

    float acc = 0.0f;
    if (num_blocks == 24) {
      const uint4 w0 = __ldg(&w_row[lane8]);
      const uint4 w1 = __ldg(&w_row[lane8 + 8]);
      const uint4 w2 = __ldg(&w_row[lane8 + 16]);
      const uint8_t s0 = __ldg(&s_row[lane8]);
      const uint8_t s1 = __ldg(&s_row[lane8 + 8]);
      const uint8_t s2 = __ldg(&s_row[lane8 + 16]);
      acc = dot32_mxfp4_block_lop3(w0, s0, sh_z + lane8 * 17)
          + dot32_mxfp4_block_lop3(w1, s1, sh_z + (lane8 + 8) * 17)
          + dot32_mxfp4_block_lop3(w2, s2, sh_z + (lane8 + 16) * 17);
    } else {
      for (int blk = lane8; blk < num_blocks; blk += 8) {
        acc += dot32_mxfp4_block_lop3(__ldg(&w_row[blk]), __ldg(&s_row[blk]), sh_z + blk * 17);
      }
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    if (lane8 == 0) {
      if (acc <= 0.0f) {
        act_out[static_cast<size_t>(pair) * hidden_inter + row] = 0u;
      } else {
        const float inv_s = 1.0f / clamp_scale;
        const float c = bf16_to_f32(f32_to_bf16(clamp_scale * fast_tanhf(acc * inv_s)));
        const float r = fmaxf(0.0f, c);
        const uint16_t out_bits = f32_to_bf16(r * r);
        act_out[static_cast<size_t>(pair) * hidden_inter + row] = out_bits;
        nz = ((out_bits & 0x7FFFu) != 0);
      }
    }
  }
  if (__syncthreads_or(nz) && tid == 0) {
    const int out_blk = blockIdx.x; // 0..127 (each CTA owns exact 32-elem output block!)
    atomicOr(&nz_mask_out[static_cast<size_t>(pair) * 4 + (out_blk >> 5)],
             1u << (out_blk & 31));
  }
}

// Zero the 128-bit non-zero masks before w1 launches (tiny kernel: T * topk * 4 uint32s)
extern "C" __global__ __launch_bounds__(128) void nemochonk_zero_u32(
    uint32_t* __restrict__ buf, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) buf[i] = 0u;
}

// ============================================================================
// 2a. Full-GPU Parallel MXFP4 w2 per-expert GEMV (K=4096 -> N=768)
// ============================================================================
// Grid: (ceil(N/8) = 96, num_tokens * topk), blockDim: 256 (8 warps = 8 rows/CTA).
// 4-way parallel __ldg preload + LOP3-SHIFT half2 + zero-block skip!
extern "C" __global__ __launch_bounds__(256) void nemochonk_mxfp4_w2_exp_gemv(
    const uint16_t* __restrict__ act_in,     // [T, topk, 4096] BF16
    const uint32_t* __restrict__ nz_mask_in, // [T, topk, 4] uint32 (nullable -> no skip)
    const uint8_t* __restrict__ w2_all,      // [E, 768, 2048] uint8
    const uint8_t* __restrict__ s2_all,      // [E, 768,  128] uint8
    const int32_t* __restrict__ topk_ids,    // [T, topk]
    uint16_t* __restrict__ y_exp_out,        // [T, topk, 768] BF16
    int num_tokens,
    int topk,
    int latent_dim,   // 768
    int hidden_inter) // 4096 (128 blocks of 32)
{
  const int pair = blockIdx.y; // t * topk + k
  if (pair >= num_tokens * topk) return;
  const int eid = topk_ids[pair];
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5; // 0..7
  const int lane = tid & 31;    // 0..31
  const int row = blockIdx.x * 8 + warp_id;

  if (eid < 0) {
    if (row < latent_dim && lane == 0) {
      y_exp_out[static_cast<size_t>(pair) * latent_dim + row] = 0u;
    }
    return;
  }

  // Compact active (non-zero) block indices via warp-ballot so ReLU^2 sparsity gives
  // 100% warp-uniform speedup (zero warp divergence + skips BF16->FP16 conversion on zero blocks!).
  __shared__ __half2 sh_a[128 * 17];
  __shared__ uint8_t sh_blks[128];
  __shared__ int sh_w_cnt[4];
  __shared__ int sh_n_nz;

  const int num_blocks = hidden_inter >> 5; // <= 128
  if (num_blocks <= 128) {
    uint32_t m = 0u, b = 0u;
    if (tid < 128) {
      if (tid < num_blocks) {
        m = (nz_mask_in != nullptr)
            ? ((nz_mask_in[static_cast<size_t>(pair) * 4 + (tid >> 5)] >> (tid & 31)) & 1u)
            : 1u;
      }
      b = __ballot_sync(0xffffffffu, m);
      if (lane == 0) sh_w_cnt[warp_id] = __popc(b);
    }
    __syncthreads();
    if (tid < 128) {
      int off = 0;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (w < warp_id) off += sh_w_cnt[w];
      }
      if (m) {
        sh_blks[off + __popc(b & ((1u << lane) - 1u))] = static_cast<uint8_t>(tid);
      }
      if (tid == 0) {
        sh_n_nz = sh_w_cnt[0] + sh_w_cnt[1] + sh_w_cnt[2] + sh_w_cnt[3];
      }
    }
    __syncthreads();

    const int n_nz = sh_n_nz;
    const uint4* a_src = reinterpret_cast<const uint4*>(
        act_in + static_cast<size_t>(pair) * hidden_inter);
    // Load & convert ONLY the n_nz active blocks (4 groups of 8 elements per block)
    for (int i = tid; i < n_nz * 4; i += 256) {
      const int bi = i >> 2;
      const int sub = i & 3;
      const int orig_blk = sh_blks[bi];
      uint4 v = __ldg(&a_src[orig_blk * 4 + sub]);
      const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
      __half2* dst = sh_a + bi * 17 + sub * 4;
      dst[0] = __floats2half2_rn(bf16_to_f32(p[0]) * 64.0f, bf16_to_f32(p[4]) * 64.0f);
      dst[1] = __floats2half2_rn(bf16_to_f32(p[1]) * 64.0f, bf16_to_f32(p[5]) * 64.0f);
      dst[2] = __floats2half2_rn(bf16_to_f32(p[2]) * 64.0f, bf16_to_f32(p[6]) * 64.0f);
      dst[3] = __floats2half2_rn(bf16_to_f32(p[3]) * 64.0f, bf16_to_f32(p[7]) * 64.0f);
    }
    __syncthreads();

    if (row >= latent_dim) return;

    const size_t w_stride_e = static_cast<size_t>(latent_dim) * (hidden_inter >> 1);
    const size_t s_stride_e = static_cast<size_t>(latent_dim) * num_blocks;
    const uint4* w_row = reinterpret_cast<const uint4*>(
        w2_all + static_cast<size_t>(eid) * w_stride_e +
        static_cast<size_t>(row) * (hidden_inter >> 1));
    const uint8_t* s_row =
        s2_all + static_cast<size_t>(eid) * s_stride_e +
        static_cast<size_t>(row) * num_blocks;

    float acc = 0.0f;
    for (int bi = lane; bi < n_nz; bi += 32) {
      const int blk = sh_blks[bi];
      acc += dot32_mxfp4_block_lop3(__ldg(&w_row[blk]), __ldg(&s_row[blk]), sh_a + bi * 17);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      y_exp_out[static_cast<size_t>(pair) * latent_dim + row] = f32_to_bf16(acc);
    }
    return;
  }

  // Fallback for hidden_inter > 4096
  const uint4* a_src = reinterpret_cast<const uint4*>(
      act_in + static_cast<size_t>(pair) * hidden_inter);
  const int vec_cnt = hidden_inter >> 3;
  for (int g = tid; g < vec_cnt; g += 256) {
    uint4 v = a_src[g];
    const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
    __half2* dst = sh_a + (g >> 2) * 17 + (g & 3) * 4;
    dst[0] = __floats2half2_rn(bf16_to_f32(p[0]) * 64.0f, bf16_to_f32(p[4]) * 64.0f);
    dst[1] = __floats2half2_rn(bf16_to_f32(p[1]) * 64.0f, bf16_to_f32(p[5]) * 64.0f);
    dst[2] = __floats2half2_rn(bf16_to_f32(p[2]) * 64.0f, bf16_to_f32(p[6]) * 64.0f);
    dst[3] = __floats2half2_rn(bf16_to_f32(p[3]) * 64.0f, bf16_to_f32(p[7]) * 64.0f);
  }
  __syncthreads();
  if (row >= latent_dim) return;
  const size_t w_stride_e = static_cast<size_t>(latent_dim) * (hidden_inter >> 1);
  const size_t s_stride_e = static_cast<size_t>(latent_dim) * num_blocks;
  const uint4* w_row = reinterpret_cast<const uint4*>(
      w2_all + static_cast<size_t>(eid) * w_stride_e +
      static_cast<size_t>(row) * (hidden_inter >> 1));
  const uint8_t* s_row =
      s2_all + static_cast<size_t>(eid) * s_stride_e +
      static_cast<size_t>(row) * num_blocks;
  float acc = 0.0f;
  for (int blk = lane; blk < num_blocks; blk += 32) {
    acc += dot32_mxfp4_block_lop3(__ldg(&w_row[blk]), __ldg(&s_row[blk]), sh_a + blk * 17);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    y_exp_out[static_cast<size_t>(pair) * latent_dim + row] = f32_to_bf16(acc);
  }
}

// ============================================================================
// 2b. Fused Deterministic Top-K Weighted Reduction + Latent RMSNorm
// ============================================================================
// Grid: (num_tokens, 1), blockDim: 256.
// Bit-for-bit matches w2_reduce_gemv (BF16 per-expert -> FP32 weighted sum -> BF16 -> RMSNorm).
extern "C" __global__ __launch_bounds__(256) void nemochonk_moe_reduce_rmsnorm_bf16(
    const uint16_t* __restrict__ y_exp,       // [T, topk, 768] BF16
    const float* __restrict__ topk_weights,   // [T, topk] FP32
    const uint16_t* __restrict__ norm_weight, // [768] BF16
    uint16_t* __restrict__ y_norm_out,        // [T, 768] BF16
    int num_tokens,
    int topk,
    int latent_dim, // 768
    float eps) {
  const int t = blockIdx.x;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x;

  __shared__ float sh_w[16];
  if (tid < topk && tid < 16) {
    sh_w[tid] = topk_weights[static_cast<size_t>(t) * topk + tid];
  }
  __syncthreads();

  __shared__ float sh_lat[768];
  const uint16_t* exp_base = y_exp + static_cast<size_t>(t) * topk * latent_dim;

  float ss = 0.0f;
  for (int d = tid; d < latent_dim; d += 256) {
    float total = 0.0f;
    for (int k = 0; k < topk; ++k) {
      total += sh_w[k] * bf16_to_f32(exp_base[static_cast<size_t>(k) * latent_dim + d]);
    }
    const float v = bf16_to_f32(f32_to_bf16(total));
    sh_lat[d] = v;
    ss += v * v;
  }

  __shared__ float warp_ss[8];
  ss = warp_reduce_sum(ss);
  if ((tid & 31) == 0) warp_ss[tid >> 5] = ss;
  __syncthreads();
  float tot = (tid < 8) ? warp_ss[tid] : 0.0f;
  tot = warp_reduce_sum(tot);
  __shared__ float inv_rms;
  if (tid == 0) inv_rms = rsqrtf(tot / static_cast<float>(latent_dim) + eps);
  __syncthreads();

  uint16_t* dst = y_norm_out + static_cast<size_t>(t) * latent_dim;
  for (int d = tid; d < latent_dim; d += 256) {
    dst[d] = f32_to_bf16(sh_lat[d] * inv_rms * bf16_to_f32(norm_weight[d]));
  }
}

// ============================================================================
// 2c. Legacy Combined MXFP4 w2 + Top-K Weighted Reduction (kept for unit tests)
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void nemochonk_mxfp4_w2_reduce_gemv(
    const uint16_t* __restrict__ act_in,     // [T, topk, 4096] BF16
    const uint32_t* __restrict__ nz_mask_in, // [T, topk, 4] uint32 (nullable -> no skip)
    const uint8_t* __restrict__ w2_all,      // [E, 768, 2048] uint8
    const uint8_t* __restrict__ s2_all,      // [E, 768,  128] uint8
    const int32_t* __restrict__ topk_ids,    // [T, topk]
    const float* __restrict__ topk_weights,  // [T, topk]
    uint16_t* __restrict__ y_lat_out,        // [T, 768] BF16
    int num_tokens,
    int topk,
    int latent_dim,   // 768
    int hidden_inter) // 4096 (128 blocks of 32)
{
  const int t = blockIdx.y;
  if (t >= num_tokens) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5; // 0..3
  const int lane = tid & 31;    // 0..31
  const int row = blockIdx.x * 4 + warp_id;

  __shared__ __half2 sh_a[128 * 17]; // 8.7 KiB
  __shared__ uint32_t sh_mask[4];

  const int num_blocks = hidden_inter >> 5; // 128
  const size_t w_stride_e = static_cast<size_t>(latent_dim) * (hidden_inter >> 1);
  const size_t s_stride_e = static_cast<size_t>(latent_dim) * num_blocks;

  float total = 0.0f;

  for (int k = 0; k < topk; ++k) {
    const int pair = t * topk + k;
    const int eid = topk_ids[pair];
    const float wk = topk_weights[pair];
    if (eid < 0) continue;

    const uint4* a_src = reinterpret_cast<const uint4*>(
        act_in + static_cast<size_t>(pair) * hidden_inter);
    const int vec_cnt = hidden_inter >> 3; // 512
    for (int g = tid; g < vec_cnt; g += 128) {
      uint4 v = a_src[g];
      const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
      __half2* dst = sh_a + (g >> 2) * 17 + (g & 3) * 4;
      dst[0] = __floats2half2_rn(bf16_to_f32(p[0]) * 64.0f, bf16_to_f32(p[4]) * 64.0f);
      dst[1] = __floats2half2_rn(bf16_to_f32(p[1]) * 64.0f, bf16_to_f32(p[5]) * 64.0f);
      dst[2] = __floats2half2_rn(bf16_to_f32(p[2]) * 64.0f, bf16_to_f32(p[6]) * 64.0f);
      dst[3] = __floats2half2_rn(bf16_to_f32(p[3]) * 64.0f, bf16_to_f32(p[7]) * 64.0f);
    }
    if (tid < 4) {
      sh_mask[tid] = (nz_mask_in != nullptr)
          ? nz_mask_in[static_cast<size_t>(pair) * 4 + tid]
          : 0xFFFFFFFFu;
    }
    __syncthreads();

    if (row < latent_dim) {
      const uint4* w_row = reinterpret_cast<const uint4*>(
          w2_all + static_cast<size_t>(eid) * w_stride_e +
          static_cast<size_t>(row) * (hidden_inter >> 1));
      const uint8_t* s_row =
          s2_all + static_cast<size_t>(eid) * s_stride_e +
          static_cast<size_t>(row) * num_blocks;

      float acc = 0.0f;
      for (int blk = lane; blk < num_blocks; blk += 32) {
        if ((sh_mask[blk >> 5] >> (blk & 31)) & 1u) {
          acc += dot32_mxfp4_block_lop3(__ldg(&w_row[blk]), __ldg(&s_row[blk]), sh_a + blk * 17);
        }
      }
      acc = warp_reduce_sum(acc);
      if (lane == 0) {
        total += wk * bf16_to_f32(f32_to_bf16(acc));
      }
    }
    __syncthreads();
  }

  if (row < latent_dim && lane == 0) {
    y_lat_out[static_cast<size_t>(t) * latent_dim + row] = f32_to_bf16(total);
  }
}

// ============================================================================
// 3. General MXFP4 -> BF16 Dequantizer (for large-M prefill cuBLASLt path)
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void nemochonk_mxfp4_dequant_bf16(
    const uint8_t* __restrict__ weight_u8, // [N, K/2]
    const uint8_t* __restrict__ scale_u8,  // [N, K/32]
    uint16_t* __restrict__ out_bf16,       // [N, K]
    int size_n,
    int size_k) {
  const int row = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 4 + warp_id;
  const int num_blocks = size_k >> 5;
  if (row >= size_n || blk >= num_blocks) return;

  const uint8_t su = scale_u8[static_cast<size_t>(row) * num_blocks + blk];
  const float scale = ue8m0_to_f32(su);
  const uint8_t* bytes =
      weight_u8 + static_cast<size_t>(row) * (size_k >> 1) + static_cast<size_t>(blk) * 16;
  const uint8_t b = bytes[lane >> 1];
  const uint32_t nib = (lane & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
  out_bf16[static_cast<size_t>(row) * size_k + blk * 32 + lane] =
      f32_to_bf16(decode_e2m1_fast(nib) * scale);
}

// ============================================================================
// 4. Tensor-Core Grouped 16-Token-Reuse MXFP4 MoE Prefill (mma.sync.m16n8k16!)
// ============================================================================

// Bucket-sort topk_ids [num_pairs] by expert into <=64-token tiles (1 CTA, 512 threads).
extern "C" __global__ __launch_bounds__(512) void nemochonk_moe_group_tokens(
    const int32_t* __restrict__ topk_ids, // [num_pairs]
    int32_t* __restrict__ sorted_pairs,   // [num_pairs]
    int32_t* __restrict__ tile_expert,    // [max_tiles]
    int32_t* __restrict__ tile_start,     // [max_tiles]
    int32_t* __restrict__ tile_len,       // [max_tiles]
    int32_t* __restrict__ num_tiles_out,  // [1]
    int num_pairs,
    int num_experts) {
  const int tid = threadIdx.x; // 0..511
  __shared__ int32_t sh_cnt[512];
  __shared__ int32_t sh_off[512];
  __shared__ int32_t sh_cursor[512];
  __shared__ int32_t sh_toff[512];

  sh_cnt[tid] = 0;
  __syncthreads();

  for (int i = tid; i < num_pairs; i += 512) {
    const int e = topk_ids[i];
    if (e >= 0 && e < num_experts) {
      atomicAdd(&sh_cnt[e], 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int p_off = 0;
    int t_off = 0;
    for (int e = 0; e < num_experts; ++e) {
      const int c = sh_cnt[e];
      sh_off[e] = p_off;
      sh_toff[e] = t_off;
      p_off += c;
      t_off += (c + 63) >> 6;
    }
    *num_tiles_out = t_off;
  }
  __syncthreads();

  sh_cursor[tid] = (tid < num_experts) ? sh_off[tid] : 0;
  __syncthreads();

  for (int i = tid; i < num_pairs; i += 512) {
    const int e = topk_ids[i];
    if (e >= 0 && e < num_experts) {
      const int dst = atomicAdd(&sh_cursor[e], 1);
      sorted_pairs[dst] = i;
    }
  }
  __syncthreads();

  if (tid < num_experts) {
    const int c = sh_cnt[tid];
    const int base_off = sh_off[tid];
    const int base_t = sh_toff[tid];
    const int n_t = (c + 63) >> 6;
    for (int sub = 0; sub < n_t; ++sub) {
      tile_expert[base_t + sub] = tid;
      tile_start[base_t + sub] = base_off + sub * 64;
      tile_len[base_t + sub] = min(64, c - sub * 64);
    }
  }
}

// Coalesced Z gather + BF16 -> pre-scaled (*64) lop3-permuted FP16 + zero tile_nz_mask!
// Eliminates 32x redundant scattered z_in reads & conversions inside grouped_w1!
// Grid: (num_pairs, 1, 1), blockDim: 96 (latent_dim/8 = 96 threads/pair -> 1 uint4/thread!).
extern "C" __global__ __launch_bounds__(96) void nemochonk_moe_gather_z_fp16(
    const uint16_t* __restrict__ z_in,       // [M, latent_dim] BF16
    const int32_t* __restrict__ sorted_pairs,// [num_pairs]
    uint32_t* __restrict__ z_sorted_fp16,    // [num_pairs, num_blocks * 16] uint32_t (pre-scaled FP16)
    uint32_t* __restrict__ tile_nz_mask,     // [max_tiles * 4] uint32_t (zeroed in-flight, nullable)
    int num_pairs,
    int max_tiles,
    int topk,
    int latent_dim) {
  const int idx = blockIdx.x;
  const int tid = threadIdx.x;
  if (tile_nz_mask != nullptr && idx == 0) {
    const int n_mask = max_tiles * 4;
    for (int i = tid; i < n_mask; i += blockDim.x) {
      tile_nz_mask[i] = 0u;
    }
  }
  if (idx >= num_pairs) return;
  const int tok = __ldg(&sorted_pairs[idx]) / topk;
  const int n_groups = latent_dim >> 3; // 96
  __shared__ uint32_t sh_tmp[24 * 16]; // 1.5 KiB (latent_dim <= 768)
  for (int grp = tid; grp < n_groups; grp += blockDim.x) {
    const int blk = grp >> 2;
    const int word = grp & 3;
    const uint4 v = __ldg(&reinterpret_cast<const uint4*>(
        z_in + static_cast<size_t>(tok) * latent_dim)[grp]);
    const uint16_t* zp = reinterpret_cast<const uint16_t*>(&v);
    __half2 h0 = __floats2half2_rn(bf16_to_f32(zp[0]) * 64.0f, bf16_to_f32(zp[4]) * 64.0f);
    __half2 h1 = __floats2half2_rn(bf16_to_f32(zp[1]) * 64.0f, bf16_to_f32(zp[5]) * 64.0f);
    __half2 h2 = __floats2half2_rn(bf16_to_f32(zp[2]) * 64.0f, bf16_to_f32(zp[6]) * 64.0f);
    __half2 h3 = __floats2half2_rn(bf16_to_f32(zp[3]) * 64.0f, bf16_to_f32(zp[7]) * 64.0f);
    uint32_t* dst = sh_tmp + blk * 16;
    dst[word]      = *reinterpret_cast<const uint32_t*>(&h0);
    dst[4 + word]  = *reinterpret_cast<const uint32_t*>(&h1);
    dst[8 + word]  = *reinterpret_cast<const uint32_t*>(&h2);
    dst[12 + word] = *reinterpret_cast<const uint32_t*>(&h3);
  }
  __syncthreads();
  uint4* dst_u4 = reinterpret_cast<uint4*>(z_sorted_fp16) + static_cast<size_t>(idx) * n_groups;
  const uint4* src_u4 = reinterpret_cast<const uint4*>(sh_tmp);
  for (int i = tid; i < n_groups; i += blockDim.x) {
    dst_u4[i] = src_u4[i];
  }
}

// Wave 9 Tensor-Core Grouped 64-token-reuse MXFP4 w1 + clamped_relu2 + coalesced sorted FP16 output!
// 256 rows/CTA (8 warps x 32 rows/warp = 2 M-tiles -> 2x MMA ILP, 2x less z reads, 1 warp = 1 w2 block!).
// Reads pre-scaled lop3-ordered z_sorted_fp16 via raw LDG.128->STS.128 (zero ALU!) and writes
// pre-scaled lop3-ordered act_sorted_fp16 via coalesced 64B warp stores + 1-atomic/tile tile_nz_mask!
// Grid: (ceil(hidden_inter/256) = 16, max_tiles, 1), blockDim: 256.
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_mxfp4_grouped_w1_relu2(
    const uint32_t* __restrict__ z_sorted_fp16, // [T*topk, num_blocks*16] pre-scaled FP16
    const uint8_t* __restrict__ w1_all,         // [E, 4096, 384] uint8
    const uint8_t* __restrict__ s1_all,         // [E, 4096,  24] uint8
    const int32_t* __restrict__ tile_expert,    // [max_tiles]
    const int32_t* __restrict__ tile_start,     // [max_tiles]
    const int32_t* __restrict__ tile_len,       // [max_tiles]
    const int32_t* __restrict__ num_tiles,      // [1]
    uint32_t* __restrict__ act_sorted_fp16,     // [T*topk, (hidden_inter/32)*16] pre-scaled FP16
    uint32_t* __restrict__ tile_nz_mask_out,    // [max_tiles, 4] uint32 (nullable)
    int hidden_inter,
    int latent_dim,
    float clamp_scale) {
  const int tile_id = blockIdx.y;
  if (tile_id >= *num_tiles) return;

  const int eid = tile_expert[tile_id];
  const int t_start = tile_start[tile_id];
  const int t_len = tile_len[tile_id]; // 1..64
  const int n_tok_groups = (t_len + 7) >> 3; // 1..8
  const int load_toks = n_tok_groups << 3;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5; // 0..7
  const int lane = tid & 31;
  const int g = lane >> 2;      // 0..7
  const int t = lane & 3;       // 0..3

  // Double-buffered SMEM (2 x 20.48 KiB = 40.96 KiB) with cp.async.cg.shared.global!
  __shared__ __align__(16) uint32_t sh_z[2][64 * 4 * 20];

  const int row_base = blockIdx.x * 256 + warp_id * 32;
  const int row0 = row_base + g;
  const int row1 = row_base + g + 8;
  const int row2 = row_base + g + 16;
  const int row3 = row_base + g + 24;
  const int num_blocks = latent_dim >> 5; // 24 (multiple of 4)
  const int z_row_u4 = latent_dim >> 3;   // 96 uint4/token
  const size_t w_stride_e = static_cast<size_t>(hidden_inter) * (latent_dim >> 1);
  const size_t s_stride_e = static_cast<size_t>(hidden_inter) * num_blocks;
  const uint8_t* we = w1_all + static_cast<size_t>(eid) * w_stride_e;
  const uint8_t* se = s1_all + static_cast<size_t>(eid) * s_stride_e;
  const uint32_t* w_r0 = reinterpret_cast<const uint32_t*>(we + static_cast<size_t>(row0) * (latent_dim >> 1));
  const uint32_t* w_r1 = reinterpret_cast<const uint32_t*>(we + static_cast<size_t>(row1) * (latent_dim >> 1));
  const uint32_t* w_r2 = reinterpret_cast<const uint32_t*>(we + static_cast<size_t>(row2) * (latent_dim >> 1));
  const uint32_t* w_r3 = reinterpret_cast<const uint32_t*>(we + static_cast<size_t>(row3) * (latent_dim >> 1));
  const uint8_t* s_r0 = se + static_cast<size_t>(row0) * num_blocks;
  const uint8_t* s_r1 = se + static_cast<size_t>(row1) * num_blocks;
  const uint8_t* s_r2 = se + static_cast<size_t>(row2) * num_blocks;
  const uint8_t* s_r3 = se + static_cast<size_t>(row3) * num_blocks;

  float acc0[8][4] = {{0.0f}};
  float acc1[8][4] = {{0.0f}};
  const uint4* z_u4 = reinterpret_cast<const uint4*>(z_sorted_fp16);

  auto issue_stage = [&](int stage, int blk_base) {
    const int n_iters = load_toks << 4; // load_toks * 16 (zero int-div!)
    for (int idx = tid; idx < n_iters; idx += 256) {
      const int u = idx >> 4;
      const int grp = idx & 15;
      const int lb = grp >> 2;
      const int word = grp & 3;
      uint32_t* dst = sh_z[stage] + u * 80 + lb * 20 + word * 4;
      if (u < t_len) {
        const void* src = &z_u4[static_cast<size_t>(t_start + u) * z_row_u4 + blk_base * 4 + grp];
        uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src));
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  const int n_stages = num_blocks >> 2; // 6
  if (n_stages > 0) issue_stage(0, 0);

  for (int st = 0; st < n_stages; ++st) {
    const int blk_base = st << 2;
    const int cur = st & 1;
    if (st + 1 < n_stages) {
      issue_stage(cur ^ 1, blk_base + 4);
      asm volatile("cp.async.wait_group 1;\n" ::);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();

    if (row3 < hidden_inter) {
      uint32_t wl0 = __ldg(&w_r0[blk_base * 4 + t]);
      uint32_t wl1 = __ldg(&w_r1[blk_base * 4 + t]);
      uint32_t wl2 = __ldg(&w_r2[blk_base * 4 + t]);
      uint32_t wl3 = __ldg(&w_r3[blk_base * 4 + t]);
      uint32_t sc0_4 = *reinterpret_cast<const uint32_t*>(s_r0 + blk_base);
      uint32_t sc1_4 = *reinterpret_cast<const uint32_t*>(s_r1 + blk_base);
      uint32_t sc2_4 = *reinterpret_cast<const uint32_t*>(s_r2 + blk_base);
      uint32_t sc3_4 = *reinterpret_cast<const uint32_t*>(s_r3 + blk_base);
#pragma unroll
      for (int lb = 0; lb < 4; ++lb) {
        const float sc0 = ue8m0_to_f32(static_cast<uint8_t>((sc0_4 >> (lb * 8)) & 0xFFu)) * 256.0f;
        const float sc1 = ue8m0_to_f32(static_cast<uint8_t>((sc1_4 >> (lb * 8)) & 0xFFu)) * 256.0f;
        const float sc2 = ue8m0_to_f32(static_cast<uint8_t>((sc2_4 >> (lb * 8)) & 0xFFu)) * 256.0f;
        const float sc3 = ue8m0_to_f32(static_cast<uint8_t>((sc3_4 >> (lb * 8)) & 0xFFu)) * 256.0f;

        const uint32_t a0_0 = lop3_e2m1_u32(wl0 << 9, wl0 << 12);
        const uint32_t a1_0 = lop3_e2m1_u32(wl1 << 9, wl1 << 12);
        const uint32_t a2_0 = lop3_e2m1_u32(wl0 << 5, wl0 << 8);
        const uint32_t a3_0 = lop3_e2m1_u32(wl1 << 5, wl1 << 8);
        const uint32_t a0_1 = lop3_e2m1_u32(wl2 << 9, wl2 << 12);
        const uint32_t a1_1 = lop3_e2m1_u32(wl3 << 9, wl3 << 12);
        const uint32_t a2_1 = lop3_e2m1_u32(wl2 << 5, wl2 << 8);
        const uint32_t a3_1 = lop3_e2m1_u32(wl3 << 5, wl3 << 8);

        const uint32_t b0_0 = lop3_e2m1_u32(wl0 << 1, wl0 << 4);
        const uint32_t b1_0 = lop3_e2m1_u32(wl1 << 1, wl1 << 4);
        const uint32_t b2_0 = lop3_e2m1_u32(wl0 >> 3, wl0);
        const uint32_t b3_0 = lop3_e2m1_u32(wl1 >> 3, wl1);
        const uint32_t b0_1 = lop3_e2m1_u32(wl2 << 1, wl2 << 4);
        const uint32_t b1_1 = lop3_e2m1_u32(wl3 << 1, wl3 << 4);
        const uint32_t b2_1 = lop3_e2m1_u32(wl2 >> 3, wl2);
        const uint32_t b3_1 = lop3_e2m1_u32(wl3 >> 3, wl3);

        // Prefetch lb + 1 weights BEFORE MMA loop (hides HBM2e latency behind Tensor Cores!)
        if (lb + 1 < 4) {
          wl0 = __ldg(&w_r0[(blk_base + lb + 1) * 4 + t]);
          wl1 = __ldg(&w_r1[(blk_base + lb + 1) * 4 + t]);
          wl2 = __ldg(&w_r2[(blk_base + lb + 1) * 4 + t]);
          wl3 = __ldg(&w_r3[(blk_base + lb + 1) * 4 + t]);
        }

        const int b_off = lb * 20;
#pragma unroll
        for (int tg = 0; tg < 8; ++tg) {
          if (tg < n_tok_groups) {
            const uint32_t* bt = sh_z[cur] + (tg * 8 + g) * 80 + b_off;
            const uint32_t x0 = bt[t], x1 = bt[4 + t], x2 = bt[8 + t], x3 = bt[12 + t];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
            mma_m16n8k16_f16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, x0, x1, 0.0f, 0.0f, 0.0f, 0.0f);
            mma_m16n8k16_f16(e0, e1, e2, e3, a0_1, a1_1, a2_1, a3_1, x0, x1, 0.0f, 0.0f, 0.0f, 0.0f);
            mma_m16n8k16_f16(d0, d1, d2, d3, b0_0, b1_0, b2_0, b3_0, x2, x3, d0, d1, d2, d3);
            mma_m16n8k16_f16(e0, e1, e2, e3, b0_1, b1_1, b2_1, b3_1, x2, x3, e0, e1, e2, e3);
            acc0[tg][0] = fmaf(d0, sc0, acc0[tg][0]);
            acc0[tg][1] = fmaf(d1, sc0, acc0[tg][1]);
            acc0[tg][2] = fmaf(d2, sc1, acc0[tg][2]);
            acc0[tg][3] = fmaf(d3, sc1, acc0[tg][3]);
            acc1[tg][0] = fmaf(e0, sc2, acc1[tg][0]);
            acc1[tg][1] = fmaf(e1, sc2, acc1[tg][1]);
            acc1[tg][2] = fmaf(e2, sc3, acc1[tg][2]);
            acc1[tg][3] = fmaf(e3, sc3, acc1[tg][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  // Coalesced epilogue: reuse sh_z[0] as per-warp sh_ep[8][8][32] uint16_t (4 KiB!)
  if (row3 < hidden_inter) {
    const float inv_s = 1.0f / clamp_scale;
    auto act_f32 = [&](float x) -> float {
      if (x <= 0.0f) return 0.0f;
      float c = bf16_to_f32(f32_to_bf16(clamp_scale * fast_tanhf(x * inv_s)));
      float r = fmaxf(0.0f, c);
      return bf16_to_f32(f32_to_bf16(r * r)) * 64.0f;
    };
    const int out_blk = row_base >> 5;
    const int act_stride_u32 = (hidden_inter >> 5) * 16; // 2048 uint32_t/token
    uint16_t* sh_ep = reinterpret_cast<uint16_t*>(sh_z[0]) + warp_id * (8 * 32);
    uint32_t blk_any_nz = 0u;

#pragma unroll
    for (int tg = 0; tg < 8; ++tg) {
      if (tg < n_tok_groups) {
        const int u_base = tg * 8;
        const int u0_l = t * 2;
        const int u1_l = u0_l + 1;
        if (u_base + u0_l < t_len) {
          float v0 = act_f32(acc0[tg][0]), v1 = act_f32(acc0[tg][2]);
          float v2 = act_f32(acc1[tg][0]), v3 = act_f32(acc1[tg][2]);
          uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
          uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
          uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
          uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
          sh_ep[u0_l * 32 + g]      = h0;
          sh_ep[u0_l * 32 + g + 8]  = h1;
          sh_ep[u0_l * 32 + g + 16] = h2;
          sh_ep[u0_l * 32 + g + 24] = h3;
          blk_any_nz |= (h0 | h1 | h2 | h3) & 0x7FFFu;
        }
        if (u_base + u1_l < t_len) {
          float v0 = act_f32(acc0[tg][1]), v1 = act_f32(acc0[tg][3]);
          float v2 = act_f32(acc1[tg][1]), v3 = act_f32(acc1[tg][3]);
          uint16_t h0 = __half_as_ushort(__float2half_rn(v0));
          uint16_t h1 = __half_as_ushort(__float2half_rn(v1));
          uint16_t h2 = __half_as_ushort(__float2half_rn(v2));
          uint16_t h3 = __half_as_ushort(__float2half_rn(v3));
          sh_ep[u1_l * 32 + g]      = h0;
          sh_ep[u1_l * 32 + g + 8]  = h1;
          sh_ep[u1_l * 32 + g + 16] = h2;
          sh_ep[u1_l * 32 + g + 24] = h3;
          blk_any_nz |= (h0 | h1 | h2 | h3) & 0x7FFFu;
        }
        __syncwarp();
        const int sub_tok = lane >> 4;
        const int out_w = lane & 15;
        const int sub = out_w >> 2;
        const int word = out_w & 3;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int ul = p * 2 + sub_tok;
          const int u = u_base + ul;
          if (u < t_len) {
            const uint16_t* row_h = sh_ep + ul * 32 + word * 8;
            const uint32_t packed = static_cast<uint32_t>(row_h[sub]) |
                                    (static_cast<uint32_t>(row_h[sub + 4]) << 16);
            act_sorted_fp16[static_cast<size_t>(t_start + u) * act_stride_u32 + out_blk * 16 + out_w] = packed;
          }
        }
        __syncwarp();
      }
    }
    if (tile_nz_mask_out != nullptr && __any_sync(0xffffffffu, blk_any_nz != 0u) && lane == 0) {
      atomicOr(&tile_nz_mask_out[static_cast<size_t>(tile_id) * 4 + (out_blk >> 5)],
               1u << (out_blk & 31));
    }
  }
}

// Wave 9 Tensor-Core Grouped 64-token-reuse MXFP4 w2_exp (256 rows/CTA -> gridDim.x = 3 -> 4x less act reads!).
// Reads pre-scaled lop3-ordered act_sorted_fp16 via raw LDG.128->STS.128 (zero gather, zero conversion!),
// 8 warps x 32 rows/warp = 256 rows/CTA (2 M-tiles -> 2x MMA ILP), coalesced y_exp_out stores!
// Grid: (ceil(latent_dim/256) = 3, max_tiles, 1), blockDim: 256.
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_mxfp4_grouped_w2_exp(
    const uint32_t* __restrict__ act_sorted_fp16, // [T*topk, (hidden_inter/32)*16] pre-scaled FP16
    const uint32_t* __restrict__ tile_nz_mask_in, // [max_tiles, 4] uint32 (nullable)
    const uint8_t* __restrict__ w2_all,           // [E, 768, 2048] uint8
    const uint8_t* __restrict__ s2_all,           // [E, 768,  128] uint8
    const int32_t* __restrict__ sorted_pairs,     // [T*topk]
    const int32_t* __restrict__ tile_expert,      // [max_tiles]
    const int32_t* __restrict__ tile_start,       // [max_tiles]
    const int32_t* __restrict__ tile_len,         // [max_tiles]
    const int32_t* __restrict__ num_tiles,        // [1]
    uint16_t* __restrict__ y_exp_out,             // [T*topk, 768] BF16
    int latent_dim,
    int hidden_inter) {
  const int tile_id = blockIdx.y;
  if (tile_id >= *num_tiles) return;

  const int eid = tile_expert[tile_id];
  const int t_start = tile_start[tile_id];
  const int t_len = tile_len[tile_id]; // 1..64
  const int n_tok_groups = (t_len + 7) >> 3;
  const int load_toks = n_tok_groups << 3;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5; // 0..7
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  __shared__ int32_t sh_pairs[64];
  __shared__ uint32_t sh_union_mask[4];
  __shared__ __align__(16) uint32_t sh_a[2][64 * 4 * 20]; // 40.96 KiB double-buffered cp.async!

  if (tid < t_len) sh_pairs[tid] = __ldg(&sorted_pairs[t_start + tid]);
  if (tid < 4) {
    sh_union_mask[tid] = (tile_nz_mask_in != nullptr)
        ? __ldg(&tile_nz_mask_in[static_cast<size_t>(tile_id) * 4 + tid])
        : 0xFFFFFFFFu;
  }
  __syncthreads();

  const int row_base = blockIdx.x * 256 + warp_id * 32;
  const int row0 = row_base + g;
  const int row1 = row_base + g + 8;
  const int row2 = row_base + g + 16;
  const int row3 = row_base + g + 24;
  const int num_blocks = hidden_inter >> 5; // 128 (multiple of 4)
  const int act_row_u4 = hidden_inter >> 3; // 512 uint4/token
  const size_t w_stride_e = static_cast<size_t>(latent_dim) * (hidden_inter >> 1);
  const size_t s_stride_e = static_cast<size_t>(latent_dim) * num_blocks;
  const uint8_t* we = w2_all + static_cast<size_t>(eid) * w_stride_e;
  const uint8_t* se = s2_all + static_cast<size_t>(eid) * s_stride_e;
  const uint32_t* w_r0 = reinterpret_cast<const uint32_t*>(we + static_cast<size_t>(row0) * (hidden_inter >> 1));
  const uint32_t* w_r1 = reinterpret_cast<const uint32_t*>(we + static_cast<size_t>(row1) * (hidden_inter >> 1));
  const uint32_t* w_r2 = reinterpret_cast<const uint32_t*>(we + static_cast<size_t>(row2) * (hidden_inter >> 1));
  const uint32_t* w_r3 = reinterpret_cast<const uint32_t*>(we + static_cast<size_t>(row3) * (hidden_inter >> 1));
  const uint8_t* s_r0 = se + static_cast<size_t>(row0) * num_blocks;
  const uint8_t* s_r1 = se + static_cast<size_t>(row1) * num_blocks;
  const uint8_t* s_r2 = se + static_cast<size_t>(row2) * num_blocks;
  const uint8_t* s_r3 = se + static_cast<size_t>(row3) * num_blocks;

  float acc0[8][4] = {{0.0f}};
  float acc1[8][4] = {{0.0f}};
  const uint4* act_u4 = reinterpret_cast<const uint4*>(act_sorted_fp16);

  // Build compacted list of active 4-block stages so cp.async double-buffering never loads skipped stages!
  __shared__ uint8_t sh_active_st[32];
  __shared__ int sh_n_active;
  if (tid == 0) {
    int cnt = 0;
    const int total_st = num_blocks >> 2;
    for (int st = 0; st < total_st; ++st) {
      const int bb = st << 2;
      if (((sh_union_mask[bb >> 5] >> (bb & 31)) & 0xFu) != 0u) {
        sh_active_st[cnt++] = static_cast<uint8_t>(st);
      }
    }
    sh_n_active = cnt;
  }
  __syncthreads();
  const int n_active = sh_n_active;

  auto issue_stage = [&](int stage, int blk_base) {
    const int n_iters = load_toks << 4; // load_toks * 16 (zero int-div!)
    for (int idx = tid; idx < n_iters; idx += 256) {
      const int u = idx >> 4;
      const int grp = idx & 15;
      const int lb = grp >> 2;
      const int word = grp & 3;
      uint32_t* dst = sh_a[stage] + u * 80 + lb * 20 + word * 4;
      if (u < t_len) {
        const void* src = &act_u4[static_cast<size_t>(t_start + u) * act_row_u4 + blk_base * 4 + grp];
        uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src));
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  if (n_active > 0) issue_stage(0, static_cast<int>(sh_active_st[0]) << 2);

  for (int ai = 0; ai < n_active; ++ai) {
    const int blk_base = static_cast<int>(sh_active_st[ai]) << 2;
    const uint32_t m4 = (sh_union_mask[blk_base >> 5] >> (blk_base & 31)) & 0xFu;
    const int cur = ai & 1;
    if (ai + 1 < n_active) {
      issue_stage(cur ^ 1, static_cast<int>(sh_active_st[ai + 1]) << 2);
      asm volatile("cp.async.wait_group 1;\n" ::);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();

    if (row3 < latent_dim) {
      uint32_t sc0_4 = *reinterpret_cast<const uint32_t*>(s_r0 + blk_base);
      uint32_t sc1_4 = *reinterpret_cast<const uint32_t*>(s_r1 + blk_base);
      uint32_t sc2_4 = *reinterpret_cast<const uint32_t*>(s_r2 + blk_base);
      uint32_t sc3_4 = *reinterpret_cast<const uint32_t*>(s_r3 + blk_base);
      uint32_t wl0 = __ldg(&w_r0[blk_base * 4 + t]);
      uint32_t wl1 = __ldg(&w_r1[blk_base * 4 + t]);
      uint32_t wl2 = __ldg(&w_r2[blk_base * 4 + t]);
      uint32_t wl3 = __ldg(&w_r3[blk_base * 4 + t]);
#pragma unroll
      for (int lb = 0; lb < 4; ++lb) {
        const uint32_t cur_wl0 = wl0, cur_wl1 = wl1, cur_wl2 = wl2, cur_wl3 = wl3;
        if (lb + 1 < 4) {
          wl0 = __ldg(&w_r0[(blk_base + lb + 1) * 4 + t]);
          wl1 = __ldg(&w_r1[(blk_base + lb + 1) * 4 + t]);
          wl2 = __ldg(&w_r2[(blk_base + lb + 1) * 4 + t]);
          wl3 = __ldg(&w_r3[(blk_base + lb + 1) * 4 + t]);
        }
        if (((m4 >> lb) & 1u) == 0u) continue;
        const float sc0 = ue8m0_to_f32(static_cast<uint8_t>((sc0_4 >> (lb * 8)) & 0xFFu)) * 256.0f;
        const float sc1 = ue8m0_to_f32(static_cast<uint8_t>((sc1_4 >> (lb * 8)) & 0xFFu)) * 256.0f;
        const float sc2 = ue8m0_to_f32(static_cast<uint8_t>((sc2_4 >> (lb * 8)) & 0xFFu)) * 256.0f;
        const float sc3 = ue8m0_to_f32(static_cast<uint8_t>((sc3_4 >> (lb * 8)) & 0xFFu)) * 256.0f;

        const uint32_t a0_0 = lop3_e2m1_u32(cur_wl0 << 9, cur_wl0 << 12);
        const uint32_t a1_0 = lop3_e2m1_u32(cur_wl1 << 9, cur_wl1 << 12);
        const uint32_t a2_0 = lop3_e2m1_u32(cur_wl0 << 5, cur_wl0 << 8);
        const uint32_t a3_0 = lop3_e2m1_u32(cur_wl1 << 5, cur_wl1 << 8);
        const uint32_t a0_1 = lop3_e2m1_u32(cur_wl2 << 9, cur_wl2 << 12);
        const uint32_t a1_1 = lop3_e2m1_u32(cur_wl3 << 9, cur_wl3 << 12);
        const uint32_t a2_1 = lop3_e2m1_u32(cur_wl2 << 5, cur_wl2 << 8);
        const uint32_t a3_1 = lop3_e2m1_u32(cur_wl3 << 5, cur_wl3 << 8);

        const uint32_t b0_0 = lop3_e2m1_u32(cur_wl0 << 1, cur_wl0 << 4);
        const uint32_t b1_0 = lop3_e2m1_u32(cur_wl1 << 1, cur_wl1 << 4);
        const uint32_t b2_0 = lop3_e2m1_u32(cur_wl0 >> 3, cur_wl0);
        const uint32_t b3_0 = lop3_e2m1_u32(cur_wl1 >> 3, cur_wl1);
        const uint32_t b0_1 = lop3_e2m1_u32(cur_wl2 << 1, cur_wl2 << 4);
        const uint32_t b1_1 = lop3_e2m1_u32(cur_wl3 << 1, cur_wl3 << 4);
        const uint32_t b2_1 = lop3_e2m1_u32(cur_wl2 >> 3, cur_wl2);
        const uint32_t b3_1 = lop3_e2m1_u32(cur_wl3 >> 3, cur_wl3);

        const int b_off = lb * 20;
#pragma unroll
        for (int tg = 0; tg < 8; ++tg) {
          if (tg < n_tok_groups) {
            const uint32_t* bt = sh_a[cur] + (tg * 8 + g) * 80 + b_off;
            const uint32_t x0 = bt[t], x1 = bt[4 + t], x2 = bt[8 + t], x3 = bt[12 + t];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
            mma_m16n8k16_f16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, x0, x1, 0.0f, 0.0f, 0.0f, 0.0f);
            mma_m16n8k16_f16(e0, e1, e2, e3, a0_1, a1_1, a2_1, a3_1, x0, x1, 0.0f, 0.0f, 0.0f, 0.0f);
            mma_m16n8k16_f16(d0, d1, d2, d3, b0_0, b1_0, b2_0, b3_0, x2, x3, d0, d1, d2, d3);
            mma_m16n8k16_f16(e0, e1, e2, e3, b0_1, b1_1, b2_1, b3_1, x2, x3, e0, e1, e2, e3);
            acc0[tg][0] = fmaf(d0, sc0, acc0[tg][0]);
            acc0[tg][1] = fmaf(d1, sc0, acc0[tg][1]);
            acc0[tg][2] = fmaf(d2, sc1, acc0[tg][2]);
            acc0[tg][3] = fmaf(d3, sc1, acc0[tg][3]);
            acc1[tg][0] = fmaf(e0, sc2, acc1[tg][0]);
            acc1[tg][1] = fmaf(e1, sc2, acc1[tg][1]);
            acc1[tg][2] = fmaf(e2, sc3, acc1[tg][2]);
            acc1[tg][3] = fmaf(e3, sc3, acc1[tg][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  // Coalesced BF16 epilogue via per-warp sh_ep (64B sectors per token!)
  if (row3 < latent_dim) {
    uint16_t* sh_ep = reinterpret_cast<uint16_t*>(sh_a[0]) + warp_id * (8 * 32);
#pragma unroll
    for (int tg = 0; tg < 8; ++tg) {
      if (tg < n_tok_groups) {
        const int u_base = tg * 8;
        const int u0_l = t * 2;
        const int u1_l = u0_l + 1;
        if (u_base + u0_l < t_len) {
          sh_ep[u0_l * 32 + g]      = f32_to_bf16(acc0[tg][0]);
          sh_ep[u0_l * 32 + g + 8]  = f32_to_bf16(acc0[tg][2]);
          sh_ep[u0_l * 32 + g + 16] = f32_to_bf16(acc1[tg][0]);
          sh_ep[u0_l * 32 + g + 24] = f32_to_bf16(acc1[tg][2]);
        }
        if (u_base + u1_l < t_len) {
          sh_ep[u1_l * 32 + g]      = f32_to_bf16(acc0[tg][1]);
          sh_ep[u1_l * 32 + g + 8]  = f32_to_bf16(acc0[tg][3]);
          sh_ep[u1_l * 32 + g + 16] = f32_to_bf16(acc1[tg][1]);
          sh_ep[u1_l * 32 + g + 24] = f32_to_bf16(acc1[tg][3]);
        }
        __syncwarp();
        const int sub_tok = lane >> 4;
        const int c2 = lane & 15;
        const uint32_t* ep_u32 = reinterpret_cast<const uint32_t*>(sh_ep);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int ul = p * 2 + sub_tok;
          const int u = u_base + ul;
          if (u < t_len) {
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
                y_exp_out + static_cast<size_t>(sh_pairs[u]) * latent_dim + row_base);
            dst_u32[c2] = ep_u32[ul * 16 + c2];
          }
        }
        __syncwarp();
      }
    }
  }
}
