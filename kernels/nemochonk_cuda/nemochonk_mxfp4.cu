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

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// Exact zero-I2F, zero-SMEM, zero-branch OCP FP4 E2M1 -> FP32 bit-decode on full-rate INT32 pipe:
// m=0 -> 0x00000000 (0.0), m=1 -> 0x3F000000 (0.5), m=2..7 -> 0x3F000000 + (m << 22) (1.0..6.0).
__device__ __forceinline__ float decode_e2m1_fast(uint32_t nib) {
  const uint32_t m = nib & 7u;
  uint32_t bits = (m == 0u) ? 0u : ((m == 1u) ? 0x3F000000u : (0x3F000000u + (m << 22)));
  bits |= (nib & 8u) << 28;
  return __uint_as_float(bits);
}

// Dot product of 8 FP4 nibbles packed in one uint32_t against 8 FP32 activations in SMEM.
__device__ __forceinline__ float dot8_e2m1(
    uint32_t w_u32, const float* __restrict__ x8) {
  float sum = 0.0f;
  sum = fmaf(decode_e2m1_fast(w_u32 & 0xFu), x8[0], sum);
  sum = fmaf(decode_e2m1_fast((w_u32 >> 4) & 0xFu), x8[1], sum);
  sum = fmaf(decode_e2m1_fast((w_u32 >> 8) & 0xFu), x8[2], sum);
  sum = fmaf(decode_e2m1_fast((w_u32 >> 12) & 0xFu), x8[3], sum);
  sum = fmaf(decode_e2m1_fast((w_u32 >> 16) & 0xFu), x8[4], sum);
  sum = fmaf(decode_e2m1_fast((w_u32 >> 20) & 0xFu), x8[5], sum);
  sum = fmaf(decode_e2m1_fast((w_u32 >> 24) & 0xFu), x8[6], sum);
  sum = fmaf(decode_e2m1_fast((w_u32 >> 28) & 0xFu), x8[7], sum);
  return sum;
}

// Dot product of one 32-element MXFP4 block (1 uint4 = 16 bytes) against 32 FP32 activations.
__device__ __forceinline__ float dot32_mxfp4_block(
    uint4 w16, uint8_t scale_u8, const float* __restrict__ x32) {
  float acc = dot8_e2m1(w16.x, x32);
  acc += dot8_e2m1(w16.y, x32 + 8);
  acc += dot8_e2m1(w16.z, x32 + 16);
  acc += dot8_e2m1(w16.w, x32 + 24);
  return acc * ue8m0_to_f32(scale_u8);
}

}  // namespace

// ============================================================================
// 1. MXFP4 w1 (K=768 -> N=4096) + Fused Clamped ReLU^2 + Non-Zero Block Bitmask
// ============================================================================
// Grid: (N / 16 = 256, num_tokens * topk), blockDim: 128 (16 rows x 8 threads/row).
// Pre-converts z[t, 0..767] to FP32 in SMEM (3 KiB) + 64B E2M1 LUT.
extern "C" __global__ __launch_bounds__(128) void nemochonk_mxfp4_w1_relu2_gemv(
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
  const int row_local = tid >> 3; // 0..15
  const int lane8 = tid & 7;      // 0..7
  const int row = blockIdx.x * 16 + row_local;

  __shared__ float sh_z[24 * 33]; // 3.17 KiB (stride-33 padded: 0 SMEM bank conflicts!)
  const uint16_t* z_row = z_in + static_cast<size_t>(t) * latent_dim;
  for (int i = tid; i < latent_dim; i += 128) {
    sh_z[(i >> 5) * 33 + (i & 31)] = bf16_to_f32(z_row[i]);
  }
  __syncthreads();

  if (row >= hidden_inter) return;

  const int num_blocks = latent_dim >> 5; // 24
  const size_t w_stride_e = static_cast<size_t>(hidden_inter) * (latent_dim >> 1);
  const size_t s_stride_e = static_cast<size_t>(hidden_inter) * num_blocks;
  const uint4* w_row = reinterpret_cast<const uint4*>(
      w1_all + static_cast<size_t>(eid) * w_stride_e + static_cast<size_t>(row) * (latent_dim >> 1));
  const uint8_t* s_row =
      s1_all + static_cast<size_t>(eid) * s_stride_e + static_cast<size_t>(row) * num_blocks;

  float acc = 0.0f;
  for (int blk = lane8; blk < num_blocks; blk += 8) {
    acc += dot32_mxfp4_block(w_row[blk], s_row[blk], sh_z + blk * 33);
  }

  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);

  if (lane8 == 0) {
    const float inv_s = 1.0f / clamp_scale;
    const float c = bf16_to_f32(f32_to_bf16(clamp_scale * tanhf(acc * inv_s)));
    const float r = fmaxf(0.0f, c);
    const uint16_t out_bits = f32_to_bf16(r * r);
    act_out[static_cast<size_t>(pair) * hidden_inter + row] = out_bits;

    if ((out_bits & 0x7FFFu) != 0) {
      const int out_blk = row >> 5; // 0..127
      atomicOr(&nz_mask_out[static_cast<size_t>(pair) * 4 + (out_blk >> 5)],
               1u << (out_blk & 31));
    }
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
// Runs ALL active experts across ALL tokens concurrently across all SMs with 1 barrier,
// pre-converted FP32 SMEM activations (16 KiB), 64B E2M1 LUT, and zero-block skip!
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

  __shared__ float sh_a[128 * 33]; // 16.9 KiB FP32 (stride-33 padded: 0 SMEM bank conflicts!)
  __shared__ uint32_t sh_mask[4];

  const uint4* a_src = reinterpret_cast<const uint4*>(
      act_in + static_cast<size_t>(pair) * hidden_inter);
  const int vec_cnt = hidden_inter >> 3; // 512 uint4s = 4096 BF16s
  for (int i = tid; i < vec_cnt; i += 256) {
    uint4 v = a_src[i];
    const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
    const int base = i * 8;
    float* dst = sh_a + (base >> 5) * 33 + (base & 31);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      dst[j] = bf16_to_f32(p[j]);
    }
  }
  if (tid < 4) {
    sh_mask[tid] = (nz_mask_in != nullptr)
        ? nz_mask_in[static_cast<size_t>(pair) * 4 + tid]
        : 0xFFFFFFFFu;
  }
  __syncthreads();

  if (row >= latent_dim) return;

  const int num_blocks = hidden_inter >> 5; // 128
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
    if ((sh_mask[blk >> 5] >> (blk & 31)) & 1u) {
      acc += dot32_mxfp4_block(w_row[blk], s_row[blk], sh_a + blk * 33);
    }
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

  __shared__ float sh_a[4096]; // 16 KiB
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
    for (int i = tid; i < vec_cnt; i += 128) {
      uint4 v = a_src[i];
      const uint16_t* p = reinterpret_cast<const uint16_t*>(&v);
      float* dst = sh_a + i * 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) dst[j] = bf16_to_f32(p[j]);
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
          acc += dot32_mxfp4_block(w_row[blk], s_row[blk], sh_a + blk * 32);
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
