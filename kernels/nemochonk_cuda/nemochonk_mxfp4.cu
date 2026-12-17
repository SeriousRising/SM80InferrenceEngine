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
// - Branchless FP4 E2M1 register decode (0 local memory, 0 spills)
// - Fused clamped_relu2(16.0) epilogue in w1 + 128-bit non-zero block mask for w2 zero-block skip
// - Deterministic zero-atomic top-k weighted reduction in w2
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

// Exact OCP FP4 E2M1 decode without local memory array spills.
// Bit 3 = sign, bits 2:1 = exp (0..3), bit 0 = mantissa (0..1):
// mag: 0->0.0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0.
__device__ __forceinline__ float decode_e2m1(uint32_t code) {
  const uint32_t m = code & 7u;
  // Exact piecewise formula using pure ALU:
  // m=0: 0.0, 1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0, 5: 3.0, 6: 4.0, 7: 6.0
  // Notice: for m < 4: m * 0.5f; for m >= 4: ((m & 1) ? 1.5f : 1.0f) * (1 << ((m >> 1) - 1))
  // Even simpler with bit-packed FP32 or select:
  float val;
  if (m < 4u) {
    val = static_cast<float>(m) * 0.5f;
  } else {
    float base = (m & 2u) ? 4.0f : 2.0f;
    val = (m & 1u) ? (base * 1.5f) : base;
  }
  return (code & 8u) ? -val : val;
}

// Dot product of 8 FP4 nibbles packed in one uint32_t against 8 BF16 activations (in SMEM).
__device__ __forceinline__ float dot8_e2m1_bf16(uint32_t w_u32, const uint16_t* x8) {
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t nib = (w_u32 >> (i * 4)) & 0xFu;
    sum = fmaf(decode_e2m1(nib), bf16_to_f32(x8[i]), sum);
  }
  return sum;
}

// Dot product of one 32-element MXFP4 block (1 uint4 = 16 bytes) against 32 BF16 activations.
__device__ __forceinline__ float dot32_mxfp4_block(
    uint4 w16, uint8_t scale_u8, const uint16_t* x32) {
  float acc = dot8_e2m1_bf16(w16.x, x32);
  acc += dot8_e2m1_bf16(w16.y, x32 + 8);
  acc += dot8_e2m1_bf16(w16.z, x32 + 16);
  acc += dot8_e2m1_bf16(w16.w, x32 + 24);
  return acc * ue8m0_to_f32(scale_u8);
}

}  // namespace

// ============================================================================
// 1. MXFP4 w1 (K=768 -> N=4096) + Fused Clamped ReLU^2 + Non-Zero Block Bitmask
// ============================================================================
// Grid: (N / 16 = 256, num_tokens * topk), blockDim: 128 (16 rows x 8 threads/row).
// Each of the 8 threads per row processes 3 blocks of 32 (3 x 8 = 24 blocks = 768).
// Consecutive 8 threads read 8 x 16B = 128B (exact L2 cache line).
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
    int latent_dim,     // 768 (must be 768 -> 24 blocks of 32)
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

  // Load z[t, 0..767] into SMEM (1.5 KiB)
  __shared__ uint16_t sh_z[768];
  const uint16_t* z_row = z_in + static_cast<size_t>(t) * latent_dim;
  for (int i = tid; i < latent_dim; i += 128) {
    sh_z[i] = z_row[i];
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
    uint4 w16 = w_row[blk];
    uint8_t su = s_row[blk];
    acc += dot32_mxfp4_block(w16, su, sh_z + blk * 32);
  }

  // Reduce across the 8 threads in this row (sub-warp xor reduction)
  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);

  if (lane8 == 0) {
    // Exact ML5 clamped_relu2 with BF16 rounding point
    const float inv_s = 1.0f / clamp_scale;
    const float c = bf16_to_f32(f32_to_bf16(clamp_scale * tanhf(acc * inv_s)));
    const float r = fmaxf(0.0f, c);
    const uint16_t out_bits = f32_to_bf16(r * r);
    act_out[static_cast<size_t>(pair) * hidden_inter + row] = out_bits;

    // Mark the 32-element block non-zero if any of its 32 outputs is non-zero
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
// 2. MXFP4 w2 (K=4096 -> N=768) + Zero-Block Skip + Top-K Weighted Reduction
// ============================================================================
// Grid: (N / 4 = 192, num_tokens), blockDim: 128 (4 warps = 4 output rows per CTA).
// Loops deterministically over k = 0..topk-1, caching act[t, k, 0..4095] (8 KiB) in SMEM.
// Each warp (32 lanes) processes 128 blocks of 32 (4 blocks/lane) and skips any block
// whose nz_mask bit is 0 (skips ~50%+ of w2 HBM reads from ReLU^2 sparsity!).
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
  const int warp_id = threadIdx.x >> 5; // 0..3
  const int lane = threadIdx.x & 31;    // 0..31
  const int row = blockIdx.x * 4 + warp_id;

  __shared__ uint16_t sh_a[4096]; // 8 KiB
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

    // Cooperatively load act[t, k, 0..4095] into SMEM (uint4 vectorized: 512 uint4s / 128 threads = 4 loads)
    const uint4* a_src = reinterpret_cast<const uint4*>(
        act_in + static_cast<size_t>(pair) * hidden_inter);
    uint4* a_dst = reinterpret_cast<uint4*>(sh_a);
    const int vec_cnt = hidden_inter >> 3; // 512
    for (int i = threadIdx.x; i < vec_cnt; i += 128) {
      a_dst[i] = a_src[i];
    }
    if (threadIdx.x < 4) {
      sh_mask[threadIdx.x] = (nz_mask_in != nullptr)
          ? nz_mask_in[static_cast<size_t>(pair) * 4 + threadIdx.x]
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
      // Warp reduce across all 32 lanes
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
      }
      if (lane == 0) {
        // Match BF16 rounding of individual expert output before weighted sum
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
// Grid: (ceil(K/32), N), blockDim: 32 (1 warp per 32-element block, 1 element/lane).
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
      f32_to_bf16(decode_e2m1(nib) * scale);
}
