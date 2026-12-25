// SPDX-License-Identifier: Apache-2.0
// SM80 device helpers shared by the Muse Glimmer and Qwen3.8-27B kernel sources.
// CUDA 12.0+ compatible (no <cuda_fp8.h>, no SM90+ PTX).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "sm80_primitives.cuh"

// ============================================================================
// BF16 Conversion, Packing & Elementwise Math
// ============================================================================

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
  return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float ldg_bf16_to_f32(const __nv_bfloat16* p) {
  const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
  return bf16_bits_to_f32(bits);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t norm_pair_bf16(
    uint32_t x_pair, uint32_t w_pair, float inv_rms, float w_offset) {
  const float x0 = bf16_lo_f32(x_pair);
  const float x1 = bf16_hi_f32(x_pair);
  const float w0 = w_offset + bf16_lo_f32(w_pair);
  const float w1 = w_offset + bf16_hi_f32(w_pair);
  return pack_bf16x2_rn((x0 * inv_rms) * w0, (x1 * inv_rms) * w1);
}

__device__ __forceinline__ uint4 norm_vec8_bf16(const uint4& x, const uint4& w, const float& inv_rms, const float& w_offset) {
  return make_uint4(
      norm_pair_bf16(x.x, w.x, inv_rms, w_offset),
      norm_pair_bf16(x.y, w.y, inv_rms, w_offset),
      norm_pair_bf16(x.z, w.z, inv_rms, w_offset),
      norm_pair_bf16(x.w, w.w, inv_rms, w_offset));
}

__device__ __forceinline__ uint32_t add_pair_bf16(uint32_t a_pair, uint32_t b_pair) {
  return pack_bf16x2_rn(
      bf16_lo_f32(a_pair) + bf16_lo_f32(b_pair),
      bf16_hi_f32(a_pair) + bf16_hi_f32(b_pair));
}

__device__ __forceinline__ uint32_t swiglu_pair_bf16(uint32_t g_pair, uint32_t u_pair) {
  const float g0 = bf16_lo_f32(g_pair);
  const float g1 = bf16_hi_f32(g_pair);
  const float u0 = bf16_lo_f32(u_pair);
  const float u1 = bf16_hi_f32(u_pair);
  return pack_bf16x2_rn(silu_f32(g0) * u0, silu_f32(g1) * u1);
}

__device__ __forceinline__ bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ int wrap_ring_pos(int pos, int ring_len) {
  if ((ring_len & (ring_len - 1)) == 0) {
    return pos & (ring_len - 1);
  }
  int r = pos % ring_len;
  if (r < 0) r += ring_len;
  return r;
}

// out[i] = silu(gate[i]) * up[i] for i < n, spread over the whole grid.
__device__ __forceinline__ void swiglu_elems_bf16(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, int n) {
  if (n <= 0) return;

  const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);

  if (((n & 7) == 0) && is_aligned_16(gate) && is_aligned_16(up) && is_aligned_16(out)) {
    const int n_vec = n >> 3;
    const uint4* gv = reinterpret_cast<const uint4*>(gate);
    const uint4* uv = reinterpret_cast<const uint4*>(up);
    uint4* ov = reinterpret_cast<uint4*>(out);
    for (int i = tid; i < n_vec; i += stride) {
      const uint4 g8 = gv[i];
      const uint4 u8 = uv[i];
      ov[i] = make_uint4(
          swiglu_pair_bf16(g8.x, u8.x),
          swiglu_pair_bf16(g8.y, u8.y),
          swiglu_pair_bf16(g8.z, u8.z),
          swiglu_pair_bf16(g8.w, u8.w));
    }
  } else {
    for (int i = tid; i < n; i += stride) {
      out[i] = f32_to_bf16(silu_f32(bf16_to_f32(gate[i])) * bf16_to_f32(up[i]));
    }
  }
}

// The part of a BF16 row of H values that thread tid of a bdim-thread block copies.
__device__ __forceinline__ void copy_row_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int H, int tid, int bdim) {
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

// ============================================================================
// Warp & Block Reductions
// ============================================================================

__device__ __forceinline__ float block_reduce_sum(
    float val, float* s_warp, int warp_id, int lane, int n_warps) {
  val = warp_reduce_sum(val);
  if (lane == 0) {
    s_warp[warp_id] = val;
  }
  __syncthreads();
  if (warp_id == 0) {
    float v = (lane < n_warps) ? s_warp[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0) {
      s_warp[0] = v;
    }
  }
  __syncthreads();
  return s_warp[0];
}

// This thread's share of the sum of squares of a BF16 row of n octets.
__device__ __forceinline__ float row_sum_sq_vec8(const uint4* xv, int n, int tid, int bdim) {
  float ss = 0.0f;
  for (int i = tid; i < n; i += bdim) {
    ss += vec8_sum_sq(xv[i]);
  }
  return ss;
}

__device__ __forceinline__ float row_sum_sq(const __nv_bfloat16* x, int n, int tid, int bdim) {
  float ss = 0.0f;
  for (int i = tid; i < n; i += bdim) {
    const float v = bf16_to_f32(x[i]);
    ss = fmaf(v, v, ss);
  }
  return ss;
}

// 1 / rms of an H-wide row from each thread's share ss of its sum of squares.
__device__ __forceinline__ float block_inv_rms(
    float ss, float* s_warp, int warp_id, int lane, int n_warps, int H, float eps) {
  const float total_ss = block_reduce_sum(ss, s_warp, warp_id, lane, n_warps);
  return rsqrtf(total_ss / static_cast<float>(H) + eps);
}

// ============================================================================
// Branchless FP8 E4M3 & FP4 E2M1 (NVFP4) Decoders
// ============================================================================

__device__ __forceinline__ __half2 fp8x2_to_h2_m8(uint32_t u01) {
  const uint32_t u = fp8x2_to_f16x2_m8(u01);
  return *reinterpret_cast<const __half2*>(&u);
}

// Single FP8 E4M3 byte -> FP32 * 2^-8 (exact).
__device__ __forceinline__ float fp8_e4m3_to_f32_m8(uint8_t b) {
  const uint32_t u = fp8x2_to_f16x2_m8(static_cast<uint32_t>(b));
  const __half h = *reinterpret_cast<const __half*>(&u);
  return __half2float(h);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
  return fp8_e4m3_to_f32_m8(b) * 256.0f;
}

// Convert 2 packed FP8 E4M3 scale bytes (byte 0 in bits 0..7, byte 1 in bits 8..15)
// -> float2(s0 * 2^-8, s1 * 2^-8).
__device__ __forceinline__ float2 fp8_u16_to_f2_m8(uint32_t s2) {
  const uint32_t pk = (s2 & 0xFFu) | ((s2 & 0xFF00u) << 8);
  return __half22float2(fp8x2_to_h2_m8(pk));
}

// Convert 2 packed FP8 E4M3 scale bytes (bits 0..15) -> half2(s0 * 2^7, s1 * 2^7).
// Exact for all finite FP8 E4M3 values: max 448 * 128 = 57344 <= 65504,
// min subnormal 2^-9 * 128 = 0.25 (normal FP16).
__device__ __forceinline__ __half2 fp8_u16_to_h2_x128(uint32_t s2) {
  const uint32_t pk = (s2 & 0xFFu) | ((s2 & 0xFF00u) << 8);
  return __hmul2(fp8x2_to_h2_m8(pk), __float2half2_rn(32768.0f));
}

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, __half2 sc) {
  const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), sc);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// 8 E2M1 nibbles of w4 -> a[0..3] = nibble pairs (0, 4), (1, 5), (2, 6), (3, 7), each times 2^-14.
__device__ __forceinline__ void nvfp4_u32_to_f32x8(uint32_t w4, float2 (&a)[4]) {
  a[0] = __half22float2(lop3_e2m1_pair(w4 << 9, w4 << 12));
  a[1] = __half22float2(lop3_e2m1_pair(w4 << 5, w4 << 8));
  a[2] = __half22float2(lop3_e2m1_pair(w4 << 1, w4 << 4));
  a[3] = __half22float2(lop3_e2m1_pair(w4 >> 3, w4));
}

// The nibble pairs of nvfp4_u32_to_f32x8 times sc (which carries the 2^14) -> 8 BF16 in nibble order.
__device__ __forceinline__ uint4 nvfp4_f32x8_to_bf16x8(const float2 (&a)[4], float sc) {
  return make_uint4(
      pack_bf16x2_rn(a[0].x * sc, a[1].x * sc),
      pack_bf16x2_rn(a[2].x * sc, a[3].x * sc),
      pack_bf16x2_rn(a[0].y * sc, a[1].y * sc),
      pack_bf16x2_rn(a[2].y * sc, a[3].y * sc));
}

__device__ __forceinline__ uint4 nvfp4_u32_to_bf16x8(uint32_t w4, float sc) {
  float2 a[4];
  nvfp4_u32_to_f32x8(w4, a);
  return nvfp4_f32x8_to_bf16x8(a, sc);
}

// NVFP4 [N, K] -> BF16 [N, K], K % 16 == 0. gridDim.y == 1: persistent grid, 8 weights/thread
// (1 uint32 load -> 1 contiguous uint4 store). Otherwise one row per blockIdx.y, 16 weights/thread.
__device__ __forceinline__ void nvfp4_dequant_bf16_2d(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ s,
    float gs,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K) {
  if (N <= 0 || K <= 0) return;
  uint4* out4 = reinterpret_cast<uint4*>(out);

  if (gridDim.y == 1) {
    const size_t k8 = static_cast<size_t>(K >> 3);  // always even since K % 16 == 0
    const size_t total8 = static_cast<size_t>(N) * k8;
    const size_t stride = static_cast<size_t>(gridDim.x) * 256;
    const uint32_t* w1 = reinterpret_cast<const uint32_t*>(w);
    const float gs16384 = gs * 16384.0f;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * 256 + static_cast<size_t>(threadIdx.x);
         idx < total8;
         idx += stride) {
      const uint32_t w4 = __ldg(&w1[idx]);
      const float sc = fp8_e4m3_to_f32(__ldg(&s[idx >> 1])) * gs16384;
      out4[idx] = nvfp4_u32_to_bf16x8(w4, sc);
    }
    return;
  }

  const size_t k16 = static_cast<size_t>(K >> 4);
  const int row = static_cast<int>(blockIdx.y);
  const int blk = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (row >= N || static_cast<size_t>(blk) >= k16) return;

  const size_t blk_off = static_cast<size_t>(row) * k16 + static_cast<size_t>(blk);
  const uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w) + blk_off);
  const float sc = fp8_e4m3_to_f32(__ldg(&s[blk_off])) * gs * 16384.0f;
  float2 a[4], b[4];
  nvfp4_u32_to_f32x8(w8.x, a);
  nvfp4_u32_to_f32x8(w8.y, b);
  const uint4 o0 = nvfp4_f32x8_to_bf16x8(a, sc);
  const uint4 o1 = nvfp4_f32x8_to_bf16x8(b, sc);
  out4[blk_off * 2 + 0] = o0;
  out4[blk_off * 2 + 1] = o1;
}

// ============================================================================
// SM80 Tensor-Core PTX Primitives & Swizzle Helpers
// ============================================================================

// Bank-conflict-free 16-byte (8-BF16 chunk) XOR swizzle for BF16 tiles `width` columns wide.
// 0 bank conflicts on uint4/uint2 loads/stores, bf16x2 stores, ldmatrix.x4, and ldmatrix.x4.trans.
template <int width>
__device__ __forceinline__ int swz_bf16_c8(int r, int c8) {
  return c8 ^ ((width == 32) ? ((r >> 1) & 3) : (r & 7));
}

// FlashAttention with four D-warps: warp wd owns W / 4 of a head's W columns, 16 query rows from row0 on, 32 keys per tile.
template <int W>
__device__ __forceinline__ void dsplit_load_q(
    uint32_t (&q_frag)[W / 64][4], const __nv_bfloat16* sh_q, int row0, int wd, int ld_mat, int ld_row) {
  const int a_row = row0 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
  for (int kt = 0; kt < W / 64; ++kt) {
    const int a_c8 = wd * (W / 32) + kt * 2 + (ld_mat >> 1);
    ldmatrix_x4(
        q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
        smem_u32(&sh_q[a_row * W + swz_bf16_c8<W>(a_row, a_c8) * 8]));
  }
}

// s += Q @ K^T over the columns of warp wd.
template <int W>
__device__ __forceinline__ void dsplit_scores(
    float (&s)[4][4], const uint32_t (&q_frag)[W / 64][4], const __nv_bfloat16* sh_k, int wd, int ld_mat, int ld_row) {
#pragma unroll
  for (int kt = 0; kt < W / 64; ++kt) {
    const int b_c8 = wd * (W / 32) + kt * 2 + (ld_mat & 1);
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      const int b_row = np * 16 + (ld_mat >> 1) * 8 + ld_row;
      uint32_t b0_0, b1_0, b0_1, b1_1;
      ldmatrix_x4(
          b0_0, b1_0, b0_1, b1_1,
          smem_u32(&sh_k[b_row * W + swz_bf16_c8<W>(b_row, b_c8) * 8]));
      mma_m16n8k16_bf16(s[np * 2 + 0], q_frag[kt], b0_0, b1_0);
      mma_m16n8k16_bf16(s[np * 2 + 1], q_frag[kt], b0_1, b1_1);
    }
  }
}

// o += P @ V over the columns of warp wd, P [.., 32] and V [32, W] in SMEM.
template <int W>
__device__ __forceinline__ void dsplit_values(
    float (&o)[W / 32][4], const __nv_bfloat16* sh_p, const __nv_bfloat16* sh_v, int row0, int wd, int ld_mat, int ld_row) {
  const int p_row = row0 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
    const int p_c8 = kt * 2 + (ld_mat >> 1);
    uint32_t a_f[4];
    ldmatrix_x4(
        a_f[0], a_f[1], a_f[2], a_f[3],
        smem_u32(&sh_p[p_row * 32 + swz_bf16_c8<32>(p_row, p_c8) * 8]));

    const int v_row = kt * 16 + (ld_mat & 1) * 8 + ld_row;
#pragma unroll
    for (int np = 0; np < W / 64; ++np) {
      const int v_c8 = wd * (W / 32) + np * 2 + (ld_mat >> 1);
      uint32_t b0_0, b1_0, b0_1, b1_1;
      ldmatrix_x4_trans(
          b0_0, b1_0, b0_1, b1_1,
          smem_u32(&sh_v[v_row * W + swz_bf16_c8<W>(v_row, v_c8) * 8]));
      mma_m16n8k16_bf16(o[np * 2 + 0], a_f, b0_0, b1_0);
      mma_m16n8k16_bf16(o[np * 2 + 1], a_f, b0_1, b1_1);
    }
  }
}

// The scores of a D-warp, kept in SMEM [16, 32] until warp wd = 0 adds them up; the row decides the column order.
__device__ __forceinline__ void dsplit_store_partial(float* sh_s, const float (&s)[4][4], int group, int tid_in_g) {
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int sc = (nt ^ (group & 3)) * 8 + tid_in_g * 2;
    *reinterpret_cast<float2*>(&sh_s[group * 32 + sc]) = make_float2(s[nt][0], s[nt][1]);
    *reinterpret_cast<float2*>(&sh_s[(group + 8) * 32 + sc]) = make_float2(s[nt][2], s[nt][3]);
  }
}

// Rescales a two-row accumulator: a0 for query row 0, a1 for query row 1.
template <int NT>
__device__ __forceinline__ void scale_rows(float (&o)[NT][4], const float& a0, const float& a1) {
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    o[nt][0] *= a0; o[nt][1] *= a0;
    o[nt][2] *= a1; o[nt][3] *= a1;
  }
}

// ============================================================================
// NVFP4 x BF16 GEMV / Small-Batch GEMM Building Blocks (N_TILE = 16, 128-byte weight loads)
// ============================================================================

// Rows [r.x, r.y) of N owned by this warp in a persistent grid of 4-warp blocks.
__device__ __forceinline__ int2 warp_row_range(int warp_id, int N) {
  const int total_warps = static_cast<int>(gridDim.x) * 4;
  const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp_id;
  return make_int2(static_cast<int>((static_cast<int64_t>(global_warp) * N) / total_warps),
                   static_cast<int>((static_cast<int64_t>(global_warp + 1) * N) / total_warps));
}

// Convert 8 consecutive BF16 elements (uint4 v) into 4 permuted half2s:
// (x0,x4), (x1,x5), (x2,x6), (x3,x7) to match lop3_e2m1_pair and decode_2xu4_to_h2.
__device__ __forceinline__ void bf16x8_to_perm4_h2(
    uint4 v, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
  h0 = __floats2half2_rn(__uint_as_float(v.x << 16), __uint_as_float(v.z << 16));
  h1 = __floats2half2_rn(__uint_as_float(v.x & 0xFFFF0000u), __uint_as_float(v.z & 0xFFFF0000u));
  h2 = __floats2half2_rn(__uint_as_float(v.y << 16), __uint_as_float(v.w << 16));
  h3 = __floats2half2_rn(__uint_as_float(v.y & 0xFFFF0000u), __uint_as_float(v.w & 0xFFFF0000u));
}

__device__ __forceinline__ uint4 bf16x8_to_perm4_h2_u4(uint4 v) {
  __half2 h0, h1, h2, h3;
  bf16x8_to_perm4_h2(v, h0, h1, h2, h3);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

// 1-shuffle (lane ^ 4) 2x2 register remap from 100%-coalesced 128-byte load layout
// (rg = lane >> 3 in 0..3, kc = lane & 7 in 0..7, kc_hi = kc >> 2)
// to mma.sync.m16n8k16 A-fragment layout (g = lane >> 2 = 2*rg + kc_hi, t = lane & 3).
//   Input:  w_even = row (base + 2*rg + 0), half = kc_hi (bytes 64*kc_hi + 16*t .. +15)
//           w_odd  = row (base + 2*rg + 1), half = kc_hi (bytes 64*kc_hi + 16*t .. +15)
//   Output: h0     = row (base + g), half 0 (bytes 0..63,   at 16*t .. +15)
//           h1     = row (base + g), half 1 (bytes 64..127, at 64 + 16*t .. +15)
__device__ __forceinline__ void swap_128b_to_mma(
    uint4 w_even, uint4 w_odd, int kc_hi, uint4& h0, uint4& h1) {
  const uint4 send = kc_hi ? w_even : w_odd;
  uint4 recv;
  recv.x = __shfl_xor_sync(0xffffffffu, send.x, 4);
  recv.y = __shfl_xor_sync(0xffffffffu, send.y, 4);
  recv.z = __shfl_xor_sync(0xffffffffu, send.z, 4);
  recv.w = __shfl_xor_sync(0xffffffffu, send.w, 4);
  h0 = kc_hi ? recv : w_even;
  h1 = kc_hi ? w_odd : recv;
}

__device__ __forceinline__ void swap_scale_to_mma(
    uint32_t s_even, uint32_t s_odd, int kc_hi, uint32_t& sh0, uint32_t& sh1) {
  const uint32_t send = kc_hi ? s_even : s_odd;
  const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 4);
  sh0 = kc_hi ? recv : s_even;
  sh1 = kc_hi ? s_odd : recv;
}

template <bool Aligned32>
__device__ __forceinline__ uint4 ldg_nvfp4_u4_t(
    const uint8_t* row_ptr, int b32, int k16) {
  if constexpr (Aligned32) {
    return __ldg(reinterpret_cast<const uint4*>(row_ptr) + b32);
  } else {
    const int b16 = b32 * 2;
    const uint2* p2 = reinterpret_cast<const uint2*>(row_ptr);
    const uint2 lo = (b16 < k16) ? __ldg(&p2[b16]) : make_uint2(0u, 0u);
    const uint2 hi = (b16 + 1 < k16) ? __ldg(&p2[b16 + 1]) : make_uint2(0u, 0u);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
  }
}

template <bool Aligned32>
__device__ __forceinline__ uint32_t ldg_nvfp4_s2_t(
    const uint8_t* s_row, int b32, int k16) {
  if constexpr (Aligned32) {
    return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s_row) + b32));
  } else {
    const int b16 = b32 * 2;
    const uint32_t s0 = (b16 < k16) ? static_cast<uint32_t>(__ldg(&s_row[b16])) : 0u;
    const uint32_t s1 = (b16 + 1 < k16) ? static_cast<uint32_t>(__ldg(&s_row[b16 + 1])) : 0u;
    return s0 | (s1 << 8);
  }
}

// Pure FP16 HMMA NVFP4 chunk128: ZERO F2F/F2FP on W (pure LOP3 + HMUL2) + direct L1/L2 __ldg of X!
__device__ __forceinline__ void nvfp4_mma_f16_chunk128_ldg(
    float (&acc)[4],
    uint4 w_lo,
    uint32_t s_lo,
    uint4 w_hi,
    uint32_t s_hi,
    const __nv_bfloat16* __restrict__ xm,
    int tm,
    int K,
    int k_chunk,
    int lane) {
  const int g = lane >> 2;
  const int t = lane & 3;
  const __half2 slo_pair = fp8_u16_to_h2_x128(s_lo);
  const __half2 shi_pair = fp8_u16_to_h2_x128(s_hi);

  const uint32_t lo_w[4] = {w_lo.x, w_lo.y, w_lo.z, w_lo.w};
  const uint32_t hi_w[4] = {w_hi.x, w_hi.y, w_hi.z, w_hi.w};
  const int gk0 = k_chunk + (t << 5);
  const __nv_bfloat16* x_row = xm + static_cast<size_t>(g) * K;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int gk = gk0 + (q << 3);
    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    if (g < tm && gk + 8 <= K) {
      xv = bf16x8_to_perm4_h2_u4(__ldg(reinterpret_cast<const uint4*>(x_row + gk)));
    }
    const __half2 sc_lo = (q < 2) ? __low2half2(slo_pair) : __high2half2(slo_pair);
    const __half2 sc_hi = (q < 2) ? __low2half2(shi_pair) : __high2half2(shi_pair);
    const uint32_t ul = lo_w[q];
    const uint32_t uh = hi_w[q];

    const uint32_t a0 = hmul2_u32(lop3_e2m1_u32(ul << 9, ul << 12), sc_lo);
    const uint32_t a1 = hmul2_u32(lop3_e2m1_u32(uh << 9, uh << 12), sc_hi);
    const uint32_t a2 = hmul2_u32(lop3_e2m1_u32(ul << 5, ul << 8),  sc_lo);
    const uint32_t a3 = hmul2_u32(lop3_e2m1_u32(uh << 5, uh << 8),  sc_hi);
    mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                     a0, a1, a2, a3, xv.x, xv.y,
                     acc[0], acc[1], acc[2], acc[3]);

    const uint32_t b0 = hmul2_u32(lop3_e2m1_u32(ul << 1, ul << 4),  sc_lo);
    const uint32_t b1 = hmul2_u32(lop3_e2m1_u32(uh << 1, uh << 4),  sc_hi);
    const uint32_t b2 = hmul2_u32(lop3_e2m1_u32(ul >> 3, ul),       sc_lo);
    const uint32_t b3 = hmul2_u32(lop3_e2m1_u32(uh >> 3, uh),       sc_hi);
    mma_m16n8k16_f16(acc[0], acc[1], acc[2], acc[3],
                     b0, b1, b2, b3, xv.z, xv.w,
                     acc[0], acc[1], acc[2], acc[3]);
  }
}

// 100%-coalesced 128-byte (8 lanes x 16 B = 256 weights) NVFP4 load + 1-shuffle remap + 2x 128-K FP16 MMAs.
template <bool Aligned32>
__device__ __forceinline__ void nvfp4_load128_and_mma_f16_ldg(
    float (&acc)[4],
    const uint8_t* __restrict__ w_lo_mat,
    const uint8_t* __restrict__ s_lo_mat,
    int r_lo_base,
    const uint8_t* __restrict__ w_hi_mat,
    const uint8_t* __restrict__ s_hi_mat,
    int r_hi_base,
    int N,
    int K,
    size_t w_row_bytes,
    int k16,
    int k32_ceil,
    int n_chunks128,
    int c2,
    const __nv_bfloat16* __restrict__ xm,
    int tm,
    int lane) {
  const int rg = lane >> 3;      // 0..3
  const int kc = lane & 7;       // 0..7 -> 8 * 16 B = 128 B full cache line!
  const int kc_hi = kc >> 2;
  const int b_abs = c2 * 8 + kc;
  const bool v_col = (b_abs < k32_ceil);

  const int rle = r_lo_base + rg * 2;
  const int rlo = rle + 1;
  const int rhe = r_hi_base + rg * 2;
  const int rho = rhe + 1;

  uint4 wle = make_uint4(0u, 0u, 0u, 0u), wlo = make_uint4(0u, 0u, 0u, 0u);
  uint4 whe = make_uint4(0u, 0u, 0u, 0u), who = make_uint4(0u, 0u, 0u, 0u);
  uint32_t sle = 0u, slo = 0u, she = 0u, sho = 0u;

  if (v_col) {
    if (rle < N) {
      wle = ldg_nvfp4_u4_t<Aligned32>(w_lo_mat + static_cast<size_t>(rle) * w_row_bytes, b_abs, k16);
      sle = ldg_nvfp4_s2_t<Aligned32>(s_lo_mat + static_cast<size_t>(rle) * k16, b_abs, k16);
    }
    if (rlo < N) {
      wlo = ldg_nvfp4_u4_t<Aligned32>(w_lo_mat + static_cast<size_t>(rlo) * w_row_bytes, b_abs, k16);
      slo = ldg_nvfp4_s2_t<Aligned32>(s_lo_mat + static_cast<size_t>(rlo) * k16, b_abs, k16);
    }
    if (rhe < N) {
      whe = ldg_nvfp4_u4_t<Aligned32>(w_hi_mat + static_cast<size_t>(rhe) * w_row_bytes, b_abs, k16);
      she = ldg_nvfp4_s2_t<Aligned32>(s_hi_mat + static_cast<size_t>(rhe) * k16, b_abs, k16);
    }
    if (rho < N) {
      who = ldg_nvfp4_u4_t<Aligned32>(w_hi_mat + static_cast<size_t>(rho) * w_row_bytes, b_abs, k16);
      sho = ldg_nvfp4_s2_t<Aligned32>(s_hi_mat + static_cast<size_t>(rho) * k16, b_abs, k16);
    }
  }

  uint4 wl0, wl1, wh0, wh1;
  uint32_t sl0, sl1, sh0, sh1;
  swap_128b_to_mma(wle, wlo, kc_hi, wl0, wl1);
  swap_128b_to_mma(whe, who, kc_hi, wh0, wh1);
  swap_scale_to_mma(sle, slo, kc_hi, sl0, sl1);
  swap_scale_to_mma(she, sho, kc_hi, sh0, sh1);

  nvfp4_mma_f16_chunk128_ldg(acc, wl0, sl0, wh0, sh0, xm, tm, K, c2 * 256, lane);
  if (c2 * 2 + 1 < n_chunks128) {
    nvfp4_mma_f16_chunk128_ldg(acc, wl1, sl1, wh1, sh1, xm, tm, K, c2 * 256 + 128, lane);
  }
}
