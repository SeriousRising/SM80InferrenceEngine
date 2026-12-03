// SPDX-License-Identifier: Apache-2.0
// Additive SM80 register-level warp-cooperative NVFP4 MoE GEMV kernel pack.
// Reads the ALREADY-RESIDENT Marlin NVFP4 repacked weights (marlin_repack_nvfp4)
// and raw E4M3FN scales (hy4_repack_scales) with ZERO repacking changes.
//
// Target bottleneck: hy4_marlin_m8_n64_dp on M=1..4 decode (16..64 pairs,
// N = K = 1536, E = 512, top_k = 16 for gate/up and top_k = 1 for down).
// Eliminates m_block=8 Tensor Core padding, 3-stage B shared-memory staging,
// and Stream-K barriers by streaming coalesced uint4 weight tiles (16K x 64N
// per warp) directly into registers.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "../hy4_moe_cuda/shape.hpp"

namespace {

constexpr int kExperts = hy4::experts;                 // 512
constexpr int kLatent = hy4::latent;                 // 1536
constexpr int kNTiles = kLatent / 64;                // 24
constexpr int kKTiles = kLatent / 16;                // 96
constexpr int kWarps = 4;                            // 4 warps / CTA
constexpr int kThreads = 32 * kWarps;                // 128 threads / CTA
constexpr int kKTilesPerWarp = kKTiles / kWarps;     // 24 K-tiles / warp
constexpr int kMaxGroupSize = 8;                     // max pairs per grouped CTA
constexpr int kChunkMax = 4;                         // tokens processed per register pass
constexpr int kFastGroupSmemPairs = 256;             // smem-cached deterministic scatter bound

// Marlin 16K x 64N NVFP4 tile layout (kernels/marlin_moe/repack.cu:31-146):
//   - 16 * 64 / 8 = 128 uint32 words = 32 uint4 vectors = 512 bytes per tile.
//   - Lane t in [0..31] reads 1 uint4 = 4 uint32 words (j = 0..3) at offset
//     ((k_tile * kNTiles + n_tile) * 32 + t) within expert e.
//   - Let tc_col = t >> 2 (0..7), tc_pair = t & 3 (0..3), tc_row = tc_pair * 2.
//   - All 4 words for lane t share K indices {tc_row+0, tc_row+1, tc_row+8, tc_row+9}.
//   - Word j (0..3) covers columns n_lo = j*16 + tc_col and n_hi = j*16 + tc_col + 8:
//       nibble 0 [ 3: 0] -> (n_lo, k0)    nibble 4 [19:16] -> (n_lo, k1)
//       nibble 1 [ 7: 4] -> (n_lo, k8)    nibble 5 [23:20] -> (n_lo, k9)
//       nibble 2 [11: 8] -> (n_hi, k0)    nibble 6 [27:24] -> (n_hi, k1)
//       nibble 3 [15:12] -> (n_hi, k8)    nibble 7 [31:28] -> (n_hi, k9)
constexpr int kTileWeightVecs = 32;
constexpr int kKStepWeightVecs = kNTiles * kTileWeightVecs;             // 768 uint4s
constexpr int kExpertWeightVecs = kKTiles * kKStepWeightVecs;           // 73,728 uint4s

// hy4_repack_scales layout (kernels/hy4_moe_cuda/marlin.cu:33-43):
//   - Shape [E, 96, 1536] raw FP8 E4M3FN bytes.
//   - Within (group = k_tile, n_tile), 64 bytes = 8 uint2 vectors indexed by tc_col (0..7).
//   - uint2 s at (group * 192 + n_tile * 8 + tc_col) holds the exact 8 scales for lane t:
//       s.x bytes [0, 1, 2, 3] -> cols tc_col + { 0, 16,  8, 24} = {j0_lo, j1_lo, j0_hi, j1_hi}
//       s.y bytes [0, 1, 2, 3] -> cols tc_col + {32, 48, 40, 56} = {j2_lo, j3_lo, j2_hi, j3_hi}
constexpr int kTileScaleU2 = 8;
constexpr int kKStepScaleU2 = kLatent / 8;                              // 192 uint2s
constexpr int kExpertScaleU2 = kKTiles * kKStepScaleU2;                 // 18,432 uint2s

// Bit-exact NVFP4 E2M1 pair (nibbles at bits [15:12] and [31:28]) -> packed BF16x2 bits.
// Matches kernels/marlin_common/dequant.h:455-474 (HFMA2.BF16_V2 * 2^126, zero XU ops).
__device__ __forceinline__ uint32_t decode_e2m1x2_bf16_bits(uint32_t q) {
  const uint32_t raw = (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
  constexpr uint32_t kBias2p126 = 0x7e807e80u;  // 2^126 in BF16x2
  const __nv_bfloat162 v = __hmul2(
      *reinterpret_cast<const __nv_bfloat162*>(&raw),
      *reinterpret_cast<const __nv_bfloat162*>(&kBias2p126));
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Bit-exact IEEE FP8 E4M3FN x 4 -> 4 FP32 values (normals, all 14 subnormals, +-0, NaN).
// Uses FP16 exponent shift +8 (HMUL2 * 256.0) + HADD2.F32 (zero XU F2F ops).
__device__ __forceinline__ void decode_e4m3x4_f32(
    uint32_t w, float& f0, float& f1, float& f2, float& f3) {
  const uint32_t m = w & 0x7f7f7f7fu;
  const uint32_t nan = ((m + 0x01010101u) & 0x80808080u) >> 1;
  const uint32_t sn = (w & 0x80808080u) | nan;
  const uint32_t h01 = __byte_perm(sn, 0u, 0x1404u) | (__byte_perm(m, 0u, 0x1404u) >> 1);
  const uint32_t h23 = __byte_perm(sn, 0u, 0x3424u) | (__byte_perm(m, 0u, 0x3424u) >> 1);
  constexpr uint32_t kScale256 = 0x5c005c00u;  // 256.0 in FP16x2
  const __half2 sc = *reinterpret_cast<const __half2*>(&kScale256);
  const float2 p01 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h01), sc));
  const float2 p23 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h23), sc));
  f0 = p01.x;
  f1 = p01.y;
  f2 = p23.x;
  f3 = p23.y;
}

__device__ __forceinline__ void accum_word_pair(
    uint32_t u,
    float a0, float a1, float a8, float a9,
    float s_lo, float s_hi,
    float& acc_lo, float& acc_hi) {
  const uint32_t w_lo_01 = decode_e2m1x2_bf16_bits(u << 12);
  const uint32_t w_lo_89 = decode_e2m1x2_bf16_bits(u << 8);
  float d_lo = __fmul_rn(a0, __uint_as_float(w_lo_01 << 16));
  d_lo = __fmaf_rn(a1, __uint_as_float(w_lo_01 & 0xffff0000u), d_lo);
  d_lo = __fmaf_rn(a8, __uint_as_float(w_lo_89 << 16), d_lo);
  d_lo = __fmaf_rn(a9, __uint_as_float(w_lo_89 & 0xffff0000u), d_lo);
  acc_lo = __fmaf_rn(d_lo, s_lo, acc_lo);

  const uint32_t w_hi_01 = decode_e2m1x2_bf16_bits(u << 4);
  const uint32_t w_hi_89 = decode_e2m1x2_bf16_bits(u);
  float d_hi = __fmul_rn(a0, __uint_as_float(w_hi_01 << 16));
  d_hi = __fmaf_rn(a1, __uint_as_float(w_hi_01 & 0xffff0000u), d_hi);
  d_hi = __fmaf_rn(a8, __uint_as_float(w_hi_89 << 16), d_hi);
  d_hi = __fmaf_rn(a9, __uint_as_float(w_hi_89 & 0xffff0000u), d_hi);
  acc_hi = __fmaf_rn(d_hi, s_hi, acc_hi);
}

__device__ __forceinline__ void accum_ktile(
    uint4 w_vec, uint2 s_vec,
    float a0, float a1, float a8, float a9,
    float (&acc)[8]) {
  float s0_lo, s1_lo, s0_hi, s1_hi;
  float s2_lo, s3_lo, s2_hi, s3_hi;
  decode_e4m3x4_f32(s_vec.x, s0_lo, s1_lo, s0_hi, s1_hi);
  decode_e4m3x4_f32(s_vec.y, s2_lo, s3_lo, s2_hi, s3_hi);

  accum_word_pair(w_vec.x, a0, a1, a8, a9, s0_lo, s0_hi, acc[0], acc[1]);
  accum_word_pair(w_vec.y, a0, a1, a8, a9, s1_lo, s1_hi, acc[2], acc[3]);
  accum_word_pair(w_vec.z, a0, a1, a8, a9, s2_lo, s2_hi, acc[4], acc[5]);
  accum_word_pair(w_vec.w, a0, a1, a8, a9, s3_lo, s3_hi, acc[6], acc[7]);
}

__device__ __forceinline__ void load_a_to_smem(
    const __nv_bfloat16* __restrict__ a_row_ptr,
    uint32_t* __restrict__ sh_a,
    int tid) {
  const uint4* a_vec = reinterpret_cast<const uint4*>(a_row_ptr);
  uint4* sh_vec = reinterpret_cast<uint4*>(sh_a);
  // 1536 BF16 = 192 uint4s = 128 + 64 vectors across 128 threads.
  sh_vec[tid] = __ldg(a_vec + tid);
  if (tid < 64) {
    sh_vec[128 + tid] = __ldg(a_vec + 128 + tid);
  }
}

__device__ __forceinline__ void reduce_warp_to_smem(
    float (&acc)[8], float (&sh_red)[kWarps][64],
    int warp, int tc_col, int tc_pair) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 1);
    acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 2);
  }
  if (tc_pair == 0) {
    sh_red[warp][0 + tc_col]  = acc[0];
    sh_red[warp][8 + tc_col]  = acc[1];
    sh_red[warp][16 + tc_col] = acc[2];
    sh_red[warp][24 + tc_col] = acc[3];
    sh_red[warp][32 + tc_col] = acc[4];
    sh_red[warp][40 + tc_col] = acc[5];
    sh_red[warp][48 + tc_col] = acc[6];
    sh_red[warp][56 + tc_col] = acc[7];
  }
}

__device__ __forceinline__ __nv_bfloat16 swiglu_capped_bf16(float g, float u) {
  g = fminf(g, hy4::limit);
  u = fminf(fmaxf(u, -hy4::limit), hy4::limit);
  // Eager BF16 SiLU rounds before the multiply (exact match to moe.cu:98 and hy4_epilogue_fast.cu:17).
  return __hmul(__float2bfloat16_rn(g / (1.0f + expf(-g))), __float2bfloat16_rn(u));
}

__device__ __forceinline__ int warp_inclusive_scan(int val, int lane) {
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, val, offset);
    if (lane >= offset) val += n;
  }
  return val;
}

__device__ __forceinline__ void accum_halfword_chunk(
    uint32_t w_01, uint32_t w_89, float scale,
    const uint32_t (&sh_a)[kChunkMax][kLatent / 2],
    int a_off,
    int chunk_len,
    float (&acc)[kChunkMax][8],
    int col_idx) {
  const float w0 = __uint_as_float(w_01 << 16);
  const float w1 = __uint_as_float(w_01 & 0xffff0000u);
  const float w8 = __uint_as_float(w_89 << 16);
  const float w9 = __uint_as_float(w_89 & 0xffff0000u);
#pragma unroll
  for (int r = 0; r < kChunkMax; ++r) {
    if (r < chunk_len) {
      const uint32_t a01 = sh_a[r][a_off + 0];
      const uint32_t a89 = sh_a[r][a_off + 4];
      float d = __fmul_rn(__uint_as_float(a01 << 16), w0);
      d = __fmaf_rn(__uint_as_float(a01 & 0xffff0000u), w1, d);
      d = __fmaf_rn(__uint_as_float(a89 << 16), w8, d);
      d = __fmaf_rn(__uint_as_float(a89 & 0xffff0000u), w9, d);
      acc[r][col_idx] = __fmaf_rn(d, scale, acc[r][col_idx]);
    }
  }
}

__device__ __forceinline__ void accum_word_pair_chunk(
    uint32_t u, float s_lo, float s_hi,
    const uint32_t (&sh_a)[kChunkMax][kLatent / 2],
    int a_off,
    int chunk_len,
    float (&acc)[kChunkMax][8],
    int col_lo, int col_hi) {
  accum_halfword_chunk(
      decode_e2m1x2_bf16_bits(u << 12),
      decode_e2m1x2_bf16_bits(u << 8),
      s_lo, sh_a, a_off, chunk_len, acc, col_lo);
  accum_halfword_chunk(
      decode_e2m1x2_bf16_bits(u << 4),
      decode_e2m1x2_bf16_bits(u),
      s_hi, sh_a, a_off, chunk_len, acc, col_hi);
}

// Single-pass grouped NVFP4 K-reduction over up to kChunkMax=4 tokens sharing one expert.
// Decodes each weight tile & E4M3 scale ONCE into registers and accumulates across active
// rows in acc[kChunkMax][8] (32 live accumulator regs -> zero spills, REG <= 64).
__device__ __forceinline__ void run_grouped_nvfp4_pass(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    int expert,
    int n_tile,
    const uint32_t (&sh_a)[kChunkMax][kLatent / 2],
    int chunk_len,
    float (&sh_red)[kChunkMax][kWarps][64]) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_col = lane >> 2;
  const int tc_pair = lane & 3;
  const int k_start = warp * kKTilesPerWarp;

  const uint4* w_ptr = reinterpret_cast<const uint4*>(w)
      + static_cast<size_t>(expert) * kExpertWeightVecs
      + static_cast<size_t>(k_start) * kKStepWeightVecs
      + n_tile * kTileWeightVecs + lane;
  const uint2* s_ptr = reinterpret_cast<const uint2*>(scales)
      + static_cast<size_t>(expert) * kExpertScaleU2
      + static_cast<size_t>(k_start) * kKStepScaleU2
      + n_tile * kTileScaleU2 + tc_col;
  int a_off = k_start * 8 + tc_pair;

  float acc[kChunkMax][8];
#pragma unroll
  for (int r = 0; r < kChunkMax; ++r) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      acc[r][c] = 0.f;
    }
  }

#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarp; ++step) {
    const uint4 w_vec = __ldg(w_ptr);
    const uint2 s_vec = __ldg(s_ptr);
    w_ptr += kKStepWeightVecs;
    s_ptr += kKStepScaleU2;

    float s0_lo, s1_lo, s0_hi, s1_hi;
    decode_e4m3x4_f32(s_vec.x, s0_lo, s1_lo, s0_hi, s1_hi);
    accum_word_pair_chunk(w_vec.x, s0_lo, s0_hi, sh_a, a_off, chunk_len, acc, 0, 1);
    accum_word_pair_chunk(w_vec.y, s1_lo, s1_hi, sh_a, a_off, chunk_len, acc, 2, 3);

    float s2_lo, s3_lo, s2_hi, s3_hi;
    decode_e4m3x4_f32(s_vec.y, s2_lo, s3_lo, s2_hi, s3_hi);
    accum_word_pair_chunk(w_vec.z, s2_lo, s2_hi, sh_a, a_off, chunk_len, acc, 4, 5);
    accum_word_pair_chunk(w_vec.w, s3_lo, s3_hi, sh_a, a_off, chunk_len, acc, 6, 7);

    a_off += 8;
  }

  const int red_tid = threadIdx.x;
  const int red_warp = red_tid >> 5;
  const int red_lane = red_tid & 31;
  const int red_col = red_lane >> 2;
  const int red_pair = red_lane & 3;
#pragma unroll
  for (int r = 0; r < kChunkMax; ++r) {
    if (r < chunk_len) {
      reduce_warp_to_smem(acc[r], sh_red[r], red_warp, red_col, red_pair);
    }
  }
}

}  // namespace

// 1. Fast SM80 register-level warp-cooperative NVFP4 MoE GEMV (fixed N=1536, K=1536).
//    Handles BOTH gate/up (top_k=16, a_row = pair / 16) AND down (top_k=1, a_row = pair).
//    Grid: (24, pairs, 1), Block: (128, 1, 1) (4 warps, 4 KiB static smem).
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_nvfp4_moe_gemv_fast(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    int32_t pairs,
    int32_t top_k) {
  const int n_tile = static_cast<int>(blockIdx.x);
  const int pair = static_cast<int>(blockIdx.y);
  if (pair >= pairs || n_tile >= kNTiles || top_k <= 0) return;

  __shared__ __align__(16) uint32_t sh_a[kLatent / 2];  // 3,072 B
  __shared__ float sh_red[kWarps][64];                  // 1,024 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_col = lane >> 2;
  const int tc_pair = lane & 3;

  const int expert = __ldg(ids + pair);
  const int a_row = (top_k == 16) ? (pair >> 4) : ((top_k == 1) ? pair : (pair / top_k));

  load_a_to_smem(a + static_cast<size_t>(a_row) * kLatent, sh_a, tid);
  __syncthreads();

  const int k_start = warp * kKTilesPerWarp;
  const uint4* w_ptr = reinterpret_cast<const uint4*>(w)
      + static_cast<size_t>(expert) * kExpertWeightVecs
      + static_cast<size_t>(k_start) * kKStepWeightVecs
      + n_tile * kTileWeightVecs + lane;
  const uint2* s_ptr = reinterpret_cast<const uint2*>(scales)
      + static_cast<size_t>(expert) * kExpertScaleU2
      + static_cast<size_t>(k_start) * kKStepScaleU2
      + n_tile * kTileScaleU2 + tc_col;
  const uint32_t* a_sh_ptr = sh_a + k_start * 8 + tc_pair;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  // Software-pipelined 2-step prefetch across the 24 K-tiles owned by this warp.
  uint4 w_cur = __ldg(w_ptr);
  uint2 s_cur = __ldg(s_ptr);

#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarp - 1; ++step) {
    w_ptr += kKStepWeightVecs;
    s_ptr += kKStepScaleU2;
    const uint4 w_next = __ldg(w_ptr);
    const uint2 s_next = __ldg(s_ptr);

    const uint32_t a01 = a_sh_ptr[0];
    const uint32_t a89 = a_sh_ptr[4];
    a_sh_ptr += 8;

    accum_ktile(
        w_cur, s_cur,
        __uint_as_float(a01 << 16), __uint_as_float(a01 & 0xffff0000u),
        __uint_as_float(a89 << 16), __uint_as_float(a89 & 0xffff0000u),
        acc);
    w_cur = w_next;
    s_cur = s_next;
  }

  // Final K-tile in this warp's chunk.
  {
    const uint32_t a01 = a_sh_ptr[0];
    const uint32_t a89 = a_sh_ptr[4];
    accum_ktile(
        w_cur, s_cur,
        __uint_as_float(a01 << 16), __uint_as_float(a01 & 0xffff0000u),
        __uint_as_float(a89 << 16), __uint_as_float(a89 & 0xffff0000u),
        acc);
  }

  reduce_warp_to_smem(acc, sh_red, warp, tc_col, tc_pair);
  __syncthreads();

  if (tid < 32) {
    const float gscale = __ldg(global_scale + 2 * expert);
    const int c0 = tid * 2;
    const int c1 = c0 + 1;
    const float s0 = (sh_red[0][c0] + sh_red[1][c0]) + (sh_red[2][c0] + sh_red[3][c0]);
    const float s1 = (sh_red[0][c1] + sh_red[1][c1]) + (sh_red[2][c1] + sh_red[3][c1]);
    const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(s0 * gscale));
    const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(s1 * gscale));
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(
        out + static_cast<size_t>(pair) * kLatent + n_tile * 64);
    out_u32[tid] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
  }
}

// 2. Fused SM80 NVFP4 MoE Gate + Up + capped SwiGLU GEMV (fixed N=1536, K=1536, top_k=16).
//    Reads a[pair / 16, 0..1535] ONCE into smem, computes gate & up in registers, applies
//    exact Hy4 capped SwiGLU (hy4::limit = 10.f, eager BF16 rounding matching moe.cu:98),
//    and writes act[pair, 0..1535] directly (eliminates 2 global intermediates + 1 launch/layer).
//    Grid: (24, pairs, 1), Block: (128, 1, 1) (4 warps, 5 KiB static smem).
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_nvfp4_moe_gate_up_swiglu_fast(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ s_gate,
    const float* __restrict__ g_gate,
    const uint8_t* __restrict__ w_up,
    const uint8_t* __restrict__ s_up,
    const float* __restrict__ g_up,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    int32_t pairs) {
  const int n_tile = static_cast<int>(blockIdx.x);
  const int pair = static_cast<int>(blockIdx.y);
  if (pair >= pairs || n_tile >= kNTiles) return;

  __shared__ __align__(16) uint32_t sh_a[kLatent / 2];  // 3,072 B
  __shared__ float sh_red_g[kWarps][64];                // 1,024 B
  __shared__ float sh_red_u[kWarps][64];                // 1,024 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_col = lane >> 2;
  const int tc_pair = lane & 3;

  const int expert = __ldg(ids + pair);
  const int a_row = pair >> 4;  // top_k = 16

  load_a_to_smem(a + static_cast<size_t>(a_row) * kLatent, sh_a, tid);
  __syncthreads();

  const int k_start = warp * kKTilesPerWarp;
  const size_t w_off = static_cast<size_t>(expert) * kExpertWeightVecs
      + static_cast<size_t>(k_start) * kKStepWeightVecs
      + n_tile * kTileWeightVecs + lane;
  const size_t s_off = static_cast<size_t>(expert) * kExpertScaleU2
      + static_cast<size_t>(k_start) * kKStepScaleU2
      + n_tile * kTileScaleU2 + tc_col;

  const uint4* wg_ptr = reinterpret_cast<const uint4*>(w_gate) + w_off;
  const uint2* sg_ptr = reinterpret_cast<const uint2*>(s_gate) + s_off;
  const uint4* wu_ptr = reinterpret_cast<const uint4*>(w_up) + w_off;
  const uint2* su_ptr = reinterpret_cast<const uint2*>(s_up) + s_off;
  const uint32_t* a_sh_ptr = sh_a + k_start * 8 + tc_pair;

  float g_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float u_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarp; ++step) {
    // Issue both gate and up 128-bit weight loads + 64-bit scale loads up front for MLP.
    const uint4 wg = __ldg(wg_ptr);
    const uint2 sg = __ldg(sg_ptr);
    const uint4 wu = __ldg(wu_ptr);
    const uint2 su = __ldg(su_ptr);
    wg_ptr += kKStepWeightVecs;
    sg_ptr += kKStepScaleU2;
    wu_ptr += kKStepWeightVecs;
    su_ptr += kKStepScaleU2;

    const uint32_t a01 = a_sh_ptr[0];
    const uint32_t a89 = a_sh_ptr[4];
    a_sh_ptr += 8;

    const float a0 = __uint_as_float(a01 << 16);
    const float a1 = __uint_as_float(a01 & 0xffff0000u);
    const float a8 = __uint_as_float(a89 << 16);
    const float a9 = __uint_as_float(a89 & 0xffff0000u);

    accum_ktile(wg, sg, a0, a1, a8, a9, g_acc);
    accum_ktile(wu, su, a0, a1, a8, a9, u_acc);
  }

  reduce_warp_to_smem(g_acc, sh_red_g, warp, tc_col, tc_pair);
  reduce_warp_to_smem(u_acc, sh_red_u, warp, tc_col, tc_pair);
  __syncthreads();

  if (tid < 32) {
    const float gg = __ldg(g_gate + 2 * expert);
    const float gu = __ldg(g_up + 2 * expert);
    const int c0 = tid * 2;
    const int c1 = c0 + 1;

    const float g0 = (sh_red_g[0][c0] + sh_red_g[1][c0]) + (sh_red_g[2][c0] + sh_red_g[3][c0]);
    const float g1 = (sh_red_g[0][c1] + sh_red_g[1][c1]) + (sh_red_g[2][c1] + sh_red_g[3][c1]);
    const float u0 = (sh_red_u[0][c0] + sh_red_u[1][c0]) + (sh_red_u[2][c0] + sh_red_u[3][c0]);
    const float u1 = (sh_red_u[0][c1] + sh_red_u[1][c1]) + (sh_red_u[2][c1] + sh_red_u[3][c1]);

    // Round gate/up projections to BF16 before SwiGLU to match the unfused gate/up + hy4_swiglu path.
    const __nv_bfloat16 r0 = swiglu_capped_bf16(
        __bfloat162float(__float2bfloat16_rn(g0 * gg)),
        __bfloat162float(__float2bfloat16_rn(u0 * gu)));
    const __nv_bfloat16 r1 = swiglu_capped_bf16(
        __bfloat162float(__float2bfloat16_rn(g1 * gg)),
        __bfloat162float(__float2bfloat16_rn(u1 * gu)));
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(
        out + static_cast<size_t>(pair) * kLatent + n_tile * 64);
    out_u32[tid] = static_cast<uint32_t>(__bfloat16_as_ushort(r0)) |
                   (static_cast<uint32_t>(__bfloat16_as_ushort(r1)) << 16);
  }
}

// 3. Deterministic single-CTA expert deduplication & grouping for NVFP4 MoE GEMV.
//    Scans ids[0..pairs-1] (in 0..511), outputs ascending unique_experts[0..U-1],
//    prefix-sum group_offsets[0..U], grouped original pair indices group_pairs[0..pairs-1],
//    and num_unique[0] = U. Splits any expert with count > 8 into chunks of <= 8 pairs so
//    every group satisfies 1 <= count <= 8 and U <= pairs (zero host sync needed).
//    Grid: (1, 1, 1), Block: (128, 1, 1) (4 warps, ~6 KiB static smem).
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_nvfp4_group_experts_fast(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ unique_experts,
    int32_t* __restrict__ group_offsets,
    int32_t* __restrict__ group_pairs,
    int32_t* __restrict__ num_unique,
    int32_t pairs) {
  const int tid = threadIdx.x;
  if (pairs <= 0) {
    if (tid == 0) {
      group_offsets[0] = 0;
      num_unique[0] = 0;
    }
    return;
  }

  __shared__ int32_t sh_counts[kExperts];          // 2,048 B
  __shared__ int32_t sh_pos[kExperts];             // 2,048 B
  __shared__ int32_t sh_ids[kFastGroupSmemPairs];  // 1,024 B
  __shared__ int32_t sh_out[kFastGroupSmemPairs];  // 1,024 B
  __shared__ int32_t sh_warp_c[kWarps];            // 16 B
  __shared__ int32_t sh_warp_g[kWarps];            // 16 B

  const int warp = tid >> 5;
  const int lane = tid & 31;

#pragma unroll
  for (int i = 0; i < kExperts / kThreads; ++i) {
    sh_counts[tid + i * kThreads] = 0;
  }
  __syncthreads();

  const bool use_smem_cache = (pairs <= kFastGroupSmemPairs);
  for (int p = tid; p < pairs; p += kThreads) {
    const int e = __ldg(ids + p);
    if (use_smem_cache) {
      sh_ids[p] = e;
    }
    if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kExperts)) {
      atomicAdd(&sh_counts[e], 1);
    }
  }
  __syncthreads();

  // Parallel exclusive scan over all 512 experts (4 contiguous experts per thread).
  const int e0 = tid * 4;
  const int c0 = sh_counts[e0 + 0];
  const int c1 = sh_counts[e0 + 1];
  const int c2 = sh_counts[e0 + 2];
  const int c3 = sh_counts[e0 + 3];
  const int g0 = (c0 + (kMaxGroupSize - 1)) >> 3;
  const int g1 = (c1 + (kMaxGroupSize - 1)) >> 3;
  const int g2 = (c2 + (kMaxGroupSize - 1)) >> 3;
  const int g3 = (c3 + (kMaxGroupSize - 1)) >> 3;

  const int tc = c0 + c1 + c2 + c3;
  const int tg = g0 + g1 + g2 + g3;
  const int inc_c = warp_inclusive_scan(tc, lane);
  const int inc_g = warp_inclusive_scan(tg, lane);
  if (lane == 31) {
    sh_warp_c[warp] = inc_c;
    sh_warp_g[warp] = inc_g;
  }
  __syncthreads();

  int warp_off_c = 0;
  int warp_off_g = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    if (w < warp) {
      warp_off_c += sh_warp_c[w];
      warp_off_g += sh_warp_g[w];
    }
  }
  int p_off = warp_off_c + (inc_c - tc);
  int g_off = warp_off_g + (inc_g - tg);

  const int cs[4] = {c0, c1, c2, c3};
  const int gs[4] = {g0, g1, g2, g3};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int e = e0 + k;
    const int c = cs[k];
    sh_pos[e] = p_off;
    if (c > 0) {
      int rem = c;
      int cur_p = p_off;
      int cur_g = g_off;
      while (rem > 0) {
        const int chunk = (rem > kMaxGroupSize) ? kMaxGroupSize : rem;
        unique_experts[cur_g] = e;
        group_offsets[cur_g] = cur_p;
        cur_p += chunk;
        rem -= chunk;
        cur_g += 1;
      }
    }
    p_off += c;
    g_off += gs[k];
  }
  if (tid == kThreads - 1) {
    group_offsets[g_off] = p_off;
    num_unique[0] = g_off;
  }
  __syncthreads();

  // Deterministic ascending-pair scatter into group_pairs.
  if (use_smem_cache) {
    if (tid == 0) {
      for (int p = 0; p < pairs; ++p) {
        const int e = sh_ids[p];
        if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kExperts)) {
          sh_out[sh_pos[e]++] = p;
        }
      }
    }
    __syncthreads();
    const int total_pairs = sh_warp_c[0] + sh_warp_c[1] + sh_warp_c[2] + sh_warp_c[3];
    for (int p = tid; p < total_pairs; p += kThreads) {
      group_pairs[p] = sh_out[p];
    }
  } else if (tid == 0) {
    for (int p = 0; p < pairs; ++p) {
      const int e = __ldg(ids + p);
      if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kExperts)) {
        group_pairs[sh_pos[e]++] = p;
      }
    }
  }
}

// 4. Expert-deduplicated (grouped) SM80 NVFP4 MoE Gate + Up + capped SwiGLU GEMV
//    (fixed N=1536, K=1536, top_k=16). Reads each expert's w_gate/w_up ONCE per chunk of
//    up to 4 tokens in sequential gate -> up register passes (32 live acc regs -> 0 spills,
//    REG <= 64), producing bit-exact output matching hy4_nvfp4_moe_gate_up_swiglu_fast.
//    Grid: (24, max_groups, 1), Block: (128, 1, 1) (4 warps, ~16.5 KiB static smem).
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_nvfp4_moe_grouped_gate_up_swiglu_fast(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ s_gate,
    const float* __restrict__ g_gate,
    const uint8_t* __restrict__ w_up,
    const uint8_t* __restrict__ s_up,
    const float* __restrict__ g_up,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_pairs,
    const int32_t* __restrict__ num_unique,
    __nv_bfloat16* __restrict__ out) {
  const int n_tile = static_cast<int>(blockIdx.x);
  const int g = static_cast<int>(blockIdx.y);
  if (n_tile >= kNTiles || g >= __ldg(num_unique)) return;

  const int expert = __ldg(unique_experts + g);
  const int start = __ldg(group_offsets + g);
  const int end = __ldg(group_offsets + g + 1);
  if (end <= start) return;

  __shared__ __align__(16) uint32_t sh_a[kChunkMax][kLatent / 2];  // 12,288 B
  __shared__ float sh_red[kChunkMax][kWarps][64];                  // 4,096 B
  __shared__ __nv_bfloat16 sh_gate_bf16[kChunkMax][64];            // 512 B

  for (int chunk_start = start; chunk_start < end; chunk_start += kChunkMax) {
    const int rem = end - chunk_start;
    const int chunk_len = (rem > kChunkMax) ? kChunkMax : rem;

    for (int r = 0; r < chunk_len; ++r) {
      const int pair_r = __ldg(group_pairs + chunk_start + r);
      const int a_row_r = pair_r >> 4;  // top_k = 16
      load_a_to_smem(a + static_cast<size_t>(a_row_r) * kLatent, sh_a[r], threadIdx.x);
    }
    __syncthreads();

    // Pass 0: Gate projection -> sh_gate_bf16; Pass 1: Up projection + fused capped SwiGLU.
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      const uint8_t* w_cur = (pass == 0) ? w_gate : w_up;
      const uint8_t* s_cur = (pass == 0) ? s_gate : s_up;
      run_grouped_nvfp4_pass(w_cur, s_cur, expert, n_tile, sh_a, chunk_len, sh_red);
      __syncthreads();

      const int warp = threadIdx.x >> 5;
      const int lane = threadIdx.x & 31;
      if (warp < chunk_len) {
        const int c0 = lane * 2;
        const int c1 = c0 + 1;
        const float v0 = (sh_red[warp][0][c0] + sh_red[warp][1][c0]) +
                         (sh_red[warp][2][c0] + sh_red[warp][3][c0]);
        const float v1 = (sh_red[warp][0][c1] + sh_red[warp][1][c1]) +
                         (sh_red[warp][2][c1] + sh_red[warp][3][c1]);
        if (pass == 0) {
          const float gg = __ldg(g_gate + 2 * expert);
          sh_gate_bf16[warp][c0] = __float2bfloat16_rn(v0 * gg);
          sh_gate_bf16[warp][c1] = __float2bfloat16_rn(v1 * gg);
        } else {
          const float gu = __ldg(g_up + 2 * expert);
          const int pair_r = __ldg(group_pairs + chunk_start + warp);
          const __nv_bfloat16 r0 = swiglu_capped_bf16(
              __bfloat162float(sh_gate_bf16[warp][c0]),
              __bfloat162float(__float2bfloat16_rn(v0 * gu)));
          const __nv_bfloat16 r1 = swiglu_capped_bf16(
              __bfloat162float(sh_gate_bf16[warp][c1]),
              __bfloat162float(__float2bfloat16_rn(v1 * gu)));
          uint32_t* out_u32 = reinterpret_cast<uint32_t*>(
              out + static_cast<size_t>(pair_r) * kLatent + n_tile * 64);
          out_u32[lane] = static_cast<uint32_t>(__bfloat16_as_ushort(r0)) |
                          (static_cast<uint32_t>(__bfloat16_as_ushort(r1)) << 16);
        }
      }

      if (pass == 0 || chunk_start + kChunkMax < end) {
        __syncthreads();
      }
    }
  }
}

// 5. Expert-deduplicated (grouped) SM80 NVFP4 MoE GEMV for down_proj (fixed N=1536, K=1536,
//    top_k=1, a_row = pair). Reads each expert's weights & scales ONCE per chunk of up to 4
//    pairs (32 live acc regs -> 0 spills, REG <= 64), bit-exact with hy4_nvfp4_moe_gemv_fast.
//    Grid: (24, max_groups, 1), Block: (128, 1, 1) (4 warps, 16 KiB static smem).
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_nvfp4_moe_grouped_gemv_fast(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ unique_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_pairs,
    const int32_t* __restrict__ num_unique,
    __nv_bfloat16* __restrict__ out) {
  const int n_tile = static_cast<int>(blockIdx.x);
  const int g = static_cast<int>(blockIdx.y);
  if (n_tile >= kNTiles || g >= __ldg(num_unique)) return;

  const int expert = __ldg(unique_experts + g);
  const int start = __ldg(group_offsets + g);
  const int end = __ldg(group_offsets + g + 1);
  if (end <= start) return;

  __shared__ __align__(16) uint32_t sh_a[kChunkMax][kLatent / 2];  // 12,288 B
  __shared__ float sh_red[kChunkMax][kWarps][64];                  // 4,096 B

  for (int chunk_start = start; chunk_start < end; chunk_start += kChunkMax) {
    const int rem = end - chunk_start;
    const int chunk_len = (rem > kChunkMax) ? kChunkMax : rem;

    for (int r = 0; r < chunk_len; ++r) {
      const int pair_r = __ldg(group_pairs + chunk_start + r);
      load_a_to_smem(a + static_cast<size_t>(pair_r) * kLatent, sh_a[r], threadIdx.x);
    }
    __syncthreads();

    run_grouped_nvfp4_pass(w, scales, expert, n_tile, sh_a, chunk_len, sh_red);
    __syncthreads();

    {
      const int warp = threadIdx.x >> 5;
      const int lane = threadIdx.x & 31;
      if (warp < chunk_len) {
        const float gscale = __ldg(global_scale + 2 * expert);
        const int pair_r = __ldg(group_pairs + chunk_start + warp);
        const int c0 = lane * 2;
        const int c1 = c0 + 1;
        const float s0 = (sh_red[warp][0][c0] + sh_red[warp][1][c0]) +
                         (sh_red[warp][2][c0] + sh_red[warp][3][c0]);
        const float s1 = (sh_red[warp][0][c1] + sh_red[warp][1][c1]) +
                         (sh_red[warp][2][c1] + sh_red[warp][3][c1]);
        const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(s0 * gscale));
        const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(s1 * gscale));
        uint32_t* out_u32 = reinterpret_cast<uint32_t*>(
            out + static_cast<size_t>(pair_r) * kLatent + n_tile * 64);
        out_u32[lane] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
      }
    }

    if (chunk_start + kChunkMax < end) {
      __syncthreads();
    }
  }
}
