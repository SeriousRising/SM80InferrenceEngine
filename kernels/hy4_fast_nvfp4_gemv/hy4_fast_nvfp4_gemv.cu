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
constexpr int kKTilesSplit2Half = kKTiles / 2;       // 48 K-tiles / K-split
constexpr int kKTilesPerWarpSplit2 = kKTilesSplit2Half / kWarps;  // 12 K-tiles / warp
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
//   - Within (group = k_tile, n_tile), 64 bytes = 8 uint2 vectors indexed by tc_col (0..7),
//     or equivalently 32 uint16_t pairs indexed directly by lane = 4*tc_col + tc_pair:
//       tc_pair == 0 -> bytes [0, 1] -> (j0_lo, j1_lo)
//       tc_pair == 1 -> bytes [2, 3] -> (j0_hi, j1_hi)
//       tc_pair == 2 -> bytes [4, 5] -> (j2_lo, j3_lo)
//       tc_pair == 3 -> bytes [6, 7] -> (j2_hi, j3_hi)
constexpr int kTileScaleU16 = 32;
constexpr int kKStepScaleU16 = kLatent / 2;                             // 768 uint16_ts
constexpr int kExpertScaleU16 = kKTiles * kKStepScaleU16;               // 73,728 uint16_ts

// Streaming (cache evict-first, .cs) global loads for one-shot rows=1 MoE weight reads so
// expert weights stream straight through L2 without evicting KV cache or activations.
__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint16_t ld_global_cs_u16(const uint16_t* ptr) {
  uint16_t v;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

template <bool Streaming>
__device__ __forceinline__ uint4 load_w_u4(const uint4* ptr) {
  if constexpr (Streaming) {
    return ld_global_cs_u4(ptr);
  } else {
    return __ldg(ptr);
  }
}

template <bool Streaming>
__device__ __forceinline__ uint16_t load_s_u16(const uint16_t* ptr) {
  if constexpr (Streaming) {
    return ld_global_cs_u16(ptr);
  } else {
    return __ldg(ptr);
  }
}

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

// Bit-exact IEEE FP8 E4M3FN x 2 (low 16 bits of pair16) -> 2 FP32 values.
// Uses FP16 exponent shift +8 (HMUL2 * 256.0) + half22float2 (normals, all 14 subnormals, +-0, NaN).
__device__ __forceinline__ float2 decode_e4m3x2_f32(uint32_t pair16) {
  const uint32_t m = pair16 & 0x7f7fu;
  const uint32_t nan = ((m + 0x0101u) & 0x8080u) >> 1;
  const uint32_t sn = (pair16 & 0x8080u) | nan;
  const uint32_t h01 = __byte_perm(sn, 0u, 0x1404u) | (__byte_perm(m, 0u, 0x1404u) >> 1);
  constexpr uint32_t kScale256 = 0x5c005c00u;  // 256.0 in FP16x2
  const __half2 sc = *reinterpret_cast<const __half2*>(&kScale256);
  return __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h01), sc));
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

// 4x-deduplicated scale decode across the 4 lanes sharing tc_col = lane >> 2:
// each lane decodes only its own 2 FP8 bytes (1 half2 -> float2) and broadcasts via
// 4-lane subwarp shuffles (__shfl_sync width=4), cutting FP8 decode ops by 4x and
// keeping only 4 scales live at a time.
__device__ __forceinline__ void accum_ktile_dedup(
    uint4 w_vec, uint16_t s_pair16,
    float a0, float a1, float a8, float a9,
    float (&acc)[8]) {
  const float2 my_s = decode_e4m3x2_f32(static_cast<uint32_t>(s_pair16));

  const float s0_lo = __shfl_sync(0xffffffffu, my_s.x, 0, 4);
  const float s1_lo = __shfl_sync(0xffffffffu, my_s.y, 0, 4);
  const float s0_hi = __shfl_sync(0xffffffffu, my_s.x, 1, 4);
  const float s1_hi = __shfl_sync(0xffffffffu, my_s.y, 1, 4);
  accum_word_pair(w_vec.x, a0, a1, a8, a9, s0_lo, s0_hi, acc[0], acc[1]);
  accum_word_pair(w_vec.y, a0, a1, a8, a9, s1_lo, s1_hi, acc[2], acc[3]);

  const float s2_lo = __shfl_sync(0xffffffffu, my_s.x, 2, 4);
  const float s3_lo = __shfl_sync(0xffffffffu, my_s.y, 2, 4);
  const float s2_hi = __shfl_sync(0xffffffffu, my_s.x, 3, 4);
  const float s3_hi = __shfl_sync(0xffffffffu, my_s.y, 3, 4);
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

__device__ __forceinline__ void load_a_half_to_smem(
    const __nv_bfloat16* __restrict__ a_half_ptr,
    uint32_t* __restrict__ sh_a,
    int tid) {
  // 768 BF16 = 96 uint4s -> single coalesced load for threads 0..95.
  if (tid < 96) {
    const uint4* a_vec = reinterpret_cast<const uint4*>(a_half_ptr);
    uint4* sh_vec = reinterpret_cast<uint4*>(sh_a);
    sh_vec[tid] = __ldg(a_vec + tid);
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

__device__ __forceinline__ void accum_word_pair_c2(
    uint32_t u,
    uint32_t a0_01, uint32_t a0_89,
    uint32_t a1_01, uint32_t a1_89,
    float s_lo, float s_hi,
    float& acc0_lo, float& acc0_hi,
    float& acc1_lo, float& acc1_hi) {
  const uint32_t w_lo_01 = decode_e2m1x2_bf16_bits(u << 12);
  const uint32_t w_lo_89 = decode_e2m1x2_bf16_bits(u << 8);
  const float wl0 = __uint_as_float(w_lo_01 << 16);
  const float wl1 = __uint_as_float(w_lo_01 & 0xffff0000u);
  const float wl8 = __uint_as_float(w_lo_89 << 16);
  const float wl9 = __uint_as_float(w_lo_89 & 0xffff0000u);

  float d0 = __fmul_rn(__uint_as_float(a0_01 << 16), wl0);
  d0 = __fmaf_rn(__uint_as_float(a0_01 & 0xffff0000u), wl1, d0);
  d0 = __fmaf_rn(__uint_as_float(a0_89 << 16), wl8, d0);
  d0 = __fmaf_rn(__uint_as_float(a0_89 & 0xffff0000u), wl9, d0);
  acc0_lo = __fmaf_rn(d0, s_lo, acc0_lo);

  float d1 = __fmul_rn(__uint_as_float(a1_01 << 16), wl0);
  d1 = __fmaf_rn(__uint_as_float(a1_01 & 0xffff0000u), wl1, d1);
  d1 = __fmaf_rn(__uint_as_float(a1_89 << 16), wl8, d1);
  d1 = __fmaf_rn(__uint_as_float(a1_89 & 0xffff0000u), wl9, d1);
  acc1_lo = __fmaf_rn(d1, s_lo, acc1_lo);

  const uint32_t w_hi_01 = decode_e2m1x2_bf16_bits(u << 4);
  const uint32_t w_hi_89 = decode_e2m1x2_bf16_bits(u);
  const float wh0 = __uint_as_float(w_hi_01 << 16);
  const float wh1 = __uint_as_float(w_hi_01 & 0xffff0000u);
  const float wh8 = __uint_as_float(w_hi_89 << 16);
  const float wh9 = __uint_as_float(w_hi_89 & 0xffff0000u);

  d0 = __fmul_rn(__uint_as_float(a0_01 << 16), wh0);
  d0 = __fmaf_rn(__uint_as_float(a0_01 & 0xffff0000u), wh1, d0);
  d0 = __fmaf_rn(__uint_as_float(a0_89 << 16), wh8, d0);
  d0 = __fmaf_rn(__uint_as_float(a0_89 & 0xffff0000u), wh9, d0);
  acc0_hi = __fmaf_rn(d0, s_hi, acc0_hi);

  d1 = __fmul_rn(__uint_as_float(a1_01 << 16), wh0);
  d1 = __fmaf_rn(__uint_as_float(a1_01 & 0xffff0000u), wh1, d1);
  d1 = __fmaf_rn(__uint_as_float(a1_89 << 16), wh8, d1);
  d1 = __fmaf_rn(__uint_as_float(a1_89 & 0xffff0000u), wh9, d1);
  acc1_hi = __fmaf_rn(d1, s_hi, acc1_hi);
}

__device__ __forceinline__ void accum_ktile_dedup_c2(
    uint4 w_vec, uint16_t s_pair16,
    uint32_t a0_01, uint32_t a0_89,
    uint32_t a1_01, uint32_t a1_89,
    float (&acc0)[8], float (&acc1)[8]) {
  const float2 my_s = decode_e4m3x2_f32(static_cast<uint32_t>(s_pair16));

  const float s0_lo = __shfl_sync(0xffffffffu, my_s.x, 0, 4);
  const float s1_lo = __shfl_sync(0xffffffffu, my_s.y, 0, 4);
  const float s0_hi = __shfl_sync(0xffffffffu, my_s.x, 1, 4);
  const float s1_hi = __shfl_sync(0xffffffffu, my_s.y, 1, 4);
  accum_word_pair_c2(
      w_vec.x, a0_01, a0_89, a1_01, a1_89,
      s0_lo, s0_hi, acc0[0], acc0[1], acc1[0], acc1[1]);
  accum_word_pair_c2(
      w_vec.y, a0_01, a0_89, a1_01, a1_89,
      s1_lo, s1_hi, acc0[2], acc0[3], acc1[2], acc1[3]);

  const float s2_lo = __shfl_sync(0xffffffffu, my_s.x, 2, 4);
  const float s3_lo = __shfl_sync(0xffffffffu, my_s.y, 2, 4);
  const float s2_hi = __shfl_sync(0xffffffffu, my_s.x, 3, 4);
  const float s3_hi = __shfl_sync(0xffffffffu, my_s.y, 3, 4);
  accum_word_pair_c2(
      w_vec.z, a0_01, a0_89, a1_01, a1_89,
      s2_lo, s2_hi, acc0[4], acc0[5], acc1[4], acc1[5]);
  accum_word_pair_c2(
      w_vec.w, a0_01, a0_89, a1_01, a1_89,
      s3_lo, s3_hi, acc0[6], acc0[7], acc1[6], acc1[7]);
}

__device__ __forceinline__ uint32_t ld_smem_u32_nocse(const uint32_t* ptr) {
  return *reinterpret_cast<const volatile uint32_t*>(ptr);
}

__device__ __forceinline__ void accum_halfword_c34(
    uint32_t w_01, uint32_t w_89, float scale,
    const uint32_t (&sh_a)[kChunkMax][kLatent / 2],
    int a_off,
    bool has_r3,
    float (&acc)[kChunkMax][8],
    int col_idx) {
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const uint32_t a01 = ld_smem_u32_nocse(&sh_a[r][a_off + 0]);
    const uint32_t a89 = ld_smem_u32_nocse(&sh_a[r][a_off + 4]);
    float d = __fmul_rn(__uint_as_float(a01 << 16), __uint_as_float(w_01 << 16));
    d = __fmaf_rn(__uint_as_float(a01 & 0xffff0000u), __uint_as_float(w_01 & 0xffff0000u), d);
    d = __fmaf_rn(__uint_as_float(a89 << 16), __uint_as_float(w_89 << 16), d);
    d = __fmaf_rn(__uint_as_float(a89 & 0xffff0000u), __uint_as_float(w_89 & 0xffff0000u), d);
    acc[r][col_idx] = __fmaf_rn(d, scale, acc[r][col_idx]);
  }
  if (has_r3) {
    const uint32_t a01 = ld_smem_u32_nocse(&sh_a[3][a_off + 0]);
    const uint32_t a89 = ld_smem_u32_nocse(&sh_a[3][a_off + 4]);
    float d = __fmul_rn(__uint_as_float(a01 << 16), __uint_as_float(w_01 << 16));
    d = __fmaf_rn(__uint_as_float(a01 & 0xffff0000u), __uint_as_float(w_01 & 0xffff0000u), d);
    d = __fmaf_rn(__uint_as_float(a89 << 16), __uint_as_float(w_89 << 16), d);
    d = __fmaf_rn(__uint_as_float(a89 & 0xffff0000u), __uint_as_float(w_89 & 0xffff0000u), d);
    acc[3][col_idx] = __fmaf_rn(d, scale, acc[3][col_idx]);
  }
}

__device__ __forceinline__ void accum_ktile_dedup_c34_prefetched(
    uint4 w_vec, uint16_t s_pair16,
    const uint4* w_next_ptr, const uint16_t* s_next_ptr,
    bool do_prefetch,
    uint4& w_next_out, uint16_t& s_next_out,
    const uint32_t (&sh_a)[kChunkMax][kLatent / 2],
    int a_off,
    bool has_r3,
    float (&acc)[kChunkMax][8]) {
  const float2 my_s = decode_e4m3x2_f32(static_cast<uint32_t>(s_pair16));

  accum_halfword_c34(
      decode_e2m1x2_bf16_bits(w_vec.x << 12), decode_e2m1x2_bf16_bits(w_vec.x << 8),
      __shfl_sync(0xffffffffu, my_s.x, 0, 4), sh_a, a_off, has_r3, acc, 0);
  accum_halfword_c34(
      decode_e2m1x2_bf16_bits(w_vec.x << 4), decode_e2m1x2_bf16_bits(w_vec.x),
      __shfl_sync(0xffffffffu, my_s.x, 1, 4), sh_a, a_off, has_r3, acc, 1);

  accum_halfword_c34(
      decode_e2m1x2_bf16_bits(w_vec.y << 12), decode_e2m1x2_bf16_bits(w_vec.y << 8),
      __shfl_sync(0xffffffffu, my_s.y, 0, 4), sh_a, a_off, has_r3, acc, 2);
  accum_halfword_c34(
      decode_e2m1x2_bf16_bits(w_vec.y << 4), decode_e2m1x2_bf16_bits(w_vec.y),
      __shfl_sync(0xffffffffu, my_s.y, 1, 4), sh_a, a_off, has_r3, acc, 3);

  accum_halfword_c34(
      decode_e2m1x2_bf16_bits(w_vec.z << 12), decode_e2m1x2_bf16_bits(w_vec.z << 8),
      __shfl_sync(0xffffffffu, my_s.x, 2, 4), sh_a, a_off, has_r3, acc, 4);
  accum_halfword_c34(
      decode_e2m1x2_bf16_bits(w_vec.z << 4), decode_e2m1x2_bf16_bits(w_vec.z),
      __shfl_sync(0xffffffffu, my_s.x, 3, 4), sh_a, a_off, has_r3, acc, 5);

  // w_vec.x, w_vec.y, w_vec.z and my_s.x are now dead (-4 regs) -> zero spills at REG <= 64
  // while overlapping w_next HBM fetch behind w_vec.w and s_next behind col 7!
  if (do_prefetch) {
    w_next_out = ld_global_cs_u4(w_next_ptr);
  }

  accum_halfword_c34(
      decode_e2m1x2_bf16_bits(w_vec.w << 12), decode_e2m1x2_bf16_bits(w_vec.w << 8),
      __shfl_sync(0xffffffffu, my_s.y, 2, 4), sh_a, a_off, has_r3, acc, 6);
  const float s3_hi = __shfl_sync(0xffffffffu, my_s.y, 3, 4);
  if (do_prefetch) {
    s_next_out = ld_global_cs_u16(s_next_ptr);
  }
  accum_halfword_c34(
      decode_e2m1x2_bf16_bits(w_vec.w << 4), decode_e2m1x2_bf16_bits(w_vec.w),
      s3_hi, sh_a, a_off, has_r3, acc, 7);
}

// Single-pass grouped NVFP4 K-reduction over 1..4 tokens sharing one unique expert.
// Uses evict-first streaming (.cs) 2-stage software-pipelined weight/scale prefetch and
// 4x-deduplicated FP8 scale decode, with register-specialized fast paths for chunk_len == 1
// and chunk_len == 2 (covering ~95% of unique experts at M=2..8 without inner-loop branches
// or redundant smem activation reloads).
template <bool AllowC1>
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
  const uint16_t* s_ptr = reinterpret_cast<const uint16_t*>(scales)
      + static_cast<size_t>(expert) * kExpertScaleU16
      + static_cast<size_t>(k_start) * kKStepScaleU16
      + n_tile * kTileScaleU16 + lane;
  int a_off = k_start * 8 + tc_pair;

  if (AllowC1 && chunk_len == 1) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t* a_sh_ptr = sh_a[0] + a_off;
    uint4 w_cur = ld_global_cs_u4(w_ptr);
    uint16_t s_cur = ld_global_cs_u16(s_ptr);

#pragma unroll 1
    for (int step = 0; step < kKTilesPerWarp - 1; ++step) {
      w_ptr += kKStepWeightVecs;
      s_ptr += kKStepScaleU16;
      const uint4 w_next = ld_global_cs_u4(w_ptr);
      const uint16_t s_next = ld_global_cs_u16(s_ptr);

      const uint32_t a01 = a_sh_ptr[0];
      const uint32_t a89 = a_sh_ptr[4];
      a_sh_ptr += 8;

      accum_ktile_dedup(
          w_cur, s_cur,
          __uint_as_float(a01 << 16), __uint_as_float(a01 & 0xffff0000u),
          __uint_as_float(a89 << 16), __uint_as_float(a89 & 0xffff0000u),
          acc);
      w_cur = w_next;
      s_cur = s_next;
    }
    {
      const uint32_t a01 = a_sh_ptr[0];
      const uint32_t a89 = a_sh_ptr[4];
      accum_ktile_dedup(
          w_cur, s_cur,
          __uint_as_float(a01 << 16), __uint_as_float(a01 & 0xffff0000u),
          __uint_as_float(a89 << 16), __uint_as_float(a89 & 0xffff0000u),
          acc);
    }
    reduce_warp_to_smem(acc, sh_red[0], warp, tc_col, tc_pair);
  } else if (chunk_len == 2) {
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t* a0_sh = sh_a[0] + a_off;
    const uint32_t* a1_sh = sh_a[1] + a_off;
    uint4 w_cur = ld_global_cs_u4(w_ptr);
    uint16_t s_cur = ld_global_cs_u16(s_ptr);

#pragma unroll 1
    for (int step = 0; step < kKTilesPerWarp - 1; ++step) {
      w_ptr += kKStepWeightVecs;
      s_ptr += kKStepScaleU16;
      const uint4 w_next = ld_global_cs_u4(w_ptr);
      const uint16_t s_next = ld_global_cs_u16(s_ptr);

      const uint32_t a0_01 = a0_sh[0];
      const uint32_t a0_89 = a0_sh[4];
      const uint32_t a1_01 = a1_sh[0];
      const uint32_t a1_89 = a1_sh[4];
      a0_sh += 8;
      a1_sh += 8;

      accum_ktile_dedup_c2(
          w_cur, s_cur, a0_01, a0_89, a1_01, a1_89, acc0, acc1);
      w_cur = w_next;
      s_cur = s_next;
    }
    {
      const uint32_t a0_01 = a0_sh[0];
      const uint32_t a0_89 = a0_sh[4];
      const uint32_t a1_01 = a1_sh[0];
      const uint32_t a1_89 = a1_sh[4];
      accum_ktile_dedup_c2(
          w_cur, s_cur, a0_01, a0_89, a1_01, a1_89, acc0, acc1);
    }
    reduce_warp_to_smem(acc0, sh_red[0], warp, tc_col, tc_pair);
    reduce_warp_to_smem(acc1, sh_red[1], warp, tc_col, tc_pair);
  } else {
    const bool has_r3 = (chunk_len >= 4);
    float acc[kChunkMax][8];
#pragma unroll
    for (int r = 0; r < kChunkMax; ++r) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        acc[r][c] = 0.f;
      }
    }

    uint4 w_cur = ld_global_cs_u4(w_ptr);
    uint16_t s_cur = ld_global_cs_u16(s_ptr);

#pragma unroll 1
    for (int step = 0; step < kKTilesPerWarp - 1; ++step) {
      w_ptr += kKStepWeightVecs;
      s_ptr += kKStepScaleU16;
      uint4 w_next;
      uint16_t s_next;
      accum_ktile_dedup_c34_prefetched(
          w_cur, s_cur, w_ptr, s_ptr, true, w_next, s_next, sh_a, a_off, has_r3, acc);
      w_cur = w_next;
      s_cur = s_next;
      a_off += 8;
    }
    {
      uint4 w_dummy;
      uint16_t s_dummy;
      accum_ktile_dedup_c34_prefetched(
          w_cur, s_cur, w_ptr, s_ptr, false, w_dummy, s_dummy, sh_a, a_off, has_r3, acc);
    }

    const int red_tid = threadIdx.x;
    const int red_warp = red_tid >> 5;
    const int red_lane = red_tid & 31;
    const int red_col = red_lane >> 2;
    const int red_pair = red_lane & 3;
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      reduce_warp_to_smem(acc[r], sh_red[r], red_warp, red_col, red_pair);
    }
    if (has_r3) {
      reduce_warp_to_smem(acc[3], sh_red[3], red_warp, red_col, red_pair);
    }
  }
}

template <bool Streaming>
__device__ __forceinline__ void run_nvfp4_moe_gemv_pair(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    int n_tile,
    int pair,
    int32_t top_k) {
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
  const uint16_t* s_ptr = reinterpret_cast<const uint16_t*>(scales)
      + static_cast<size_t>(expert) * kExpertScaleU16
      + static_cast<size_t>(k_start) * kKStepScaleU16
      + n_tile * kTileScaleU16 + lane;
  const uint32_t* a_sh_ptr = sh_a + k_start * 8 + tc_pair;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  // Software-pipelined 2-step prefetch across the 24 K-tiles owned by this warp.
  uint4 w_cur = load_w_u4<Streaming>(w_ptr);
  uint16_t s_cur = load_s_u16<Streaming>(s_ptr);

#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarp - 1; ++step) {
    w_ptr += kKStepWeightVecs;
    s_ptr += kKStepScaleU16;
    const uint4 w_next = load_w_u4<Streaming>(w_ptr);
    const uint16_t s_next = load_s_u16<Streaming>(s_ptr);

    const uint32_t a01 = a_sh_ptr[0];
    const uint32_t a89 = a_sh_ptr[4];
    a_sh_ptr += 8;

    accum_ktile_dedup(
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
    accum_ktile_dedup(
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

template <bool Streaming>
__device__ __forceinline__ void run_nvfp4_moe_gate_up_swiglu_core(
    const uint32_t* __restrict__ sh_a,
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ s_gate,
    const float* __restrict__ g_gate,
    const uint8_t* __restrict__ w_up,
    const uint8_t* __restrict__ s_up,
    const float* __restrict__ g_up,
    __nv_bfloat16* __restrict__ out,
    int expert,
    int n_tile,
    int pair,
    float (&sh_red_g)[kWarps][64],
    float (&sh_red_u)[kWarps][64]) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_col = lane >> 2;
  const int tc_pair = lane & 3;

  const int k_start = warp * kKTilesPerWarp;
  const size_t w_off = static_cast<size_t>(expert) * kExpertWeightVecs
      + static_cast<size_t>(k_start) * kKStepWeightVecs
      + n_tile * kTileWeightVecs + lane;
  const size_t s_off = static_cast<size_t>(expert) * kExpertScaleU16
      + static_cast<size_t>(k_start) * kKStepScaleU16
      + n_tile * kTileScaleU16 + lane;

  const uint4* wg_ptr = reinterpret_cast<const uint4*>(w_gate) + w_off;
  const uint16_t* sg_ptr = reinterpret_cast<const uint16_t*>(s_gate) + s_off;
  const uint4* wu_ptr = reinterpret_cast<const uint4*>(w_up) + w_off;
  const uint16_t* su_ptr = reinterpret_cast<const uint16_t*>(s_up) + s_off;
  const uint32_t* a_sh_ptr = sh_a + k_start * 8 + tc_pair;

  float g_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float u_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  // Alternating gate/up 2-stage software prefetch:
  // keeps one 128-bit weight + 16-bit scale load continuously in flight while
  // the opposite matrix executes accum_ktile_dedup, adding only 5 live regs.
  uint4 wg_cur = load_w_u4<Streaming>(wg_ptr);
  uint16_t sg_cur = load_s_u16<Streaming>(sg_ptr);

#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarp - 1; ++step) {
    const uint4 wu_cur = load_w_u4<Streaming>(wu_ptr);
    const uint16_t su_cur = load_s_u16<Streaming>(su_ptr);
    wu_ptr += kKStepWeightVecs;
    su_ptr += kKStepScaleU16;

    const uint32_t a01 = a_sh_ptr[0];
    const uint32_t a89 = a_sh_ptr[4];
    a_sh_ptr += 8;

    const float a0 = __uint_as_float(a01 << 16);
    const float a1 = __uint_as_float(a01 & 0xffff0000u);
    const float a8 = __uint_as_float(a89 << 16);
    const float a9 = __uint_as_float(a89 & 0xffff0000u);

    accum_ktile_dedup(wg_cur, sg_cur, a0, a1, a8, a9, g_acc);

    wg_ptr += kKStepWeightVecs;
    sg_ptr += kKStepScaleU16;
    wg_cur = load_w_u4<Streaming>(wg_ptr);
    sg_cur = load_s_u16<Streaming>(sg_ptr);

    accum_ktile_dedup(wu_cur, su_cur, a0, a1, a8, a9, u_acc);
  }

  // Final K-tile in this warp's chunk.
  {
    const uint4 wu_cur = load_w_u4<Streaming>(wu_ptr);
    const uint16_t su_cur = load_s_u16<Streaming>(su_ptr);

    const uint32_t a01 = a_sh_ptr[0];
    const uint32_t a89 = a_sh_ptr[4];

    const float a0 = __uint_as_float(a01 << 16);
    const float a1 = __uint_as_float(a01 & 0xffff0000u);
    const float a8 = __uint_as_float(a89 << 16);
    const float a9 = __uint_as_float(a89 & 0xffff0000u);

    accum_ktile_dedup(wg_cur, sg_cur, a0, a1, a8, a9, g_acc);
    accum_ktile_dedup(wu_cur, su_cur, a0, a1, a8, a9, u_acc);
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

template <bool Streaming>
__device__ __forceinline__ void run_nvfp4_moe_gate_up_swiglu_pair(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ s_gate,
    const float* __restrict__ g_gate,
    const uint8_t* __restrict__ w_up,
    const uint8_t* __restrict__ s_up,
    const float* __restrict__ g_up,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    int n_tile,
    int pair) {
  __shared__ __align__(16) uint32_t sh_a[kLatent / 2];  // 3,072 B
  __shared__ float sh_red_g[kWarps][64];                // 1,024 B
  __shared__ float sh_red_u[kWarps][64];                // 1,024 B

  const int tid = threadIdx.x;
  const int expert = __ldg(ids + pair);
  const int a_row = pair >> 4;  // top_k = 16

  load_a_to_smem(a + static_cast<size_t>(a_row) * kLatent, sh_a, tid);
  __syncthreads();

  run_nvfp4_moe_gate_up_swiglu_core<Streaming>(
      sh_a, w_gate, s_gate, g_gate, w_up, s_up, g_up, out,
      expert, n_tile, pair, sh_red_g, sh_red_u);
}

__device__ __forceinline__ int run_nvfp4_moe_down_ksplit2_body(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const int32_t* __restrict__ ids,
    int n_tile,
    int pair,
    int k_split,
    float (&sh_red)[kWarps][64]) {
  __shared__ __align__(16) uint32_t sh_a[kLatent / 4];  // 1,536 B (half of K=1536)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_col = lane >> 2;
  const int tc_pair = lane & 3;

  const int expert = __ldg(ids + pair);

  load_a_half_to_smem(
      a + static_cast<size_t>(pair) * kLatent + static_cast<size_t>(k_split) * (kLatent / 2),
      sh_a,
      tid);
  __syncthreads();

  const int k_start = k_split * kKTilesSplit2Half + warp * kKTilesPerWarpSplit2;
  const uint4* w_ptr = reinterpret_cast<const uint4*>(w)
      + static_cast<size_t>(expert) * kExpertWeightVecs
      + static_cast<size_t>(k_start) * kKStepWeightVecs
      + n_tile * kTileWeightVecs + lane;
  const uint16_t* s_ptr = reinterpret_cast<const uint16_t*>(scales)
      + static_cast<size_t>(expert) * kExpertScaleU16
      + static_cast<size_t>(k_start) * kKStepScaleU16
      + n_tile * kTileScaleU16 + lane;
  const uint32_t* a_sh_ptr = sh_a + (warp * kKTilesPerWarpSplit2) * 8 + tc_pair;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  // Streaming evict-first (.cs) 2-stage software prefetch across 12 K-tiles per warp.
  uint4 w_cur = load_w_u4<true>(w_ptr);
  uint16_t s_cur = load_s_u16<true>(s_ptr);

#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarpSplit2 - 1; ++step) {
    w_ptr += kKStepWeightVecs;
    s_ptr += kKStepScaleU16;
    const uint4 w_next = load_w_u4<true>(w_ptr);
    const uint16_t s_next = load_s_u16<true>(s_ptr);

    const uint32_t a01 = a_sh_ptr[0];
    const uint32_t a89 = a_sh_ptr[4];
    a_sh_ptr += 8;

    accum_ktile_dedup(
        w_cur, s_cur,
        __uint_as_float(a01 << 16), __uint_as_float(a01 & 0xffff0000u),
        __uint_as_float(a89 << 16), __uint_as_float(a89 & 0xffff0000u),
        acc);
    w_cur = w_next;
    s_cur = s_next;
  }

  // Final K-tile in this warp's half-K chunk.
  {
    const uint32_t a01 = a_sh_ptr[0];
    const uint32_t a89 = a_sh_ptr[4];
    accum_ktile_dedup(
        w_cur, s_cur,
        __uint_as_float(a01 << 16), __uint_as_float(a01 & 0xffff0000u),
        __uint_as_float(a89 << 16), __uint_as_float(a89 & 0xffff0000u),
        acc);
  }

  reduce_warp_to_smem(acc, sh_red, warp, tc_col, tc_pair);
  __syncthreads();
  return expert;
}

// ============================================================================
// Wave N12-A: SM80 Tensor-Core (mma.sync.aligned.m16n8k16.row.col.f32.bf16)
// NVFP4 MoE Kernels for M=1..16 (zero fragment shuffles, zero spills).
//
// Transposed MMA orientation matching Marlin repack layout 1-to-1:
//   - A = scaled Marlin weight tile [16N, 16K] (4 words/lane -> 4 HMMAs = 64N).
//   - B = activations^T [16K, 8M] (up to 8 tokens simultaneously in 1 pass).
//   - D = A @ B = [16N, 8M] -> 16 FP32 acc regs cover ALL 8 tokens x 64 cols
//     with ZERO dead registers, ZERO warp-reduce shuffles, and ZERO FFMA ops.
//   - Scale fusion: raw_e2m1 (val * 2^-126) * (E4M3FN * 2^118) in BF16x2 is
//     100% bit-exact for all 4,064 finite (E2M1, E4M3FN) pairs (<= 5 frac bits
//     vs BF16's 7 frac bits; range [2^-18, 10.5] fully normal), folding scale
//     application into the existing E2M1 bias HMUL2 at zero extra cost; final
//     epilogue multiplies global_scale by 256.0f (exact +8 FP32 exponent).
// ============================================================================

__device__ __forceinline__ uint32_t decode_e4m3x2_bf16x2_scaled2p118(uint32_t pair16) {
  const uint32_t m = pair16 & 0x7f7fu;
  const uint32_t nan = (m + 0x0101u) & 0x8080u;
  const uint32_t p = __byte_perm(pair16, 0u, 0x1404u);
  const uint32_t nan_hi = __byte_perm(nan, 0u, 0x1404u);
  const uint32_t h_raw =
      (p & 0x80008000u) | ((p & 0x7f007f00u) >> 4) | (nan_hi - (nan_hi >> 4));
  constexpr uint32_t kScale2p120 = 0x7b807b80u;  // 2^120 in BF16x2
  constexpr uint32_t kScale2p118 = 0x7a807a80u;  // 2^118 in BF16x2
  const __nv_bfloat162 s_exact = __hmul2(
      *reinterpret_cast<const __nv_bfloat162*>(&h_raw),
      *reinterpret_cast<const __nv_bfloat162*>(&kScale2p120));
  const __nv_bfloat162 s_scaled = __hmul2(
      s_exact,
      *reinterpret_cast<const __nv_bfloat162*>(&kScale2p118));
  return *reinterpret_cast<const uint32_t*>(&s_scaled);
}

__device__ __forceinline__ uint32_t decode_e2m1x2_scaled_bf16_bits(
    uint32_t q, uint32_t scale_2p118_bf16x2) {
  const uint32_t raw = (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
  const __nv_bfloat162 v = __hmul2(
      *reinterpret_cast<const __nv_bfloat162*>(&raw),
      *reinterpret_cast<const __nv_bfloat162*>(&scale_2p118_bf16x2));
  return *reinterpret_cast<const uint32_t*>(&v);
}

// 3-op LOP3 + HFMA2.BF16_V2 (HMUL2) bit-exact NVFP4 E2M1 * (E4M3FN * 2^118) -> BF16x2 (scaled 2^-8).
__device__ __forceinline__ uint32_t decode_e2m1x2_scaled_bf16_fast(
    uint32_t q, uint32_t scale_2p118_bf16x2) {
  const uint32_t mag = (q >> 6) & 0x01c001c0u;
  uint32_t raw;
  asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(raw) : "r"(mag), "r"(q), "r"(0x80008000u));
  const __nv_bfloat162 v = __hmul2(
      *reinterpret_cast<const __nv_bfloat162*>(&raw),
      *reinterpret_cast<const __nv_bfloat162*>(&scale_2p118_bf16x2));
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void accum_word_fused_m1(
    uint32_t u,
    float a0, float a1, float a8, float a9,
    uint32_t s_lo_bf16x2,
    uint32_t s_hi_bf16x2,
    float& acc_lo,
    float& acc_hi) {
  // Decode 2 pairs at a time (89 then 01) and interleave acc_lo/acc_hi FFMA chains
  // to hide 4-cycle FMA latency while saving 2 live registers.
  const uint32_t w_hi_89 = decode_e2m1x2_scaled_bf16_fast(u, s_hi_bf16x2);
  const uint32_t w_lo_89 = decode_e2m1x2_scaled_bf16_fast(u << 8, s_lo_bf16x2);
  acc_lo = __fmaf_rn(a8, __uint_as_float(w_lo_89 << 16), acc_lo);
  acc_hi = __fmaf_rn(a8, __uint_as_float(w_hi_89 << 16), acc_hi);
  acc_lo = __fmaf_rn(a9, __uint_as_float(w_lo_89 & 0xffff0000u), acc_lo);
  acc_hi = __fmaf_rn(a9, __uint_as_float(w_hi_89 & 0xffff0000u), acc_hi);

  const uint32_t w_hi_01 = decode_e2m1x2_scaled_bf16_fast(u << 4, s_hi_bf16x2);
  const uint32_t w_lo_01 = decode_e2m1x2_scaled_bf16_fast(u << 12, s_lo_bf16x2);
  acc_lo = __fmaf_rn(a0, __uint_as_float(w_lo_01 << 16), acc_lo);
  acc_hi = __fmaf_rn(a0, __uint_as_float(w_hi_01 << 16), acc_hi);
  acc_lo = __fmaf_rn(a1, __uint_as_float(w_lo_01 & 0xffff0000u), acc_lo);
  acc_hi = __fmaf_rn(a1, __uint_as_float(w_hi_01 & 0xffff0000u), acc_hi);
}

// Fused-scale register-level NVFP4 K-tile accumulator for M=1:
//   - 4x-deduplicated BF16x2 scale decode + only 4 subwarp-4 shuffles (vs 8 FP32 shuffles)
//   - Fuses E4M3FN scale into E2M1 BF16x2 HMUL2 (bit-exact across all 4,064 finite pairs)
//   - Eliminates 8 per-column scale FMAs + all wasted HMMA lanes (8 acc regs vs 16 in TC)
__device__ __forceinline__ void accum_ktile_fused_m1(
    uint4 w_vec,
    uint16_t s_pair16,
    float a0, float a1, float a8, float a9,
    float (&acc)[8]) {
  const uint32_t my_s2 = decode_e4m3x2_bf16x2_scaled2p118(static_cast<uint32_t>(s_pair16));

  const uint32_t s01_lo = __shfl_sync(0xffffffffu, my_s2, 0, 4);
  const uint32_t s01_hi = __shfl_sync(0xffffffffu, my_s2, 1, 4);
  accum_word_fused_m1(
      w_vec.x, a0, a1, a8, a9,
      __byte_perm(s01_lo, s01_lo, 0x1010u),
      __byte_perm(s01_hi, s01_hi, 0x1010u),
      acc[0], acc[1]);
  accum_word_fused_m1(
      w_vec.y, a0, a1, a8, a9,
      __byte_perm(s01_lo, s01_lo, 0x3232u),
      __byte_perm(s01_hi, s01_hi, 0x3232u),
      acc[2], acc[3]);

  const uint32_t s23_lo = __shfl_sync(0xffffffffu, my_s2, 2, 4);
  const uint32_t s23_hi = __shfl_sync(0xffffffffu, my_s2, 3, 4);
  accum_word_fused_m1(
      w_vec.z, a0, a1, a8, a9,
      __byte_perm(s23_lo, s23_lo, 0x1010u),
      __byte_perm(s23_hi, s23_hi, 0x1010u),
      acc[4], acc[5]);
  accum_word_fused_m1(
      w_vec.w, a0, a1, a8, a9,
      __byte_perm(s23_lo, s23_lo, 0x3232u),
      __byte_perm(s23_hi, s23_hi, 0x3232u),
      acc[6], acc[7]);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_word_nvfp4_bf16(
    float (&acc)[4],
    uint32_t u,
    uint32_t s_lo_bf16x2,
    uint32_t s_hi_bf16x2,
    uint32_t b0,
    uint32_t b1) {
  const uint32_t a3 = decode_e2m1x2_scaled_bf16_fast(u, s_hi_bf16x2);
  u <<= 4;
  const uint32_t a1 = decode_e2m1x2_scaled_bf16_fast(u, s_hi_bf16x2);
  u <<= 4;
  const uint32_t a2 = decode_e2m1x2_scaled_bf16_fast(u, s_lo_bf16x2);
  u <<= 4;
  const uint32_t a0 = decode_e2m1x2_scaled_bf16_fast(u, s_lo_bf16x2);
  mma_m16n8k16_bf16(acc, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ void accum_ktile_tc(
    uint4 w_vec,
    uint16_t s_pair16,
    uint32_t b0,
    uint32_t b1,
    float (&acc)[4][4]) {
  const uint32_t my_s2 = decode_e4m3x2_bf16x2_scaled2p118(static_cast<uint32_t>(s_pair16));

  const uint32_t s01_lo = __shfl_sync(0xffffffffu, my_s2, 0, 4);
  const uint32_t s01_hi = __shfl_sync(0xffffffffu, my_s2, 1, 4);
  mma_word_nvfp4_bf16(
      acc[0], w_vec.x,
      __byte_perm(s01_lo, s01_lo, 0x1010u),
      __byte_perm(s01_hi, s01_hi, 0x1010u),
      b0, b1);
  mma_word_nvfp4_bf16(
      acc[1], w_vec.y,
      __byte_perm(s01_lo, s01_lo, 0x3232u),
      __byte_perm(s01_hi, s01_hi, 0x3232u),
      b0, b1);

  const uint32_t s23_lo = __shfl_sync(0xffffffffu, my_s2, 2, 4);
  const uint32_t s23_hi = __shfl_sync(0xffffffffu, my_s2, 3, 4);
  mma_word_nvfp4_bf16(
      acc[2], w_vec.z,
      __byte_perm(s23_lo, s23_lo, 0x1010u),
      __byte_perm(s23_hi, s23_hi, 0x1010u),
      b0, b1);
  mma_word_nvfp4_bf16(
      acc[3], w_vec.w,
      __byte_perm(s23_lo, s23_lo, 0x3232u),
      __byte_perm(s23_hi, s23_hi, 0x3232u),
      b0, b1);
}

// Low-register-pressure 2-stage .cs prefetched Tensor-Core NVFP4 K-tile accumulator:
// issues next tile's LDG.E.EF.128 weight + scale load after w_vec.x/y/z and my_s2 are dead,
// overlapping HBM fetch behind w_vec.w HMMA while fitting in <= 40 regs with 0 spills.
template <bool DoPrefetch>
__device__ __forceinline__ void accum_ktile_tc_prefetched(
    uint4 w_vec,
    uint16_t s_pair16,
    const uint4* w_next_ptr,
    const uint16_t* s_next_ptr,
    uint4& w_next_out,
    uint16_t& s_next_out,
    uint32_t b0,
    uint32_t b1,
    float (&acc)[4][4]) {
  const uint32_t my_s2 = decode_e4m3x2_bf16x2_scaled2p118(static_cast<uint32_t>(s_pair16));

  const uint32_t s01_lo = __shfl_sync(0xffffffffu, my_s2, 0, 4);
  const uint32_t s01_hi = __shfl_sync(0xffffffffu, my_s2, 1, 4);
  mma_word_nvfp4_bf16(
      acc[0], w_vec.x,
      __byte_perm(s01_lo, s01_lo, 0x1010u),
      __byte_perm(s01_hi, s01_hi, 0x1010u),
      b0, b1);
  mma_word_nvfp4_bf16(
      acc[1], w_vec.y,
      __byte_perm(s01_lo, s01_lo, 0x3232u),
      __byte_perm(s01_hi, s01_hi, 0x3232u),
      b0, b1);

  const uint32_t s23_lo = __shfl_sync(0xffffffffu, my_s2, 2, 4);
  const uint32_t s23_hi = __shfl_sync(0xffffffffu, my_s2, 3, 4);
  if constexpr (DoPrefetch) {
    w_next_out = ld_global_cs_u4(w_next_ptr);
    s_next_out = ld_global_cs_u16(s_next_ptr);
  }
  mma_word_nvfp4_bf16(
      acc[2], w_vec.z,
      __byte_perm(s23_lo, s23_lo, 0x1010u),
      __byte_perm(s23_hi, s23_hi, 0x1010u),
      b0, b1);
  mma_word_nvfp4_bf16(
      acc[3], w_vec.w,
      __byte_perm(s23_lo, s23_lo, 0x3232u),
      __byte_perm(s23_hi, s23_hi, 0x3232u),
      b0, b1);
}

__device__ __forceinline__ void load_a_half_swizzled(
    const __nv_bfloat16* __restrict__ a_half_ptr,
    uint4 (&sh_a_u4)[kMaxGroupSize][kLatent / 16],
    int r,
    int tid) {
  if (tid < 96) {
    const uint4* src = reinterpret_cast<const uint4*>(a_half_ptr);
    sh_a_u4[r][tid ^ r] = __ldg(src + tid);
  }
}

__device__ __forceinline__ void store_tc_acc_to_smem_m1(
    const float (&acc)[4][4],
    float (&sh_red)[kWarps][64],
    int warp,
    int tc_col,
    int tc_pair) {
  if (tc_pair == 0) {
    sh_red[warp][0 + tc_col]  = acc[0][0];
    sh_red[warp][8 + tc_col]  = acc[0][2];
    sh_red[warp][16 + tc_col] = acc[1][0];
    sh_red[warp][24 + tc_col] = acc[1][2];
    sh_red[warp][32 + tc_col] = acc[2][0];
    sh_red[warp][40 + tc_col] = acc[2][2];
    sh_red[warp][48 + tc_col] = acc[3][0];
    sh_red[warp][56 + tc_col] = acc[3][2];
  }
}

__device__ __forceinline__ uint2 select_half_u4(uint4 v, int half_n) {
  return half_n ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y);
}

template <bool DoPrefetch>
__device__ __forceinline__ void accum_ktile_tc_half_prefetched(
    uint2 w_pair,
    uint16_t s_pair16,
    int half_n,
    const uint4* w_next_ptr,
    const uint16_t* s_next_ptr,
    uint4& w_next_out,
    uint16_t& s_next_out,
    uint32_t b0,
    uint32_t b1,
    float (&acc)[2][4]) {
  const uint32_t my_s2 = decode_e4m3x2_bf16x2_scaled2p118(static_cast<uint32_t>(s_pair16));
  const int src_lo = half_n << 1;
  const uint32_t s_lo = __shfl_sync(0xffffffffu, my_s2, src_lo, 4);
  const uint32_t s_hi = __shfl_sync(0xffffffffu, my_s2, src_lo | 1, 4);
  mma_word_nvfp4_bf16(
      acc[0], w_pair.x,
      __byte_perm(s_lo, s_lo, 0x1010u),
      __byte_perm(s_hi, s_hi, 0x1010u),
      b0, b1);
  if constexpr (DoPrefetch) {
    w_next_out = ld_global_cs_u4(w_next_ptr);
    s_next_out = ld_global_cs_u16(s_next_ptr);
  }
  mma_word_nvfp4_bf16(
      acc[1], w_pair.y,
      __byte_perm(s_lo, s_lo, 0x3232u),
      __byte_perm(s_hi, s_hi, 0x3232u),
      b0, b1);
}

__device__ __forceinline__ void store_tc_acc_half_to_smem_m1(
    const float (&acc)[2][4],
    float (&sh_red)[kWarps][32],
    int warp,
    int tc_col,
    int tc_pair) {
  if (tc_pair == 0) {
    sh_red[warp][0 + tc_col]  = acc[0][0];
    sh_red[warp][8 + tc_col]  = acc[0][2];
    sh_red[warp][16 + tc_col] = acc[1][0];
    sh_red[warp][24 + tc_col] = acc[1][2];
  }
}

__device__ __forceinline__ void store_tc_acc_to_smem_grouped(
    const float (&acc)[4][4],
    float (&sh_red)[kWarps][kMaxGroupSize][68],
    int warp,
    int tc_col,
    int tc_pair,
    int chunk_len) {
  const int r0 = tc_pair * 2;
  const int r1 = r0 + 1;
  if (r0 < chunk_len) {
    sh_red[warp][r0][0 + tc_col]  = acc[0][0];
    sh_red[warp][r0][8 + tc_col]  = acc[0][2];
    sh_red[warp][r0][16 + tc_col] = acc[1][0];
    sh_red[warp][r0][24 + tc_col] = acc[1][2];
    sh_red[warp][r0][32 + tc_col] = acc[2][0];
    sh_red[warp][r0][40 + tc_col] = acc[2][2];
    sh_red[warp][r0][48 + tc_col] = acc[3][0];
    sh_red[warp][r0][56 + tc_col] = acc[3][2];
  }
  if (r1 < chunk_len) {
    sh_red[warp][r1][0 + tc_col]  = acc[0][1];
    sh_red[warp][r1][8 + tc_col]  = acc[0][3];
    sh_red[warp][r1][16 + tc_col] = acc[1][1];
    sh_red[warp][r1][24 + tc_col] = acc[1][3];
    sh_red[warp][r1][32 + tc_col] = acc[2][1];
    sh_red[warp][r1][40 + tc_col] = acc[2][3];
    sh_red[warp][r1][48 + tc_col] = acc[3][1];
    sh_red[warp][r1][56 + tc_col] = acc[3][3];
  }
}

}  // namespace

// 1. Fast SM80 register-level warp-cooperative NVFP4 MoE GEMV (fixed N=1536, K=1536).
//    Handles BOTH gate/up (top_k=16, a_row = pair / 16) AND down (top_k=1, a_row = pair).
//    Uses evict-first streaming (.cs) 2-stage software prefetch so one-shot weights do not thrash L2.
//    Grid: (24, pairs, 1), Block: (128, 1, 1) (4 warps, 4 KiB static smem).
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_nvfp4_moe_gemv_fast(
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
  run_nvfp4_moe_gemv_pair<true>(a, w, scales, global_scale, ids, out, n_tile, pair, top_k);
}

// 2. Fused SM80 NVFP4 MoE Gate + Up + capped SwiGLU GEMV (fixed N=1536, K=1536, top_k=16).
//    Reads a[pair / 16, 0..1535] ONCE into smem, computes gate & up in registers with
//    evict-first (.cs) alternating gate/up 2-stage software prefetching + 4x deduplicated FP8 scale decode,
//    applies exact Hy4 capped SwiGLU (hy4::limit = 10.f, eager BF16 rounding matching moe.cu:98),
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
  run_nvfp4_moe_gate_up_swiglu_pair<true>(
      a, w_gate, s_gate, g_gate, w_up, s_up, g_up, ids, out, n_tile, pair);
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

#pragma unroll 1
    for (int r = 0; r < chunk_len; ++r) {
      const int pair_r = __ldg(group_pairs + chunk_start + r);
      const int a_row_r = pair_r >> 4;  // top_k = 16
      load_a_to_smem(a + static_cast<size_t>(a_row_r) * kLatent, sh_a[r], threadIdx.x);
    }
    __syncthreads();

    if (chunk_len == 1) {
      // Single-token unique expert fast path (~88% of groups at M=8):
      // fused alternating gate/up 2-stage .cs prefetch (2 barriers total, zero sh_gate_bf16 round-trip).
      const int pair_0 = __ldg(group_pairs + chunk_start);
      run_nvfp4_moe_gate_up_swiglu_core<true>(
          sh_a[0], w_gate, s_gate, g_gate, w_up, s_up, g_up, out,
          expert, n_tile, pair_0, sh_red[0], sh_red[1]);
      break;
    }

    // Pass 0: Gate projection -> sh_gate_bf16; Pass 1: Up projection + fused capped SwiGLU.
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      const uint8_t* w_cur = (pass == 0) ? w_gate : w_up;
      const uint8_t* s_cur = (pass == 0) ? s_gate : s_up;
      run_grouped_nvfp4_pass<false>(w_cur, s_cur, expert, n_tile, sh_a, chunk_len, sh_red);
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

#pragma unroll 1
    for (int r = 0; r < chunk_len; ++r) {
      const int pair_r = __ldg(group_pairs + chunk_start + r);
      load_a_to_smem(a + static_cast<size_t>(pair_r) * kLatent, sh_a[r], threadIdx.x);
    }
    __syncthreads();

    run_grouped_nvfp4_pass<true>(w, scales, expert, n_tile, sh_a, chunk_len, sh_red);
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

// 6. L2-coalesced expert-sorted fused NVFP4 MoE Gate + Up + capped SwiGLU GEMV.
//    Indexes pair = sorted_pairs[blockIdx.y] (produced by hy4_nvfp4_group_experts_fast in
//    group_pairs) so duplicate experts across M=6/M=8 decode run back-to-back in GA100's
//    40 MiB L2 at full 8 CTAs/SM occupancy (5 KiB static smem, 0 occupancy regression).
//    Grid: (24, pairs, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_nvfp4_moe_gate_up_swiglu_sorted_fast(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ s_gate,
    const float* __restrict__ g_gate,
    const uint8_t* __restrict__ w_up,
    const uint8_t* __restrict__ s_up,
    const float* __restrict__ g_up,
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ sorted_pairs,
    __nv_bfloat16* __restrict__ out,
    int32_t pairs) {
  const int n_tile = static_cast<int>(blockIdx.x);
  const int sorted_idx = static_cast<int>(blockIdx.y);
  if (sorted_idx >= pairs || n_tile >= kNTiles) return;
  const int pair = __ldg(sorted_pairs + sorted_idx);
  if (static_cast<uint32_t>(pair) >= static_cast<uint32_t>(pairs)) return;
  run_nvfp4_moe_gate_up_swiglu_pair<false>(
      a, w_gate, s_gate, g_gate, w_up, s_up, g_up, ids, out, n_tile, pair);
}

// 7. L2-coalesced expert-sorted NVFP4 MoE GEMV (gate/up top_k=16 or down top_k=1).
//    Indexes pair = sorted_pairs[blockIdx.y] so repeated experts hit L2 at 8 CTAs/SM.
//    Grid: (24, pairs, 1), Block: (128, 1, 1) (4 KiB static smem).
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_nvfp4_moe_gemv_sorted_fast(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ sorted_pairs,
    __nv_bfloat16* __restrict__ out,
    int32_t pairs,
    int32_t top_k) {
  const int n_tile = static_cast<int>(blockIdx.x);
  const int sorted_idx = static_cast<int>(blockIdx.y);
  if (sorted_idx >= pairs || n_tile >= kNTiles || top_k <= 0) return;
  const int pair = __ldg(sorted_pairs + sorted_idx);
  if (static_cast<uint32_t>(pair) >= static_cast<uint32_t>(pairs)) return;
  run_nvfp4_moe_gemv_pair<false>(a, w, scales, global_scale, ids, out, n_tile, pair, top_k);
}

// 8. High-occupancy K-split=2 fused NVFP4 MoE down_proj + weighted FP32 reduce for rows=1
//    (k=0 decode: 24 * 16 * 2 = 768 CTAs across 74 SMs, 2.5 KiB static smem -> 8 CTAs/SM).
//    Splits K=1536 into 2 halves (48 K-tiles/half, 12 K-tiles/warp), streams weights & scales
//    via ld.global.cs (evict-first) so one-shot expert weights do not thrash L2 activations/KV,
//    and accumulates (dot_half * global_scale[e] * weights[pair]) via exact FP32 atomicAdd into
//    zeroed out_f32[rows, 1536] (pair >> 4 == row for top_k=16).
//    Grid: (24, pairs, 2), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_nvfp4_moe_down_ksplit2_fast(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    float* __restrict__ out_f32,
    int32_t pairs) {
  const int n_tile = static_cast<int>(blockIdx.x);
  const int pair = static_cast<int>(blockIdx.y);
  const int k_split = static_cast<int>(blockIdx.z);
  if (pair >= pairs || n_tile >= kNTiles || static_cast<uint32_t>(k_split) >= 2u) return;

  __shared__ float sh_red[kWarps][64];  // 1,024 B
  const int expert = run_nvfp4_moe_down_ksplit2_body(a, w, scales, ids, n_tile, pair, k_split, sh_red);

  const int tid = threadIdx.x;
  if (tid < 64) {
    const float gscale = __ldg(global_scale + 2 * expert);
    const float rweight = __ldg(weights + pair);
    const float scale = __fmul_rn(gscale, rweight);
    const float s = (sh_red[0][tid] + sh_red[1][tid]) + (sh_red[2][tid] + sh_red[3][tid]);
    const int row = pair >> 4;  // top_k = 16
    atomicAdd(
        out_f32 + static_cast<size_t>(row) * kLatent + n_tile * 64 + tid,
        __fmul_rn(s, scale));
  }
}

// 9. Vectorized FP32 -> BF16 finalize + zero-clear epilogue for hy4_nvfp4_moe_down_ksplit2_fast.
//    Converts in_f32[0..count-1] to BF16 out_bf16[0..count-1] and clears in_f32 back to 0.0f
//    in a single memory pass, eliminating any separate cuMemsetD32Async before the next layer.
//    Grid: (cdiv(count, 512), 1, 1), Block: (128, 1, 1) (4 float4s/warp = 512 elems/CTA).
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_nvfp4_f32_to_bf16_zero_fast(
    float* __restrict__ in_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int32_t count) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t base = tid * 4;
  if (base >= count) return;

  const bool can_vec =
      (base + 4 <= count) &&
      ((reinterpret_cast<uintptr_t>(in_f32) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u);

  if (can_vec) {
    float4* in_vec = reinterpret_cast<float4*>(in_f32 + base);
    const float4 v = *in_vec;
    *in_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<const uint32_t*>(&b01);
    out_u2.y = *reinterpret_cast<const uint32_t*>(&b23);
    *reinterpret_cast<uint2*>(out_bf16 + base) = out_u2;
  } else {
    const int64_t end = (base + 4 < count) ? (base + 4) : static_cast<int64_t>(count);
    for (int64_t i = base; i < end; ++i) {
      const float v = in_f32[i];
      in_f32[i] = 0.0f;
      out_bf16[i] = __float2bfloat16_rn(v);
    }
  }
}

// 10. Deterministic, atomic-free K-split=2 NVFP4 MoE down_proj stage 1 (fixed N=1536, K=1536).
//     Same 2-way K-split and streaming .cs loads as hy4_nvfp4_moe_down_ksplit2_fast, but writes
//     exact FP32 partial dot (s * global_scale[e]) directly to out_partial[k_split, pair, col]
//     with ZERO atomicAdd (192 KiB for m=1 -> 100% L2-resident, zero buffer zeroing needed).
//     Grid: (24, pairs, 2), Block: (128, 1, 1) (4 warps, 2.5 KiB static smem).
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_nvfp4_moe_down_ksplit2_det_fast(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ ids,
    float* __restrict__ out_partial,
    int32_t pairs) {
  const int n_tile = static_cast<int>(blockIdx.x);
  const int pair = static_cast<int>(blockIdx.y);
  const int k_split = static_cast<int>(blockIdx.z);
  if (pair >= pairs || n_tile >= kNTiles || static_cast<uint32_t>(k_split) >= 2u) return;

  __shared__ float sh_red[kWarps][64];  // 1,024 B
  const int expert = run_nvfp4_moe_down_ksplit2_body(a, w, scales, ids, n_tile, pair, k_split, sh_red);

  const int tid = threadIdx.x;
  if (tid < 64) {
    const float gscale = __ldg(global_scale + 2 * expert);
    const float s = (sh_red[0][tid] + sh_red[1][tid]) + (sh_red[2][tid] + sh_red[3][tid]);
    const size_t dst_idx =
        (static_cast<size_t>(k_split) * static_cast<size_t>(pairs) + static_cast<size_t>(pair))
        * kLatent + n_tile * 64 + tid;
    out_partial[dst_idx] = __fmul_rn(s, gscale);
  }
}

// 11. Deterministic fixed-order weighted reduction for hy4_nvfp4_moe_down_ksplit2_det_fast.
//     For each (row, col), sums (out_partial[0, row*16 + k, col] + out_partial[1, row*16 + k, col])
//     * weights[row*16 + k] in exact fixed ascending k = 0..15 order and writes BF16 out[row, col].
//     100% bit-deterministic, zero atomic contention, zero out_f32 zeroing needed.
//     Grid: (cdiv(rows * 1536, 256), 1, 1), Block: (256, 1, 1) (8 warps, 0 static smem).
extern "C" __global__ __launch_bounds__(256, 6) void hy4_nvfp4_down_ksplit2_reduce_fast(
    const float* __restrict__ out_partial,
    const float* __restrict__ weights,
    __nv_bfloat16* __restrict__ out,
    int32_t rows) {
  constexpr int kTopK = 16;
  constexpr int kCtasPerRow = kLatent / 256;  // 1536 / 256 = 6
  const int row = static_cast<int>(blockIdx.x) / kCtasPerRow;
  const int col = (static_cast<int>(blockIdx.x) % kCtasPerRow) * 256 + static_cast<int>(threadIdx.x);
  if (row >= rows || col >= kLatent) return;

  const size_t pair_base = static_cast<size_t>(row) * kTopK;
  const size_t split_stride = static_cast<size_t>(rows) * kTopK * kLatent;
  const float* p0 = out_partial + pair_base * kLatent + col;
  const float* p1 = p0 + split_stride;
  const float* w_row = weights + pair_base;

  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const float v0 = __ldg(p0 + static_cast<size_t>(k) * kLatent);
    const float v1 = __ldg(p1 + static_cast<size_t>(k) * kLatent);
    const float w = __ldg(w_row + k);
    acc = __fmaf_rn(__fadd_rn(v0, v1), w, acc);
  }
  out[static_cast<size_t>(row) * kLatent + col] = __float2bfloat16_rn(acc);
}

// 12. Wave N12-A: SM80 Tensor-Core (HMMA.16816.F32.BF16) expert-deduplicated NVFP4 MoE
//     Gate + Up + capped SwiGLU GEMM/GEMV for M=1..16 (handles up to 8 tokens/group in
//     ONE single fused gate+up pass, 32 acc regs, 12 KiB static smem, 0 bank conflicts,
//     0 spills, REG <= 64). Exact 12-arg ABI match to hy4_nvfp4_moe_grouped_gate_up_swiglu_fast.
//     Grid: (24, max_groups, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(kThreads, 8) void
hy4_nvfp4_moe_grouped_gate_up_swiglu_tc_fast(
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

  __shared__ union {
    uint4 a_u4[kMaxGroupSize][kLatent / 16];        // 12,288 B (one 768-K half, XOR-swizzled)
    float red[kWarps][kMaxGroupSize][68];           //  8,704 B (0-bank-conflict epilogue)
  } smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_col = lane >> 2;
  const int tc_pair = lane & 3;

  const uint4* wg_base = reinterpret_cast<const uint4*>(w_gate);
  const uint16_t* sg_base = reinterpret_cast<const uint16_t*>(s_gate);
  const uint4* wu_base = reinterpret_cast<const uint4*>(w_up);
  const uint16_t* su_base = reinterpret_cast<const uint16_t*>(s_up);
  const uint32_t base_tile_idx =
      static_cast<uint32_t>(expert) * kExpertWeightVecs +
      static_cast<uint32_t>(warp * kKTilesPerWarpSplit2) * kKStepWeightVecs +
      static_cast<uint32_t>(n_tile * kTileWeightVecs + lane);

  for (int chunk_start = start; chunk_start < end; chunk_start += kMaxGroupSize) {
    const int rem = end - chunk_start;
    const int chunk_len = (rem > kMaxGroupSize) ? kMaxGroupSize : rem;
    const bool valid_row = (tc_col < chunk_len);
    const uint32_t* a_row_u32 = reinterpret_cast<const uint32_t*>(smem.a_u4[tc_col]);

    float g_acc[4][4];
    float u_acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        g_acc[j][c] = 0.0f;
        u_acc[j][c] = 0.0f;
      }
    }

#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
#pragma unroll 1
      for (int r = 0; r < chunk_len; ++r) {
        const int pair_r = __ldg(group_pairs + chunk_start + r);
        const int a_row_r = pair_r >> 4;  // top_k = 16
        load_a_half_swizzled(
            a + static_cast<size_t>(a_row_r) * kLatent + static_cast<size_t>(half) * (kLatent / 2),
            smem.a_u4,
            r,
            tid);
      }
      uint32_t idx = base_tile_idx + static_cast<uint32_t>(half * kKTilesSplit2Half) * kKStepWeightVecs;
      uint4 wg_cur = ld_global_cs_u4(wg_base + static_cast<size_t>(idx));
      uint16_t sg_cur = ld_global_cs_u16(sg_base + static_cast<size_t>(idx));
      __syncthreads();

      int local_kt = warp * kKTilesPerWarpSplit2;
#pragma unroll 1
      for (int step = 0; step < kKTilesPerWarpSplit2 - 1; ++step) {
        const uint4 wu_cur = ld_global_cs_u4(wu_base + static_cast<size_t>(idx));
        const uint16_t su_cur = ld_global_cs_u16(su_base + static_cast<size_t>(idx));

        const int v0 = (local_kt * 2) ^ tc_col;
        const int v1 = v0 ^ 1;
        const uint32_t b0 = valid_row ? a_row_u32[v0 * 4 + tc_pair] : 0u;
        const uint32_t b1 = valid_row ? a_row_u32[v1 * 4 + tc_pair] : 0u;
        local_kt += 1;

        accum_ktile_tc(wg_cur, sg_cur, b0, b1, g_acc);

        idx += kKStepWeightVecs;
        wg_cur = ld_global_cs_u4(wg_base + static_cast<size_t>(idx));
        sg_cur = ld_global_cs_u16(sg_base + static_cast<size_t>(idx));

        accum_ktile_tc(wu_cur, su_cur, b0, b1, u_acc);
      }

      // Final K-tile of this half.
      {
        const uint4 wu_cur = ld_global_cs_u4(wu_base + static_cast<size_t>(idx));
        const uint16_t su_cur = ld_global_cs_u16(su_base + static_cast<size_t>(idx));
        const int v0 = (local_kt * 2) ^ tc_col;
        const int v1 = v0 ^ 1;
        const uint32_t b0 = valid_row ? a_row_u32[v0 * 4 + tc_pair] : 0u;
        const uint32_t b1 = valid_row ? a_row_u32[v1 * 4 + tc_pair] : 0u;
        accum_ktile_tc(wg_cur, sg_cur, b0, b1, g_acc);
        accum_ktile_tc(wu_cur, su_cur, b0, b1, u_acc);
      }
      __syncthreads();
    }

    // Reduce gate across the 4 K-warps via smem.red, save BF16x2 gate pairs in 2 regs/thread.
    store_tc_acc_to_smem_grouped(g_acc, smem.red, warp, tc_col, tc_pair, chunk_len);
    __syncthreads();

    const float gg = __fmul_rn(__ldg(g_gate + 2 * expert), 256.0f);
    const int c0 = lane * 2;
    uint32_t g_bf_r0 = 0u;
    uint32_t g_bf_r1 = 0u;
    if (warp < chunk_len) {
      const float2 v0 = *reinterpret_cast<const float2*>(&smem.red[0][warp][c0]);
      const float2 v1 = *reinterpret_cast<const float2*>(&smem.red[1][warp][c0]);
      const float2 v2 = *reinterpret_cast<const float2*>(&smem.red[2][warp][c0]);
      const float2 v3 = *reinterpret_cast<const float2*>(&smem.red[3][warp][c0]);
      const __nv_bfloat162 gb = __floats2bfloat162_rn(
          ((v0.x + v1.x) + (v2.x + v3.x)) * gg,
          ((v0.y + v1.y) + (v2.y + v3.y)) * gg);
      g_bf_r0 = *reinterpret_cast<const uint32_t*>(&gb);
    }
    if (warp + kWarps < chunk_len) {
      const int r = warp + kWarps;
      const float2 v0 = *reinterpret_cast<const float2*>(&smem.red[0][r][c0]);
      const float2 v1 = *reinterpret_cast<const float2*>(&smem.red[1][r][c0]);
      const float2 v2 = *reinterpret_cast<const float2*>(&smem.red[2][r][c0]);
      const float2 v3 = *reinterpret_cast<const float2*>(&smem.red[3][r][c0]);
      const __nv_bfloat162 gb = __floats2bfloat162_rn(
          ((v0.x + v1.x) + (v2.x + v3.x)) * gg,
          ((v0.y + v1.y) + (v2.y + v3.y)) * gg);
      g_bf_r1 = *reinterpret_cast<const uint32_t*>(&gb);
    }
    __syncthreads();

    // Reduce up across the 4 K-warps via smem.red and fuse exact capped SwiGLU -> BF16x2 store.
    store_tc_acc_to_smem_grouped(u_acc, smem.red, warp, tc_col, tc_pair, chunk_len);
    __syncthreads();

    const float gu = __fmul_rn(__ldg(g_up + 2 * expert), 256.0f);
    if (warp < chunk_len) {
      const float2 v0 = *reinterpret_cast<const float2*>(&smem.red[0][warp][c0]);
      const float2 v1 = *reinterpret_cast<const float2*>(&smem.red[1][warp][c0]);
      const float2 v2 = *reinterpret_cast<const float2*>(&smem.red[2][warp][c0]);
      const float2 v3 = *reinterpret_cast<const float2*>(&smem.red[3][warp][c0]);
      const float u0 = __bfloat162float(__float2bfloat16_rn(((v0.x + v1.x) + (v2.x + v3.x)) * gu));
      const float u1 = __bfloat162float(__float2bfloat16_rn(((v0.y + v1.y) + (v2.y + v3.y)) * gu));
      const __nv_bfloat16 r0 = swiglu_capped_bf16(__uint_as_float(g_bf_r0 << 16), u0);
      const __nv_bfloat16 r1 = swiglu_capped_bf16(__uint_as_float(g_bf_r0 & 0xffff0000u), u1);
      const int pair_r = __ldg(group_pairs + chunk_start + warp);
      uint32_t* out_u32 = reinterpret_cast<uint32_t*>(
          out + static_cast<size_t>(pair_r) * kLatent + n_tile * 64);
      out_u32[lane] = static_cast<uint32_t>(__bfloat16_as_ushort(r0)) |
                      (static_cast<uint32_t>(__bfloat16_as_ushort(r1)) << 16);
    }
    if (warp + kWarps < chunk_len) {
      const int r = warp + kWarps;
      const float2 v0 = *reinterpret_cast<const float2*>(&smem.red[0][r][c0]);
      const float2 v1 = *reinterpret_cast<const float2*>(&smem.red[1][r][c0]);
      const float2 v2 = *reinterpret_cast<const float2*>(&smem.red[2][r][c0]);
      const float2 v3 = *reinterpret_cast<const float2*>(&smem.red[3][r][c0]);
      const float u0 = __bfloat162float(__float2bfloat16_rn(((v0.x + v1.x) + (v2.x + v3.x)) * gu));
      const float u1 = __bfloat162float(__float2bfloat16_rn(((v0.y + v1.y) + (v2.y + v3.y)) * gu));
      const __nv_bfloat16 r0 = swiglu_capped_bf16(__uint_as_float(g_bf_r1 << 16), u0);
      const __nv_bfloat16 r1 = swiglu_capped_bf16(__uint_as_float(g_bf_r1 & 0xffff0000u), u1);
      const int pair_r = __ldg(group_pairs + chunk_start + r);
      uint32_t* out_u32 = reinterpret_cast<uint32_t*>(
          out + static_cast<size_t>(pair_r) * kLatent + n_tile * 64);
      out_u32[lane] = static_cast<uint32_t>(__bfloat16_as_ushort(r0)) |
                      (static_cast<uint32_t>(__bfloat16_as_ushort(r1)) << 16);
    }

    if (chunk_start + kMaxGroupSize < end) {
      __syncthreads();
    }
  }
}

// 13. Wave N12-A: SM80 Tensor-Core (HMMA.16816.F32.BF16) expert-deduplicated NVFP4 MoE
//     down_proj GEMM/GEMV for M=1..16 (top_k=1, a_row = pair). Handles up to 8 tokens/group
//     in ONE single pass (16 acc regs, 12 KiB static smem, 0 bank conflicts, 0 spills, REG <= 48).
//     Exact 9-arg ABI match to hy4_nvfp4_moe_grouped_gemv_fast.
//     Grid: (24, max_groups, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(kThreads, 8) void
hy4_nvfp4_moe_grouped_gemv_tc_fast(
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

  __shared__ union {
    uint4 a_u4[kMaxGroupSize][kLatent / 16];        // 12,288 B (one 768-K half, XOR-swizzled)
    float red[kWarps][kMaxGroupSize][68];           //  8,704 B (0-bank-conflict epilogue)
  } smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_col = lane >> 2;
  const int tc_pair = lane & 3;

  const uint4* w_base = reinterpret_cast<const uint4*>(w);
  const uint16_t* s_base = reinterpret_cast<const uint16_t*>(scales);
  const uint32_t base_tile_idx =
      static_cast<uint32_t>(expert) * kExpertWeightVecs +
      static_cast<uint32_t>(warp * kKTilesPerWarpSplit2) * kKStepWeightVecs +
      static_cast<uint32_t>(n_tile * kTileWeightVecs + lane);

  for (int chunk_start = start; chunk_start < end; chunk_start += kMaxGroupSize) {
    const int rem = end - chunk_start;
    const int chunk_len = (rem > kMaxGroupSize) ? kMaxGroupSize : rem;
    const bool valid_row = (tc_col < chunk_len);
    const uint32_t* a_row_u32 = reinterpret_cast<const uint32_t*>(smem.a_u4[tc_col]);

    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        acc[j][c] = 0.0f;
      }
    }

#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
#pragma unroll 1
      for (int r = 0; r < chunk_len; ++r) {
        const int pair_r = __ldg(group_pairs + chunk_start + r);
        load_a_half_swizzled(
            a + static_cast<size_t>(pair_r) * kLatent + static_cast<size_t>(half) * (kLatent / 2),
            smem.a_u4,
            r,
            tid);
      }
      uint32_t idx = base_tile_idx + static_cast<uint32_t>(half * kKTilesSplit2Half) * kKStepWeightVecs;
      uint4 w_cur = ld_global_cs_u4(w_base + static_cast<size_t>(idx));
      uint16_t s_cur = ld_global_cs_u16(s_base + static_cast<size_t>(idx));
      __syncthreads();

      int local_kt = warp * kKTilesPerWarpSplit2;
#pragma unroll 1
      for (int step = 0; step < kKTilesPerWarpSplit2 - 1; ++step) {
        idx += kKStepWeightVecs;
        const uint4 w_next = ld_global_cs_u4(w_base + static_cast<size_t>(idx));
        const uint16_t s_next = ld_global_cs_u16(s_base + static_cast<size_t>(idx));

        const int v0 = (local_kt * 2) ^ tc_col;
        const int v1 = v0 ^ 1;
        const uint32_t b0 = valid_row ? a_row_u32[v0 * 4 + tc_pair] : 0u;
        const uint32_t b1 = valid_row ? a_row_u32[v1 * 4 + tc_pair] : 0u;
        local_kt += 1;

        accum_ktile_tc(w_cur, s_cur, b0, b1, acc);
        w_cur = w_next;
        s_cur = s_next;
      }

      // Final K-tile of this half.
      {
        const int v0 = (local_kt * 2) ^ tc_col;
        const int v1 = v0 ^ 1;
        const uint32_t b0 = valid_row ? a_row_u32[v0 * 4 + tc_pair] : 0u;
        const uint32_t b1 = valid_row ? a_row_u32[v1 * 4 + tc_pair] : 0u;
        accum_ktile_tc(w_cur, s_cur, b0, b1, acc);
      }
      __syncthreads();
    }

    store_tc_acc_to_smem_grouped(acc, smem.red, warp, tc_col, tc_pair, chunk_len);
    __syncthreads();

    const float gscale = __fmul_rn(__ldg(global_scale + 2 * expert), 256.0f);
    const int c0 = lane * 2;
    for (int r = warp; r < chunk_len; r += kWarps) {
      const int pair_r = __ldg(group_pairs + chunk_start + r);
      const float2 v0 = *reinterpret_cast<const float2*>(&smem.red[0][r][c0]);
      const float2 v1 = *reinterpret_cast<const float2*>(&smem.red[1][r][c0]);
      const float2 v2 = *reinterpret_cast<const float2*>(&smem.red[2][r][c0]);
      const float2 v3 = *reinterpret_cast<const float2*>(&smem.red[3][r][c0]);
      const float s0 = (v0.x + v1.x) + (v2.x + v3.x);
      const float s1 = (v0.y + v1.y) + (v2.y + v3.y);
      const __nv_bfloat162 out_bf = __floats2bfloat162_rn(s0 * gscale, s1 * gscale);
      uint32_t* out_u32 = reinterpret_cast<uint32_t*>(
          out + static_cast<size_t>(pair_r) * kLatent + n_tile * 64);
      out_u32[lane] = *reinterpret_cast<const uint32_t*>(&out_bf);
    }

    if (chunk_start + kMaxGroupSize < end) {
      __syncthreads();
    }
  }
}

// 14. Wave N12-A (restored in W15-B): SM80 Tensor-Core (HMMA.16816.F32.BF16) fused NVFP4
//     MoE Gate + Up + capped SwiGLU for M=1 decode (fixed N=1536, K=1536, top_k=16).
//     Single-pass alternating Gate+Up loop with sh_a preload and streaming .cs 2-stage
//     prefetch + fused bit-exact BF16(E2M1 * E4M3FN * 2^-8) HMMA (45.0 us on CMP 170HX).
//     Exact 10-arg ABI match to hy4_nvfp4_moe_gate_up_swiglu_fast.
//     Grid: (24, pairs, 1), Block: (128, 1, 1) (4 warps, 5 KiB static smem).
extern "C" __global__ __launch_bounds__(kThreads, 8) void
hy4_nvfp4_moe_gate_up_swiglu_tc_m1_fast(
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
  const bool is_row0 = (tc_col == 0);

  const int expert = __ldg(ids + pair);
  const int a_row = pair >> 4;  // top_k = 16

  load_a_to_smem(a + static_cast<size_t>(a_row) * kLatent, sh_a, tid);

  const int k_start = warp * kKTilesPerWarp;
  uint32_t idx =
      static_cast<uint32_t>(expert) * kExpertWeightVecs +
      static_cast<uint32_t>(k_start) * kKStepWeightVecs +
      static_cast<uint32_t>(n_tile * kTileWeightVecs + lane);

  const uint4* wg_base = reinterpret_cast<const uint4*>(w_gate);
  const uint16_t* sg_base = reinterpret_cast<const uint16_t*>(s_gate);
  const uint4* wu_base = reinterpret_cast<const uint4*>(w_up);
  const uint16_t* su_base = reinterpret_cast<const uint16_t*>(s_up);
  const uint32_t* a_sh_ptr = sh_a + k_start * 8 + tc_pair;

  uint4 wg_cur = ld_global_cs_u4(wg_base + static_cast<size_t>(idx));
  uint16_t sg_cur = ld_global_cs_u16(sg_base + static_cast<size_t>(idx));
  __syncthreads();

  float g_acc[4][4];
  float u_acc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      g_acc[j][c] = 0.0f;
      u_acc[j][c] = 0.0f;
    }
  }

#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarp - 1; ++step) {
    const uint4 wu_cur = ld_global_cs_u4(wu_base + static_cast<size_t>(idx));
    const uint16_t su_cur = ld_global_cs_u16(su_base + static_cast<size_t>(idx));

    const uint32_t b0 = is_row0 ? a_sh_ptr[0] : 0u;
    const uint32_t b1 = is_row0 ? a_sh_ptr[4] : 0u;
    a_sh_ptr += 8;

    accum_ktile_tc(wg_cur, sg_cur, b0, b1, g_acc);

    idx += kKStepWeightVecs;
    wg_cur = ld_global_cs_u4(wg_base + static_cast<size_t>(idx));
    sg_cur = ld_global_cs_u16(sg_base + static_cast<size_t>(idx));

    accum_ktile_tc(wu_cur, su_cur, b0, b1, u_acc);
  }

  // Final K-tile in this warp's chunk.
  {
    const uint4 wu_cur = ld_global_cs_u4(wu_base + static_cast<size_t>(idx));
    const uint16_t su_cur = ld_global_cs_u16(su_base + static_cast<size_t>(idx));
    const uint32_t b0 = is_row0 ? a_sh_ptr[0] : 0u;
    const uint32_t b1 = is_row0 ? a_sh_ptr[4] : 0u;
    accum_ktile_tc(wg_cur, sg_cur, b0, b1, g_acc);
    accum_ktile_tc(wu_cur, su_cur, b0, b1, u_acc);
  }

  store_tc_acc_to_smem_m1(g_acc, sh_red_g, warp, tc_col, tc_pair);
  store_tc_acc_to_smem_m1(u_acc, sh_red_u, warp, tc_col, tc_pair);
  __syncthreads();

  if (tid < 32) {
    const float gg = __fmul_rn(__ldg(g_gate + 2 * expert), 256.0f);
    const float gu = __fmul_rn(__ldg(g_up + 2 * expert), 256.0f);
    const int c0 = tid * 2;
    const int c1 = c0 + 1;

    const float g0 = (sh_red_g[0][c0] + sh_red_g[1][c0]) + (sh_red_g[2][c0] + sh_red_g[3][c0]);
    const float g1 = (sh_red_g[0][c1] + sh_red_g[1][c1]) + (sh_red_g[2][c1] + sh_red_g[3][c1]);
    const float u0 = (sh_red_u[0][c0] + sh_red_u[1][c0]) + (sh_red_u[2][c0] + sh_red_u[3][c0]);
    const float u1 = (sh_red_u[0][c1] + sh_red_u[1][c1]) + (sh_red_u[2][c1] + sh_red_u[3][c1]);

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

// 15. Wave N12-A (restored in W15-B): SM80 Tensor-Core (HMMA.16816.F32.BF16) deterministic,
//     atomic-free K-split=2 NVFP4 MoE down_proj stage 1 (fixed N=1536, K=1536). Uses sh_a
//     preload + streaming .cs 2-stage prefetch + fused BF16(E2M1 * E4M3FN * 2^-8) HMMA with
//     ZERO warp shuffles and ZERO atomics (27.8 us on CMP 170HX, 2.5 KiB static smem).
//     Exact 7-arg ABI match to hy4_nvfp4_moe_down_ksplit2_det_fast.
//     Grid: (24, pairs, 2), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(kThreads, 10) void
hy4_nvfp4_moe_down_ksplit2_det_tc_fast(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ ids,
    float* __restrict__ out_partial,
    int32_t pairs) {
  const int n_tile = static_cast<int>(blockIdx.x);
  const int pair = static_cast<int>(blockIdx.y);
  const int k_split = static_cast<int>(blockIdx.z);
  if (pair >= pairs || n_tile >= kNTiles || static_cast<uint32_t>(k_split) >= 2u) return;

  __shared__ __align__(16) uint32_t sh_a[kLatent / 4];  // 1,536 B (half of K=1536)
  __shared__ float sh_red[kWarps][64];                  // 1,024 B

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_col = lane >> 2;
  const int tc_pair = lane & 3;
  const bool is_row0 = (tc_col == 0);

  const int expert = __ldg(ids + pair);

  load_a_half_to_smem(
      a + static_cast<size_t>(pair) * kLatent + static_cast<size_t>(k_split) * (kLatent / 2),
      sh_a,
      tid);

  const int k_start = k_split * kKTilesSplit2Half + warp * kKTilesPerWarpSplit2;
  uint32_t idx =
      static_cast<uint32_t>(expert) * kExpertWeightVecs +
      static_cast<uint32_t>(k_start) * kKStepWeightVecs +
      static_cast<uint32_t>(n_tile * kTileWeightVecs + lane);

  const uint4* w_base = reinterpret_cast<const uint4*>(w);
  const uint16_t* s_base = reinterpret_cast<const uint16_t*>(scales);
  const uint32_t* a_sh_ptr = sh_a + (warp * kKTilesPerWarpSplit2) * 8 + tc_pair;

  uint4 w_cur = ld_global_cs_u4(w_base + static_cast<size_t>(idx));
  uint16_t s_cur = ld_global_cs_u16(s_base + static_cast<size_t>(idx));
  __syncthreads();

  float acc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      acc[j][c] = 0.0f;
    }
  }

#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarpSplit2 - 1; ++step) {
    idx += kKStepWeightVecs;
    const uint4 w_next = ld_global_cs_u4(w_base + static_cast<size_t>(idx));
    const uint16_t s_next = ld_global_cs_u16(s_base + static_cast<size_t>(idx));

    const uint32_t b0 = is_row0 ? a_sh_ptr[0] : 0u;
    const uint32_t b1 = is_row0 ? a_sh_ptr[4] : 0u;
    a_sh_ptr += 8;

    accum_ktile_tc(w_cur, s_cur, b0, b1, acc);
    w_cur = w_next;
    s_cur = s_next;
  }

  // Final K-tile in this warp's half-K chunk.
  {
    const uint32_t b0 = is_row0 ? a_sh_ptr[0] : 0u;
    const uint32_t b1 = is_row0 ? a_sh_ptr[4] : 0u;
    accum_ktile_tc(w_cur, s_cur, b0, b1, acc);
  }

  store_tc_acc_to_smem_m1(acc, sh_red, warp, tc_col, tc_pair);
  __syncthreads();

  if (tid < 64) {
    const float gscale = __fmul_rn(__ldg(global_scale + 2 * expert), 256.0f);
    const float s = (sh_red[0][tid] + sh_red[1][tid]) + (sh_red[2][tid] + sh_red[3][tid]);
    const size_t dst_idx =
        (static_cast<size_t>(k_split) * static_cast<size_t>(pairs) + static_cast<size_t>(pair)) *
            kLatent +
        n_tile * 64 + tid;
    out_partial[dst_idx] = __fmul_rn(s, gscale);
  }
}

// 16. Wave N13-C: Zero-smem-A, zero-K-barrier fused NVFP4 MoE Gate + Up + capped SwiGLU
//     for M=1 decode (fixed N=1536, K=1536, top_k=16). Eliminates HMMA's 7/8 wasted lanes,
//     3 KiB sh_a staging, and pre-loop barrier by reading L1-cached activations directly via
//     __ldg, fusing bit-exact BF16x2(E2M1 * E4M3FN * 2^-8) HMUL2 with exact FP32 FMA
//     accumulation (16 acc regs vs 32 in TC -> higher occupancy, 0 spills), and alternating
//     gate/up 2-stage .cs LDG.E.EF.128 weight prefetch.
//     Exact 10-arg ABI match to hy4_nvfp4_moe_gate_up_swiglu_fast.
//     Grid: (24, pairs, 1), Block: (128, 1, 1) (4 warps, 2 KiB epilogue smem, 1 barrier total).
extern "C" __global__ __launch_bounds__(kThreads, 10) void
hy4_nvfp4_moe_gate_up_swiglu_hfma2_m1_fast(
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

  __shared__ float sh_red_g[kWarps][64];  // 1,024 B (epilogue only)
  __shared__ float sh_red_u[kWarps][64];  // 1,024 B (epilogue only)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_col = lane >> 2;
  const int tc_pair = lane & 3;

  const int expert = __ldg(ids + pair);
  const int a_row = pair >> 4;  // top_k = 16
  const int k_start = warp * kKTilesPerWarp;

  uint32_t idx =
      static_cast<uint32_t>(expert) * kExpertWeightVecs +
      static_cast<uint32_t>(k_start) * kKStepWeightVecs +
      static_cast<uint32_t>(n_tile * kTileWeightVecs + lane);

  const uint4* wg_base = reinterpret_cast<const uint4*>(w_gate);
  const uint16_t* sg_base = reinterpret_cast<const uint16_t*>(s_gate);
  const uint4* wu_base = reinterpret_cast<const uint4*>(w_up);
  const uint16_t* su_base = reinterpret_cast<const uint16_t*>(s_up);
  const uint32_t* a_ptr =
      reinterpret_cast<const uint32_t*>(a + static_cast<size_t>(a_row) * kLatent)
      + k_start * 8 + tc_pair;

  float g_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float u_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  uint4 wg_cur = ld_global_cs_u4(wg_base + static_cast<size_t>(idx));
  uint16_t sg_cur = ld_global_cs_u16(sg_base + static_cast<size_t>(idx));

#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarp - 1; ++step) {
    const uint4 wu_cur = ld_global_cs_u4(wu_base + static_cast<size_t>(idx));
    const uint16_t su_cur = ld_global_cs_u16(su_base + static_cast<size_t>(idx));

    const uint32_t a01 = __ldg(a_ptr);
    const uint32_t a89 = __ldg(a_ptr + 4);
    a_ptr += 8;

    const float a0 = __uint_as_float(a01 << 16);
    const float a1 = __uint_as_float(a01 & 0xffff0000u);
    const float a8 = __uint_as_float(a89 << 16);
    const float a9 = __uint_as_float(a89 & 0xffff0000u);

    accum_ktile_fused_m1(wg_cur, sg_cur, a0, a1, a8, a9, g_acc);

    idx += kKStepWeightVecs;
    wg_cur = ld_global_cs_u4(wg_base + static_cast<size_t>(idx));
    sg_cur = ld_global_cs_u16(sg_base + static_cast<size_t>(idx));

    accum_ktile_fused_m1(wu_cur, su_cur, a0, a1, a8, a9, u_acc);
  }

  // Final K-tile in this warp's chunk.
  {
    const uint4 wu_cur = ld_global_cs_u4(wu_base + static_cast<size_t>(idx));
    const uint16_t su_cur = ld_global_cs_u16(su_base + static_cast<size_t>(idx));

    const uint32_t a01 = __ldg(a_ptr);
    const uint32_t a89 = __ldg(a_ptr + 4);

    const float a0 = __uint_as_float(a01 << 16);
    const float a1 = __uint_as_float(a01 & 0xffff0000u);
    const float a8 = __uint_as_float(a89 << 16);
    const float a9 = __uint_as_float(a89 & 0xffff0000u);

    accum_ktile_fused_m1(wg_cur, sg_cur, a0, a1, a8, a9, g_acc);
    accum_ktile_fused_m1(wu_cur, su_cur, a0, a1, a8, a9, u_acc);
  }

  reduce_warp_to_smem(g_acc, sh_red_g, warp, tc_col, tc_pair);
  reduce_warp_to_smem(u_acc, sh_red_u, warp, tc_col, tc_pair);
  __syncthreads();

  if (tid < 32) {
    const float gg = __fmul_rn(__ldg(g_gate + 2 * expert), 256.0f);
    const float gu = __fmul_rn(__ldg(g_up + 2 * expert), 256.0f);
    const int c0 = tid * 2;

    const float2 gv0 = *reinterpret_cast<const float2*>(&sh_red_g[0][c0]);
    const float2 gv1 = *reinterpret_cast<const float2*>(&sh_red_g[1][c0]);
    const float2 gv2 = *reinterpret_cast<const float2*>(&sh_red_g[2][c0]);
    const float2 gv3 = *reinterpret_cast<const float2*>(&sh_red_g[3][c0]);
    const float2 uv0 = *reinterpret_cast<const float2*>(&sh_red_u[0][c0]);
    const float2 uv1 = *reinterpret_cast<const float2*>(&sh_red_u[1][c0]);
    const float2 uv2 = *reinterpret_cast<const float2*>(&sh_red_u[2][c0]);
    const float2 uv3 = *reinterpret_cast<const float2*>(&sh_red_u[3][c0]);

    const float g0 = (gv0.x + gv1.x) + (gv2.x + gv3.x);
    const float g1 = (gv0.y + gv1.y) + (gv2.y + gv3.y);
    const float u0 = (uv0.x + uv1.x) + (uv2.x + uv3.x);
    const float u1 = (uv0.y + uv1.y) + (uv2.y + uv3.y);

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

// 17. Wave N13-C: Single-wave, zero-smem-A, zero-K-barrier deterministic K-split=2 NVFP4
//     MoE down_proj stage 1 for M=1 decode (fixed N=1536, K=1536). Eliminates HMMA's 7/8
//     wasted lanes, 1.5 KiB sh_a staging, pre-loop barrier, AND wave-2 tail cliff by fitting
//     in <= 40 regs (12 CTAs/SM -> 888 CTAs/wave >= 768 CTAs on 74 SMs -> single wave!).
//     Exact 7-arg ABI & out_partial[k_split, pair, col] layout match to
//     hy4_nvfp4_moe_down_ksplit2_det_fast.
//     Grid: (24, pairs, 2), Block: (128, 1, 1) (4 warps, 1 KiB epilogue smem, 1 barrier total).
extern "C" __global__ __launch_bounds__(kThreads, 12) void
hy4_nvfp4_moe_down_ksplit2_det_v2_m1_fast(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ ids,
    float* __restrict__ out_partial,
    int32_t pairs) {
  const int n_tile = static_cast<int>(blockIdx.x);
  const int pair = static_cast<int>(blockIdx.y);
  const int k_split = static_cast<int>(blockIdx.z);
  if (pair >= pairs || n_tile >= kNTiles || static_cast<uint32_t>(k_split) >= 2u) return;

  __shared__ float sh_red[kWarps][64];  // 1,024 B (epilogue only)

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_col = lane >> 2;
  const int tc_pair = lane & 3;

  const int expert = __ldg(ids + pair);
  const int k_start = k_split * kKTilesSplit2Half + warp * kKTilesPerWarpSplit2;

  const uint4* w_ptr = reinterpret_cast<const uint4*>(w)
      + static_cast<size_t>(expert) * kExpertWeightVecs
      + static_cast<size_t>(k_start) * kKStepWeightVecs
      + n_tile * kTileWeightVecs + lane;
  const uint16_t* s_ptr = reinterpret_cast<const uint16_t*>(scales)
      + static_cast<size_t>(expert) * kExpertScaleU16
      + static_cast<size_t>(k_start) * kKStepScaleU16
      + n_tile * kTileScaleU16 + lane;
  const uint32_t* a_ptr =
      reinterpret_cast<const uint32_t*>(a + static_cast<size_t>(pair) * kLatent)
      + k_start * 8 + tc_pair;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  uint4 w_cur = ld_global_cs_u4(w_ptr);
  uint16_t s_cur = ld_global_cs_u16(s_ptr);

#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarpSplit2 - 1; ++step) {
    w_ptr += kKStepWeightVecs;
    s_ptr += kKStepScaleU16;
    const uint4 w_next = ld_global_cs_u4(w_ptr);
    const uint16_t s_next = ld_global_cs_u16(s_ptr);

    const uint32_t a01 = __ldg(a_ptr);
    const uint32_t a89 = __ldg(a_ptr + 4);
    a_ptr += 8;

    accum_ktile_fused_m1(
        w_cur, s_cur,
        __uint_as_float(a01 << 16), __uint_as_float(a01 & 0xffff0000u),
        __uint_as_float(a89 << 16), __uint_as_float(a89 & 0xffff0000u),
        acc);
    w_cur = w_next;
    s_cur = s_next;
  }

  // Final K-tile in this warp's half-K chunk.
  {
    const uint32_t a01 = __ldg(a_ptr);
    const uint32_t a89 = __ldg(a_ptr + 4);
    accum_ktile_fused_m1(
        w_cur, s_cur,
        __uint_as_float(a01 << 16), __uint_as_float(a01 & 0xffff0000u),
        __uint_as_float(a89 << 16), __uint_as_float(a89 & 0xffff0000u),
        acc);
  }

  reduce_warp_to_smem(acc, sh_red, warp, tc_col, tc_pair);
  __syncthreads();

  if (tid < 32) {
    const float gscale = __fmul_rn(__ldg(global_scale + 2 * expert), 256.0f);
    const int c0 = tid * 2;
    const float2 v0 = *reinterpret_cast<const float2*>(&sh_red[0][c0]);
    const float2 v1 = *reinterpret_cast<const float2*>(&sh_red[1][c0]);
    const float2 v2 = *reinterpret_cast<const float2*>(&sh_red[2][c0]);
    const float2 v3 = *reinterpret_cast<const float2*>(&sh_red[3][c0]);
    const float s0 = (v0.x + v1.x) + (v2.x + v3.x);
    const float s1 = (v0.y + v1.y) + (v2.y + v3.y);
    const size_t dst_idx =
        (static_cast<size_t>(k_split) * static_cast<size_t>(pairs) + static_cast<size_t>(pair)) *
            kLatent +
        n_tile * 64 + c0;
    *reinterpret_cast<float2*>(out_partial + dst_idx) =
        make_float2(__fmul_rn(s0, gscale), __fmul_rn(s1, gscale));
  }
}

// 18. Wave N15-B: 3-stage cp.async.cg.16B single-pass SM80 Tensor-Core (HMMA.16816.F32.BF16)
//     fused NVFP4 MoE Gate + Up + capped SwiGLU for M=1 decode (fixed N=1536, K=1536, top_k=16).
//     Preserves W12's single-pass Gate+Up structure + sh_a preload while upgrading weight &
//     scale fetching to 3-stage hardware cp.async.cg.16B (2 full Gate+Up K-tiles continuously
//     in flight in HBM, 4x fewer scale load instructions via 4-lane uint4 async copies, ZERO
//     K-loop CTA barriers, aliased epilogue reduction, <= 64 regs, 0 spills).
//     Exact 10-arg ABI match to hy4_nvfp4_moe_gate_up_swiglu_tc_m1_fast.
//     Grid: (24, pairs, 1), Block: (128, 1, 1) (4 warps, 16.5 KiB static smem).
extern "C" __global__ __launch_bounds__(kThreads, 8) void
hy4_nvfp4_moe_gate_up_swiglu_tc_m1_v2_fast(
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

  constexpr int kStages = 3;
  constexpr int kTileScaleU4 = kTileScaleU16 / 8;        // 4 uint4s = 64 B
  constexpr int kKStepScaleU4 = kKStepScaleU16 / 8;      // 96 uint4s = 1536 B
  constexpr int kExpertScaleU4 = kKTiles * kKStepScaleU4;  // 9,216 uint4s

  struct PipeSmem {
    uint4 wg[kStages][kWarps][32];  // 3 * 4 * 32 * 16 = 6,144 B
    uint4 wu[kStages][kWarps][32];  // 3 * 4 * 32 * 16 = 6,144 B
    uint4 sg[kStages][kWarps][4];   // 3 * 4 * 4  * 16 =   768 B
    uint4 su[kStages][kWarps][4];   // 3 * 4 * 4  * 16 =   768 B
  };
  union M1V2Smem {
    PipeSmem pipe;                  // 13,824 B
    struct {
      float g[kWarps][64];          //  1,024 B
      float u[kWarps][64];          //  1,024 B
    } red;
  };
  __shared__ __align__(16) uint32_t sh_a[kLatent / 2];  //  3,072 B
  __shared__ __align__(16) M1V2Smem smem;               // 13,824 B -> 16,896 B total

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_col = lane >> 2;
  const int tc_pair = lane & 3;
  const bool is_row0 = (tc_col == 0);
  const bool is_scale_lane = (lane < kTileScaleU4);

  const int expert = __ldg(ids + pair);
  const int a_row = pair >> 4;  // top_k = 16

  load_a_to_smem(a + static_cast<size_t>(a_row) * kLatent, sh_a, tid);

  const int k_start = warp * kKTilesPerWarp;
  const size_t w_off =
      static_cast<size_t>(expert) * kExpertWeightVecs +
      static_cast<size_t>(k_start) * kKStepWeightVecs +
      static_cast<size_t>(n_tile * kTileWeightVecs + lane);
  const size_t s_off =
      static_cast<size_t>(expert) * kExpertScaleU4 +
      static_cast<size_t>(k_start) * kKStepScaleU4 +
      static_cast<size_t>(n_tile * kTileScaleU4 + lane);

  const uint4* wg_p = reinterpret_cast<const uint4*>(w_gate) + w_off;
  const uint4* wu_p = reinterpret_cast<const uint4*>(w_up) + w_off;
  const uint4* sg_p = reinterpret_cast<const uint4*>(s_gate) + s_off;
  const uint4* su_p = reinterpret_cast<const uint4*>(s_up) + s_off;

  auto issue_stage = [&](int st) __attribute__((always_inline)) {
    cp_async_cg_16(&smem.pipe.wg[st][warp][lane], wg_p);
    cp_async_cg_16(&smem.pipe.wu[st][warp][lane], wu_p);
    if (is_scale_lane) {
      cp_async_cg_16(&smem.pipe.sg[st][warp][lane], sg_p);
      cp_async_cg_16(&smem.pipe.su[st][warp][lane], su_p);
    }
    cp_async_commit();
    wg_p += kKStepWeightVecs;
    wu_p += kKStepWeightVecs;
    sg_p += kKStepScaleU4;
    su_p += kKStepScaleU4;
  };

  // Prologue: kick off 2 full Gate+Up K-tiles via cp.async while sh_a finishes syncing.
  issue_stage(0);
  issue_stage(1);
  __syncthreads();

  float g_acc[4][4];
  float u_acc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      g_acc[j][c] = 0.0f;
      u_acc[j][c] = 0.0f;
    }
  }

  const uint32_t* a_sh_ptr = sh_a + k_start * 8 + tc_pair;
  int cur = 0;
  int nxt = 2;

#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarp; ++step) {
    if (step < kKTilesPerWarp - 2) {
      issue_stage(nxt);
      cp_async_wait<2>();
    } else if (step == kKTilesPerWarp - 2) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncwarp();

    const uint32_t b0 = is_row0 ? a_sh_ptr[0] : 0u;
    const uint32_t b1 = is_row0 ? a_sh_ptr[4] : 0u;
    a_sh_ptr += 8;

    const uint4 wg_vec = smem.pipe.wg[cur][warp][lane];
    const uint16_t sg_pair =
        reinterpret_cast<const uint16_t*>(smem.pipe.sg[cur][warp])[lane];
    accum_ktile_tc(wg_vec, sg_pair, b0, b1, g_acc);

    const uint4 wu_vec = smem.pipe.wu[cur][warp][lane];
    const uint16_t su_pair =
        reinterpret_cast<const uint16_t*>(smem.pipe.su[cur][warp])[lane];
    accum_ktile_tc(wu_vec, su_pair, b0, b1, u_acc);

    if (step < kKTilesPerWarp - 3) {
      __syncwarp();
    }
    cur = (cur == 2) ? 0 : (cur + 1);
    nxt = (nxt == 2) ? 0 : (nxt + 1);
  }

  // Sync CTA before aliasing smem.pipe -> smem.red.
  __syncthreads();
  store_tc_acc_to_smem_m1(g_acc, smem.red.g, warp, tc_col, tc_pair);
  store_tc_acc_to_smem_m1(u_acc, smem.red.u, warp, tc_col, tc_pair);
  __syncthreads();

  if (tid < 32) {
    const float gg = __fmul_rn(__ldg(g_gate + 2 * expert), 256.0f);
    const float gu = __fmul_rn(__ldg(g_up + 2 * expert), 256.0f);
    const int c0 = tid * 2;

    const float2 gv0 = *reinterpret_cast<const float2*>(&smem.red.g[0][c0]);
    const float2 gv1 = *reinterpret_cast<const float2*>(&smem.red.g[1][c0]);
    const float2 gv2 = *reinterpret_cast<const float2*>(&smem.red.g[2][c0]);
    const float2 gv3 = *reinterpret_cast<const float2*>(&smem.red.g[3][c0]);
    const float2 uv0 = *reinterpret_cast<const float2*>(&smem.red.u[0][c0]);
    const float2 uv1 = *reinterpret_cast<const float2*>(&smem.red.u[1][c0]);
    const float2 uv2 = *reinterpret_cast<const float2*>(&smem.red.u[2][c0]);
    const float2 uv3 = *reinterpret_cast<const float2*>(&smem.red.u[3][c0]);

    const float g0 = (gv0.x + gv1.x) + (gv2.x + gv3.x);
    const float g1 = (gv0.y + gv1.y) + (gv2.y + gv3.y);
    const float u0 = (uv0.x + uv1.x) + (uv2.x + uv3.x);
    const float u1 = (uv0.y + uv1.y) + (uv2.y + uv3.y);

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

// 19. Wave N15-B: Single-wave (<= 40 regs -> 12 CTAs/SM -> 888 CTAs/wave >= 768 CTAs!),
//     3-stage cp.async.cg.16B + sh_a preload SM80 Tensor-Core (HMMA.16816.F32.BF16)
//     deterministic K-split=2 NVFP4 MoE down_proj stage 1 (fixed N=1536, K=1536).
//     Combines W12's sh_a preload (no L1 thrashing) with 3-stage hardware cp.async.cg.16B
//     (2 full K-tiles continuously in flight in HBM, 4x fewer scale loads, freeing w_next/s_next
//     registers so REG <= 40 -> 12 CTAs/SM -> ZERO wave-2 tail cliff on 74 SMs, 0 spills).
//     Exact 7-arg ABI match to hy4_nvfp4_moe_down_ksplit2_det_tc_fast.
//     Grid: (24, pairs, 2), Block: (128, 1, 1) (4 warps, 8.25 KiB static smem).
extern "C" __global__ __launch_bounds__(kThreads, 12) void
hy4_nvfp4_moe_down_ksplit2_det_tc_v2_fast(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ ids,
    float* __restrict__ out_partial,
    int32_t pairs) {
  const int n_tile = static_cast<int>(blockIdx.x);
  const int pair = static_cast<int>(blockIdx.y);
  const int k_split = static_cast<int>(blockIdx.z);
  if (pair >= pairs || n_tile >= kNTiles || static_cast<uint32_t>(k_split) >= 2u) return;

  constexpr int kStages = 3;
  constexpr int kTileScaleU4 = kTileScaleU16 / 8;        // 4 uint4s = 64 B
  constexpr int kKStepScaleU4 = kKStepScaleU16 / 8;      // 96 uint4s = 1536 B
  constexpr int kExpertScaleU4 = kKTiles * kKStepScaleU4;  // 9,216 uint4s

  struct PipeSmem {
    uint4 w[kStages][kWarps][32];   // 3 * 4 * 32 * 16 = 6,144 B
    uint4 s[kStages][kWarps][4];    // 3 * 4 * 4  * 16 =   768 B
  };
  union DownV2Smem {
    PipeSmem pipe;                  // 6,912 B
    float red[kWarps][64];          // 1,024 B (epilogue)
  };
  __shared__ __align__(16) uint32_t sh_a[kLatent / 4];  // 1,536 B (half of K=1536)
  __shared__ __align__(16) DownV2Smem smem;             // 6,912 B -> 8,448 B total

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_col = lane >> 2;
  const int tc_pair = lane & 3;
  const bool is_row0 = (tc_col == 0);
  const bool is_scale_lane = (lane < kTileScaleU4);

  const int expert = __ldg(ids + pair);

  load_a_half_to_smem(
      a + static_cast<size_t>(pair) * kLatent + static_cast<size_t>(k_split) * (kLatent / 2),
      sh_a,
      tid);

  const int k_start = k_split * kKTilesSplit2Half + warp * kKTilesPerWarpSplit2;
  const uint4* w_p = reinterpret_cast<const uint4*>(w) +
      static_cast<size_t>(expert) * kExpertWeightVecs +
      static_cast<size_t>(k_start) * kKStepWeightVecs +
      static_cast<size_t>(n_tile * kTileWeightVecs + lane);
  const uint4* s_p = reinterpret_cast<const uint4*>(scales) +
      static_cast<size_t>(expert) * kExpertScaleU4 +
      static_cast<size_t>(k_start) * kKStepScaleU4 +
      static_cast<size_t>(n_tile * kTileScaleU4 + lane);

  auto issue_stage = [&](int st) __attribute__((always_inline)) {
    cp_async_cg_16(&smem.pipe.w[st][warp][lane], w_p);
    if (is_scale_lane) {
      cp_async_cg_16(&smem.pipe.s[st][warp][lane], s_p);
    }
    cp_async_commit();
    w_p += kKStepWeightVecs;
    s_p += kKStepScaleU4;
  };

  issue_stage(0);
  issue_stage(1);
  __syncthreads();

  float acc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      acc[j][c] = 0.0f;
    }
  }

  const uint32_t* a_sh_ptr = sh_a + (warp * kKTilesPerWarpSplit2) * 8 + tc_pair;
  int cur = 0;
  int nxt = 2;

#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarpSplit2; ++step) {
    if (step < kKTilesPerWarpSplit2 - 2) {
      issue_stage(nxt);
      cp_async_wait<2>();
    } else if (step == kKTilesPerWarpSplit2 - 2) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncwarp();

    const uint32_t b0 = is_row0 ? a_sh_ptr[0] : 0u;
    const uint32_t b1 = is_row0 ? a_sh_ptr[4] : 0u;
    a_sh_ptr += 8;

    const uint4 w_vec = smem.pipe.w[cur][warp][lane];
    const uint16_t s_pair =
        reinterpret_cast<const uint16_t*>(smem.pipe.s[cur][warp])[lane];
    accum_ktile_tc(w_vec, s_pair, b0, b1, acc);

    if (step < kKTilesPerWarpSplit2 - 3) {
      __syncwarp();
    }
    cur = (cur == 2) ? 0 : (cur + 1);
    nxt = (nxt == 2) ? 0 : (nxt + 1);
  }

  // Sync CTA before aliasing smem.pipe -> smem.red.
  __syncthreads();
  store_tc_acc_to_smem_m1(acc, smem.red, warp, tc_col, tc_pair);
  __syncthreads();

  if (tid < 32) {
    const float gscale = __fmul_rn(__ldg(global_scale + 2 * expert), 256.0f);
    const int c0 = tid * 2;
    const float2 v0 = *reinterpret_cast<const float2*>(&smem.red[0][c0]);
    const float2 v1 = *reinterpret_cast<const float2*>(&smem.red[1][c0]);
    const float2 v2 = *reinterpret_cast<const float2*>(&smem.red[2][c0]);
    const float2 v3 = *reinterpret_cast<const float2*>(&smem.red[3][c0]);
    const float s0 = (v0.x + v1.x) + (v2.x + v3.x);
    const float s1 = (v0.y + v1.y) + (v2.y + v3.y);
    const size_t dst_idx =
        (static_cast<size_t>(k_split) * static_cast<size_t>(pairs) + static_cast<size_t>(pair)) *
            kLatent +
        n_tile * 64 + c0;
    *reinterpret_cast<float2*>(out_partial + dst_idx) =
        make_float2(__fmul_rn(s0, gscale), __fmul_rn(s1, gscale));
  }
}

// 20. Wave N16-B: Single-wave (<= 40 regs -> 12 CTAs/SM -> 888 CTAs/wave >= 768 CTAs!),
//     48-N-block (32 rows/CTA) pure-register LDG.E.EF.128 + sh_a preload SM80 Tensor-Core
//     (HMMA.16816.F32.BF16) fused NVFP4 MoE Gate + Up + capped SwiGLU for M=1 decode
//     (fixed N=1536, K=1536, top_k=16). Eliminates W12's 384-CTA wave imbalance on 74 SMs
//     (5.19 CTAs/SM -> 10.38 CTAs/SM in 1 wave) and cuts accumulator regs in half (16 vs 32)
//     while keeping 2 full Gate+Up K-tiles in flight via pure-register LDG.E.EF.128 (0 spills,
//     4 KiB static smem, 2 BAR.SYNC). Bit-exact with hy4_nvfp4_moe_gate_up_swiglu_tc_m1_fast.
//     Exact 10-arg ABI match to hy4_nvfp4_moe_gate_up_swiglu_tc_m1_fast.
//     Grid: (48, pairs, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(kThreads, 12) void
hy4_nvfp4_moe_gate_up_swiglu_tc_m1_w48_fast(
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
  const int bx = static_cast<int>(blockIdx.x);
  const int pair = static_cast<int>(blockIdx.y);
  if (pair >= pairs || bx >= 2 * kNTiles) return;

  const int n_tile = bx >> 1;
  const int half_n = bx & 1;

  __shared__ __align__(16) uint32_t sh_a[kLatent / 2];  // 3,072 B
  __shared__ float sh_red_g[kWarps][32];                //   512 B
  __shared__ float sh_red_u[kWarps][32];                //   512 B -> 4,096 B total

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_pair = lane & 3;

  const int expert = __ldg(ids + pair);
  const int a_row = pair >> 4;  // top_k = 16

  load_a_to_smem(a + static_cast<size_t>(a_row) * kLatent, sh_a, tid);

  const int k_start = warp * kKTilesPerWarp;
  uint32_t idx =
      static_cast<uint32_t>(expert) * kExpertWeightVecs +
      static_cast<uint32_t>(k_start) * kKStepWeightVecs +
      static_cast<uint32_t>(n_tile * kTileWeightVecs + lane);

  const uint4* wg_base = reinterpret_cast<const uint4*>(w_gate);
  const uint16_t* sg_base = reinterpret_cast<const uint16_t*>(s_gate);
  const uint4* wu_base = reinterpret_cast<const uint4*>(w_up);
  const uint16_t* su_base = reinterpret_cast<const uint16_t*>(s_up);
  const uint32_t* a_sh_ptr = sh_a + k_start * 8 + tc_pair;

  uint4 wg_cur_raw = ld_global_cs_u4(wg_base + static_cast<size_t>(idx));
  uint16_t sg_cur = ld_global_cs_u16(sg_base + static_cast<size_t>(idx));
  __syncthreads();

  float g_acc[2][4];
  float u_acc[2][4];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      g_acc[j][c] = 0.0f;
      u_acc[j][c] = 0.0f;
    }
  }

  // For M=1, HMMA D[:, 0] (tc_pair==0) depends exclusively on B[:, 0] (lanes 0..3);
  // broadcasting sh_a across all 8 tc_col groups is 0-bank-conflict and frees the lane reg.
#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarp - 1; ++step) {
    const uint32_t b0 = a_sh_ptr[0];
    const uint32_t b1 = a_sh_ptr[4];
    a_sh_ptr += 8;

    const uint2 wg_cur = select_half_u4(wg_cur_raw, half_n);
    uint4 wu_raw;
    uint16_t su_cur;
    accum_ktile_tc_half_prefetched<true>(
        wg_cur, sg_cur, half_n,
        wu_base + static_cast<size_t>(idx),
        su_base + static_cast<size_t>(idx),
        wu_raw, su_cur,
        b0, b1, g_acc);

    idx += kKStepWeightVecs;
    const uint2 wu_cur = select_half_u4(wu_raw, half_n);
    accum_ktile_tc_half_prefetched<true>(
        wu_cur, su_cur, half_n,
        wg_base + static_cast<size_t>(idx),
        sg_base + static_cast<size_t>(idx),
        wg_cur_raw, sg_cur,
        b0, b1, u_acc);
  }

  // Final K-tile in this warp's chunk.
  {
    const uint32_t b0 = a_sh_ptr[0];
    const uint32_t b1 = a_sh_ptr[4];
    const uint2 wg_cur = select_half_u4(wg_cur_raw, half_n);
    uint4 wu_raw;
    uint16_t su_cur;
    accum_ktile_tc_half_prefetched<true>(
        wg_cur, sg_cur, half_n,
        wu_base + static_cast<size_t>(idx),
        su_base + static_cast<size_t>(idx),
        wu_raw, su_cur,
        b0, b1, g_acc);
    const uint2 wu_cur = select_half_u4(wu_raw, half_n);
    uint4 w_dummy;
    uint16_t s_dummy;
    accum_ktile_tc_half_prefetched<false>(
        wu_cur, su_cur, half_n,
        wg_base, sg_base,
        w_dummy, s_dummy,
        b0, b1, u_acc);
  }

  const int epi_tid = threadIdx.x;
  const int epi_warp = epi_tid >> 5;
  const int epi_lane = epi_tid & 31;
  store_tc_acc_half_to_smem_m1(g_acc, sh_red_g, epi_warp, epi_lane >> 2, epi_lane & 3);
  store_tc_acc_half_to_smem_m1(u_acc, sh_red_u, epi_warp, epi_lane >> 2, epi_lane & 3);
  __syncthreads();

  if (epi_tid < 16) {
    const int epi_expert = __ldg(ids + pair);
    const float gg = __fmul_rn(__ldg(g_gate + 2 * epi_expert), 256.0f);
    const float gu = __fmul_rn(__ldg(g_up + 2 * epi_expert), 256.0f);
    const int c0 = epi_tid * 2;

    const float2 gv0 = *reinterpret_cast<const float2*>(&sh_red_g[0][c0]);
    const float2 gv1 = *reinterpret_cast<const float2*>(&sh_red_g[1][c0]);
    const float2 gv2 = *reinterpret_cast<const float2*>(&sh_red_g[2][c0]);
    const float2 gv3 = *reinterpret_cast<const float2*>(&sh_red_g[3][c0]);
    const float2 uv0 = *reinterpret_cast<const float2*>(&sh_red_u[0][c0]);
    const float2 uv1 = *reinterpret_cast<const float2*>(&sh_red_u[1][c0]);
    const float2 uv2 = *reinterpret_cast<const float2*>(&sh_red_u[2][c0]);
    const float2 uv3 = *reinterpret_cast<const float2*>(&sh_red_u[3][c0]);

    const float g0 = (gv0.x + gv1.x) + (gv2.x + gv3.x);
    const float g1 = (gv0.y + gv1.y) + (gv2.y + gv3.y);
    const float u0 = (uv0.x + uv1.x) + (uv2.x + uv3.x);
    const float u1 = (uv0.y + uv1.y) + (uv2.y + uv3.y);

    const __nv_bfloat16 r0 = swiglu_capped_bf16(
        __bfloat162float(__float2bfloat16_rn(g0 * gg)),
        __bfloat162float(__float2bfloat16_rn(u0 * gu)));
    const __nv_bfloat16 r1 = swiglu_capped_bf16(
        __bfloat162float(__float2bfloat16_rn(g1 * gg)),
        __bfloat162float(__float2bfloat16_rn(u1 * gu)));
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(
        out + static_cast<size_t>(pair) * kLatent + bx * 32);
    out_u32[epi_tid] = static_cast<uint32_t>(__bfloat16_as_ushort(r0)) |
                       (static_cast<uint32_t>(__bfloat16_as_ushort(r1)) << 16);
  }
}

// 21. Wave N16-B: Single-wave (<= 40 regs -> 12 CTAs/SM -> 888 CTAs/wave >= 768 CTAs!),
//     pure-register LDG.E.EF.128 + sh_a preload SM80 Tensor-Core (HMMA.16816.F32.BF16)
//     deterministic K-split=2 NVFP4 MoE down_proj stage 1 (fixed N=1536, K=1536).
//     Keeps W12's winning pure-register LDG.E.EF.128 + sh_a preload (2.5 KiB static smem,
//     2 BAR.SYNC, zero cp.async weight smem) while trimming live register ranges via
//     mid-tile prefetch (accum_ktile_tc_prefetched) + epilogue expert/lane recomputation so
//     nvcc fits strictly in <= 40 regs with 0 spills, eliminating W12's 176-CTA wave-2 cliff.
//     Exact 7-arg ABI & grid=(24, pairs, 2) match to hy4_nvfp4_moe_down_ksplit2_det_tc_fast.
//     Grid: (24, pairs, 2), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(kThreads, 12) void
hy4_nvfp4_moe_down_ksplit2_det_tc_1wave_fast(
    const __nv_bfloat16* __restrict__ a,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ ids,
    float* __restrict__ out_partial,
    int32_t pairs) {
  const int n_tile = static_cast<int>(blockIdx.x);
  const int pair = static_cast<int>(blockIdx.y);
  const int k_split = static_cast<int>(blockIdx.z);
  if (pair >= pairs || n_tile >= kNTiles || static_cast<uint32_t>(k_split) >= 2u) return;

  __shared__ __align__(16) uint32_t sh_a[kLatent / 4];  // 1,536 B (half of K=1536)
  __shared__ float sh_red[kWarps][64];                  // 1,024 B -> 2,560 B total

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tc_pair = lane & 3;

  const int expert = __ldg(ids + pair);

  load_a_half_to_smem(
      a + static_cast<size_t>(pair) * kLatent + static_cast<size_t>(k_split) * (kLatent / 2),
      sh_a,
      tid);

  const int k_start = k_split * kKTilesSplit2Half + warp * kKTilesPerWarpSplit2;
  uint32_t idx =
      static_cast<uint32_t>(expert) * kExpertWeightVecs +
      static_cast<uint32_t>(k_start) * kKStepWeightVecs +
      static_cast<uint32_t>(n_tile * kTileWeightVecs + lane);

  const uint4* w_base = reinterpret_cast<const uint4*>(w);
  const uint16_t* s_base = reinterpret_cast<const uint16_t*>(scales);
  const uint32_t* a_sh_ptr = sh_a + (warp * kKTilesPerWarpSplit2) * 8 + tc_pair;

  uint4 w_cur = ld_global_cs_u4(w_base + static_cast<size_t>(idx));
  uint16_t s_cur = ld_global_cs_u16(s_base + static_cast<size_t>(idx));
  __syncthreads();

  float acc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      acc[j][c] = 0.0f;
    }
  }

  // For M=1, HMMA D[:, 0] (tc_pair==0) depends exclusively on B[:, 0] (lanes 0..3);
  // broadcasting sh_a across all 8 tc_col groups is 0-bank-conflict and frees the lane reg.
#pragma unroll 1
  for (int step = 0; step < kKTilesPerWarpSplit2 - 1; ++step) {
    idx += kKStepWeightVecs;
    const uint4 w_next = ld_global_cs_u4(w_base + static_cast<size_t>(idx));
    const uint16_t s_next = ld_global_cs_u16(s_base + static_cast<size_t>(idx));

    const uint32_t b0 = a_sh_ptr[0];
    const uint32_t b1 = a_sh_ptr[4];
    a_sh_ptr += 8;

    accum_ktile_tc(w_cur, s_cur, b0, b1, acc);
    w_cur = w_next;
    s_cur = s_next;
  }

  // Final K-tile in this warp's half-K chunk.
  {
    const uint32_t b0 = a_sh_ptr[0];
    const uint32_t b1 = a_sh_ptr[4];
    accum_ktile_tc(w_cur, s_cur, b0, b1, acc);
  }

  const int epi_tid = threadIdx.x;
  const int epi_warp = epi_tid >> 5;
  const int epi_lane = epi_tid & 31;
  store_tc_acc_to_smem_m1(acc, sh_red, epi_warp, epi_lane >> 2, epi_lane & 3);
  __syncthreads();

  if (epi_tid < 32) {
    const int epi_expert = __ldg(ids + pair);
    const float gscale = __fmul_rn(__ldg(global_scale + 2 * epi_expert), 256.0f);
    const int c0 = epi_tid * 2;
    const float2 v0 = *reinterpret_cast<const float2*>(&sh_red[0][c0]);
    const float2 v1 = *reinterpret_cast<const float2*>(&sh_red[1][c0]);
    const float2 v2 = *reinterpret_cast<const float2*>(&sh_red[2][c0]);
    const float2 v3 = *reinterpret_cast<const float2*>(&sh_red[3][c0]);
    const float s0 = (v0.x + v1.x) + (v2.x + v3.x);
    const float s1 = (v0.y + v1.y) + (v2.y + v3.y);
    const size_t dst_idx =
        (static_cast<size_t>(k_split) * static_cast<size_t>(pairs) + static_cast<size_t>(pair)) *
            kLatent +
        n_tile * 64 + c0;
    *reinterpret_cast<float2*>(out_partial + dst_idx) =
        make_float2(__fmul_rn(s0, gscale), __fmul_rn(s1, gscale));
  }
}
