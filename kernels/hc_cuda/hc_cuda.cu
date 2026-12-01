// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA Hyper-Connections kernel pack (Wave Q5d v3 Tensor-Core +
// Wave Q26-up + Wave D6 Q46 v5 + Wave P3 v6 M<=64 + Wave P5b v7 prefill mix).
//
// Fourteen entry points in one SM80 cubin (`hc_cuda.cubin`), zero PyTorch headers,
// 0 B stack frame / register spills:
//   1. hc_combine_norm_cuda: fused residual stream combine + Gemma RMSNorm
//      (H = 2560, HC = 4, vectorized 16B uint4 loads/stores, 256 threads/CTA,
//       exact IEEE combine/norm rounding for <= 1 ULP parity).
//   2. hc_down_bf16_fused_cuda: single-launch self-cleaning split-K=4 SM80
//      Tensor-Core (`mma.m16n8k16`) BF16 hc_down GEMM + lowrank SiLU(x/4) +
//      injection extract (1 <= M <= 16, K % 64 == 0, N_TILE = 8,
//      Grid=(cdiv(N, 8), 4, 1), Block=(256, 1, 1), 4-deep LDG.E.128 pipeline).
//   3. hc_down_w8a16_fused_cuda: single-launch self-cleaning split-K=4 SM80
//      Tensor-Core (`mma.m16n8k16`) W8A16 hc_down GEMM + lowrank SiLU(x/4) +
//      injection extract (int8 [N, K] + FP32 scales[N], N_TILE = 8,
//      Grid=(cdiv(N, 8), 4, 1), Block=(256, 1, 1), 5x upfront LDG.E.128 MLP,
//      zero-I2F bitwise int8->bf16x2 unpack).
//   4. hc_up_gated_mix_bf16_cuda: fused SM80 Tensor-Core (`mma.m16n8k16`) BF16
//      hc_up (K=320, N=10240) + hc_gated_mix_chunks (Grid=(320, 1, 1),
//      Block=(128, 1, 1), 8 cols/CTA, 1 warp/stream, 5-deep LDG.E.128 ring
//      pipeline overlapped with padded s_lowrank[16][328] load).
//   5. hc_up_gated_mix_w8a16_cuda: fused SM80 Tensor-Core (`mma.m16n8k16`)
//      W8A16 hc_up + hc_gated_mix_chunks (Grid=(320, 1, 1), Block=(128, 1, 1),
//      8 cols/CTA, 1 warp/stream, 5x upfront LDG.E.128 MLP overlapped with
//      padded s_lowrank[16][328] load, zero-I2F bitwise int8->bf16x2 unpack).
//   6. hc_up_repack_w8a16_cuda: load-time bijection repack of row-major
//      int8 W_up_q[10240, 320] into MMA-ready layout (Grid=(320, 1, 1),
//      Block=(128, 1, 1), exact 3,276,800 B -> 3,276,800 B, 0 B extra VRAM).
//   7. hc_up_gated_mix_w8a16_repacked_cuda: fused SM80 Tensor-Core W8A16
//      hc_up + hc_gated_mix_chunks on pre-repacked W_up_q_repacked (skips
//      permute_s8x16_for_mma; 0.00000 bit-exact with hc_up_gated_mix_w8a16_cuda).
//   8. hc_repack_down_w8a16_cuda (Wave D6 v5): true in-place load-time
//      bijection repack of row-major int8 W_down_q[N, K] (N in {320, 336},
//      K % 64 == 0) into SM80 m16n8k16 MMA lane order (0 B extra VRAM).
//   9. hc_combine_norm_down_w8a16_repacked_m8_cuda (Wave D6 v5): zero-grid-sync
//      stream-fused combine_norm + W8A16 repacked hc_down for M <= 8
//      (Grid=(cdiv(N, 24), 4, 1) = 56 CTAs = 1 wave on 74 SMs, Block=(256, 1, 1),
//      41.3 KiB static union smem, 3x A-fragment reuse, 0 permute_s8x16_for_mma).
//  10. hc_down_w8a16_repacked_fused_cuda (Wave D6 v5): M <= 16 W8A16 repacked
//      hc_down fallback (for 8 < M <= 16 when W_down_q is repacked in-place;
//      bit-exact with hc_down_w8a16_fused_cuda).
//  11. hc_up_gated_mix_w8a16_repacked_m8_cuda (Wave D6 v5): specialized M <= 8
//      W8A16 repacked hc_up + hc_gated_mix (Grid=(160, 1, 1), N_TILE=16,
//      7.1 KiB smem, 2x fewer s_lowrank copies, 16B uint4 normed loads & out
//      stores, optional 64B staged injection copy for race-free v5 handoff).
//  12. hc_down_w8a16_repacked_fused_m64_cuda (Wave P3 v6): M <= 64 W8A16
//      repacked hc_down GEMM + lowrank SiLU(x/4) + injection extract; loads
//      pt0..pt4 ONCE from HBM and reuses across up to four 16-row m_tiles
//      (4.1 KiB smem, 0 B spills, bit-exact with hc_down_w8a16_repacked_fused_cuda).
//  13. hc_up_gated_mix_w8a16_repacked_m64_cuda (Wave P3 v6): M <= 64 W8A16
//      repacked hc_up + hc_gated_mix_chunks; loads pt0..pt4 ONCE from HBM and
//      loops over 16-row m_tiles reusing the 12.25 KiB static smem (0 B spills,
//      bit-exact with hc_up_gated_mix_w8a16_repacked_cuda).
//  14. hc_gated_mix_chunks_cuda (Wave P5b v7): vectorized uint4 SM80 CUDA
//      hc_gated_mix_chunks for arbitrary M >= 1 (prefill M > qwen_hc_cuda_max_m;
//      Grid=(M, 5, 1), Block=(64, 1, 1), 0 B smem, 0 B spills, 0-1 ULP BF16).

#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

namespace {

constexpr int HC_H = 2560;
constexpr int HC_STREAMS = 4;
constexpr int HC_R = 320;
constexpr int HC_MAX_M = 16;
constexpr int HC_SPLIT_K = 4;
constexpr int HC_DOWN_OUT_COLS = HC_R + HC_STREAMS;  // 324
constexpr int HC_DOWN_N_TILE = 8;
constexpr int HC_UP_N_TILE = 8;
constexpr int HC_R_VEC8 = HC_R / 8;                  // 40 uint4 (8 BF16 each)
// 328 BF16 = 656 B = 41 uint4 = 164 u32 words (164 % 32 == 4 -> 0 bank
// conflicts across rows g = 0..7, t = 0..3 in m16n8k16 A-fragment loads).
constexpr int HC_UP_SMEM_STRIDE = 328;

// Wave D6 (Q46) v5 constants.
constexpr int HC_V5_MAX_M = 8;
constexpr int HC_DOWN_V5_N_TILE = 24;
// 2568 BF16 = 1284 u32 words = 321 uint4s (1284 % 32 == 4 -> 0 bank conflicts
// across rows g = 0..7, t = 0..3 in m16n8k16 A-fragment smem loads).
constexpr int HC_DOWN_V5_SMEM_WORDS = (HC_H + 8) / 2;  // 1284
constexpr int HC_UP_V5_N_TILE = 16;

// Wave P3 (hc_cuda_v6) constants.
constexpr int HC_M64_MAX_M = 64;

// Wave V2A constants.
constexpr int HC_DOWN_SK5 = 5;
constexpr int HC_DOWN_SK5_K_ALIGN = 320;
constexpr int HC_COMBINE_160_THREADS = 160;

__device__ __forceinline__ float sigmoid_f32(float x) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float pair_sum_sq(uint32_t pair) {
  const float lo = __uint_as_float(pair << 16);
  const float hi = __uint_as_float(pair & 0xffff0000u);
  // BF16 * BF16 has <= 16 mantissa bits, so lo*lo and hi*hi are exact in FP32.
  return __fmaf_rn(hi, hi, lo * lo);
}

__device__ __forceinline__ float vec_sum_sq(uint4 v) {
  return (pair_sum_sq(v.x) + pair_sum_sq(v.y)) +
         (pair_sum_sq(v.z) + pair_sum_sq(v.w));
}

__device__ __forceinline__ uint32_t combine_pair_bf16(
    uint32_t s_pair, uint32_t b_pair, float inj_w) {
  const float s0 = __uint_as_float(s_pair << 16);
  const float s1 = __uint_as_float(s_pair & 0xffff0000u);
  const float b0 = __uint_as_float(b_pair << 16);
  const float b1 = __uint_as_float(b_pair & 0xffff0000u);
  // Explicit separate mul + add avoids FMA divergence from eager PyTorch/Triton,
  // preventing 1-ULP combined diffs from amplifying to 2-ULP normalized diffs.
  return pack_bf16x2_rn(
      __fadd_rn(s0, __fmul_rn(inj_w, b0)),
      __fadd_rn(s1, __fmul_rn(inj_w, b1)));
}

__device__ __forceinline__ uint4 combine_vec_bf16(
    uint4 s_vec, uint4 b_vec, float inj_w) {
  return make_uint4(
      combine_pair_bf16(s_vec.x, b_vec.x, inj_w),
      combine_pair_bf16(s_vec.y, b_vec.y, inj_w),
      combine_pair_bf16(s_vec.z, b_vec.z, inj_w),
      combine_pair_bf16(s_vec.w, b_vec.w, inj_w));
}

__device__ __forceinline__ uint32_t norm_pair_bf16(
    uint32_t c_pair, uint32_t w_pair, float scale) {
  const float c0 = __uint_as_float(c_pair << 16);
  const float c1 = __uint_as_float(c_pair & 0xffff0000u);
  const float w0 = __uint_as_float(w_pair << 16);
  const float w1 = __uint_as_float(w_pair & 0xffff0000u);
  return pack_bf16x2_rn(
      __fmul_rn(__fmul_rn(c0, scale), __fadd_rn(1.0f, w0)),
      __fmul_rn(__fmul_rn(c1, scale), __fadd_rn(1.0f, w1)));
}

__device__ __forceinline__ uint4 norm_vec_bf16(
    uint4 c_vec, uint4 w_vec, float scale) {
  return make_uint4(
      norm_pair_bf16(c_vec.x, w_vec.x, scale),
      norm_pair_bf16(c_vec.y, w_vec.y, scale),
      norm_pair_bf16(c_vec.z, w_vec.z, scale),
      norm_pair_bf16(c_vec.w, w_vec.w, scale));
}

__device__ __forceinline__ uint32_t select_word(uint4 v, int i) {
  return (i & 2) ? ((i & 1) ? v.w : v.z) : ((i & 1) ? v.y : v.x);
}

// 4x4 lane-group word transpose across t = lane & 3 in 3 warp XOR shuffles.
// After transpose, lane (g, t)'s component s holds lane (g, s)'s original word t.
__device__ __forceinline__ uint4 transpose_words(uint4 values, int t) {
  const uint4 diagonal = {
      select_word(values, t),
      __shfl_xor_sync(0xffffffffu, select_word(values, t ^ 1), 1),
      __shfl_xor_sync(0xffffffffu, select_word(values, t ^ 2), 2),
      __shfl_xor_sync(0xffffffffu, select_word(values, t ^ 3), 3),
  };
  return {
      select_word(diagonal, t),
      select_word(diagonal, t ^ 1),
      select_word(diagonal, t ^ 2),
      select_word(diagonal, t ^ 3),
  };
}

// Permutes 16 signed int8 weights loaded in uint4 (bytes 0..15 of k_blk = t)
// into 4 packed int8x4 words so that after transpose_words, lane (g, t)'s
// component s holds bytes {2*t, 2*t+1, 8+2*t, 9+2*t} of k_blk = s.
__device__ __forceinline__ uint4 permute_s8x16_for_mma(uint4 wq, int t) {
  const uint4 packed = {
      __byte_perm(wq.x, wq.z, 0x5410u),
      __byte_perm(wq.x, wq.z, 0x7632u),
      __byte_perm(wq.y, wq.w, 0x5410u),
      __byte_perm(wq.y, wq.w, 0x7632u),
  };
  return transpose_words(packed, t);
}

// Fast exact signed int8x4 -> two bf16x2 registers on SM80's 64-wide
// INT32/FP32 pipes (zero XU/I2F/F2FP ops). Every integer in [-128, 127] is
// exact in BF16 (its low 16 FP32 mantissa bits are 0), so __byte_perm extracts
// exact bf16x2 pairs without rounding instructions.
__device__ __forceinline__ void unpack_s8x4_to_bf16x2_fast(
    uint32_t packed, uint32_t& out0, uint32_t& out1) {
  const uint32_t biased = packed ^ 0x80808080u;
  constexpr float kBias = 8388736.0f;  // 2^23 + 128
  const float f0 =
      __fsub_rn(__uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7650u)), kBias);
  const float f1 =
      __fsub_rn(__uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7651u)), kBias);
  const float f2 =
      __fsub_rn(__uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7652u)), kBias);
  const float f3 =
      __fsub_rn(__uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7653u)), kBias);
  out0 = __byte_perm(__float_as_uint(f0), __float_as_uint(f1), 0x7632u);
  out1 = __byte_perm(__float_as_uint(f2), __float_as_uint(f3), 0x7632u);
}

template <bool ReadOnly>
__device__ __forceinline__ uint4 load_vector(const uint4* row, int chunk) {
  if (row == nullptr) {
    return make_uint4(0u, 0u, 0u, 0u);
  }
  if constexpr (ReadOnly) {
    return __ldg(row + chunk);
  }
  return row[chunk];
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&acc)[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool M_GT_8>
__device__ __forceinline__ void hc_down_bf16_mma_from_b(
    float (&acc)[4],
    const uint4* x0_row,
    const uint4* x1_row,
    int chunk,
    int t,
    uint4 b) {
  const uint4 a0 = transpose_words(load_vector<true>(x0_row, chunk), t);
  uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (M_GT_8) {
    a1 = transpose_words(load_vector<true>(x1_row, chunk), t);
  }
  mma_m16n8k16_bf16(acc, a0.x, a1.x, a0.y, a1.y, b.x, b.y);
  mma_m16n8k16_bf16(acc, a0.z, a1.z, a0.w, a1.w, b.z, b.w);
}

template <bool M_GT_8>
__device__ __forceinline__ void hc_down_w8_mma_step64(
    float (&acc)[4],
    const uint4* x0_row,
    const uint4* x1_row,
    int cx0,
    int t,
    uint4 wq) {
  const uint4 pt = permute_s8x16_for_mma(wq, t);
  {
    const uint4 a0 = transpose_words(load_vector<true>(x0_row, cx0), t);
    uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (M_GT_8) {
      a1 = transpose_words(load_vector<true>(x1_row, cx0), t);
    }
    uint32_t b0, b1;
    unpack_s8x4_to_bf16x2_fast(pt.x, b0, b1);
    mma_m16n8k16_bf16(acc, a0.x, a1.x, a0.y, a1.y, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt.y, b0, b1);
    mma_m16n8k16_bf16(acc, a0.z, a1.z, a0.w, a1.w, b0, b1);
  }
  {
    const int cx1 = cx0 + 4;
    const uint4 a0 = transpose_words(load_vector<true>(x0_row, cx1), t);
    uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (M_GT_8) {
      a1 = transpose_words(load_vector<true>(x1_row, cx1), t);
    }
    uint32_t b0, b1;
    unpack_s8x4_to_bf16x2_fast(pt.z, b0, b1);
    mma_m16n8k16_bf16(acc, a0.x, a1.x, a0.y, a1.y, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt.w, b0, b1);
    mma_m16n8k16_bf16(acc, a0.z, a1.z, a0.w, a1.w, b0, b1);
  }
}

template <bool M_GT_8, bool W8A16>
__device__ __forceinline__ void splitk_reduce_and_store_hc_down(
    const float (&acc)[4],
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    float* __restrict__ partials,
    uint32_t* __restrict__ split_counters,
    int32_t m,
    int32_t n,
    int tile_x,
    int n0,
    int split,
    float (&s_warp)[8][HC_MAX_M][HC_DOWN_N_TILE],
    int& s_is_last) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  s_warp[warp][g][2 * t] = acc[0];
  s_warp[warp][g][2 * t + 1] = acc[1];
  if constexpr (M_GT_8) {
    s_warp[warp][g + 8][2 * t] = acc[2];
    s_warp[warp][g + 8][2 * t + 1] = acc[3];
  }
  __syncthreads();

  const int total_elems = m * HC_DOWN_N_TILE;  // <= 16 * 8 = 128 < 256
  if (tid < total_elems) {
    const int r = tid >> 3;
    const int c = tid & 7;
    const int col = n0 + c;
    if (col < n && col < HC_DOWN_OUT_COLS) {
      const float sum =
          ((s_warp[0][r][c] + s_warp[1][r][c]) +
           (s_warp[2][r][c] + s_warp[3][r][c])) +
          ((s_warp[4][r][c] + s_warp[5][r][c]) +
           (s_warp[6][r][c] + s_warp[7][r][c]));
      partials[(static_cast<int64_t>(split) * m + r) * n + col] = sum;
    }
  }

  // Publish this CTA's partial writes device-wide before signaling completion.
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    const uint32_t prev = atomicAdd(&split_counters[tile_x], 1u);
    const bool is_last = (prev == static_cast<uint32_t>(HC_SPLIT_K - 1));
    if (is_last) {
      // Safe self-clean for CUDA Graph replay: all 4 CTAs of tile_x have
      // already finished atomicAdd before prev == 3 is observed, and CUDA
      // stream ordering prevents the next grid from starting until we exit.
      atomicExch(&split_counters[tile_x], 0u);
    }
    s_is_last = is_last ? 1 : 0;
  }
  __syncthreads();

  if (!s_is_last) {
    return;
  }

  if (tid < total_elems) {
    const int r = tid >> 3;
    const int c = tid & 7;
    const int col = n0 + c;
    if (col < n && col < HC_DOWN_OUT_COLS) {
      const int64_t split_stride = static_cast<int64_t>(m) * n;
      const int64_t base = static_cast<int64_t>(r) * n + col;
      // Bypass L1 via __ldcg to guarantee reading L2-published partials.
      const float p0 = __ldcg(partials + base);
      const float p1 = __ldcg(partials + split_stride + base);
      const float p2 = __ldcg(partials + 2 * split_stride + base);
      const float p3 = __ldcg(partials + 3 * split_stride + base);
      // Fixed deterministic accumulation order 0..3 regardless of arrival order.
      float sum = ((p0 + p1) + p2) + p3;
      if constexpr (W8A16) {
        sum *= __ldg(w_scales + col);
      }
      const __nv_bfloat16 projected = __float2bfloat16_rn(sum);
      if (col < HC_R) {
        const float scaled = __bfloat162float(projected) * 0.25f;
        lowrank_out[static_cast<int64_t>(r) * HC_R + col] =
            __float2bfloat16_rn(scaled * sigmoid_f32(scaled));
      } else if (injection_out != nullptr) {
        injection_out[static_cast<int64_t>(r) * HC_STREAMS + (col - HC_R)] =
            projected;
      }
    }
  }
}

template <bool M_GT_8>
__device__ __forceinline__ void run_hc_down_bf16_fused(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    float* __restrict__ partials,
    uint32_t* __restrict__ split_counters,
    int32_t m,
    int32_t n,
    int32_t k,
    int tile_x,
    int n0,
    int split,
    float (&s_warp)[8][HC_MAX_M][HC_DOWN_N_TILE],
    int& s_is_last) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int k_slice = k >> 2;
  const int k_start = split * k_slice;
  const int k_end = k_start + k_slice;

  const uint4* x0_row =
      (g < m) ? reinterpret_cast<const uint4*>(x + static_cast<int64_t>(g) * k)
              : nullptr;
  const uint4* x1_row = nullptr;
  if constexpr (M_GT_8) {
    if (g + 8 < m) {
      x1_row = reinterpret_cast<const uint4*>(
          x + static_cast<int64_t>(g + 8) * k);
    }
  }
  const uint4* w_row =
      (n0 + g < n && n0 + g < HC_DOWN_OUT_COLS)
          ? reinterpret_cast<const uint4*>(
                w + static_cast<int64_t>(n0 + g) * k)
          : nullptr;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (k == HC_STREAMS * HC_H) {
    // K = 10240 -> k_slice = 2560 -> 80 steps of K=32 -> 10 exact steps/warp.
    // 4-deep LDG.E.128 ring pipeline keeps 4 HBM weight vectors in flight/lane.
    const int c0 = (k_start >> 3) + warp * 4 + t;
    uint4 w0 = load_vector<false>(w_row, c0);
    uint4 w1 = load_vector<false>(w_row, c0 + 32);
    uint4 w2 = load_vector<false>(w_row, c0 + 64);
    uint4 w3 = load_vector<false>(w_row, c0 + 96);

    {
      const uint4 b = transpose_words(w0, t);
      w0 = load_vector<false>(w_row, c0 + 128);
      hc_down_bf16_mma_from_b<M_GT_8>(acc, x0_row, x1_row, c0, t, b);
    }
    {
      const uint4 b = transpose_words(w1, t);
      w1 = load_vector<false>(w_row, c0 + 160);
      hc_down_bf16_mma_from_b<M_GT_8>(acc, x0_row, x1_row, c0 + 32, t, b);
    }
    {
      const uint4 b = transpose_words(w2, t);
      w2 = load_vector<false>(w_row, c0 + 192);
      hc_down_bf16_mma_from_b<M_GT_8>(acc, x0_row, x1_row, c0 + 64, t, b);
    }
    {
      const uint4 b = transpose_words(w3, t);
      w3 = load_vector<false>(w_row, c0 + 224);
      hc_down_bf16_mma_from_b<M_GT_8>(acc, x0_row, x1_row, c0 + 96, t, b);
    }
    {
      const uint4 b = transpose_words(w0, t);
      w0 = load_vector<false>(w_row, c0 + 256);
      hc_down_bf16_mma_from_b<M_GT_8>(acc, x0_row, x1_row, c0 + 128, t, b);
    }
    {
      const uint4 b = transpose_words(w1, t);
      w1 = load_vector<false>(w_row, c0 + 288);
      hc_down_bf16_mma_from_b<M_GT_8>(acc, x0_row, x1_row, c0 + 160, t, b);
    }
    {
      const uint4 b = transpose_words(w2, t);
      hc_down_bf16_mma_from_b<M_GT_8>(acc, x0_row, x1_row, c0 + 192, t, b);
    }
    {
      const uint4 b = transpose_words(w3, t);
      hc_down_bf16_mma_from_b<M_GT_8>(acc, x0_row, x1_row, c0 + 224, t, b);
    }
    {
      const uint4 b = transpose_words(w0, t);
      hc_down_bf16_mma_from_b<M_GT_8>(acc, x0_row, x1_row, c0 + 256, t, b);
    }
    {
      const uint4 b = transpose_words(w1, t);
      hc_down_bf16_mma_from_b<M_GT_8>(acc, x0_row, x1_row, c0 + 288, t, b);
    }
  } else {
    const int k_full_end = k_start + (k_slice & ~31);
    for (int k_pos = k_start + warp * 32; k_pos < k_full_end; k_pos += 256) {
      const int chunk = (k_pos >> 3) + t;
      const uint4 b = transpose_words(load_vector<false>(w_row, chunk), t);
      hc_down_bf16_mma_from_b<M_GT_8>(acc, x0_row, x1_row, chunk, t, b);
    }
    if (warp == 0 && (k_slice & 31) != 0) {
      const int k_tail = k_end - 16;
      const bool active = (t < 2);
      const int chunk = (k_tail >> 3) + t;
      const uint4 wv =
          active ? load_vector<false>(w_row, chunk) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 b = transpose_words(wv, t);
      const uint4 a0 = transpose_words(
          active ? load_vector<true>(x0_row, chunk) : make_uint4(0u, 0u, 0u, 0u),
          t);
      uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (M_GT_8) {
        a1 = transpose_words(
            active ? load_vector<true>(x1_row, chunk)
                   : make_uint4(0u, 0u, 0u, 0u),
            t);
      }
      mma_m16n8k16_bf16(acc, a0.x, a1.x, a0.y, a1.y, b.x, b.y);
    }
  }

  splitk_reduce_and_store_hc_down<M_GT_8, false>(
      acc,
      nullptr,
      lowrank_out,
      injection_out,
      partials,
      split_counters,
      m,
      n,
      tile_x,
      n0,
      split,
      s_warp,
      s_is_last);
}

template <bool M_GT_8>
__device__ __forceinline__ void run_hc_down_w8a16_fused(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    float* __restrict__ partials,
    uint32_t* __restrict__ split_counters,
    int32_t m,
    int32_t n,
    int32_t k,
    int tile_x,
    int n0,
    int split,
    float (&s_warp)[8][HC_MAX_M][HC_DOWN_N_TILE],
    int& s_is_last) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int k_slice = k >> 2;
  const int k_start = split * k_slice;
  const int k_end = k_start + k_slice;

  const uint4* x0_row =
      (g < m) ? reinterpret_cast<const uint4*>(x + static_cast<int64_t>(g) * k)
              : nullptr;
  const uint4* x1_row = nullptr;
  if constexpr (M_GT_8) {
    if (g + 8 < m) {
      x1_row = reinterpret_cast<const uint4*>(
          x + static_cast<int64_t>(g + 8) * k);
    }
  }
  const uint4* w_row =
      (n0 + g < n && n0 + g < HC_DOWN_OUT_COLS)
          ? reinterpret_cast<const uint4*>(
                w_q + static_cast<int64_t>(n0 + g) * k)
          : nullptr;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (k == HC_STREAMS * HC_H) {
    // K = 10240 -> k_slice = 2560 -> 40 steps of K=64 -> 5 exact steps/warp.
    // Issue all 5 HBM LDG.E.128 weight loads upfront for 5x MLP per lane.
    const int cw0 = (k_start >> 4) + warp * 4 + t;
    const uint4 wq0 = load_vector<false>(w_row, cw0);
    const uint4 wq1 = load_vector<false>(w_row, cw0 + 32);
    const uint4 wq2 = load_vector<false>(w_row, cw0 + 64);
    const uint4 wq3 = load_vector<false>(w_row, cw0 + 96);
    const uint4 wq4 = load_vector<false>(w_row, cw0 + 128);

    const int cx0 = (k_start >> 3) + warp * 8 + t;
    hc_down_w8_mma_step64<M_GT_8>(acc, x0_row, x1_row, cx0, t, wq0);
    hc_down_w8_mma_step64<M_GT_8>(acc, x0_row, x1_row, cx0 + 64, t, wq1);
    hc_down_w8_mma_step64<M_GT_8>(acc, x0_row, x1_row, cx0 + 128, t, wq2);
    hc_down_w8_mma_step64<M_GT_8>(acc, x0_row, x1_row, cx0 + 192, t, wq3);
    hc_down_w8_mma_step64<M_GT_8>(acc, x0_row, x1_row, cx0 + 256, t, wq4);
  } else {
    const int k_full_end = k_start + (k_slice & ~63);
    for (int k_pos = k_start + warp * 64; k_pos < k_full_end; k_pos += 512) {
      const uint4 wq = load_vector<false>(w_row, (k_pos >> 4) + t);
      hc_down_w8_mma_step64<M_GT_8>(acc, x0_row, x1_row, (k_pos >> 3) + t, t, wq);
    }
    if (warp == 0) {
      for (int kt = k_full_end; kt < k_end; kt += 16) {
        const uint4 wq = (t == 0) ? load_vector<false>(w_row, kt >> 4)
                                  : make_uint4(0u, 0u, 0u, 0u);
        const uint4 pt = permute_s8x16_for_mma(wq, t);
        const bool active = (t < 2);
        const int cx = (kt >> 3) + t;
        const uint4 a0 = transpose_words(
            active ? load_vector<true>(x0_row, cx) : make_uint4(0u, 0u, 0u, 0u),
            t);
        uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (M_GT_8) {
          a1 = transpose_words(
              active ? load_vector<true>(x1_row, cx)
                     : make_uint4(0u, 0u, 0u, 0u),
              t);
        }
        uint32_t b0, b1;
        unpack_s8x4_to_bf16x2_fast(pt.x, b0, b1);
        mma_m16n8k16_bf16(acc, a0.x, a1.x, a0.y, a1.y, b0, b1);
      }
    }
  }

  splitk_reduce_and_store_hc_down<M_GT_8, true>(
      acc,
      w_scales,
      lowrank_out,
      injection_out,
      partials,
      split_counters,
      m,
      n,
      tile_x,
      n0,
      split,
      s_warp,
      s_is_last);
}

template <bool M_GT_8>
__device__ __forceinline__ void hc_up_bf16_mma_from_b(
    float (&gate_acc)[4],
    const uint32_t* sr0_base,
    const uint32_t* sr1_base,
    int k_step,
    int t,
    uint4 b) {
  const uint32_t* sr0 = sr0_base + k_step * 16;
  const uint32_t a0_0 = sr0[t];
  const uint32_t a2_0 = sr0[t + 4];
  const uint32_t a0_1 = sr0[t + 8];
  const uint32_t a2_1 = sr0[t + 12];
  uint32_t a1_0 = 0u, a3_0 = 0u, a1_1 = 0u, a3_1 = 0u;
  if constexpr (M_GT_8) {
    const uint32_t* sr1 = sr1_base + k_step * 16;
    a1_0 = sr1[t];
    a3_0 = sr1[t + 4];
    a1_1 = sr1[t + 8];
    a3_1 = sr1[t + 12];
  }
  mma_m16n8k16_bf16(gate_acc, a0_0, a1_0, a2_0, a3_0, b.x, b.y);
  mma_m16n8k16_bf16(gate_acc, a0_1, a1_1, a2_1, a3_1, b.z, b.w);
}

template <bool M_GT_8>
__device__ __forceinline__ void hc_up_w8_mma_step64(
    float (&gate_acc)[4],
    const uint32_t* sr0_base,
    const uint32_t* sr1_base,
    int k_step,
    int t,
    uint4 wq) {
  const uint4 pt = permute_s8x16_for_mma(wq, t);
  const uint32_t* sr0 = sr0_base + k_step * 32;
  const uint32_t* sr1 = M_GT_8 ? (sr1_base + k_step * 32) : nullptr;
  uint32_t b0, b1;

  unpack_s8x4_to_bf16x2_fast(pt.x, b0, b1);
  mma_m16n8k16_bf16(
      gate_acc, sr0[t], M_GT_8 ? sr1[t] : 0u, sr0[t + 4],
      M_GT_8 ? sr1[t + 4] : 0u, b0, b1);

  unpack_s8x4_to_bf16x2_fast(pt.y, b0, b1);
  mma_m16n8k16_bf16(
      gate_acc, sr0[t + 8], M_GT_8 ? sr1[t + 8] : 0u, sr0[t + 12],
      M_GT_8 ? sr1[t + 12] : 0u, b0, b1);

  unpack_s8x4_to_bf16x2_fast(pt.z, b0, b1);
  mma_m16n8k16_bf16(
      gate_acc, sr0[t + 16], M_GT_8 ? sr1[t + 16] : 0u, sr0[t + 20],
      M_GT_8 ? sr1[t + 20] : 0u, b0, b1);

  unpack_s8x4_to_bf16x2_fast(pt.w, b0, b1);
  mma_m16n8k16_bf16(
      gate_acc, sr0[t + 24], M_GT_8 ? sr1[t + 24] : 0u, sr0[t + 28],
      M_GT_8 ? sr1[t + 28] : 0u, b0, b1);
}

template <bool M_GT_8, bool W8A16>
__device__ __forceinline__ void store_hc_up_stream_mix(
    float (&gate_acc)[4],
    const float* __restrict__ w_up_scales,
    const __nv_bfloat16* __restrict__ normed,
    float (&s_mix)[HC_STREAMS][HC_MAX_M][HC_UP_N_TILE],
    int32_t m,
    int s,
    int h0,
    int g,
    int t) {
  const int h_pair = h0 + 2 * t;
  if constexpr (W8A16) {
    const float2 sc = __ldg(reinterpret_cast<const float2*>(
        w_up_scales + static_cast<int64_t>(s) * HC_H + h_pair));
    gate_acc[0] *= sc.x;
    gate_acc[1] *= sc.y;
    if constexpr (M_GT_8) {
      gate_acc[2] *= sc.x;
      gate_acc[3] *= sc.y;
    }
  }

  if (g < m) {
    const int64_t norm_off =
        (static_cast<int64_t>(g) * HC_STREAMS + s) * HC_H + h_pair;
    const uint32_t n_pair =
        __ldg(reinterpret_cast<const uint32_t*>(normed + norm_off));
    const float n0 = __uint_as_float(n_pair << 16);
    const float n1 = __uint_as_float(n_pair & 0xffff0000u);
    // Round gate to BF16 before sigmoid to match exact hc_gated_mix_chunks.
    const float g0 = __bfloat162float(__float2bfloat16_rn(gate_acc[0]));
    const float g1 = __bfloat162float(__float2bfloat16_rn(gate_acc[1]));
    s_mix[s][g][2 * t] = sigmoid_f32(g0) * n0;
    s_mix[s][g][2 * t + 1] = sigmoid_f32(g1) * n1;
  }
  if constexpr (M_GT_8) {
    if (g + 8 < m) {
      const int64_t norm_off =
          (static_cast<int64_t>(g + 8) * HC_STREAMS + s) * HC_H + h_pair;
      const uint32_t n_pair =
          __ldg(reinterpret_cast<const uint32_t*>(normed + norm_off));
      const float n0 = __uint_as_float(n_pair << 16);
      const float n1 = __uint_as_float(n_pair & 0xffff0000u);
      const float g2 = __bfloat162float(__float2bfloat16_rn(gate_acc[2]));
      const float g3 = __bfloat162float(__float2bfloat16_rn(gate_acc[3]));
      s_mix[s][g + 8][2 * t] = sigmoid_f32(g2) * n0;
      s_mix[s][g + 8][2 * t + 1] = sigmoid_f32(g3) * n1;
    }
  }
}

template <bool M_GT_8>
__device__ __forceinline__ void run_hc_up_bf16_stream(
    const __nv_bfloat16 (&s_lowrank)[HC_MAX_M][HC_UP_SMEM_STRIDE],
    const uint4* __restrict__ wr,
    const __nv_bfloat16* __restrict__ normed,
    float (&s_mix)[HC_STREAMS][HC_MAX_M][HC_UP_N_TILE],
    int32_t m,
    int s,
    int h0,
    int g,
    int t,
    uint4 w0,
    uint4 w1,
    uint4 w2,
    uint4 w3,
    uint4 w4) {
  // Clamp inactive rows to row 0 (always initialized since m >= 1) so the MMA
  // inner loop stays branch-free with zero bank conflicts (hardware broadcast).
  const int r0 = (g < m) ? g : 0;
  const uint32_t* sr0_base = reinterpret_cast<const uint32_t*>(s_lowrank[r0]);
  const uint32_t* sr1_base = nullptr;
  if constexpr (M_GT_8) {
    const int r1 = (g + 8 < m) ? (g + 8) : 0;
    sr1_base = reinterpret_cast<const uint32_t*>(s_lowrank[r1]);
  }

  float gate_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  // 5-deep ring pipeline across all 10 K=32 BF16 steps (20 m16n8k16 MMAs).
  {
    const uint4 b = transpose_words(w0, t);
    w0 = wr[t + 20];
    hc_up_bf16_mma_from_b<M_GT_8>(gate_acc, sr0_base, sr1_base, 0, t, b);
  }
  {
    const uint4 b = transpose_words(w1, t);
    w1 = wr[t + 24];
    hc_up_bf16_mma_from_b<M_GT_8>(gate_acc, sr0_base, sr1_base, 1, t, b);
  }
  {
    const uint4 b = transpose_words(w2, t);
    w2 = wr[t + 28];
    hc_up_bf16_mma_from_b<M_GT_8>(gate_acc, sr0_base, sr1_base, 2, t, b);
  }
  {
    const uint4 b = transpose_words(w3, t);
    w3 = wr[t + 32];
    hc_up_bf16_mma_from_b<M_GT_8>(gate_acc, sr0_base, sr1_base, 3, t, b);
  }
  {
    const uint4 b = transpose_words(w4, t);
    w4 = wr[t + 36];
    hc_up_bf16_mma_from_b<M_GT_8>(gate_acc, sr0_base, sr1_base, 4, t, b);
  }
  {
    const uint4 b = transpose_words(w0, t);
    hc_up_bf16_mma_from_b<M_GT_8>(gate_acc, sr0_base, sr1_base, 5, t, b);
  }
  {
    const uint4 b = transpose_words(w1, t);
    hc_up_bf16_mma_from_b<M_GT_8>(gate_acc, sr0_base, sr1_base, 6, t, b);
  }
  {
    const uint4 b = transpose_words(w2, t);
    hc_up_bf16_mma_from_b<M_GT_8>(gate_acc, sr0_base, sr1_base, 7, t, b);
  }
  {
    const uint4 b = transpose_words(w3, t);
    hc_up_bf16_mma_from_b<M_GT_8>(gate_acc, sr0_base, sr1_base, 8, t, b);
  }
  {
    const uint4 b = transpose_words(w4, t);
    hc_up_bf16_mma_from_b<M_GT_8>(gate_acc, sr0_base, sr1_base, 9, t, b);
  }

  store_hc_up_stream_mix<M_GT_8, false>(
      gate_acc, nullptr, normed, s_mix, m, s, h0, g, t);
}

template <bool M_GT_8>
__device__ __forceinline__ void run_hc_up_w8a16_stream(
    const __nv_bfloat16 (&s_lowrank)[HC_MAX_M][HC_UP_SMEM_STRIDE],
    const float* __restrict__ w_up_scales,
    const __nv_bfloat16* __restrict__ normed,
    float (&s_mix)[HC_STREAMS][HC_MAX_M][HC_UP_N_TILE],
    int32_t m,
    int s,
    int h0,
    int g,
    int t,
    uint4 wq0,
    uint4 wq1,
    uint4 wq2,
    uint4 wq3,
    uint4 wq4) {
  const int r0 = (g < m) ? g : 0;
  const uint32_t* sr0_base = reinterpret_cast<const uint32_t*>(s_lowrank[r0]);
  const uint32_t* sr1_base = nullptr;
  if constexpr (M_GT_8) {
    const int r1 = (g + 8 < m) ? (g + 8) : 0;
    sr1_base = reinterpret_cast<const uint32_t*>(s_lowrank[r1]);
  }

  float gate_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  hc_up_w8_mma_step64<M_GT_8>(gate_acc, sr0_base, sr1_base, 0, t, wq0);
  hc_up_w8_mma_step64<M_GT_8>(gate_acc, sr0_base, sr1_base, 1, t, wq1);
  hc_up_w8_mma_step64<M_GT_8>(gate_acc, sr0_base, sr1_base, 2, t, wq2);
  hc_up_w8_mma_step64<M_GT_8>(gate_acc, sr0_base, sr1_base, 3, t, wq3);
  hc_up_w8_mma_step64<M_GT_8>(gate_acc, sr0_base, sr1_base, 4, t, wq4);

  store_hc_up_stream_mix<M_GT_8, true>(
      gate_acc, w_up_scales, normed, s_mix, m, s, h0, g, t);
}

template <bool M_GT_8>
__device__ __forceinline__ void hc_up_w8_mma_step64_repacked(
    float (&gate_acc)[4],
    const uint32_t* sr0_base,
    const uint32_t* sr1_base,
    int k_step,
    int t,
    uint4 pt) {
  const uint32_t* sr0 = sr0_base + k_step * 32;
  const uint32_t* sr1 = M_GT_8 ? (sr1_base + k_step * 32) : nullptr;
  uint32_t b0, b1;

  unpack_s8x4_to_bf16x2_fast(pt.x, b0, b1);
  mma_m16n8k16_bf16(
      gate_acc, sr0[t], M_GT_8 ? sr1[t] : 0u, sr0[t + 4],
      M_GT_8 ? sr1[t + 4] : 0u, b0, b1);

  unpack_s8x4_to_bf16x2_fast(pt.y, b0, b1);
  mma_m16n8k16_bf16(
      gate_acc, sr0[t + 8], M_GT_8 ? sr1[t + 8] : 0u, sr0[t + 12],
      M_GT_8 ? sr1[t + 12] : 0u, b0, b1);

  unpack_s8x4_to_bf16x2_fast(pt.z, b0, b1);
  mma_m16n8k16_bf16(
      gate_acc, sr0[t + 16], M_GT_8 ? sr1[t + 16] : 0u, sr0[t + 20],
      M_GT_8 ? sr1[t + 20] : 0u, b0, b1);

  unpack_s8x4_to_bf16x2_fast(pt.w, b0, b1);
  mma_m16n8k16_bf16(
      gate_acc, sr0[t + 24], M_GT_8 ? sr1[t + 24] : 0u, sr0[t + 28],
      M_GT_8 ? sr1[t + 28] : 0u, b0, b1);
}

template <bool M_GT_8>
__device__ __forceinline__ void run_hc_up_w8a16_repacked_stream(
    const __nv_bfloat16 (&s_lowrank)[HC_MAX_M][HC_UP_SMEM_STRIDE],
    const float* __restrict__ w_up_scales,
    const __nv_bfloat16* __restrict__ normed,
    float (&s_mix)[HC_STREAMS][HC_MAX_M][HC_UP_N_TILE],
    int32_t m,
    int s,
    int h0,
    int g,
    int t,
    uint4 pt0,
    uint4 pt1,
    uint4 pt2,
    uint4 pt3,
    uint4 pt4) {
  const int r0 = (g < m) ? g : 0;
  const uint32_t* sr0_base = reinterpret_cast<const uint32_t*>(s_lowrank[r0]);
  const uint32_t* sr1_base = nullptr;
  if constexpr (M_GT_8) {
    const int r1 = (g + 8 < m) ? (g + 8) : 0;
    sr1_base = reinterpret_cast<const uint32_t*>(s_lowrank[r1]);
  }

  float gate_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  hc_up_w8_mma_step64_repacked<M_GT_8>(gate_acc, sr0_base, sr1_base, 0, t, pt0);
  hc_up_w8_mma_step64_repacked<M_GT_8>(gate_acc, sr0_base, sr1_base, 1, t, pt1);
  hc_up_w8_mma_step64_repacked<M_GT_8>(gate_acc, sr0_base, sr1_base, 2, t, pt2);
  hc_up_w8_mma_step64_repacked<M_GT_8>(gate_acc, sr0_base, sr1_base, 3, t, pt3);
  hc_up_w8_mma_step64_repacked<M_GT_8>(gate_acc, sr0_base, sr1_base, 4, t, pt4);

  store_hc_up_stream_mix<M_GT_8, true>(
      gate_acc, w_up_scales, normed, s_mix, m, s, h0, g, t);
}

template <bool M_GT_8>
__device__ __forceinline__ void hc_down_w8_mma_step64_repacked(
    float (&acc)[4],
    const uint4* x0_row,
    const uint4* x1_row,
    int cx0,
    int t,
    uint4 pt) {
  {
    const uint4 a0 = transpose_words(load_vector<true>(x0_row, cx0), t);
    uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (M_GT_8) {
      a1 = transpose_words(load_vector<true>(x1_row, cx0), t);
    }
    uint32_t b0, b1;
    unpack_s8x4_to_bf16x2_fast(pt.x, b0, b1);
    mma_m16n8k16_bf16(acc, a0.x, a1.x, a0.y, a1.y, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt.y, b0, b1);
    mma_m16n8k16_bf16(acc, a0.z, a1.z, a0.w, a1.w, b0, b1);
  }
  {
    const int cx1 = cx0 + 4;
    const uint4 a0 = transpose_words(load_vector<true>(x0_row, cx1), t);
    uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (M_GT_8) {
      a1 = transpose_words(load_vector<true>(x1_row, cx1), t);
    }
    uint32_t b0, b1;
    unpack_s8x4_to_bf16x2_fast(pt.z, b0, b1);
    mma_m16n8k16_bf16(acc, a0.x, a1.x, a0.y, a1.y, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt.w, b0, b1);
    mma_m16n8k16_bf16(acc, a0.z, a1.z, a0.w, a1.w, b0, b1);
  }
}

template <bool M_GT_8>
__device__ __forceinline__ void run_hc_down_w8a16_repacked_fused(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q_repacked,
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    float* __restrict__ partials,
    uint32_t* __restrict__ split_counters,
    int32_t m,
    int32_t n,
    int32_t k,
    int tile_x,
    int n0,
    int split,
    float (&s_warp)[8][HC_MAX_M][HC_DOWN_N_TILE],
    int& s_is_last) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int k_slice = k >> 2;
  const int k_start = split * k_slice;
  const int k_end = k_start + k_slice;

  const uint4* x0_row =
      (g < m) ? reinterpret_cast<const uint4*>(x + static_cast<int64_t>(g) * k)
              : nullptr;
  const uint4* x1_row = nullptr;
  if constexpr (M_GT_8) {
    if (g + 8 < m) {
      x1_row = reinterpret_cast<const uint4*>(
          x + static_cast<int64_t>(g + 8) * k);
    }
  }
  const uint4* w_row =
      (n0 + g < n && n0 + g < HC_DOWN_OUT_COLS)
          ? reinterpret_cast<const uint4*>(
                w_q_repacked + static_cast<int64_t>(n0 + g) * k)
          : nullptr;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (k == HC_STREAMS * HC_H) {
    const int cw0 = (k_start >> 4) + warp * 4 + t;
    const uint4 pt0 = load_vector<false>(w_row, cw0);
    const uint4 pt1 = load_vector<false>(w_row, cw0 + 32);
    const uint4 pt2 = load_vector<false>(w_row, cw0 + 64);
    const uint4 pt3 = load_vector<false>(w_row, cw0 + 96);
    const uint4 pt4 = load_vector<false>(w_row, cw0 + 128);

    const int cx0 = (k_start >> 3) + warp * 8 + t;
    hc_down_w8_mma_step64_repacked<M_GT_8>(acc, x0_row, x1_row, cx0, t, pt0);
    hc_down_w8_mma_step64_repacked<M_GT_8>(acc, x0_row, x1_row, cx0 + 64, t, pt1);
    hc_down_w8_mma_step64_repacked<M_GT_8>(acc, x0_row, x1_row, cx0 + 128, t, pt2);
    hc_down_w8_mma_step64_repacked<M_GT_8>(acc, x0_row, x1_row, cx0 + 192, t, pt3);
    hc_down_w8_mma_step64_repacked<M_GT_8>(acc, x0_row, x1_row, cx0 + 256, t, pt4);
  } else {
    for (int k_pos = k_start + warp * 64; k_pos < k_end; k_pos += 512) {
      const uint4 pt = load_vector<false>(w_row, (k_pos >> 4) + t);
      hc_down_w8_mma_step64_repacked<M_GT_8>(
          acc, x0_row, x1_row, (k_pos >> 3) + t, t, pt);
    }
  }

  splitk_reduce_and_store_hc_down<M_GT_8, true>(
      acc,
      w_scales,
      lowrank_out,
      injection_out,
      partials,
      split_counters,
      m,
      n,
      tile_x,
      n0,
      split,
      s_warp,
      s_is_last);
}

__device__ __forceinline__ void hc_down_v5_mma_step64_n24(
    float (&acc0)[4],
    float (&acc1)[4],
    float (&acc2)[4],
    const uint32_t* sx_base,
    int k_word,
    int t,
    uint4 pt0,
    uint4 pt1,
    uint4 pt2) {
  const uint32_t* sx = sx_base + k_word;
  uint32_t b0, b1;

  {
    const uint32_t a0 = sx[t];
    const uint32_t a2 = sx[t + 4];
    unpack_s8x4_to_bf16x2_fast(pt0.x, b0, b1);
    mma_m16n8k16_bf16(acc0, a0, 0u, a2, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt1.x, b0, b1);
    mma_m16n8k16_bf16(acc1, a0, 0u, a2, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt2.x, b0, b1);
    mma_m16n8k16_bf16(acc2, a0, 0u, a2, 0u, b0, b1);
  }
  {
    const uint32_t a0 = sx[t + 8];
    const uint32_t a2 = sx[t + 12];
    unpack_s8x4_to_bf16x2_fast(pt0.y, b0, b1);
    mma_m16n8k16_bf16(acc0, a0, 0u, a2, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt1.y, b0, b1);
    mma_m16n8k16_bf16(acc1, a0, 0u, a2, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt2.y, b0, b1);
    mma_m16n8k16_bf16(acc2, a0, 0u, a2, 0u, b0, b1);
  }
  {
    const uint32_t a0 = sx[t + 16];
    const uint32_t a2 = sx[t + 20];
    unpack_s8x4_to_bf16x2_fast(pt0.z, b0, b1);
    mma_m16n8k16_bf16(acc0, a0, 0u, a2, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt1.z, b0, b1);
    mma_m16n8k16_bf16(acc1, a0, 0u, a2, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt2.z, b0, b1);
    mma_m16n8k16_bf16(acc2, a0, 0u, a2, 0u, b0, b1);
  }
  {
    const uint32_t a0 = sx[t + 24];
    const uint32_t a2 = sx[t + 28];
    unpack_s8x4_to_bf16x2_fast(pt0.w, b0, b1);
    mma_m16n8k16_bf16(acc0, a0, 0u, a2, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt1.w, b0, b1);
    mma_m16n8k16_bf16(acc1, a0, 0u, a2, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt2.w, b0, b1);
    mma_m16n8k16_bf16(acc2, a0, 0u, a2, 0u, b0, b1);
  }
}

__device__ __forceinline__ void hc_up_v5_mma_step64_n16(
    float (&gate0)[4],
    float (&gate1)[4],
    const uint32_t* sr0_base,
    int k_step,
    int t,
    uint4 pt0,
    uint4 pt1) {
  const uint32_t* sr0 = sr0_base + k_step * 32;
  uint32_t b0, b1;

  {
    const uint32_t a0 = sr0[t];
    const uint32_t a2 = sr0[t + 4];
    unpack_s8x4_to_bf16x2_fast(pt0.x, b0, b1);
    mma_m16n8k16_bf16(gate0, a0, 0u, a2, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt1.x, b0, b1);
    mma_m16n8k16_bf16(gate1, a0, 0u, a2, 0u, b0, b1);
  }
  {
    const uint32_t a0 = sr0[t + 8];
    const uint32_t a2 = sr0[t + 12];
    unpack_s8x4_to_bf16x2_fast(pt0.y, b0, b1);
    mma_m16n8k16_bf16(gate0, a0, 0u, a2, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt1.y, b0, b1);
    mma_m16n8k16_bf16(gate1, a0, 0u, a2, 0u, b0, b1);
  }
  {
    const uint32_t a0 = sr0[t + 16];
    const uint32_t a2 = sr0[t + 20];
    unpack_s8x4_to_bf16x2_fast(pt0.z, b0, b1);
    mma_m16n8k16_bf16(gate0, a0, 0u, a2, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt1.z, b0, b1);
    mma_m16n8k16_bf16(gate1, a0, 0u, a2, 0u, b0, b1);
  }
  {
    const uint32_t a0 = sr0[t + 24];
    const uint32_t a2 = sr0[t + 28];
    unpack_s8x4_to_bf16x2_fast(pt0.w, b0, b1);
    mma_m16n8k16_bf16(gate0, a0, 0u, a2, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt1.w, b0, b1);
    mma_m16n8k16_bf16(gate1, a0, 0u, a2, 0u, b0, b1);
  }
}

__device__ __forceinline__ uint32_t reduce_hc_up_v5_pair(
    const float (&s_mix)[HC_STREAMS][HC_V5_MAX_M][HC_UP_V5_N_TILE],
    int r,
    int c) {
  const float sum0 =
      (s_mix[0][r][c] + s_mix[1][r][c]) + (s_mix[2][r][c] + s_mix[3][r][c]);
  const float sum1 = (s_mix[0][r][c + 1] + s_mix[1][r][c + 1]) +
                     (s_mix[2][r][c + 1] + s_mix[3][r][c + 1]);
  return pack_bf16x2_rn(sum0 * 0.25f, sum1 * 0.25f);
}

__device__ __forceinline__ uint4 load_x_vec_m64(
    const uint4* __restrict__ x4, int row, int m, int k_vec, int chunk) {
  if (row >= m) {
    return make_uint4(0u, 0u, 0u, 0u);
  }
  return __ldg(x4 + static_cast<int64_t>(row) * k_vec + chunk);
}

__device__ __forceinline__ void hc_down_w8_mma_tile_m64(
    float (&acc)[4],
    const uint4* __restrict__ x4,
    int m0,
    int m,
    int k_vec,
    int cx,
    int g,
    int t,
    uint32_t b0_lo,
    uint32_t b1_lo,
    uint32_t b0_hi,
    uint32_t b1_hi) {
  const uint4 a0 = transpose_words(load_x_vec_m64(x4, m0 + g, m, k_vec, cx), t);
  const uint4 a1 =
      (m0 + 8 < m)
          ? transpose_words(load_x_vec_m64(x4, m0 + 8 + g, m, k_vec, cx), t)
          : make_uint4(0u, 0u, 0u, 0u);
  mma_m16n8k16_bf16(acc, a0.x, a1.x, a0.y, a1.y, b0_lo, b1_lo);
  mma_m16n8k16_bf16(acc, a0.z, a1.z, a0.w, a1.w, b0_hi, b1_hi);
}

template <int NUM_TILES>
__device__ __forceinline__ void hc_down_w8_mma_step64_repacked_m64(
    float (&acc0)[4],
    float (&acc1)[4],
    float (&acc2)[4],
    float (&acc3)[4],
    const uint4* __restrict__ x4,
    int m,
    int k_vec,
    int cx0,
    int g,
    int t,
    uint4 pt) {
  {
    uint32_t bx0, bx1, by0, by1;
    unpack_s8x4_to_bf16x2_fast(pt.x, bx0, bx1);
    unpack_s8x4_to_bf16x2_fast(pt.y, by0, by1);
    hc_down_w8_mma_tile_m64(
        acc0, x4, 0, m, k_vec, cx0, g, t, bx0, bx1, by0, by1);
    if constexpr (NUM_TILES >= 2) {
      hc_down_w8_mma_tile_m64(
          acc1, x4, 16, m, k_vec, cx0, g, t, bx0, bx1, by0, by1);
    }
    if constexpr (NUM_TILES >= 3) {
      hc_down_w8_mma_tile_m64(
          acc2, x4, 32, m, k_vec, cx0, g, t, bx0, bx1, by0, by1);
    }
    if constexpr (NUM_TILES >= 4) {
      hc_down_w8_mma_tile_m64(
          acc3, x4, 48, m, k_vec, cx0, g, t, bx0, bx1, by0, by1);
    }
  }
  {
    const int cx1 = cx0 + 4;
    uint32_t bz0, bz1, bw0, bw1;
    unpack_s8x4_to_bf16x2_fast(pt.z, bz0, bz1);
    unpack_s8x4_to_bf16x2_fast(pt.w, bw0, bw1);
    hc_down_w8_mma_tile_m64(
        acc0, x4, 0, m, k_vec, cx1, g, t, bz0, bz1, bw0, bw1);
    if constexpr (NUM_TILES >= 2) {
      hc_down_w8_mma_tile_m64(
          acc1, x4, 16, m, k_vec, cx1, g, t, bz0, bz1, bw0, bw1);
    }
    if constexpr (NUM_TILES >= 3) {
      hc_down_w8_mma_tile_m64(
          acc2, x4, 32, m, k_vec, cx1, g, t, bz0, bz1, bw0, bw1);
    }
    if constexpr (NUM_TILES >= 4) {
      hc_down_w8_mma_tile_m64(
          acc3, x4, 48, m, k_vec, cx1, g, t, bz0, bz1, bw0, bw1);
    }
  }
}

__device__ __forceinline__ void store_hc_down_tile_partials(
    const float (&acc)[4],
    float* __restrict__ partials,
    int m0,
    int32_t m,
    int32_t n,
    int n0,
    int split,
    int tid,
    int warp,
    int g,
    int t,
    float (&s_warp)[8][HC_MAX_M][HC_DOWN_N_TILE]) {
  s_warp[warp][g][2 * t] = acc[0];
  s_warp[warp][g][2 * t + 1] = acc[1];
  s_warp[warp][g + 8][2 * t] = acc[2];
  s_warp[warp][g + 8][2 * t + 1] = acc[3];
  __syncthreads();

  const int m_tile = (m - m0 < HC_MAX_M) ? (m - m0) : HC_MAX_M;
  const int total_elems = m_tile * HC_DOWN_N_TILE;  // <= 16 * 8 = 128 < 256
  if (tid < total_elems) {
    const int r = tid >> 3;
    const int c = tid & 7;
    const int col = n0 + c;
    if (col < n && col < HC_DOWN_OUT_COLS) {
      const float sum =
          ((s_warp[0][r][c] + s_warp[1][r][c]) +
           (s_warp[2][r][c] + s_warp[3][r][c])) +
          ((s_warp[4][r][c] + s_warp[5][r][c]) +
           (s_warp[6][r][c] + s_warp[7][r][c]));
      partials[(static_cast<int64_t>(split) * m + (m0 + r)) * n + col] = sum;
    }
  }
}

template <int NUM_TILES>
__device__ __forceinline__ void run_hc_down_w8a16_repacked_fused_m64(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q_repacked,
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    float* __restrict__ partials,
    uint32_t* __restrict__ split_counters,
    int32_t m,
    int32_t n,
    int32_t k,
    int tile_x,
    int n0,
    int split,
    float (&s_warp)[8][HC_MAX_M][HC_DOWN_N_TILE],
    int& s_is_last) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int k_slice = k >> 2;
  const int k_start = split * k_slice;
  const int k_end = k_start + k_slice;
  const int k_vec = k >> 3;

  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  const uint4* w_row =
      (n0 + g < n && n0 + g < HC_DOWN_OUT_COLS)
          ? reinterpret_cast<const uint4*>(
                w_q_repacked + static_cast<int64_t>(n0 + g) * k)
          : nullptr;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (k == HC_STREAMS * HC_H) {
    // Load all 5 weight chunks ONCE from HBM and reuse across all NUM_TILES.
    const int cw0 = (k_start >> 4) + warp * 4 + t;
    const uint4 pt0 = load_vector<false>(w_row, cw0);
    const uint4 pt1 = load_vector<false>(w_row, cw0 + 32);
    const uint4 pt2 = load_vector<false>(w_row, cw0 + 64);
    const uint4 pt3 = load_vector<false>(w_row, cw0 + 96);
    const uint4 pt4 = load_vector<false>(w_row, cw0 + 128);

    const int cx0 = (k_start >> 3) + warp * 8 + t;
    constexpr int K_VEC_FULL = (HC_STREAMS * HC_H) >> 3;  // 1280
    hc_down_w8_mma_step64_repacked_m64<NUM_TILES>(
        acc0, acc1, acc2, acc3, x4, m, K_VEC_FULL, cx0, g, t, pt0);
    hc_down_w8_mma_step64_repacked_m64<NUM_TILES>(
        acc0, acc1, acc2, acc3, x4, m, K_VEC_FULL, cx0 + 64, g, t, pt1);
    hc_down_w8_mma_step64_repacked_m64<NUM_TILES>(
        acc0, acc1, acc2, acc3, x4, m, K_VEC_FULL, cx0 + 128, g, t, pt2);
    hc_down_w8_mma_step64_repacked_m64<NUM_TILES>(
        acc0, acc1, acc2, acc3, x4, m, K_VEC_FULL, cx0 + 192, g, t, pt3);
    hc_down_w8_mma_step64_repacked_m64<NUM_TILES>(
        acc0, acc1, acc2, acc3, x4, m, K_VEC_FULL, cx0 + 256, g, t, pt4);
  } else {
    for (int k_pos = k_start + warp * 64; k_pos < k_end; k_pos += 512) {
      const uint4 pt = load_vector<false>(w_row, (k_pos >> 4) + t);
      hc_down_w8_mma_step64_repacked_m64<NUM_TILES>(
          acc0, acc1, acc2, acc3, x4, m, k_vec, (k_pos >> 3) + t, g, t, pt);
    }
  }

  store_hc_down_tile_partials(
      acc0, partials, 0, m, n, n0, split, tid, warp, g, t, s_warp);
  if constexpr (NUM_TILES >= 2) {
    __syncthreads();
    store_hc_down_tile_partials(
        acc1, partials, 16, m, n, n0, split, tid, warp, g, t, s_warp);
  }
  if constexpr (NUM_TILES >= 3) {
    __syncthreads();
    store_hc_down_tile_partials(
        acc2, partials, 32, m, n, n0, split, tid, warp, g, t, s_warp);
  }
  if constexpr (NUM_TILES >= 4) {
    __syncthreads();
    store_hc_down_tile_partials(
        acc3, partials, 48, m, n, n0, split, tid, warp, g, t, s_warp);
  }

  // Publish this CTA's partial writes device-wide before signaling completion.
  __threadfence();
  __syncthreads();

  if (tid == 0) {
    const uint32_t prev = atomicAdd(&split_counters[tile_x], 1u);
    const bool is_last = (prev == static_cast<uint32_t>(HC_SPLIT_K - 1));
    if (is_last) {
      // Safe self-clean for CUDA Graph replay: all 4 CTAs of tile_x have
      // already finished atomicAdd before prev == 3 is observed, and CUDA
      // stream ordering prevents the next grid from starting until we exit.
      atomicExch(&split_counters[tile_x], 0u);
    }
    s_is_last = is_last ? 1 : 0;
  }
  __syncthreads();

  if (!s_is_last) {
    return;
  }

  const int total_elems = m * HC_DOWN_N_TILE;  // <= 64 * 8 = 512 (<= 2 iters)
  for (int idx = tid; idx < total_elems; idx += 256) {
    const int r = idx >> 3;
    const int c = idx & 7;
    const int col = n0 + c;
    if (col < n && col < HC_DOWN_OUT_COLS) {
      const int64_t split_stride = static_cast<int64_t>(m) * n;
      const int64_t base = static_cast<int64_t>(r) * n + col;
      // Bypass L1 via __ldcg to guarantee reading L2-published partials.
      const float p0 = __ldcg(partials + base);
      const float p1 = __ldcg(partials + split_stride + base);
      const float p2 = __ldcg(partials + 2 * split_stride + base);
      const float p3 = __ldcg(partials + 3 * split_stride + base);
      // Fixed deterministic accumulation order 0..3 regardless of arrival order.
      const float sum = (((p0 + p1) + p2) + p3) * __ldg(w_scales + col);
      const __nv_bfloat16 projected = __float2bfloat16_rn(sum);
      if (col < HC_R) {
        const float scaled = __bfloat162float(projected) * 0.25f;
        lowrank_out[static_cast<int64_t>(r) * HC_R + col] =
            __float2bfloat16_rn(scaled * sigmoid_f32(scaled));
      } else if (injection_out != nullptr) {
        injection_out[static_cast<int64_t>(r) * HC_STREAMS + (col - HC_R)] =
            projected;
      }
    }
  }
}

}  // namespace

// 1. Fused HC stream combine + Gemma RMSNorm (unchanged from Q5c).
// Grid: (tokens, 4, 1), Block: (256, 1, 1).
// Each CTA handles one (token, stream) row of H = 2560 BF16 (320 uint4 vectors).
extern "C" __global__ __launch_bounds__(256) void hc_combine_norm_cuda(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ block,
    const __nv_bfloat16* __restrict__ injection,
    const int32_t* __restrict__ has_pending,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ combined_out,
    __nv_bfloat16* __restrict__ normed_out,
    int32_t combine,
    float eps,
    int32_t tokens) {
  if (tokens <= 0) {
    return;
  }
  const int token = static_cast<int>(blockIdx.x);
  const int stream = static_cast<int>(blockIdx.y);
  if (token >= tokens || stream >= HC_STREAMS) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  constexpr int VEC_PER_ROW = HC_H / 8;  // 320
  const int64_t row_vec =
      static_cast<int64_t>(token * HC_STREAMS + stream) * VEC_PER_ROW;
  const uint4* streams4 = reinterpret_cast<const uint4*>(streams) + row_vec;
  const uint4* weight4 =
      reinterpret_cast<const uint4*>(weight) + static_cast<int64_t>(stream) * VEC_PER_ROW;
  uint4* normed4 = reinterpret_cast<uint4*>(normed_out) + row_vec;

  uint4 c0 = streams4[tid];
  uint4 c1 = (tid < 64) ? streams4[tid + 256] : make_uint4(0u, 0u, 0u, 0u);

  if (combine != 0) {
    if (has_pending[token] != 0) {
      const float inj =
          __bfloat162float(injection[static_cast<int64_t>(token) * HC_STREAMS + stream]);
      const float inj_w = __fmul_rn(2.0f, sigmoid_f32(inj * 0.25f));
      const uint4* block4 =
          reinterpret_cast<const uint4*>(block) + static_cast<int64_t>(token) * VEC_PER_ROW;
      c0 = combine_vec_bf16(c0, block4[tid], inj_w);
      if (tid < 64) {
        c1 = combine_vec_bf16(c1, block4[tid + 256], inj_w);
      }
    }
    uint4* combined4 = reinterpret_cast<uint4*>(combined_out) + row_vec;
    combined4[tid] = c0;
    if (tid < 64) {
      combined4[tid + 256] = c1;
    }
  }

  float sq = vec_sum_sq(c0);
  if (tid < 64) {
    sq += vec_sum_sq(c1);
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, offset);
  }

  __shared__ float warp_sums[8];
  if (lane == 0) {
    warp_sums[warp] = sq;
  }
  __syncthreads();

  const float total_sq =
      ((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])) +
      ((warp_sums[4] + warp_sums[5]) + (warp_sums[6] + warp_sums[7]));
  const float mean_sq = __fadd_rn(__fdiv_rn(total_sq, static_cast<float>(HC_H)), eps);
  const float scale = __fdiv_rn(1.0f, sqrtf(mean_sq));

  normed4[tid] = norm_vec_bf16(c0, weight4[tid], scale);
  if (tid < 64) {
    normed4[tid + 256] = norm_vec_bf16(c1, weight4[tid + 256], scale);
  }
}

// 2. Single-launch self-cleaning split-K=4 Tensor-Core BF16 hc_down GEMM +
//    lowrank SiLU(x/4) + injection extract.
// X[M, K] @ W[N, K]^T -> lowrank_out[M, 320], injection_out[M, 4] (when n > 320).
// Grid: (cdiv(N, 8), 4, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void hc_down_bf16_fused_cuda(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    float* __restrict__ partials,
    uint32_t* __restrict__ split_counters,
    int32_t m,
    int32_t n,
    int32_t k) {
  if (m <= 0 || m > HC_MAX_M || n <= 0 || k <= 0 || (k & 63) != 0) {
    return;
  }
  const int tile_x = static_cast<int>(blockIdx.x);
  const int n0 = tile_x * HC_DOWN_N_TILE;
  const int split = static_cast<int>(blockIdx.y);
  if (n0 >= n || n0 >= HC_DOWN_OUT_COLS || split >= HC_SPLIT_K) {
    return;
  }

  alignas(16) __shared__ float s_warp[8][HC_MAX_M][HC_DOWN_N_TILE];
  __shared__ int s_is_last;

  if (m > 8) {
    run_hc_down_bf16_fused<true>(
        x, w, lowrank_out, injection_out, partials, split_counters,
        m, n, k, tile_x, n0, split, s_warp, s_is_last);
  } else {
    run_hc_down_bf16_fused<false>(
        x, w, lowrank_out, injection_out, partials, split_counters,
        m, n, k, tile_x, n0, split, s_warp, s_is_last);
  }
}

// 3. Single-launch self-cleaning split-K=4 Tensor-Core W8A16 hc_down GEMM +
//    lowrank SiLU(x/4) + injection extract.
// X[M, K] @ (W_q[N, K] * scales[N])^T -> lowrank_out[M, 320], injection_out[M, 4].
// Grid: (cdiv(N, 8), 4, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void hc_down_w8a16_fused_cuda(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    float* __restrict__ partials,
    uint32_t* __restrict__ split_counters,
    int32_t m,
    int32_t n,
    int32_t k) {
  if (m <= 0 || m > HC_MAX_M || n <= 0 || k <= 0 || (k & 63) != 0) {
    return;
  }
  const int tile_x = static_cast<int>(blockIdx.x);
  const int n0 = tile_x * HC_DOWN_N_TILE;
  const int split = static_cast<int>(blockIdx.y);
  if (n0 >= n || n0 >= HC_DOWN_OUT_COLS || split >= HC_SPLIT_K) {
    return;
  }

  alignas(16) __shared__ float s_warp[8][HC_MAX_M][HC_DOWN_N_TILE];
  __shared__ int s_is_last;

  if (m > 8) {
    run_hc_down_w8a16_fused<true>(
        x, w_q, w_scales, lowrank_out, injection_out, partials, split_counters,
        m, n, k, tile_x, n0, split, s_warp, s_is_last);
  } else {
    run_hc_down_w8a16_fused<false>(
        x, w_q, w_scales, lowrank_out, injection_out, partials, split_counters,
        m, n, k, tile_x, n0, split, s_warp, s_is_last);
  }
}

// 4. Fused Tensor-Core BF16 hc_up (lowrank[M, 320] @ W_up[10240, 320]^T) +
//    hc_gated_mix_chunks.
// Grid: (cdiv(2560, 8), 1, 1) = (320, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void hc_up_gated_mix_bf16_cuda(
    const __nv_bfloat16* __restrict__ lowrank,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ out,
    int32_t m) {
  if (m <= 0 || m > HC_MAX_M) {
    return;
  }
  const int h0 = static_cast<int>(blockIdx.x) * HC_UP_N_TILE;
  if (h0 >= HC_H) {
    return;
  }

  alignas(16) __shared__ __nv_bfloat16 s_lowrank[HC_MAX_M][HC_UP_SMEM_STRIDE];
  alignas(16) __shared__ float s_mix[HC_STREAMS][HC_MAX_M][HC_UP_N_TILE];

  const int tid = static_cast<int>(threadIdx.x);
  const uint4* lowrank4 = reinterpret_cast<const uint4*>(lowrank);
  const int total_vecs = m * HC_R_VEC8;
  for (int idx = tid; idx < total_vecs; idx += 128) {
    const int row = idx / HC_R_VEC8;
    const int col_vec = idx - row * HC_R_VEC8;
    reinterpret_cast<uint4*>(s_lowrank[row])[col_vec] = __ldg(lowrank4 + idx);
  }

  const int s = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int w_row = s * HC_H + h0 + g;
  const uint4* wr =
      reinterpret_cast<const uint4*>(w_up + static_cast<int64_t>(w_row) * HC_R);

  // Issue first 5 HBM weight loads before __syncthreads() to hide smem barrier.
  const uint4 w0 = wr[t];
  const uint4 w1 = wr[t + 4];
  const uint4 w2 = wr[t + 8];
  const uint4 w3 = wr[t + 12];
  const uint4 w4 = wr[t + 16];
  __syncthreads();

  if (m > 8) {
    run_hc_up_bf16_stream<true>(
        s_lowrank, wr, normed, s_mix, m, s, h0, g, t, w0, w1, w2, w3, w4);
  } else {
    run_hc_up_bf16_stream<false>(
        s_lowrank, wr, normed, s_mix, m, s, h0, g, t, w0, w1, w2, w3, w4);
  }

  __syncthreads();
  const int total_out = m * HC_UP_N_TILE;
  if (tid < total_out) {
    const int r = tid >> 3;
    const int g_out = tid & 7;
    const float sum =
        (s_mix[0][r][g_out] + s_mix[1][r][g_out]) +
        (s_mix[2][r][g_out] + s_mix[3][r][g_out]);
    out[static_cast<int64_t>(r) * HC_H + h0 + g_out] =
        __float2bfloat16_rn(sum * 0.25f);
  }
}

// 5. Fused Tensor-Core W8A16 hc_up (lowrank[M, 320] @ (W_up_q[10240, 320] * scales)^T)
//    + hc_gated_mix_chunks.
// Grid: (cdiv(2560, 8), 1, 1) = (320, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void hc_up_gated_mix_w8a16_cuda(
    const __nv_bfloat16* __restrict__ lowrank,
    const int8_t* __restrict__ w_up_q,
    const float* __restrict__ w_up_scales,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ out,
    int32_t m) {
  if (m <= 0 || m > HC_MAX_M) {
    return;
  }
  const int h0 = static_cast<int>(blockIdx.x) * HC_UP_N_TILE;
  if (h0 >= HC_H) {
    return;
  }

  alignas(16) __shared__ __nv_bfloat16 s_lowrank[HC_MAX_M][HC_UP_SMEM_STRIDE];
  alignas(16) __shared__ float s_mix[HC_STREAMS][HC_MAX_M][HC_UP_N_TILE];

  const int tid = static_cast<int>(threadIdx.x);
  const uint4* lowrank4 = reinterpret_cast<const uint4*>(lowrank);
  const int total_vecs = m * HC_R_VEC8;
  for (int idx = tid; idx < total_vecs; idx += 128) {
    const int row = idx / HC_R_VEC8;
    const int col_vec = idx - row * HC_R_VEC8;
    reinterpret_cast<uint4*>(s_lowrank[row])[col_vec] = __ldg(lowrank4 + idx);
  }

  const int s = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int w_row = s * HC_H + h0 + g;
  const uint4* wr =
      reinterpret_cast<const uint4*>(w_up_q + static_cast<int64_t>(w_row) * HC_R);

  // Issue all 5 HBM LDG.E.128 weight loads upfront before __syncthreads().
  const uint4 wq0 = wr[t];
  const uint4 wq1 = wr[t + 4];
  const uint4 wq2 = wr[t + 8];
  const uint4 wq3 = wr[t + 12];
  const uint4 wq4 = wr[t + 16];
  __syncthreads();

  if (m > 8) {
    run_hc_up_w8a16_stream<true>(
        s_lowrank, w_up_scales, normed, s_mix, m, s, h0, g, t, wq0, wq1, wq2, wq3, wq4);
  } else {
    run_hc_up_w8a16_stream<false>(
        s_lowrank, w_up_scales, normed, s_mix, m, s, h0, g, t, wq0, wq1, wq2, wq3, wq4);
  }

  __syncthreads();
  const int total_out = m * HC_UP_N_TILE;
  if (tid < total_out) {
    const int r = tid >> 3;
    const int g_out = tid & 7;
    const float sum =
        (s_mix[0][r][g_out] + s_mix[1][r][g_out]) +
        (s_mix[2][r][g_out] + s_mix[3][r][g_out]);
    out[static_cast<int64_t>(r) * HC_H + h0 + g_out] =
        __float2bfloat16_rn(sum * 0.25f);
  }
}

// 6. One-time load-time bijection repack of row-major W_up_q[10240, 320] int8
//    into MMA-ready layout (exact 3,276,800 B -> 3,276,800 B, 0 B extra VRAM).
// Grid: (cdiv(2560, 8), 1, 1) = (320, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void hc_up_repack_w8a16_cuda(
    const int8_t* __restrict__ w_up_q,
    int8_t* __restrict__ w_up_q_repacked) {
  const int h0 = static_cast<int>(blockIdx.x) * HC_UP_N_TILE;
  if (h0 >= HC_H) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int s = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int w_row = s * HC_H + h0 + g;
  const int64_t row_off = static_cast<int64_t>(w_row) * HC_R;
  const uint4* wr = reinterpret_cast<const uint4*>(w_up_q + row_off);
  uint4* out_wr = reinterpret_cast<uint4*>(w_up_q_repacked + row_off);

#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const uint4 wq = wr[t + k * 4];
    const uint4 pt = permute_s8x16_for_mma(wq, t);
    out_wr[t + k * 4] = pt;
  }
}

// 7. Fused Tensor-Core W8A16 hc_up on pre-repacked W_up_q_repacked[10240, 320]
//    + hc_gated_mix_chunks (Wave Q26-up; bit-exact with hc_up_gated_mix_w8a16_cuda).
// Grid: (cdiv(2560, 8), 1, 1) = (320, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void hc_up_gated_mix_w8a16_repacked_cuda(
    const __nv_bfloat16* __restrict__ lowrank,
    const int8_t* __restrict__ w_up_q_repacked,
    const float* __restrict__ w_up_scales,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ out,
    int32_t m) {
  if (m <= 0 || m > HC_MAX_M) {
    return;
  }
  const int h0 = static_cast<int>(blockIdx.x) * HC_UP_N_TILE;
  if (h0 >= HC_H) {
    return;
  }

  alignas(16) __shared__ __nv_bfloat16 s_lowrank[HC_MAX_M][HC_UP_SMEM_STRIDE];
  alignas(16) __shared__ float s_mix[HC_STREAMS][HC_MAX_M][HC_UP_N_TILE];

  const int tid = static_cast<int>(threadIdx.x);
  const uint4* lowrank4 = reinterpret_cast<const uint4*>(lowrank);
  const int total_vecs = m * HC_R_VEC8;
  for (int idx = tid; idx < total_vecs; idx += 128) {
    const int row = idx / HC_R_VEC8;
    const int col_vec = idx - row * HC_R_VEC8;
    reinterpret_cast<uint4*>(s_lowrank[row])[col_vec] = __ldg(lowrank4 + idx);
  }

  const int s = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int w_row = s * HC_H + h0 + g;
  const uint4* wr = reinterpret_cast<const uint4*>(
      w_up_q_repacked + static_cast<int64_t>(w_row) * HC_R);

  // Issue all 5 HBM LDG.E.128 pre-repacked weight loads upfront before __syncthreads().
  const uint4 pt0 = wr[t];
  const uint4 pt1 = wr[t + 4];
  const uint4 pt2 = wr[t + 8];
  const uint4 pt3 = wr[t + 12];
  const uint4 pt4 = wr[t + 16];
  __syncthreads();

  if (m > 8) {
    run_hc_up_w8a16_repacked_stream<true>(
        s_lowrank, w_up_scales, normed, s_mix, m, s, h0, g, t, pt0, pt1, pt2, pt3, pt4);
  } else {
    run_hc_up_w8a16_repacked_stream<false>(
        s_lowrank, w_up_scales, normed, s_mix, m, s, h0, g, t, pt0, pt1, pt2, pt3, pt4);
  }

  __syncthreads();
  const int total_out = m * HC_UP_N_TILE;
  if (tid < total_out) {
    const int r = tid >> 3;
    const int g_out = tid & 7;
    const float sum =
        (s_mix[0][r][g_out] + s_mix[1][r][g_out]) +
        (s_mix[2][r][g_out] + s_mix[3][r][g_out]);
    out[static_cast<int64_t>(r) * HC_H + h0 + g_out] =
        __float2bfloat16_rn(sum * 0.25f);
  }
}

// 8. Wave D6 (Q46) v5: true in-place load-time bijection repack of row-major
//    W_down_q[N, K] int8 (N in {320, 324, 336}, K % 64 == 0) into SM80
//    m16n8k16 MMA lane order (0 B transient and 0 B steady-state extra VRAM).
// Grid: (cdiv(N, 8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void hc_repack_down_w8a16_cuda(
    int8_t* __restrict__ w_down_q,
    int32_t n,
    int32_t k) {
  if (n <= 0 || k <= 0 || (k & 63) != 0) {
    return;
  }
  const int n0 = static_cast<int>(blockIdx.x) * HC_DOWN_N_TILE;
  if (n0 >= n) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int row = n0 + g;
  uint4* row4 =
      (row < n)
          ? reinterpret_cast<uint4*>(w_down_q + static_cast<int64_t>(row) * k)
          : nullptr;
  const int num_chunks64 = k >> 6;
  for (int blk = warp; blk < num_chunks64; blk += 8) {
    const int vec_idx = blk * 4 + t;
    const uint4 wq =
        (row4 != nullptr) ? row4[vec_idx] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 pt = permute_s8x16_for_mma(wq, t);
    __syncwarp(0xffffffffu);
    if (row4 != nullptr) {
      row4[vec_idx] = pt;
    }
  }
}

// 9. Wave D6 (Q46) v5: zero-grid-sync stream-fused combine_norm + W8A16
//    repacked hc_down GEMM + lowrank SiLU(x/4) + injection extract for M <= 8.
//    Exploits HC_SPLIT_K = 4 == 4 independent 2560-wide HC streams; only
//    tile_x == 0 writes combined_out (when combine != 0) and normed_out.
//    Callers MUST NOT alias `injection` (input) with `injection_out` (output)
//    when combine != 0 and n > 320; runtime stages `injection_out` in the
//    unused upper half of `partials` and copies it in `hc_up_v5`.
// Grid: (cdiv(N, 24), 4, 1) = (14, 4, 1) = 56 CTAs (1 wave on 74 SMs).
// Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void hc_combine_norm_down_w8a16_repacked_m8_cuda(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ block,
    const __nv_bfloat16* __restrict__ injection,
    const int32_t* __restrict__ has_pending,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ combined_out,
    __nv_bfloat16* __restrict__ normed_out,
    const int8_t* __restrict__ w_down_q_repacked,
    const float* __restrict__ w_down_scales,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    float* __restrict__ partials,
    uint32_t* __restrict__ split_counters,
    int32_t combine,
    float eps,
    int32_t m,
    int32_t n) {
  if (m <= 0 || m > HC_V5_MAX_M || n <= 0) {
    return;
  }
  const int tile_x = static_cast<int>(blockIdx.x);
  const int n0 = tile_x * HC_DOWN_V5_N_TILE;
  const int s = static_cast<int>(blockIdx.y);
  if (n0 >= n || n0 >= HC_DOWN_OUT_COLS || s >= HC_STREAMS) {
    return;
  }

  union SharedStorage {
    uint32_t s_x[HC_V5_MAX_M][HC_DOWN_V5_SMEM_WORDS];
    float s_warp[8][HC_V5_MAX_M][HC_DOWN_V5_N_TILE];
  };
  alignas(16) __shared__ SharedStorage smem;
  __shared__ float s_warp_sums[HC_V5_MAX_M][8];
  __shared__ int s_is_last;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  constexpr int VEC_PER_ROW = HC_H / 8;  // 320
  const uint4* weight4 = reinterpret_cast<const uint4*>(norm_weight) +
                         static_cast<int64_t>(s) * VEC_PER_ROW;
  const uint4 w0 = __ldg(weight4 + tid);
  const uint4 w1 =
      (tid < 64) ? __ldg(weight4 + tid + 256) : make_uint4(0u, 0u, 0u, 0u);

  // Prologue: fuse combine (optional) + Gemma RMSNorm of stream s for all M
  // rows directly into padded smem.s_x[0..M-1]. Only tile_x == 0 writes
  // combined_out and normed_out to global memory.
  for (int r = 0; r < m; ++r) {
    const int64_t row_vec =
        static_cast<int64_t>(r * HC_STREAMS + s) * VEC_PER_ROW;
    const uint4* streams4 = reinterpret_cast<const uint4*>(streams) + row_vec;
    uint4 c0 = __ldg(streams4 + tid);
    uint4 c1 =
        (tid < 64) ? __ldg(streams4 + tid + 256) : make_uint4(0u, 0u, 0u, 0u);

    if (combine != 0) {
      if (__ldg(has_pending + r) != 0) {
        const float inj = __bfloat162float(
            __ldg(injection + static_cast<int64_t>(r) * HC_STREAMS + s));
        const float inj_w = __fmul_rn(2.0f, sigmoid_f32(inj * 0.25f));
        const uint4* block4 = reinterpret_cast<const uint4*>(block) +
                              static_cast<int64_t>(r) * VEC_PER_ROW;
        c0 = combine_vec_bf16(c0, __ldg(block4 + tid), inj_w);
        if (tid < 64) {
          c1 = combine_vec_bf16(c1, __ldg(block4 + tid + 256), inj_w);
        }
      }
      if (tile_x == 0 && combined_out != nullptr) {
        uint4* combined4 = reinterpret_cast<uint4*>(combined_out) + row_vec;
        combined4[tid] = c0;
        if (tid < 64) {
          combined4[tid + 256] = c1;
        }
      }
    }

    float sq = vec_sum_sq(c0);
    if (tid < 64) {
      sq += vec_sum_sq(c1);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, offset);
    }
    if (lane == 0) {
      s_warp_sums[r][warp] = sq;
    }
    __syncthreads();

    const float total_sq =
        ((s_warp_sums[r][0] + s_warp_sums[r][1]) +
         (s_warp_sums[r][2] + s_warp_sums[r][3])) +
        ((s_warp_sums[r][4] + s_warp_sums[r][5]) +
         (s_warp_sums[r][6] + s_warp_sums[r][7]));
    const float mean_sq =
        __fadd_rn(__fdiv_rn(total_sq, static_cast<float>(HC_H)), eps);
    const float scale = __fdiv_rn(1.0f, sqrtf(mean_sq));

    const uint4 n0_vec = norm_vec_bf16(c0, w0, scale);
    uint4* sx_row4 = reinterpret_cast<uint4*>(smem.s_x[r]);
    sx_row4[tid] = n0_vec;
    uint4 n1_vec = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 64) {
      n1_vec = norm_vec_bf16(c1, w1, scale);
      sx_row4[tid + 256] = n1_vec;
    }
    if (tile_x == 0 && normed_out != nullptr) {
      uint4* normed4 = reinterpret_cast<uint4*>(normed_out) + row_vec;
      normed4[tid] = n0_vec;
      if (tid < 64) {
        normed4[tid + 256] = n1_vec;
      }
    }
  }

  const int n_eff = (n < HC_DOWN_OUT_COLS) ? n : HC_DOWN_OUT_COLS;
  constexpr int K_FULL = HC_STREAMS * HC_H;  // 10240
  const uint4* w_row0 =
      (n0 + g < n_eff)
          ? reinterpret_cast<const uint4*>(
                w_down_q_repacked + static_cast<int64_t>(n0 + g) * K_FULL)
          : nullptr;
  const uint4* w_row1 =
      (n0 + 8 + g < n_eff)
          ? reinterpret_cast<const uint4*>(
                w_down_q_repacked + static_cast<int64_t>(n0 + 8 + g) * K_FULL)
          : nullptr;
  const uint4* w_row2 =
      (n0 + 16 + g < n_eff)
          ? reinterpret_cast<const uint4*>(
                w_down_q_repacked + static_cast<int64_t>(n0 + 16 + g) * K_FULL)
          : nullptr;

  // Issue steps 0 and 1 (6 LDG.E.128 loads/lane = 96 B in flight) before the
  // smem barrier to overlap HBM weight fetch with the prologue sync.
  const int cw0 = s * 160 + warp * 4 + t;
  uint4 cur0 = load_vector<false>(w_row0, cw0);
  uint4 cur1 = load_vector<false>(w_row1, cw0);
  uint4 cur2 = load_vector<false>(w_row2, cw0);
  uint4 nxt0 = load_vector<false>(w_row0, cw0 + 32);
  uint4 nxt1 = load_vector<false>(w_row1, cw0 + 32);
  uint4 nxt2 = load_vector<false>(w_row2, cw0 + 32);
  __syncthreads();

  const int r0 = (g < m) ? g : 0;
  const uint32_t* sx_base = smem.s_x[r0];
  const int kw0 = warp * 32;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  // 5 exact K=64 steps/warp across k_slice = 2560 (2-step double-buffered MLP).
  hc_down_v5_mma_step64_n24(
      acc0, acc1, acc2, sx_base, kw0, t, cur0, cur1, cur2);
  cur0 = load_vector<false>(w_row0, cw0 + 64);
  cur1 = load_vector<false>(w_row1, cw0 + 64);
  cur2 = load_vector<false>(w_row2, cw0 + 64);

  hc_down_v5_mma_step64_n24(
      acc0, acc1, acc2, sx_base, kw0 + 256, t, nxt0, nxt1, nxt2);
  nxt0 = load_vector<false>(w_row0, cw0 + 96);
  nxt1 = load_vector<false>(w_row1, cw0 + 96);
  nxt2 = load_vector<false>(w_row2, cw0 + 96);

  hc_down_v5_mma_step64_n24(
      acc0, acc1, acc2, sx_base, kw0 + 512, t, cur0, cur1, cur2);
  cur0 = load_vector<false>(w_row0, cw0 + 128);
  cur1 = load_vector<false>(w_row1, cw0 + 128);
  cur2 = load_vector<false>(w_row2, cw0 + 128);

  hc_down_v5_mma_step64_n24(
      acc0, acc1, acc2, sx_base, kw0 + 768, t, nxt0, nxt1, nxt2);
  hc_down_v5_mma_step64_n24(
      acc0, acc1, acc2, sx_base, kw0 + 1024, t, cur0, cur1, cur2);

  // All warps must finish reading smem.s_x before reusing the union for s_warp.
  __syncthreads();

  smem.s_warp[warp][g][2 * t] = acc0[0];
  smem.s_warp[warp][g][2 * t + 1] = acc0[1];
  smem.s_warp[warp][g][8 + 2 * t] = acc1[0];
  smem.s_warp[warp][g][8 + 2 * t + 1] = acc1[1];
  smem.s_warp[warp][g][16 + 2 * t] = acc2[0];
  smem.s_warp[warp][g][16 + 2 * t + 1] = acc2[1];
  __syncthreads();

  const int total_elems = m * HC_DOWN_V5_N_TILE;  // <= 8 * 24 = 192 < 256
  if (tid < total_elems) {
    const int r = tid / HC_DOWN_V5_N_TILE;
    const int c = tid - r * HC_DOWN_V5_N_TILE;
    const int col = n0 + c;
    if (col < n_eff) {
      const float sum =
          ((smem.s_warp[0][r][c] + smem.s_warp[1][r][c]) +
           (smem.s_warp[2][r][c] + smem.s_warp[3][r][c])) +
          ((smem.s_warp[4][r][c] + smem.s_warp[5][r][c]) +
           (smem.s_warp[6][r][c] + smem.s_warp[7][r][c]));
      partials[(static_cast<int64_t>(s) * m + r) * n + col] = sum;
    }
  }

  __threadfence();
  __syncthreads();

  if (tid == 0) {
    const uint32_t prev = atomicAdd(&split_counters[tile_x], 1u);
    const bool is_last = (prev == static_cast<uint32_t>(HC_SPLIT_K - 1));
    if (is_last) {
      atomicExch(&split_counters[tile_x], 0u);
    }
    s_is_last = is_last ? 1 : 0;
  }
  __syncthreads();

  if (!s_is_last) {
    return;
  }

  if (tid < total_elems) {
    const int r = tid / HC_DOWN_V5_N_TILE;
    const int c = tid - r * HC_DOWN_V5_N_TILE;
    const int col = n0 + c;
    if (col < n_eff) {
      const int64_t split_stride = static_cast<int64_t>(m) * n;
      const int64_t base = static_cast<int64_t>(r) * n + col;
      const float p0 = __ldcg(partials + base);
      const float p1 = __ldcg(partials + split_stride + base);
      const float p2 = __ldcg(partials + 2 * split_stride + base);
      const float p3 = __ldcg(partials + 3 * split_stride + base);
      const float sum = (((p0 + p1) + p2) + p3) * __ldg(w_down_scales + col);
      const __nv_bfloat16 projected = __float2bfloat16_rn(sum);
      if (col < HC_R) {
        const float scaled = __bfloat162float(projected) * 0.25f;
        lowrank_out[static_cast<int64_t>(r) * HC_R + col] =
            __float2bfloat16_rn(scaled * sigmoid_f32(scaled));
      } else if (injection_out != nullptr) {
        injection_out[static_cast<int64_t>(r) * HC_STREAMS + (col - HC_R)] =
            projected;
      }
    }
  }
}

// 10. Wave D6 (Q46) v5: M <= 16 W8A16 repacked hc_down GEMM + epilogue
//     fallback for 8 < M <= 16 when W_down_q is repacked in-place.
//     Requires k % 256 == 0 (k_slice % 64 == 0). Bit-exact with
//     hc_down_w8a16_fused_cuda.
// Grid: (cdiv(N, 8), 4, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void hc_down_w8a16_repacked_fused_cuda(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q_repacked,
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    float* __restrict__ partials,
    uint32_t* __restrict__ split_counters,
    int32_t m,
    int32_t n,
    int32_t k) {
  if (m <= 0 || m > HC_MAX_M || n <= 0 || k <= 0 || (k & 255) != 0) {
    return;
  }
  const int tile_x = static_cast<int>(blockIdx.x);
  const int n0 = tile_x * HC_DOWN_N_TILE;
  const int split = static_cast<int>(blockIdx.y);
  if (n0 >= n || n0 >= HC_DOWN_OUT_COLS || split >= HC_SPLIT_K) {
    return;
  }

  alignas(16) __shared__ float s_warp[8][HC_MAX_M][HC_DOWN_N_TILE];
  __shared__ int s_is_last;

  if (m > 8) {
    run_hc_down_w8a16_repacked_fused<true>(
        x, w_q_repacked, w_scales, lowrank_out, injection_out, partials,
        split_counters, m, n, k, tile_x, n0, split, s_warp, s_is_last);
  } else {
    run_hc_down_w8a16_repacked_fused<false>(
        x, w_q_repacked, w_scales, lowrank_out, injection_out, partials,
        split_counters, m, n, k, tile_x, n0, split, s_warp, s_is_last);
  }
}

// 11. Wave D6 (Q46) v5: specialized M <= 8 W8A16 repacked hc_up +
//     hc_gated_mix_chunks with N_TILE = 16 (160 CTAs -> 2x fewer s_lowrank
//     copies), 7.1 KiB smem, 16 B uint4 normed loads (overlapped with final
//     MMAs + warp shuffle), and 16 B uint4 out stores. Optional CTA 0 copy
//     from `staged_injection` to `injection_out` completes the race-free v5
//     handoff with 0 extra launches and 0 B extra VRAM.
// Grid: (cdiv(2560, 16), 1, 1) = (160, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void hc_up_gated_mix_w8a16_repacked_m8_cuda(
    const __nv_bfloat16* __restrict__ lowrank,
    const int8_t* __restrict__ w_up_q_repacked,
    const float* __restrict__ w_up_scales,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ staged_injection,
    __nv_bfloat16* __restrict__ injection_out,
    int32_t m) {
  if (m <= 0 || m > HC_V5_MAX_M) {
    return;
  }
  const int h0 = static_cast<int>(blockIdx.x) * HC_UP_V5_N_TILE;
  if (h0 >= HC_H) {
    return;
  }

  alignas(16) __shared__ __nv_bfloat16 s_lowrank[HC_V5_MAX_M][HC_UP_SMEM_STRIDE];
  alignas(16) __shared__ float s_mix[HC_STREAMS][HC_V5_MAX_M][HC_UP_V5_N_TILE];

  const int tid = static_cast<int>(threadIdx.x);
  if (blockIdx.x == 0 && staged_injection != nullptr &&
      injection_out != nullptr) {
    const int inj_elems = m * HC_STREAMS;
    if (tid < inj_elems) {
      injection_out[tid] = __ldg(staged_injection + tid);
    }
  }

  const uint4* lowrank4 = reinterpret_cast<const uint4*>(lowrank);
  const int total_vecs = m * HC_R_VEC8;  // <= 8 * 40 = 320
  for (int idx = tid; idx < total_vecs; idx += 128) {
    const int row = idx / HC_R_VEC8;
    const int col_vec = idx - row * HC_R_VEC8;
    reinterpret_cast<uint4*>(s_lowrank[row])[col_vec] = __ldg(lowrank4 + idx);
  }

  const int s = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint4* wr0 = reinterpret_cast<const uint4*>(
      w_up_q_repacked + static_cast<int64_t>(s * HC_H + h0 + g) * HC_R);
  const uint4* wr1 = reinterpret_cast<const uint4*>(
      w_up_q_repacked + static_cast<int64_t>(s * HC_H + h0 + 8 + g) * HC_R);

  // Double-buffered weight loads: issue steps 0 and 1 (4 uint4/lane) upfront
  // before __syncthreads() to hide the smem barrier latency.
  uint4 cur0 = wr0[t];
  uint4 cur1 = wr1[t];
  uint4 nxt0 = wr0[t + 4];
  uint4 nxt1 = wr1[t + 4];
  __syncthreads();

  const int r0 = (g < m) ? g : 0;
  const uint32_t* sr0_base = reinterpret_cast<const uint32_t*>(s_lowrank[r0]);

  float gate0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float gate1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  hc_up_v5_mma_step64_n16(gate0, gate1, sr0_base, 0, t, cur0, cur1);
  cur0 = wr0[t + 8];
  cur1 = wr1[t + 8];

  hc_up_v5_mma_step64_n16(gate0, gate1, sr0_base, 1, t, nxt0, nxt1);
  nxt0 = wr0[t + 12];
  nxt1 = wr1[t + 12];

  hc_up_v5_mma_step64_n16(gate0, gate1, sr0_base, 2, t, cur0, cur1);
  cur0 = wr0[t + 16];
  cur1 = wr1[t + 16];

  // Issue coalesced 16 B uint4 normed loads overlapped with steps 3 and 4.
  uint4 nv = make_uint4(0u, 0u, 0u, 0u);
  if (lane < 2 * m) {
    const int nr = lane >> 1;
    const int nh = lane & 1;
    const int64_t norm_off =
        (static_cast<int64_t>(nr) * HC_STREAMS + s) * HC_H + h0 + nh * 8;
    nv = __ldg(reinterpret_cast<const uint4*>(normed + norm_off));
  }

  hc_up_v5_mma_step64_n16(gate0, gate1, sr0_base, 3, t, nxt0, nxt1);
  hc_up_v5_mma_step64_n16(gate0, gate1, sr0_base, 4, t, cur0, cur1);

  const float2 sc0 = __ldg(reinterpret_cast<const float2*>(
      w_up_scales + static_cast<int64_t>(s) * HC_H + h0 + 2 * t));
  const float2 sc1 = __ldg(reinterpret_cast<const float2*>(
      w_up_scales + static_cast<int64_t>(s) * HC_H + h0 + 8 + 2 * t));
  gate0[0] *= sc0.x;
  gate0[1] *= sc0.y;
  gate1[0] *= sc1.x;
  gate1[1] *= sc1.y;

  const int src0 = (g < m) ? (2 * g) : 0;
  const int src1 = (g < m) ? (2 * g + 1) : 0;
  const uint32_t n0_pair = select_word(
      make_uint4(
          __shfl_sync(0xffffffffu, nv.x, src0),
          __shfl_sync(0xffffffffu, nv.y, src0),
          __shfl_sync(0xffffffffu, nv.z, src0),
          __shfl_sync(0xffffffffu, nv.w, src0)),
      t);
  const uint32_t n1_pair = select_word(
      make_uint4(
          __shfl_sync(0xffffffffu, nv.x, src1),
          __shfl_sync(0xffffffffu, nv.y, src1),
          __shfl_sync(0xffffffffu, nv.z, src1),
          __shfl_sync(0xffffffffu, nv.w, src1)),
      t);

  if (g < m) {
    const float n00 = __uint_as_float(n0_pair << 16);
    const float n01 = __uint_as_float(n0_pair & 0xffff0000u);
    const float g00 = __bfloat162float(__float2bfloat16_rn(gate0[0]));
    const float g01 = __bfloat162float(__float2bfloat16_rn(gate0[1]));
    s_mix[s][g][2 * t] = sigmoid_f32(g00) * n00;
    s_mix[s][g][2 * t + 1] = sigmoid_f32(g01) * n01;

    const float n10 = __uint_as_float(n1_pair << 16);
    const float n11 = __uint_as_float(n1_pair & 0xffff0000u);
    const float g10 = __bfloat162float(__float2bfloat16_rn(gate1[0]));
    const float g11 = __bfloat162float(__float2bfloat16_rn(gate1[1]));
    s_mix[s][g][8 + 2 * t] = sigmoid_f32(g10) * n10;
    s_mix[s][g][8 + 2 * t + 1] = sigmoid_f32(g11) * n11;
  }

  __syncthreads();
  const int total_vecs_out = m * 2;  // 2 uint4s (16 BF16) per row, <= 16 < 128
  if (tid < total_vecs_out) {
    const int r = tid >> 1;
    const int half = tid & 1;
    const int c0 = half * 8;
    const uint4 packed_out = make_uint4(
        reduce_hc_up_v5_pair(s_mix, r, c0),
        reduce_hc_up_v5_pair(s_mix, r, c0 + 2),
        reduce_hc_up_v5_pair(s_mix, r, c0 + 4),
        reduce_hc_up_v5_pair(s_mix, r, c0 + 6));
    reinterpret_cast<uint4*>(out + static_cast<int64_t>(r) * HC_H + h0)[half] =
        packed_out;
  }
}

// 12. Wave P3 (hc_cuda_v6): M <= 64 W8A16 repacked hc_down GEMM + lowrank
//     SiLU(x/4) + injection extract. Loads pre-repacked W_down_q (pt0..pt4)
//     ONCE from HBM and reuses across up to four 16-row m_tiles (4.1 KiB smem,
//     0 B spills, deterministic self-cleaning split-K=4). Requires k % 256 == 0.
//     Bit-exact with hc_down_w8a16_repacked_fused_cuda on every row.
// Grid: (cdiv(N, 8), 4, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void hc_down_w8a16_repacked_fused_m64_cuda(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q_repacked,
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    float* __restrict__ partials,
    uint32_t* __restrict__ split_counters,
    int32_t m,
    int32_t n,
    int32_t k) {
  if (m <= 0 || m > HC_M64_MAX_M || n <= 0 || k <= 0 || (k & 255) != 0) {
    return;
  }
  const int tile_x = static_cast<int>(blockIdx.x);
  const int n0 = tile_x * HC_DOWN_N_TILE;
  const int split = static_cast<int>(blockIdx.y);
  if (n0 >= n || n0 >= HC_DOWN_OUT_COLS || split >= HC_SPLIT_K) {
    return;
  }

  alignas(16) __shared__ float s_warp[8][HC_MAX_M][HC_DOWN_N_TILE];
  __shared__ int s_is_last;

  if (m > 48) {
    run_hc_down_w8a16_repacked_fused_m64<4>(
        x, w_q_repacked, w_scales, lowrank_out, injection_out, partials,
        split_counters, m, n, k, tile_x, n0, split, s_warp, s_is_last);
  } else if (m > 32) {
    run_hc_down_w8a16_repacked_fused_m64<3>(
        x, w_q_repacked, w_scales, lowrank_out, injection_out, partials,
        split_counters, m, n, k, tile_x, n0, split, s_warp, s_is_last);
  } else if (m > 16) {
    run_hc_down_w8a16_repacked_fused_m64<2>(
        x, w_q_repacked, w_scales, lowrank_out, injection_out, partials,
        split_counters, m, n, k, tile_x, n0, split, s_warp, s_is_last);
  } else {
    run_hc_down_w8a16_repacked_fused_m64<1>(
        x, w_q_repacked, w_scales, lowrank_out, injection_out, partials,
        split_counters, m, n, k, tile_x, n0, split, s_warp, s_is_last);
  }
}

// 13. Wave P3 (hc_cuda_v6): M <= 64 W8A16 repacked hc_up + hc_gated_mix_chunks.
//     Loads pre-repacked W_up_q_repacked (pt0..pt4, 20 regs) ONCE from HBM and
//     loops over 16-row m_tiles reusing the exact same 12.25 KiB static smem
//     (s_lowrank[16][328] + s_mix[4][16][8]), 0 B extra scratch, 0 B spills.
//     Bit-exact with hc_up_gated_mix_w8a16_repacked_cuda on every 16-row tile.
// Grid: (cdiv(2560, 8), 1, 1) = (320, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void hc_up_gated_mix_w8a16_repacked_m64_cuda(
    const __nv_bfloat16* __restrict__ lowrank,
    const int8_t* __restrict__ w_up_q_repacked,
    const float* __restrict__ w_up_scales,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ out,
    int32_t m) {
  if (m <= 0 || m > HC_M64_MAX_M) {
    return;
  }
  const int h0 = static_cast<int>(blockIdx.x) * HC_UP_N_TILE;
  if (h0 >= HC_H) {
    return;
  }

  alignas(16) __shared__ __nv_bfloat16 s_lowrank[HC_MAX_M][HC_UP_SMEM_STRIDE];
  alignas(16) __shared__ float s_mix[HC_STREAMS][HC_MAX_M][HC_UP_N_TILE];

  const int tid = static_cast<int>(threadIdx.x);
  const int s = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int w_row = s * HC_H + h0 + g;
  const uint4* wr = reinterpret_cast<const uint4*>(
      w_up_q_repacked + static_cast<int64_t>(w_row) * HC_R);

  // Issue all 5 HBM LDG.E.128 pre-repacked weight loads ONCE upfront and reuse
  // across every 16-row m_tile.
  const uint4 pt0 = wr[t];
  const uint4 pt1 = wr[t + 4];
  const uint4 pt2 = wr[t + 8];
  const uint4 pt3 = wr[t + 12];
  const uint4 pt4 = wr[t + 16];

  for (int m0 = 0; m0 < m; m0 += HC_MAX_M) {
    const int m_tile = (m - m0 < HC_MAX_M) ? (m - m0) : HC_MAX_M;
    const uint4* lowrank4 = reinterpret_cast<const uint4*>(
        lowrank + static_cast<int64_t>(m0) * HC_R);
    const int total_vecs = m_tile * HC_R_VEC8;
    for (int idx = tid; idx < total_vecs; idx += 128) {
      const int row = idx / HC_R_VEC8;
      const int col_vec = idx - row * HC_R_VEC8;
      reinterpret_cast<uint4*>(s_lowrank[row])[col_vec] = __ldg(lowrank4 + idx);
    }
    __syncthreads();

    const __nv_bfloat16* normed_tile =
        normed + static_cast<int64_t>(m0) * HC_STREAMS * HC_H;
    if (m_tile > 8) {
      run_hc_up_w8a16_repacked_stream<true>(
          s_lowrank, w_up_scales, normed_tile, s_mix, m_tile, s, h0, g, t,
          pt0, pt1, pt2, pt3, pt4);
    } else {
      run_hc_up_w8a16_repacked_stream<false>(
          s_lowrank, w_up_scales, normed_tile, s_mix, m_tile, s, h0, g, t,
          pt0, pt1, pt2, pt3, pt4);
    }

    __syncthreads();
    const int total_out = m_tile * HC_UP_N_TILE;
    if (tid < total_out) {
      const int r = tid >> 3;
      const int g_out = tid & 7;
      const float sum =
          (s_mix[0][r][g_out] + s_mix[1][r][g_out]) +
          (s_mix[2][r][g_out] + s_mix[3][r][g_out]);
      out[static_cast<int64_t>(m0 + r) * HC_H + h0 + g_out] =
          __float2bfloat16_rn(sum * 0.25f);
    }
    if (m0 + HC_MAX_M < m) {
      __syncthreads();
    }
  }
}

namespace {

__device__ __forceinline__ void accum_gated_mix_pair(
    uint32_t np, uint32_t gp, float& a0, float& a1) {
  const float nf0 = __uint_as_float(np << 16);
  const float nf1 = __uint_as_float(np & 0xffff0000u);
  const float gf0 = __uint_as_float(gp << 16);
  const float gf1 = __uint_as_float(gp & 0xffff0000u);
  a0 = __fadd_rn(a0, __fmul_rn(sigmoid_f32(gf0), nf0));
  a1 = __fadd_rn(a1, __fmul_rn(sigmoid_f32(gf1), nf1));
}

}  // namespace

// 14. Wave P5b (hc_cuda_v7): Vectorized 128-bit uint4 SM80 CUDA
//     hc_gated_mix_chunks for arbitrary M >= 1 (prefill path where
//     M > qwen_hc_cuda_max_m).
//     5 chunks * 64 threads * 8 BF16 = 2560 exact (zero tail divergence,
//     0 B smem, 0 B spills/stack, 0 B extra VRAM, 0-1 ULP BF16 vs Triton).
// Grid: (M, 5, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64) void hc_gated_mix_chunks_cuda(
    const __nv_bfloat16* __restrict__ normed,
    const __nv_bfloat16* __restrict__ gates,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens) {
  const int64_t token = static_cast<int64_t>(blockIdx.x);
  const int chunk = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (tokens <= 0 || token >= static_cast<int64_t>(tokens) || chunk >= 5 || tid >= 64) {
    return;
  }
  constexpr int64_t H_VEC8 = HC_H / 8;  // 320 uint4s per row
  const int64_t col_vec = static_cast<int64_t>(chunk) * 64 + tid;
  const int64_t base_vec = token * static_cast<int64_t>(HC_STREAMS) * H_VEC8 + col_vec;

  const uint4* normed4 = reinterpret_cast<const uint4*>(normed);
  const uint4* gates4 = reinterpret_cast<const uint4*>(gates);
  uint4* out4 = reinterpret_cast<uint4*>(out);

  // Batch streams 0..1 then streams 2..3 (4 x LDG.E.128 in flight per pair)
  // for full SM80 occupancy (<= 32 regs/thread) and HBM2e saturation.
  const uint4 n0 = __ldg(normed4 + base_vec);
  const uint4 g0 = __ldg(gates4 + base_vec);
  const uint4 n1 = __ldg(normed4 + base_vec + H_VEC8);
  const uint4 g1 = __ldg(gates4 + base_vec + H_VEC8);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  float acc4 = 0.0f;
  float acc5 = 0.0f;
  float acc6 = 0.0f;
  float acc7 = 0.0f;

  accum_gated_mix_pair(n0.x, g0.x, acc0, acc1);
  accum_gated_mix_pair(n0.y, g0.y, acc2, acc3);
  accum_gated_mix_pair(n0.z, g0.z, acc4, acc5);
  accum_gated_mix_pair(n0.w, g0.w, acc6, acc7);

  accum_gated_mix_pair(n1.x, g1.x, acc0, acc1);
  accum_gated_mix_pair(n1.y, g1.y, acc2, acc3);
  accum_gated_mix_pair(n1.z, g1.z, acc4, acc5);
  accum_gated_mix_pair(n1.w, g1.w, acc6, acc7);

  const uint4 n2 = __ldg(normed4 + base_vec + 2 * H_VEC8);
  const uint4 g2 = __ldg(gates4 + base_vec + 2 * H_VEC8);
  const uint4 n3 = __ldg(normed4 + base_vec + 3 * H_VEC8);
  const uint4 g3 = __ldg(gates4 + base_vec + 3 * H_VEC8);

  accum_gated_mix_pair(n2.x, g2.x, acc0, acc1);
  accum_gated_mix_pair(n2.y, g2.y, acc2, acc3);
  accum_gated_mix_pair(n2.z, g2.z, acc4, acc5);
  accum_gated_mix_pair(n2.w, g2.w, acc6, acc7);

  accum_gated_mix_pair(n3.x, g3.x, acc0, acc1);
  accum_gated_mix_pair(n3.y, g3.y, acc2, acc3);
  accum_gated_mix_pair(n3.z, g3.z, acc4, acc5);
  accum_gated_mix_pair(n3.w, g3.w, acc6, acc7);

  const uint4 packed_out = make_uint4(
      pack_bf16x2_rn(__fmul_rn(acc0, 0.25f), __fmul_rn(acc1, 0.25f)),
      pack_bf16x2_rn(__fmul_rn(acc2, 0.25f), __fmul_rn(acc3, 0.25f)),
      pack_bf16x2_rn(__fmul_rn(acc4, 0.25f), __fmul_rn(acc5, 0.25f)),
      pack_bf16x2_rn(__fmul_rn(acc6, 0.25f), __fmul_rn(acc7, 0.25f)));
  out4[token * H_VEC8 + col_vec] = packed_out;
}

namespace {

constexpr int HC_UP_LM_BM = 32;
constexpr int HC_UP_LM_BN = 64;
constexpr int HC_UP_LM_BK = 32;
constexpr int HC_UP_LM_K_SLICES = HC_R / HC_UP_LM_BK;  // 10

__device__ __forceinline__ uint32_t hc_smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int hc_swz_a_c8(int r, int c8) {
  return (c8 & ~7) | ((c8 & 7) ^ (r & 7));
}

__device__ __forceinline__ int hc_swz_b_c8(int r, int c8) {
  return c8 ^ ((r >> 1) & 3);
}

__device__ __forceinline__ int hc_swz_o_c8(int r, int c8) {
  return c8 ^ (r & 7);
}

__device__ __forceinline__ void hc_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr)
      : "memory");
}

__device__ __forceinline__ void hc_cp_async_16(void* dst_smem, const void* src_gmem) {
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16;\n"
      :
      : "r"(hc_smem_u32(dst_smem)), "l"(src_gmem)
      : "memory");
}

__device__ __forceinline__ void hc_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void hc_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

struct alignas(16) HcUpLargeMSmem {
  __nv_bfloat16 A[HC_UP_LM_BM * HC_R];          // 20,480 B (32 x 320 BF16)
  union {
    __nv_bfloat16 B[2][HC_UP_LM_BN * HC_UP_LM_BK];  // 8,192 B (2 x 64 x 32 BF16)
    __nv_bfloat16 O[HC_UP_LM_BM * HC_UP_LM_BN];     // 4,096 B (32 x 64 BF16 epilogue)
  } work;
};  // 28,672 B <= 32 KiB (3 CTAs/SM)

static_assert(sizeof(HcUpLargeMSmem) <= 32 * 1024, "HcUpLargeMSmem must fit in 32 KiB");

}  // namespace

// 15. Wave v16 (Neon A4 / Astra A14): Fused BF16 Tensor-Core hc_up + gated_mix
//     for arbitrary M >= 1 (prefill M > qwen_hc_cuda_max_m).
//     Eliminates cuBLASLt hc_up + scratch.gates (125.8 MB/call at M=3072) +
//     hc_gated_mix_chunks. Reuses lowrank[32, 320] across all 4 streams inside
//     28 KiB static smem (3 CTAs/SM), double-buffered cp.async on W_up,
//     register-only mix_acc[4][4], coalesced uint4 output stores, 0 B spills.
// Grid: (cdiv(M, 32), 40, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 3) void hc_up_gated_mix_bf16_large_m_cuda(
    const __nv_bfloat16* __restrict__ lowrank,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ out,
    int32_t m) {
  const int m0 = static_cast<int>(blockIdx.x) * HC_UP_LM_BM;
  const int h0 = static_cast<int>(blockIdx.y) * HC_UP_LM_BN;
  if (m <= 0 || m0 >= m || h0 >= HC_H) {
    return;
  }

  __shared__ HcUpLargeMSmem smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp_id >> 1;      // 0..1 (16 rows per warp)
  const int wn = warp_id & 1;       // 0..1 (32 cols per warp)
  const int g = lane >> 2;          // 0..7
  const int t = lane & 3;           // 0..3
  const int ld_mat = lane >> 3;     // 0..3
  const int ld_row = lane & 7;      // 0..7

  auto issue_b = [&](int stage, int stream_idx, int k_slice) {
    const int64_t w_stream_base = static_cast<int64_t>(stream_idx) * HC_H + h0;
    const int k_base = k_slice * HC_UP_LM_BK;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int idx = iter * 128 + tid;  // 0..255
      const int r = idx >> 2;            // 0..63
      const int c8 = idx & 3;            // 0..3
      const int sc8 = hc_swz_b_c8(r, c8);
      const __nv_bfloat16* src =
          w_up + (w_stream_base + r) * HC_R + k_base + c8 * 8;
      hc_cp_async_16(&smem.work.B[stage][r * HC_UP_LM_BK + sc8 * 8], src);
    }
    hc_cp_async_commit();
  };

  // Start prefetching stream 0, k_slice 0 while staging lowrank[m0..m0+31, 0..319] into smem.A.
  issue_b(0, 0, 0);

  const uint4* lowrank4 = reinterpret_cast<const uint4*>(lowrank);
  #pragma unroll
  for (int iter = 0; iter < 10; ++iter) {
    const int idx = iter * 128 + tid;  // 0..1279
    const int r = idx / HC_R_VEC8;     // 0..31
    const int c8 = idx - r * HC_R_VEC8;
    const int m_row = m0 + r;
    const uint4 val = (m_row < m)
        ? __ldg(lowrank4 + static_cast<int64_t>(m_row) * HC_R_VEC8 + c8)
        : make_uint4(0u, 0u, 0u, 0u);
    const int sc8 = hc_swz_a_c8(r, c8);
    *reinterpret_cast<uint4*>(&smem.A[r * HC_R + sc8 * 8]) = val;
  }

  float mix_acc[4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    mix_acc[nt][0] = 0.0f;
    mix_acc[nt][1] = 0.0f;
    mix_acc[nt][2] = 0.0f;
    mix_acc[nt][3] = 0.0f;
  }

  const int a_row = wm * 16 + (ld_mat & 1) * 8 + ld_row;
  const int r0_local = wm * 16 + g;
  const int r1_local = r0_local + 8;
  const int r0 = m0 + r0_local;
  const int r1 = m0 + r1_local;

  for (int s = 0; s < HC_STREAMS; ++s) {
    float gate_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      gate_acc[nt][0] = 0.0f;
      gate_acc[nt][1] = 0.0f;
      gate_acc[nt][2] = 0.0f;
      gate_acc[nt][3] = 0.0f;
    }

    #pragma unroll
    for (int k_slice = 0; k_slice < HC_UP_LM_K_SLICES; ++k_slice) {
      const int step = s * HC_UP_LM_K_SLICES + k_slice;
      const int cur_stage = step & 1;
      const int next_step = step + 1;
      if (next_step < HC_STREAMS * HC_UP_LM_K_SLICES) {
        issue_b(cur_stage ^ 1, next_step / HC_UP_LM_K_SLICES, next_step % HC_UP_LM_K_SLICES);
        hc_cp_async_wait<1>();
      } else {
        hc_cp_async_wait<0>();
      }
      __syncthreads();

      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const int a_c8 = k_slice * 4 + kt * 2 + (ld_mat >> 1);
        const int a_sc8 = hc_swz_a_c8(a_row, a_c8);
        uint32_t a0, a1, a2, a3;
        hc_ldmatrix_x4(a0, a1, a2, a3, hc_smem_u32(&smem.A[a_row * HC_R + a_sc8 * 8]));

        const int b_c8 = kt * 2 + (ld_mat & 1);
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int b_row = wn * 32 + np * 16 + (ld_mat >> 1) * 8 + ld_row;
          const int b_sc8 = hc_swz_b_c8(b_row, b_c8);
          uint32_t b0_0, b1_0, b0_1, b1_1;
          hc_ldmatrix_x4(
              b0_0, b1_0, b0_1, b1_1,
              hc_smem_u32(&smem.work.B[cur_stage][b_row * HC_UP_LM_BK + b_sc8 * 8]));
          mma_m16n8k16_bf16(gate_acc[np * 2 + 0], a0, a1, a2, a3, b0_0, b1_0);
          mma_m16n8k16_bf16(gate_acc[np * 2 + 1], a0, a1, a2, a3, b0_1, b1_1);
        }
      }
      __syncthreads();
    }

    // Fuse exact BF16-rounded gate + sigmoid * normed into register mix_acc
    // (overlapped with next stream's k_slice=0 cp.async already in flight).
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int h_pair = h0 + wn * 32 + nt * 8 + 2 * t;
      if (r0 < m) {
        const int64_t norm_off =
            (static_cast<int64_t>(r0) * HC_STREAMS + s) * HC_H + h_pair;
        const uint32_t n_pair = __ldg(reinterpret_cast<const uint32_t*>(normed + norm_off));
        const float n0 = __uint_as_float(n_pair << 16);
        const float n1 = __uint_as_float(n_pair & 0xffff0000u);
        const float g0 = __bfloat162float(__float2bfloat16_rn(gate_acc[nt][0]));
        const float g1 = __bfloat162float(__float2bfloat16_rn(gate_acc[nt][1]));
        mix_acc[nt][0] = __fadd_rn(mix_acc[nt][0], __fmul_rn(sigmoid_f32(g0), n0));
        mix_acc[nt][1] = __fadd_rn(mix_acc[nt][1], __fmul_rn(sigmoid_f32(g1), n1));
      }
      if (r1 < m) {
        const int64_t norm_off =
            (static_cast<int64_t>(r1) * HC_STREAMS + s) * HC_H + h_pair;
        const uint32_t n_pair = __ldg(reinterpret_cast<const uint32_t*>(normed + norm_off));
        const float n0 = __uint_as_float(n_pair << 16);
        const float n1 = __uint_as_float(n_pair & 0xffff0000u);
        const float g2 = __bfloat162float(__float2bfloat16_rn(gate_acc[nt][2]));
        const float g3 = __bfloat162float(__float2bfloat16_rn(gate_acc[nt][3]));
        mix_acc[nt][2] = __fadd_rn(mix_acc[nt][2], __fmul_rn(sigmoid_f32(g2), n0));
        mix_acc[nt][3] = __fadd_rn(mix_acc[nt][3], __fmul_rn(sigmoid_f32(g3), n1));
      }
    }
  }

  // Stage finalized BF16 outputs into dead smem.work.O and emit coalesced 128-bit uint4 stores.
  #pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c8 = wn * 4 + nt;
    const int sc0 = hc_swz_o_c8(r0_local, c8) * 8 + 2 * t;
    const int sc1 = hc_swz_o_c8(r1_local, c8) * 8 + 2 * t;
    *reinterpret_cast<uint32_t*>(&smem.work.O[r0_local * HC_UP_LM_BN + sc0]) =
        pack_bf16x2_rn(__fmul_rn(mix_acc[nt][0], 0.25f), __fmul_rn(mix_acc[nt][1], 0.25f));
    *reinterpret_cast<uint32_t*>(&smem.work.O[r1_local * HC_UP_LM_BN + sc1]) =
        pack_bf16x2_rn(__fmul_rn(mix_acc[nt][2], 0.25f), __fmul_rn(mix_acc[nt][3], 0.25f));
  }
  __syncthreads();

  #pragma unroll
  for (int iter = 0; iter < 2; ++iter) {
    const int idx = iter * 128 + tid;  // 0..255
    const int r = idx >> 3;            // 0..31
    const int c8 = idx & 7;            // 0..7
    const int m_row = m0 + r;
    if (m_row < m) {
      const int sc8 = hc_swz_o_c8(r, c8);
      const uint4 val = *reinterpret_cast<const uint4*>(&smem.work.O[r * HC_UP_LM_BN + sc8 * 8]);
      *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m_row) * HC_H + h0 + c8 * 8) = val;
    }
  }
}

namespace {

__device__ __forceinline__ void hc_down_sk5_mma_step64_n24(
    float (&acc0)[4],
    float (&acc1)[4],
    float (&acc2)[4],
    const uint4* x0_row,
    int cx0,
    int t,
    uint4 pt0,
    uint4 pt1,
    uint4 pt2) {
  uint32_t b0, b1;
  {
    const uint4 a0 = transpose_words(load_vector<true>(x0_row, cx0), t);
    unpack_s8x4_to_bf16x2_fast(pt0.x, b0, b1);
    mma_m16n8k16_bf16(acc0, a0.x, 0u, a0.y, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt1.x, b0, b1);
    mma_m16n8k16_bf16(acc1, a0.x, 0u, a0.y, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt2.x, b0, b1);
    mma_m16n8k16_bf16(acc2, a0.x, 0u, a0.y, 0u, b0, b1);

    unpack_s8x4_to_bf16x2_fast(pt0.y, b0, b1);
    mma_m16n8k16_bf16(acc0, a0.z, 0u, a0.w, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt1.y, b0, b1);
    mma_m16n8k16_bf16(acc1, a0.z, 0u, a0.w, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt2.y, b0, b1);
    mma_m16n8k16_bf16(acc2, a0.z, 0u, a0.w, 0u, b0, b1);
  }
  {
    const uint4 a0 = transpose_words(load_vector<true>(x0_row, cx0 + 4), t);
    unpack_s8x4_to_bf16x2_fast(pt0.z, b0, b1);
    mma_m16n8k16_bf16(acc0, a0.x, 0u, a0.y, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt1.z, b0, b1);
    mma_m16n8k16_bf16(acc1, a0.x, 0u, a0.y, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt2.z, b0, b1);
    mma_m16n8k16_bf16(acc2, a0.x, 0u, a0.y, 0u, b0, b1);

    unpack_s8x4_to_bf16x2_fast(pt0.w, b0, b1);
    mma_m16n8k16_bf16(acc0, a0.z, 0u, a0.w, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt1.w, b0, b1);
    mma_m16n8k16_bf16(acc1, a0.z, 0u, a0.w, 0u, b0, b1);
    unpack_s8x4_to_bf16x2_fast(pt2.w, b0, b1);
    mma_m16n8k16_bf16(acc2, a0.z, 0u, a0.w, 0u, b0, b1);
  }
}

}  // namespace

// 16. Wave V2A (--qwen-hc-down-n24-sk5): N_TILE=24, SPLIT_K=5 W8A16 repacked
//     hc_down GEMM + lowrank SiLU(x/4) + injection extract for 1 <= M <= 8.
//     Grid: (cdiv(N, 24), 5, 1) = (14, 5, 1) = 70 CTAs (1 full wave on 74 SMs),
//     Block: (256, 1, 1), k_slice = 2048 exact (4 K=64 steps/warp), compatible
//     with existing hc_repack_down_w8a16_cuda, deterministic sum
//     (((p0+p1)+(p2+p3))+p4)*scale, 0 B extra VRAM reusing existing 86 KiB partials.
extern "C" __global__ __launch_bounds__(256) void hc_down_w8a16_repacked_n24_sk5_cuda(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q_repacked,
    const float* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    float* __restrict__ partials,
    uint32_t* __restrict__ split_counters,
    int32_t m,
    int32_t n,
    int32_t k) {
  if (m <= 0 || m > HC_V5_MAX_M || n <= 0 || k <= 0 || (k % HC_DOWN_SK5_K_ALIGN) != 0) {
    return;
  }
  const int tile_x = static_cast<int>(blockIdx.x);
  const int n0 = tile_x * HC_DOWN_V5_N_TILE;
  const int split = static_cast<int>(blockIdx.y);
  const int n_eff = (n < HC_DOWN_OUT_COLS) ? n : HC_DOWN_OUT_COLS;
  if (n0 >= n_eff || split >= HC_DOWN_SK5) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const uint4* x0_row =
      (g < m) ? reinterpret_cast<const uint4*>(x + static_cast<int64_t>(g) * k)
              : nullptr;
  const uint4* w_row0 =
      (n0 + g < n_eff)
          ? reinterpret_cast<const uint4*>(
                w_q_repacked + static_cast<int64_t>(n0 + g) * k)
          : nullptr;
  const uint4* w_row1 =
      (n0 + 8 + g < n_eff)
          ? reinterpret_cast<const uint4*>(
                w_q_repacked + static_cast<int64_t>(n0 + 8 + g) * k)
          : nullptr;
  const uint4* w_row2 =
      (n0 + 16 + g < n_eff)
          ? reinterpret_cast<const uint4*>(
                w_q_repacked + static_cast<int64_t>(n0 + 16 + g) * k)
          : nullptr;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (k == HC_STREAMS * HC_H) {
    // K = 10240 -> k_slice = 2048 -> 32 steps of K=64 -> 4 exact steps/warp.
    const int cw0 = split * 128 + warp * 4 + t;
    const int cx0 = split * 256 + warp * 8 + t;
    uint4 cur0 = load_vector<false>(w_row0, cw0);
    uint4 cur1 = load_vector<false>(w_row1, cw0);
    uint4 cur2 = load_vector<false>(w_row2, cw0);
    uint4 nxt0 = load_vector<false>(w_row0, cw0 + 32);
    uint4 nxt1 = load_vector<false>(w_row1, cw0 + 32);
    uint4 nxt2 = load_vector<false>(w_row2, cw0 + 32);

    hc_down_sk5_mma_step64_n24(acc0, acc1, acc2, x0_row, cx0, t, cur0, cur1, cur2);
    cur0 = load_vector<false>(w_row0, cw0 + 64);
    cur1 = load_vector<false>(w_row1, cw0 + 64);
    cur2 = load_vector<false>(w_row2, cw0 + 64);

    hc_down_sk5_mma_step64_n24(acc0, acc1, acc2, x0_row, cx0 + 64, t, nxt0, nxt1, nxt2);
    nxt0 = load_vector<false>(w_row0, cw0 + 96);
    nxt1 = load_vector<false>(w_row1, cw0 + 96);
    nxt2 = load_vector<false>(w_row2, cw0 + 96);

    hc_down_sk5_mma_step64_n24(acc0, acc1, acc2, x0_row, cx0 + 128, t, cur0, cur1, cur2);
    hc_down_sk5_mma_step64_n24(acc0, acc1, acc2, x0_row, cx0 + 192, t, nxt0, nxt1, nxt2);
  } else {
    const int k_slice = k / HC_DOWN_SK5;
    const int k_start = split * k_slice;
    const int k_end = k_start + k_slice;
    for (int k_pos = k_start + warp * 64; k_pos < k_end; k_pos += 512) {
      const int cw = (k_pos >> 4) + t;
      const uint4 pt0 = load_vector<false>(w_row0, cw);
      const uint4 pt1 = load_vector<false>(w_row1, cw);
      const uint4 pt2 = load_vector<false>(w_row2, cw);
      hc_down_sk5_mma_step64_n24(
          acc0, acc1, acc2, x0_row, (k_pos >> 3) + t, t, pt0, pt1, pt2);
    }
  }

  alignas(16) __shared__ float s_warp[8][HC_V5_MAX_M][HC_DOWN_V5_N_TILE];
  __shared__ int s_is_last;

  s_warp[warp][g][2 * t] = acc0[0];
  s_warp[warp][g][2 * t + 1] = acc0[1];
  s_warp[warp][g][8 + 2 * t] = acc1[0];
  s_warp[warp][g][8 + 2 * t + 1] = acc1[1];
  s_warp[warp][g][16 + 2 * t] = acc2[0];
  s_warp[warp][g][16 + 2 * t + 1] = acc2[1];
  __syncthreads();

  const int total_elems = m * HC_DOWN_V5_N_TILE;  // <= 8 * 24 = 192 < 256
  if (tid < total_elems) {
    const int r = tid / HC_DOWN_V5_N_TILE;
    const int c = tid - r * HC_DOWN_V5_N_TILE;
    const int col = n0 + c;
    if (col < n_eff) {
      const float sum =
          ((s_warp[0][r][c] + s_warp[1][r][c]) +
           (s_warp[2][r][c] + s_warp[3][r][c])) +
          ((s_warp[4][r][c] + s_warp[5][r][c]) +
           (s_warp[6][r][c] + s_warp[7][r][c]));
      partials[(static_cast<int64_t>(split) * m + r) * n + col] = sum;
    }
  }

  __threadfence();
  __syncthreads();

  if (tid == 0) {
    const uint32_t prev = atomicAdd(&split_counters[tile_x], 1u);
    const bool is_last = (prev == static_cast<uint32_t>(HC_DOWN_SK5 - 1));
    if (is_last) {
      atomicExch(&split_counters[tile_x], 0u);
    }
    s_is_last = is_last ? 1 : 0;
  }
  __syncthreads();

  if (!s_is_last) {
    return;
  }

  if (tid < total_elems) {
    const int r = tid / HC_DOWN_V5_N_TILE;
    const int c = tid - r * HC_DOWN_V5_N_TILE;
    const int col = n0 + c;
    if (col < n_eff) {
      const int64_t split_stride = static_cast<int64_t>(m) * n;
      const int64_t base = static_cast<int64_t>(r) * n + col;
      const float p0 = __ldcg(partials + base);
      const float p1 = __ldcg(partials + split_stride + base);
      const float p2 = __ldcg(partials + 2 * split_stride + base);
      const float p3 = __ldcg(partials + 3 * split_stride + base);
      const float p4 = __ldcg(partials + 4 * split_stride + base);
      const float sum =
          (((p0 + p1) + (p2 + p3)) + p4) * __ldg(w_scales + col);
      const __nv_bfloat16 projected = __float2bfloat16_rn(sum);
      if (col < HC_R) {
        const float scaled = __bfloat162float(projected) * 0.25f;
        lowrank_out[static_cast<int64_t>(r) * HC_R + col] =
            __float2bfloat16_rn(scaled * sigmoid_f32(scaled));
      } else if (injection_out != nullptr) {
        injection_out[static_cast<int64_t>(r) * HC_STREAMS + (col - HC_R)] =
            projected;
      }
    }
  }
}

// 17. Wave V2A (--qwen-hc-combine-160 / --qwen-hc-down-n24-sk5):
//     160-thread (5-warp) zero-divergence fused HC stream combine + Gemma RMSNorm.
//     Each thread handles 2 exact uint4 vectors (160 * 2 = 320 = 2560 / 8) with
//     zero tail branches and warp_sums[5] deterministic reduction.
// Grid: (tokens, 4, 1), Block: (160, 1, 1).
extern "C" __global__ __launch_bounds__(HC_COMBINE_160_THREADS) void hc_combine_norm_160_cuda(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ block,
    const __nv_bfloat16* __restrict__ injection,
    const int32_t* __restrict__ has_pending,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ combined_out,
    __nv_bfloat16* __restrict__ normed_out,
    int32_t combine,
    float eps,
    int32_t tokens) {
  if (tokens <= 0) {
    return;
  }
  const int token = static_cast<int>(blockIdx.x);
  const int stream = static_cast<int>(blockIdx.y);
  if (token >= tokens || stream >= HC_STREAMS) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  constexpr int VEC_PER_ROW = HC_H / 8;  // 320 = 2 * 160 exact
  const int64_t row_vec =
      static_cast<int64_t>(token * HC_STREAMS + stream) * VEC_PER_ROW;
  const uint4* streams4 = reinterpret_cast<const uint4*>(streams) + row_vec;
  const uint4* weight4 =
      reinterpret_cast<const uint4*>(weight) + static_cast<int64_t>(stream) * VEC_PER_ROW;
  uint4* normed4 = reinterpret_cast<uint4*>(normed_out) + row_vec;

  uint4 c0 = streams4[tid];
  uint4 c1 = streams4[tid + HC_COMBINE_160_THREADS];

  if (combine != 0) {
    if (has_pending[token] != 0) {
      const float inj =
          __bfloat162float(injection[static_cast<int64_t>(token) * HC_STREAMS + stream]);
      const float inj_w = __fmul_rn(2.0f, sigmoid_f32(inj * 0.25f));
      const uint4* block4 =
          reinterpret_cast<const uint4*>(block) + static_cast<int64_t>(token) * VEC_PER_ROW;
      c0 = combine_vec_bf16(c0, block4[tid], inj_w);
      c1 = combine_vec_bf16(c1, block4[tid + HC_COMBINE_160_THREADS], inj_w);
    }
    uint4* combined4 = reinterpret_cast<uint4*>(combined_out) + row_vec;
    combined4[tid] = c0;
    combined4[tid + HC_COMBINE_160_THREADS] = c1;
  }

  float sq = vec_sum_sq(c0) + vec_sum_sq(c1);

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, offset);
  }

  __shared__ float warp_sums[5];
  if (lane == 0) {
    warp_sums[warp] = sq;
  }
  __syncthreads();

  const float total_sq =
      ((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])) + warp_sums[4];
  const float mean_sq = __fadd_rn(__fdiv_rn(total_sq, static_cast<float>(HC_H)), eps);
  const float scale = __fdiv_rn(1.0f, sqrtf(mean_sq));

  normed4[tid] = norm_vec_bf16(c0, weight4[tid], scale);
  normed4[tid + HC_COMBINE_160_THREADS] =
      norm_vec_bf16(c1, weight4[tid + HC_COMBINE_160_THREADS], scale);
}

// One CTA per token. Both supported row strides are 8-byte aligned.
extern "C" __global__ __launch_bounds__(96) void hc_down_epilogue_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    __nv_bfloat16* __restrict__ lowrank_out_ptr,
    __nv_bfloat16* __restrict__ injection_out_ptr,
    int32_t down_n) {
  const int64_t token = blockIdx.x;
  const int vec = threadIdx.x;
  const uint2* row = reinterpret_cast<const uint2*>(x_ptr + token * down_n);
  if (vec < HC_R / 4) {
    uint2 raw = row[vec];
    uint32_t* words[] = {&raw.x, &raw.y};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float2 pair =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(words[i]));
      const float scaled[] = {pair.x * 0.25f, pair.y * 0.25f};
      float out[2];
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        float e, sig;
        // Match Triton's exp2 and div.full before the BF16 rounding.
        asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(-scaled[j] * 0x1.715476p+0f));
        asm("div.full.f32 %0, 0f3F800000, %1;" : "=f"(sig) : "f"(1.0f + e));
        out[j] = scaled[j] * sig;
      }
      *words[i] = pack_bf16x2_rn(out[0], out[1]);
    }
    reinterpret_cast<uint2*>(lowrank_out_ptr)[token * (HC_R / 4) + vec] = raw;
  } else if (vec == HC_R / 4 && down_n >= HC_DOWN_OUT_COLS) {
    reinterpret_cast<uint2*>(injection_out_ptr)[token] = row[vec];
  }
}
