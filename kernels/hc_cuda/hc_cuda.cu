// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA Hyper-Connections kernel pack (Wave Q5a).
//
// Six entry points in one SM80 cubin (`hc_cuda.cubin`), zero PyTorch headers,
// 0 B stack frame / register spills:
//   1. hc_combine_norm_cuda: fused residual stream combine + Gemma RMSNorm
//      (H = 2560, HC = 4, vectorized 16B uint4 loads/stores, 256 threads/CTA).
//   2. hc_down_bf16_splitk_cuda: SM80 Tensor-Core split-K=4 BF16 GEMM
//      (1 <= M <= 16, N_TILE = 16, K % 64 == 0, FP32 partials [4, M, N]).
//   3. hc_down_w8a16_splitk_cuda: SM80 Tensor-Core split-K=4 W8A16 GEMM
//      (int8 [N, K] + per-row FP32 scale, FP32 partials [4, M, N]).
//   4. hc_down_reduce_epilogue_cuda: SPLIT_K = 4 FP32 reduction + BF16 round +
//      lowrank SiLU(x/4) (cols 0..319) + injection extract (cols 320..323).
//   5. hc_up_gated_mix_bf16_cuda: fused BF16 hc_up (K=320, N=10240) +
//      hc_gated_mix_chunks with zero intermediate gates traffic (80 CTAs).
//   6. hc_up_gated_mix_w8a16_cuda: fused W8A16 hc_up + hc_gated_mix_chunks
//      with zero intermediate gates traffic (80 CTAs).

#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

namespace {

constexpr int HC_H = 2560;
constexpr int HC_STREAMS = 4;
constexpr int HC_R = 320;
constexpr int HC_MAX_M = 16;
constexpr int HC_SPLIT_K = 4;
constexpr int HC_DOWN_N_TILE = 16;
constexpr int HC_UP_N_TILE = 32;
// 328 BF16 = 656 B = 41 uint4 = 164 u32 words (164 % 32 == 4 -> 0 bank conflicts
// across rows g = 0..7, t = 0..3 in m16n8k16 fragment loads).
constexpr int HC_UP_SMEM_STRIDE = 328;

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float pair_sum_sq(uint32_t pair) {
  const float lo = __uint_as_float(pair << 16);
  const float hi = __uint_as_float(pair & 0xffff0000u);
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
  return pack_bf16x2_rn(__fmaf_rn(inj_w, b0, s0), __fmaf_rn(inj_w, b1, s1));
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
  return pack_bf16x2_rn(c0 * scale * (1.0f + w0), c1 * scale * (1.0f + w1));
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

// Unpacks 4 signed int8 values in packed (byte0..byte3) into two bf16x2
// registers: out0 = bf16x2(byte0, byte1), out1 = bf16x2(byte2, byte3).
// Every int8 in [-128, 127] is exactly representable in BF16.
__device__ __forceinline__ void unpack_s8x4_to_bf16x2(
    uint32_t packed, uint32_t& out0, uint32_t& out1) {
  const float f0 = static_cast<float>(static_cast<int8_t>(packed & 0xffu));
  const float f1 = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xffu));
  const float f2 = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xffu));
  const float f3 = static_cast<float>(static_cast<int8_t>(packed >> 24));
  out0 = pack_bf16x2_rn(f0, f1);
  out1 = pack_bf16x2_rn(f2, f3);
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
__device__ __forceinline__ void store_warp_tile_to_smem(
    float (&smem)[4][16][16],
    int warp,
    int g,
    int t,
    const float (&acc_lo)[4],
    const float (&acc_hi)[4]) {
  smem[warp][g][2 * t] = acc_lo[0];
  smem[warp][g][2 * t + 1] = acc_lo[1];
  smem[warp][g][8 + 2 * t] = acc_hi[0];
  smem[warp][g][8 + 2 * t + 1] = acc_hi[1];
  if constexpr (M_GT_8) {
    smem[warp][g + 8][2 * t] = acc_lo[2];
    smem[warp][g + 8][2 * t + 1] = acc_lo[3];
    smem[warp][g + 8][8 + 2 * t] = acc_hi[2];
    smem[warp][g + 8][8 + 2 * t + 1] = acc_hi[3];
  }
}

template <bool M_GT_8>
__device__ __forceinline__ void run_hc_down_bf16_splitk(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partials,
    int32_t m,
    int32_t n,
    int32_t k,
    int n0,
    int split,
    float (&smem)[4][16][16]) {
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
  const uint4* w_lo_row =
      (n0 + g < n)
          ? reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n0 + g) * k)
          : nullptr;
  const uint4* w_hi_row =
      (n0 + 8 + g < n)
          ? reinterpret_cast<const uint4*>(
                w + static_cast<int64_t>(n0 + 8 + g) * k)
          : nullptr;

  float acc_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int k_pos = k_start + warp * 32; k_pos + 32 <= k_end; k_pos += 128) {
    const int chunk = (k_pos >> 3) + t;
    const uint4 w0 = load_vector<false>(w_lo_row, chunk);
    const uint4 w1 = load_vector<false>(w_hi_row, chunk);
    const uint4 a0 = transpose_words(load_vector<true>(x0_row, chunk), t);
    uint4 a1 = {0u, 0u, 0u, 0u};
    if constexpr (M_GT_8) {
      a1 = transpose_words(load_vector<true>(x1_row, chunk), t);
    }
    const uint4 b0 = transpose_words(w0, t);
    mma_m16n8k16_bf16(acc_lo, a0.x, a1.x, a0.y, a1.y, b0.x, b0.y);
    mma_m16n8k16_bf16(acc_lo, a0.z, a1.z, a0.w, a1.w, b0.z, b0.w);
    const uint4 b1 = transpose_words(w1, t);
    mma_m16n8k16_bf16(acc_hi, a0.x, a1.x, a0.y, a1.y, b1.x, b1.y);
    mma_m16n8k16_bf16(acc_hi, a0.z, a1.z, a0.w, a1.w, b1.z, b1.w);
  }

  if (warp == 0 && (k_slice & 31) != 0) {
    const int k_tail = k_end - 16;
    const bool active = t < 2;
    const int chunk = (k_tail >> 3) + t;
    const uint4 w0 =
        active ? load_vector<false>(w_lo_row, chunk) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 w1 =
        active ? load_vector<false>(w_hi_row, chunk) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 a0 = transpose_words(
        active ? load_vector<true>(x0_row, chunk) : make_uint4(0u, 0u, 0u, 0u),
        t);
    uint4 a1 = {0u, 0u, 0u, 0u};
    if constexpr (M_GT_8) {
      a1 = transpose_words(
          active ? load_vector<true>(x1_row, chunk) : make_uint4(0u, 0u, 0u, 0u),
          t);
    }
    const uint4 b0 = transpose_words(w0, t);
    mma_m16n8k16_bf16(acc_lo, a0.x, a1.x, a0.y, a1.y, b0.x, b0.y);
    const uint4 b1 = transpose_words(w1, t);
    mma_m16n8k16_bf16(acc_hi, a0.x, a1.x, a0.y, a1.y, b1.x, b1.y);
  }

  store_warp_tile_to_smem<M_GT_8>(smem, warp, g, t, acc_lo, acc_hi);
  __syncthreads();

  const int total = m * HC_DOWN_N_TILE;
  for (int idx = tid; idx < total; idx += 128) {
    const int row = idx >> 4;
    const int col_local = idx & 15;
    const int col = n0 + col_local;
    if (col < n) {
      const float sum =
          (smem[0][row][col_local] + smem[1][row][col_local]) +
          (smem[2][row][col_local] + smem[3][row][col_local]);
      partials[(static_cast<int64_t>(split) * m + row) * n + col] = sum;
    }
  }
}

template <bool M_GT_8>
__device__ __forceinline__ void run_hc_down_w8a16_splitk(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_scales,
    float* __restrict__ partials,
    int32_t m,
    int32_t n,
    int32_t k,
    int n0,
    int split,
    float (&smem)[4][16][16]) {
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
  const uint4* w_lo_row =
      (n0 + g < n)
          ? reinterpret_cast<const uint4*>(
                w_q + static_cast<int64_t>(n0 + g) * k)
          : nullptr;
  const uint4* w_hi_row =
      (n0 + 8 + g < n)
          ? reinterpret_cast<const uint4*>(
                w_q + static_cast<int64_t>(n0 + 8 + g) * k)
          : nullptr;

  float acc_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int k_pos = k_start + warp * 64; k_pos + 64 <= k_end; k_pos += 256) {
    const int cw = (k_pos >> 4) + t;
    const uint4 wq0 = load_vector<false>(w_lo_row, cw);
    const uint4 wq1 = load_vector<false>(w_hi_row, cw);
    const uint4 pt0 = permute_s8x16_for_mma(wq0, t);
    const uint4 pt1 = permute_s8x16_for_mma(wq1, t);

    {
      const int cx0 = (k_pos >> 3) + t;
      const uint4 a0 = transpose_words(load_vector<true>(x0_row, cx0), t);
      uint4 a1 = {0u, 0u, 0u, 0u};
      if constexpr (M_GT_8) {
        a1 = transpose_words(load_vector<true>(x1_row, cx0), t);
      }
      uint32_t b0, b1;
      unpack_s8x4_to_bf16x2(pt0.x, b0, b1);
      mma_m16n8k16_bf16(acc_lo, a0.x, a1.x, a0.y, a1.y, b0, b1);
      unpack_s8x4_to_bf16x2(pt0.y, b0, b1);
      mma_m16n8k16_bf16(acc_lo, a0.z, a1.z, a0.w, a1.w, b0, b1);
      unpack_s8x4_to_bf16x2(pt1.x, b0, b1);
      mma_m16n8k16_bf16(acc_hi, a0.x, a1.x, a0.y, a1.y, b0, b1);
      unpack_s8x4_to_bf16x2(pt1.y, b0, b1);
      mma_m16n8k16_bf16(acc_hi, a0.z, a1.z, a0.w, a1.w, b0, b1);
    }

    {
      const int cx1 = (k_pos >> 3) + 4 + t;
      const uint4 a0 = transpose_words(load_vector<true>(x0_row, cx1), t);
      uint4 a1 = {0u, 0u, 0u, 0u};
      if constexpr (M_GT_8) {
        a1 = transpose_words(load_vector<true>(x1_row, cx1), t);
      }
      uint32_t b0, b1;
      unpack_s8x4_to_bf16x2(pt0.z, b0, b1);
      mma_m16n8k16_bf16(acc_lo, a0.x, a1.x, a0.y, a1.y, b0, b1);
      unpack_s8x4_to_bf16x2(pt0.w, b0, b1);
      mma_m16n8k16_bf16(acc_lo, a0.z, a1.z, a0.w, a1.w, b0, b1);
      unpack_s8x4_to_bf16x2(pt1.z, b0, b1);
      mma_m16n8k16_bf16(acc_hi, a0.x, a1.x, a0.y, a1.y, b0, b1);
      unpack_s8x4_to_bf16x2(pt1.w, b0, b1);
      mma_m16n8k16_bf16(acc_hi, a0.z, a1.z, a0.w, a1.w, b0, b1);
    }
  }

  if (warp == 0) {
    const int k_tail = k_start + (k_slice & ~63);
    for (int kt = k_tail; kt < k_end; kt += 16) {
      const uint4 wq0 =
          (t == 0) ? load_vector<false>(w_lo_row, kt >> 4) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 wq1 =
          (t == 0) ? load_vector<false>(w_hi_row, kt >> 4) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 pt0 = permute_s8x16_for_mma(wq0, t);
      const uint4 pt1 = permute_s8x16_for_mma(wq1, t);
      const bool active = t < 2;
      const int cx = (kt >> 3) + t;
      const uint4 a0 = transpose_words(
          active ? load_vector<true>(x0_row, cx) : make_uint4(0u, 0u, 0u, 0u),
          t);
      uint4 a1 = {0u, 0u, 0u, 0u};
      if constexpr (M_GT_8) {
        a1 = transpose_words(
            active ? load_vector<true>(x1_row, cx) : make_uint4(0u, 0u, 0u, 0u),
            t);
      }
      uint32_t b0, b1;
      unpack_s8x4_to_bf16x2(pt0.x, b0, b1);
      mma_m16n8k16_bf16(acc_lo, a0.x, a1.x, a0.y, a1.y, b0, b1);
      unpack_s8x4_to_bf16x2(pt1.x, b0, b1);
      mma_m16n8k16_bf16(acc_hi, a0.x, a1.x, a0.y, a1.y, b0, b1);
    }
  }

  store_warp_tile_to_smem<M_GT_8>(smem, warp, g, t, acc_lo, acc_hi);
  __syncthreads();

  const int total = m * HC_DOWN_N_TILE;
  for (int idx = tid; idx < total; idx += 128) {
    const int row = idx >> 4;
    const int col_local = idx & 15;
    const int col = n0 + col_local;
    if (col < n) {
      const float sum =
          (smem[0][row][col_local] + smem[1][row][col_local]) +
          (smem[2][row][col_local] + smem[3][row][col_local]);
      partials[(static_cast<int64_t>(split) * m + row) * n + col] =
          sum * w_scales[col];
    }
  }
}

template <bool M_GT_8>
__device__ __forceinline__ void accumulate_gated_mix_stream(
    float (&mix_acc)[4],
    const float (&gate_acc)[4],
    const __nv_bfloat16* __restrict__ normed,
    int m,
    int s,
    int h_col,
    int g) {
  if (g < m) {
    const int64_t norm_off =
        (static_cast<int64_t>(g) * HC_STREAMS + s) * HC_H + h_col;
    const float2 nv = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162*>(normed + norm_off));
    const float g0 = __bfloat162float(__float2bfloat16_rn(gate_acc[0]));
    const float g1 = __bfloat162float(__float2bfloat16_rn(gate_acc[1]));
    mix_acc[0] = __fmaf_rn(sigmoid_f32(g0), nv.x, mix_acc[0]);
    mix_acc[1] = __fmaf_rn(sigmoid_f32(g1), nv.y, mix_acc[1]);
  }
  if constexpr (M_GT_8) {
    if (g + 8 < m) {
      const int64_t norm_off =
          (static_cast<int64_t>(g + 8) * HC_STREAMS + s) * HC_H + h_col;
      const float2 nv = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162*>(normed + norm_off));
      const float g2 = __bfloat162float(__float2bfloat16_rn(gate_acc[2]));
      const float g3 = __bfloat162float(__float2bfloat16_rn(gate_acc[3]));
      mix_acc[2] = __fmaf_rn(sigmoid_f32(g2), nv.x, mix_acc[2]);
      mix_acc[3] = __fmaf_rn(sigmoid_f32(g3), nv.y, mix_acc[3]);
    }
  }
}

template <bool M_GT_8>
__device__ __forceinline__ void store_gated_mix_out(
    __nv_bfloat16* __restrict__ out,
    const float (&mix_acc)[4],
    int m,
    int h_col,
    int g) {
  if (g < m) {
    *reinterpret_cast<__nv_bfloat162*>(
        out + static_cast<int64_t>(g) * HC_H + h_col) =
        __floats2bfloat162_rn(mix_acc[0] * 0.25f, mix_acc[1] * 0.25f);
  }
  if constexpr (M_GT_8) {
    if (g + 8 < m) {
      *reinterpret_cast<__nv_bfloat162*>(
          out + static_cast<int64_t>(g + 8) * HC_H + h_col) =
          __floats2bfloat162_rn(mix_acc[2] * 0.25f, mix_acc[3] * 0.25f);
    }
  }
}

template <bool M_GT_8>
__device__ __forceinline__ void run_hc_up_gated_mix_bf16(
    const __nv_bfloat16 (&s_lowrank)[HC_MAX_M][HC_UP_SMEM_STRIDE],
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ out,
    int m,
    int h_base) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int h_col = h_base + 2 * t;

  const uint32_t* sr0_base = reinterpret_cast<const uint32_t*>(s_lowrank[g]);
  const uint32_t* sr1_base =
      M_GT_8 ? reinterpret_cast<const uint32_t*>(s_lowrank[g + 8]) : nullptr;

  float mix_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
  for (int s = 0; s < HC_STREAMS; ++s) {
    const int w_row = s * HC_H + h_base + g;
    const uint4* wr = reinterpret_cast<const uint4*>(
        w_up + static_cast<int64_t>(w_row) * HC_R);
    float gate_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k_step = 0; k_step < HC_R / 32; ++k_step) {
      const uint4 b = transpose_words(wr[k_step * 4 + t], t);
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

    accumulate_gated_mix_stream<M_GT_8>(
        mix_acc, gate_acc, normed, m, s, h_col, g);
  }

  store_gated_mix_out<M_GT_8>(out, mix_acc, m, h_col, g);
}

template <bool M_GT_8>
__device__ __forceinline__ void run_hc_up_gated_mix_w8a16(
    const __nv_bfloat16 (&s_lowrank)[HC_MAX_M][HC_UP_SMEM_STRIDE],
    const int8_t* __restrict__ w_up_q,
    const float* __restrict__ w_up_scales,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ out,
    int m,
    int h_base) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int h_col = h_base + 2 * t;

  const uint32_t* sr0_base = reinterpret_cast<const uint32_t*>(s_lowrank[g]);
  const uint32_t* sr1_base =
      M_GT_8 ? reinterpret_cast<const uint32_t*>(s_lowrank[g + 8]) : nullptr;

  float mix_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
  for (int s = 0; s < HC_STREAMS; ++s) {
    const int w_row = s * HC_H + h_base + g;
    const uint4* wr = reinterpret_cast<const uint4*>(
        w_up_q + static_cast<int64_t>(w_row) * HC_R);
    float gate_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k_step = 0; k_step < HC_R / 64; ++k_step) {
      const uint4 pt = permute_s8x16_for_mma(wr[k_step * 4 + t], t);
      const uint32_t* sr0 = sr0_base + k_step * 32;
      const uint32_t* sr1 = M_GT_8 ? (sr1_base + k_step * 32) : nullptr;

      uint32_t b0, b1;
      unpack_s8x4_to_bf16x2(pt.x, b0, b1);
      mma_m16n8k16_bf16(
          gate_acc, sr0[t], M_GT_8 ? sr1[t] : 0u, sr0[t + 4],
          M_GT_8 ? sr1[t + 4] : 0u, b0, b1);

      unpack_s8x4_to_bf16x2(pt.y, b0, b1);
      mma_m16n8k16_bf16(
          gate_acc, sr0[t + 8], M_GT_8 ? sr1[t + 8] : 0u, sr0[t + 12],
          M_GT_8 ? sr1[t + 12] : 0u, b0, b1);

      unpack_s8x4_to_bf16x2(pt.z, b0, b1);
      mma_m16n8k16_bf16(
          gate_acc, sr0[t + 16], M_GT_8 ? sr1[t + 16] : 0u, sr0[t + 20],
          M_GT_8 ? sr1[t + 20] : 0u, b0, b1);

      unpack_s8x4_to_bf16x2(pt.w, b0, b1);
      mma_m16n8k16_bf16(
          gate_acc, sr0[t + 24], M_GT_8 ? sr1[t + 24] : 0u, sr0[t + 28],
          M_GT_8 ? sr1[t + 28] : 0u, b0, b1);
    }

    const float2 sc = *reinterpret_cast<const float2*>(
        w_up_scales + s * HC_H + h_col);
    gate_acc[0] *= sc.x;
    gate_acc[1] *= sc.y;
    if constexpr (M_GT_8) {
      gate_acc[2] *= sc.x;
      gate_acc[3] *= sc.y;
    }

    accumulate_gated_mix_stream<M_GT_8>(
        mix_acc, gate_acc, normed, m, s, h_col, g);
  }

  store_gated_mix_out<M_GT_8>(out, mix_acc, m, h_col, g);
}

}  // namespace

// 1. Fused HC stream combine + Gemma RMSNorm.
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
      const float inj_w = 2.0f * sigmoid_f32(inj * 0.25f);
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
  const float scale = rsqrtf(total_sq / static_cast<float>(HC_H) + eps);

  normed4[tid] = norm_vec_bf16(c0, weight4[tid], scale);
  if (tid < 64) {
    normed4[tid + 256] = norm_vec_bf16(c1, weight4[tid + 256], scale);
  }
}

// 2. SM80 Tensor-Core split-K=4 BF16 hc_down GEMM: X[M, K] @ W[N, K]^T -> partials[4, M, N].
// Grid: (cdiv(N, 16), 4, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void hc_down_bf16_splitk_cuda(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partials,
    int32_t m,
    int32_t n,
    int32_t k) {
  if (m <= 0 || m > HC_MAX_M || n <= 0 || k <= 0 || (k & 63) != 0) {
    return;
  }
  const int n0 = static_cast<int>(blockIdx.x) * HC_DOWN_N_TILE;
  const int split = static_cast<int>(blockIdx.y);
  if (n0 >= n || split >= HC_SPLIT_K) {
    return;
  }

  __shared__ float smem[4][16][16];
  if (m > 8) {
    run_hc_down_bf16_splitk<true>(x, w, partials, m, n, k, n0, split, smem);
  } else {
    run_hc_down_bf16_splitk<false>(x, w, partials, m, n, k, n0, split, smem);
  }
}

// 3. SM80 Tensor-Core split-K=4 W8A16 hc_down GEMM: X[M, K] @ (W_q[N, K] * scales[N])^T -> partials[4, M, N].
// Grid: (cdiv(N, 16), 4, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void hc_down_w8a16_splitk_cuda(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_scales,
    float* __restrict__ partials,
    int32_t m,
    int32_t n,
    int32_t k) {
  if (m <= 0 || m > HC_MAX_M || n <= 0 || k <= 0 || (k & 63) != 0) {
    return;
  }
  const int n0 = static_cast<int>(blockIdx.x) * HC_DOWN_N_TILE;
  const int split = static_cast<int>(blockIdx.y);
  if (n0 >= n || split >= HC_SPLIT_K) {
    return;
  }

  __shared__ float smem[4][16][16];
  if (m > 8) {
    run_hc_down_w8a16_splitk<true>(
        x, w_q, w_scales, partials, m, n, k, n0, split, smem);
  } else {
    run_hc_down_w8a16_splitk<false>(
        x, w_q, w_scales, partials, m, n, k, n0, split, smem);
  }
}

// 4. Split-K=4 FP32 reduction + exact hc_down_epilogue:
//    sums partials[0..4, m, col] in FP32, rounds to BF16 (projected),
//    writes lowrank[m, col] = bf16((projected/4) * sigmoid(projected/4)) for col < 320,
//    and injection[m, col - 320] = projected for 320 <= col < 324 when n > 320.
// Grid: (M, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void hc_down_reduce_epilogue_cuda(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ lowrank_out,
    __nv_bfloat16* __restrict__ injection_out,
    int32_t m,
    int32_t n) {
  if (m <= 0 || n <= 0) {
    return;
  }
  const int token = static_cast<int>(blockIdx.x);
  if (token >= m) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int64_t split_stride = static_cast<int64_t>(m) * n;
  const int64_t row_base = static_cast<int64_t>(token) * n;

  for (int col = tid; col < HC_R + HC_STREAMS; col += 256) {
    if (col < HC_R) {
      __nv_bfloat16 projected = __float2bfloat16_rn(0.0f);
      if (col < n) {
        const int64_t base = row_base + col;
        const float sum =
            (partials[base] + partials[split_stride + base]) +
            (partials[2 * split_stride + base] + partials[3 * split_stride + base]);
        projected = __float2bfloat16_rn(sum);
      }
      const float scaled = __bfloat162float(projected) * 0.25f;
      const float sig = sigmoid_f32(scaled);
      lowrank_out[static_cast<int64_t>(token) * HC_R + col] =
          __float2bfloat16_rn(scaled * sig);
    } else if (col < n) {
      const int64_t base = row_base + col;
      const float sum =
          (partials[base] + partials[split_stride + base]) +
          (partials[2 * split_stride + base] + partials[3 * split_stride + base]);
      injection_out[static_cast<int64_t>(token) * HC_STREAMS + (col - HC_R)] =
          __float2bfloat16_rn(sum);
    }
  }
}

// 5. Fused BF16 hc_up (lowrank[M, 320] @ W_up[10240, 320]^T) + hc_gated_mix_chunks.
// Grid: (cdiv(2560, 32), 1, 1) = (80, 1, 1), Block: (128, 1, 1).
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
  const int tid = static_cast<int>(threadIdx.x);
  const uint4* lowrank4 = reinterpret_cast<const uint4*>(lowrank);
  for (int idx = tid; idx < HC_MAX_M * (HC_R / 8); idx += 128) {
    const int row = idx / (HC_R / 8);
    const int vec = idx - row * (HC_R / 8);
    reinterpret_cast<uint4*>(s_lowrank[row])[vec] =
        (row < m) ? lowrank4[idx] : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int h_base = h0 + warp * 8;
  if (m > 8) {
    run_hc_up_gated_mix_bf16<true>(s_lowrank, w_up, normed, out, m, h_base);
  } else {
    run_hc_up_gated_mix_bf16<false>(s_lowrank, w_up, normed, out, m, h_base);
  }
}

// 6. Fused W8A16 hc_up (lowrank[M, 320] @ (W_up_q[10240, 320] * scales)^T) + hc_gated_mix_chunks.
// Grid: (cdiv(2560, 32), 1, 1) = (80, 1, 1), Block: (128, 1, 1).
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
  const int tid = static_cast<int>(threadIdx.x);
  const uint4* lowrank4 = reinterpret_cast<const uint4*>(lowrank);
  for (int idx = tid; idx < HC_MAX_M * (HC_R / 8); idx += 128) {
    const int row = idx / (HC_R / 8);
    const int vec = idx - row * (HC_R / 8);
    reinterpret_cast<uint4*>(s_lowrank[row])[vec] =
        (row < m) ? lowrank4[idx] : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int h_base = h0 + warp * 8;
  if (m > 8) {
    run_hc_up_gated_mix_w8a16<true>(
        s_lowrank, w_up_q, w_up_scales, normed, out, m, h_base);
  } else {
    run_hc_up_gated_mix_w8a16<false>(
        s_lowrank, w_up_q, w_up_scales, normed, out, m, h_base);
  }
}
