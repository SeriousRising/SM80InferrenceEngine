// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA Zero-Global-Split-K Tensor-Core BF16 GEMM Pack (Wave D7 / Q47 + Wave V2A).
//
// Seven entry points in one SM80 cubin (`small_gemm_cuda.cubin`), zero PyTorch
// headers, 0 B stack frame / 0 B local spills, 0 B global workspace VRAM:
//   1. bf16_gemm_tc_m8_n8_cuda:
//      C[M, ldc] = A[M, K] @ B[N, K]^T for 1 <= M <= 8, N % 8 == 0, K % 64 == 0,
//      ldc >= N. N_TILE = 8 (225 CTAs at N=1800 -> 3.04 CTAs/SM = 12-16 warps/SM
//      on CMP 170HX 74 SMs, 100% aligned with zero tail), 4 K-warps (128 threads),
//      SM80 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (FP32 accumulate),
//      4-deep LDG.E.128 weight ring pipeline, exact fixed-order ((w0+w1)+(w2+w3))
//      intra-CTA FP32 reduction in padded s_reduce[4][8][9] (1,152 B static smem).
//   2. bf16_gemm_tc_m8_n16_cuda:
//      Same contract with N_TILE = 16 (113 CTAs at N=1800, col < N tail guard for
//      N % 16 == 8), 4 K-warps (128 threads), transposed m16n8k16 (B[16, 16] as A,
//      A[8, 16] as B for 100% Tensor-Core utilization and half the A reads/MMAs),
//      3-deep LDG.E.128 dual-row weight ring pipeline, exact fixed-order
//      ((w0+w1)+(w2+w3)) bank-conflict-free intra-CTA FP32 reduction in 2,560 B
//      static shared memory.
//   3. bf16_silu_mul_gemm_tc_m8_n8_cuda (Wave V2A, --qwen-fused-shared-down):
//      Fused silu(gate) * up (exact BF16 rounding matching silu_and_mul_strided_bf16)
//      + shared_down GEMM C[M, ldc] = silu_mul(GateUp[M, lda]) @ B[N, K]^T for
//      1 <= M <= 8, N % 8 == 0, K % 64 == 0, lda >= 2*K, lda % 8 == 0, ldc >= N.
//      Eliminates silu_and_mul_strided_bf16 + shared_hidden HBM round-trip + cuBLASLt.
//   4. bf16_silu_mul_gemm_tc_m8_n16_cuda (Wave V2A):
//      N_TILE = 16 transposed variant of bf16_silu_mul_gemm_tc_m8_n8_cuda.
//   5. bf16_repack_b_tc_m8_cuda (Wave V2A, --small-gemm-prepack-b):
//      One-time load-time bijection repack of row-major BF16 B[N, K] into
//      tile-major MMA-ready layout [N/8, K/32, 32 lanes] uint4 (exact N*K*2 B,
//      non-aliasing so row-major B stays intact for M > 8 cuBLASLt fallback).
//   6. bf16_gemm_tc_m8_n8_prepacked_cuda (Wave V2A, --small-gemm-prepack-b):
//      Prepacked N_TILE = 8 GEMM reading 100% coalesced 512 B/warp MMA-ready B
//      with zero B-side transpose_words warp shuffles (0 ULP bit-exact with n8).
//   7. bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda (Wave V2A, --small-gemm-prepack-b):
//      Prepacked fused silu_and_mul + shared_down N_TILE = 8 GEMM (0 ULP bit-exact
//      with bf16_silu_mul_gemm_tc_m8_n8_cuda).

#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

namespace {

constexpr int TC_M8_MAX_M = 8;
constexpr int TC_M8_K_WARPS = 4;
constexpr int TC_M8_THREADS = TC_M8_K_WARPS * 32;  // 128
constexpr int TC_M8_N8_TILE = 8;
constexpr int TC_M8_N8_SMEM_STRIDE = 9;
constexpr int TC_M8_N16_TILE = 16;
// Stride 20 floats for [8][20]: 2*t*20 + g = 40*t + g == 8*t + g (mod 32)
// spans all 32 shared-memory banks with 0 bank conflicts across (g=0..7, t=0..3).
constexpr int TC_M8_N16_SMEM_STRIDE = 20;
constexpr int TC_M8_SMALL_N_MAX_N = 512;
constexpr int TC_M8_SMALL_N_MAX_SPLIT_K = 8;

__device__ __forceinline__ uint32_t select_word(uint4 v, int i) {
  return (i & 2) ? ((i & 1) ? v.w : v.z) : ((i & 1) ? v.y : v.x);
}

// 4x4 lane-group word transpose across t = lane & 3 in 3 warp XOR shuffles.
// Each lane (g, t) starts with 8 BF16 elements [8*t .. 8*t + 7] (4 bf16x2 words).
// After transpose_words, lane (g, t) holds:
//   .x = k {2*t,      2*t + 1}
//   .y = k {8 + 2*t,  8 + 2*t + 1}
//   .z = k {16 + 2*t, 16 + 2*t + 1}
//   .w = k {24 + 2*t, 24 + 2*t + 1}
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

// Exact BF16 silu(gate) * up matching silu_and_mul_strided_bf16 bit-for-bit:
//   sig = 1.0f / (1.0f + expf(-gate)); out = __float2bfloat16_rn(gate * sig * up).
__device__ __forceinline__ uint32_t silu_mul_pair_bf16(uint32_t gate_pair, uint32_t up_pair) {
  const float g0 = __uint_as_float(gate_pair << 16);
  const float g1 = __uint_as_float(gate_pair & 0xffff0000u);
  const float u0 = __uint_as_float(up_pair << 16);
  const float u1 = __uint_as_float(up_pair & 0xffff0000u);
  const float sig0 = 1.0f / (1.0f + expf(-g0));
  const float sig1 = 1.0f / (1.0f + expf(-g1));
  const __nv_bfloat162 h = __floats2bfloat162_rn(g0 * sig0 * u0, g1 * sig1 * u1);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 load_silu_mul_vector(
    const uint4* gate_row,
    const uint4* up_row,
    int chunk) {
  if (gate_row == nullptr) {
    return make_uint4(0u, 0u, 0u, 0u);
  }
  const uint4 gv = __ldg(gate_row + chunk);
  const uint4 uv = __ldg(up_row + chunk);
  return make_uint4(
      silu_mul_pair_bf16(gv.x, uv.x),
      silu_mul_pair_bf16(gv.y, uv.y),
      silu_mul_pair_bf16(gv.z, uv.z),
      silu_mul_pair_bf16(gv.w, uv.w));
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

// K=32 step for N_TILE=8: A[M<=8, 32] as m16 upper half, B[8, 32] as n8.
// Produces acc[0] = C[g, 2*t], acc[1] = C[g, 2*t + 1].
template <bool FusedSiluMul>
__device__ __forceinline__ void mma_step32_n8(
    float (&acc)[4],
    const uint4* a_row,
    const uint4* up_row,
    int chunk,
    int t,
    uint4 b) {
  const uint4 raw_a =
      FusedSiluMul ? load_silu_mul_vector(a_row, up_row, chunk) : load_vector<true>(a_row, chunk);
  const uint4 a = transpose_words(raw_a, t);
  mma_m16n8k16_bf16(acc, a.x, 0u, a.y, 0u, b.x, b.y);
  mma_m16n8k16_bf16(acc, a.z, 0u, a.w, 0u, b.z, b.w);
}

// K=32 step for N_TILE=16: transposed orientation with B[16, 32] as m16 and
// A[M<=8, 32] as n8. Full 16x8 Tensor-Core utilization with 1 A-load per 16 N-cols.
// Produces:
//   acc[0] = C[2*t,     n0 + g]
//   acc[1] = C[2*t + 1, n0 + g]
//   acc[2] = C[2*t,     n0 + g + 8]
//   acc[3] = C[2*t + 1, n0 + g + 8]
template <bool FusedSiluMul>
__device__ __forceinline__ void mma_step32_n16(
    float (&acc)[4],
    const uint4* a_row,
    const uint4* up_row,
    int chunk,
    int t,
    uint4 b0,
    uint4 b1) {
  const uint4 raw_a =
      FusedSiluMul ? load_silu_mul_vector(a_row, up_row, chunk) : load_vector<true>(a_row, chunk);
  const uint4 a = transpose_words(raw_a, t);
  mma_m16n8k16_bf16(acc, b0.x, b1.x, b0.y, b1.y, a.x, a.y);
  mma_m16n8k16_bf16(acc, b0.z, b1.z, b0.w, b1.w, a.z, a.w);
}

__device__ __forceinline__ bool valid_args(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* c,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t ldc) {
  if (a == nullptr || b == nullptr || c == nullptr) {
    return false;
  }
  if (m < 1 || m > TC_M8_MAX_M || n < 8 || (n & 7) != 0 || k < 64 || (k & 63) != 0 ||
      ldc < n) {
    return false;
  }
  if (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 15u) != 0u) {
    return false;
  }
  return true;
}

__device__ __forceinline__ bool valid_silu_mul_args(
    const __nv_bfloat16* gate_up,
    const __nv_bfloat16* b,
    __nv_bfloat16* c,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t lda,
    int32_t ldc) {
  if (!valid_args(gate_up, b, c, m, n, k, ldc)) {
    return false;
  }
  if (lda < 2 * k || (lda & 7) != 0) {
    return false;
  }
  return true;
}

__device__ __forceinline__ bool valid_repack_args(
    const __nv_bfloat16* b_in,
    __nv_bfloat16* b_out,
    int32_t n,
    int32_t k) {
  if (b_in == nullptr || b_out == nullptr || b_in == b_out) {
    return false;
  }
  if (n < 8 || (n & 7) != 0 || k < 64 || (k & 63) != 0) {
    return false;
  }
  if (((reinterpret_cast<uintptr_t>(b_in) | reinterpret_cast<uintptr_t>(b_out)) & 15u) != 0u) {
    return false;
  }
  return true;
}

__device__ __forceinline__ bool valid_small_n_sk_args(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* c,
    float* partials,
    uint32_t* locks,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t ldc,
    int32_t split_k) {
  if (!valid_args(a, b, c, m, n, k, ldc)) {
    return false;
  }
  if (n > TC_M8_SMALL_N_MAX_N || split_k < 1 || split_k > TC_M8_SMALL_N_MAX_SPLIT_K) {
    return false;
  }
  if (split_k > 1 && (partials == nullptr || locks == nullptr)) {
    return false;
  }
  return true;
}

template <bool Prepacked, bool FusedSiluMul>
__device__ __forceinline__ void run_tc_m8_n8(
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    __nv_bfloat16* __restrict__ c_ptr,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t lda,
    int32_t ldc) {
  const int n_tile = static_cast<int>(blockIdx.x);
  const int n0 = n_tile * TC_M8_N8_TILE;
  if (n0 >= n) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const uint4* a_row =
      (g < m) ? reinterpret_cast<const uint4*>(a_ptr + static_cast<int64_t>(g) * lda) : nullptr;
  const uint4* up_row = nullptr;
  if constexpr (FusedSiluMul) {
    if (g < m) {
      up_row = reinterpret_cast<const uint4*>(a_ptr + static_cast<int64_t>(g) * lda + k);
    }
  }

  const int chunks = k >> 3;  // k % 64 == 0 -> chunks % 8 == 0
  const int warp_chunk_base = warp * 4;
  const int num_steps = (chunks > warp_chunk_base) ? ((chunks - warp_chunk_base + 15) >> 4) : 0;
  const int c_start = warp_chunk_base + t;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if constexpr (Prepacked) {
    const int num_k32 = k >> 5;
    const uint4* b_step_ptr = reinterpret_cast<const uint4*>(b_ptr) +
                              (static_cast<int64_t>(n_tile) * num_k32 + warp) * 32 + lane;
    if (num_steps >= 4) {
      int c = c_start;
      int b_off = 0;
      uint4 w0 = b_step_ptr[b_off];
      uint4 w1 = b_step_ptr[b_off + 128];
      uint4 w2 = b_step_ptr[b_off + 256];
      uint4 w3 = b_step_ptr[b_off + 384];

      int s = 0;
      for (; s + 7 < num_steps; s += 4, c += 64, b_off += 512) {
        {
          const uint4 b = w0;
          w0 = b_step_ptr[b_off + 512];
          mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c, t, b);
        }
        {
          const uint4 b = w1;
          w1 = b_step_ptr[b_off + 640];
          mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 16, t, b);
        }
        {
          const uint4 b = w2;
          w2 = b_step_ptr[b_off + 768];
          mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 32, t, b);
        }
        {
          const uint4 b = w3;
          w3 = b_step_ptr[b_off + 896];
          mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 48, t, b);
        }
      }

      const int rem = num_steps - s;  // in [4, 7]
      {
        const uint4 b = w0;
        if (rem > 4) {
          w0 = b_step_ptr[b_off + 512];
        }
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c, t, b);
      }
      {
        const uint4 b = w1;
        if (rem > 5) {
          w1 = b_step_ptr[b_off + 640];
        }
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 16, t, b);
      }
      {
        const uint4 b = w2;
        if (rem > 6) {
          w2 = b_step_ptr[b_off + 768];
        }
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 32, t, b);
      }
      {
        const uint4 b = w3;
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 48, t, b);
      }
      if (rem > 4) {
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 64, t, w0);
      }
      if (rem > 5) {
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 80, t, w1);
      }
      if (rem > 6) {
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 96, t, w2);
      }
    } else {
      for (int s = 0; s < num_steps; ++s) {
        const int c = c_start + s * 16;
        const uint4 b = b_step_ptr[s * 128];
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c, t, b);
      }
    }
  } else {
    const uint4* b_row =
        (n0 + g < n) ? reinterpret_cast<const uint4*>(b_ptr + static_cast<int64_t>(n0 + g) * k)
                     : nullptr;
    if (num_steps >= 4) {
      int c = c_start;
      uint4 w0 = load_vector<false>(b_row, c);
      uint4 w1 = load_vector<false>(b_row, c + 16);
      uint4 w2 = load_vector<false>(b_row, c + 32);
      uint4 w3 = load_vector<false>(b_row, c + 48);

      int s = 0;
      for (; s + 7 < num_steps; s += 4, c += 64) {
        {
          const uint4 b = transpose_words(w0, t);
          w0 = load_vector<false>(b_row, c + 64);
          mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c, t, b);
        }
        {
          const uint4 b = transpose_words(w1, t);
          w1 = load_vector<false>(b_row, c + 80);
          mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 16, t, b);
        }
        {
          const uint4 b = transpose_words(w2, t);
          w2 = load_vector<false>(b_row, c + 96);
          mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 32, t, b);
        }
        {
          const uint4 b = transpose_words(w3, t);
          w3 = load_vector<false>(b_row, c + 112);
          mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 48, t, b);
        }
      }

      const int rem = num_steps - s;  // in [4, 7]
      {
        const uint4 b = transpose_words(w0, t);
        if (rem > 4) {
          w0 = load_vector<false>(b_row, c + 64);
        }
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c, t, b);
      }
      {
        const uint4 b = transpose_words(w1, t);
        if (rem > 5) {
          w1 = load_vector<false>(b_row, c + 80);
        }
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 16, t, b);
      }
      {
        const uint4 b = transpose_words(w2, t);
        if (rem > 6) {
          w2 = load_vector<false>(b_row, c + 96);
        }
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 32, t, b);
      }
      {
        const uint4 b = transpose_words(w3, t);
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 48, t, b);
      }
      if (rem > 4) {
        const uint4 b = transpose_words(w0, t);
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 64, t, b);
      }
      if (rem > 5) {
        const uint4 b = transpose_words(w1, t);
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 80, t, b);
      }
      if (rem > 6) {
        const uint4 b = transpose_words(w2, t);
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c + 96, t, b);
      }
    } else {
      for (int s = 0; s < num_steps; ++s) {
        const int c = c_start + s * 16;
        const uint4 b = transpose_words(load_vector<false>(b_row, c), t);
        mma_step32_n8<FusedSiluMul>(acc, a_row, up_row, c, t, b);
      }
    }
  }

  __shared__ float s_reduce[TC_M8_K_WARPS][TC_M8_MAX_M][TC_M8_N8_SMEM_STRIDE];
  s_reduce[warp][g][2 * t] = acc[0];
  s_reduce[warp][g][2 * t + 1] = acc[1];
  __syncthreads();

  if (tid < m * TC_M8_N8_TILE) {
    const int r = tid >> 3;
    const int col_local = tid & 7;
    const int col = n0 + col_local;
    if (col < n) {
      const float sum =
          (s_reduce[0][r][col_local] + s_reduce[1][r][col_local]) +
          (s_reduce[2][r][col_local] + s_reduce[3][r][col_local]);
      c_ptr[static_cast<int64_t>(r) * ldc + col] = __float2bfloat16_rn(sum);
    }
  }
}

template <bool Prepacked, bool FusedSiluMul>
__device__ __forceinline__ void run_tc_m8_n16(
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    __nv_bfloat16* __restrict__ c_ptr,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t lda,
    int32_t ldc) {
  const int n_tile16 = static_cast<int>(blockIdx.x);
  const int n0 = n_tile16 * TC_M8_N16_TILE;
  if (n0 >= n) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const uint4* a_row =
      (g < m) ? reinterpret_cast<const uint4*>(a_ptr + static_cast<int64_t>(g) * lda) : nullptr;
  const uint4* up_row = nullptr;
  if constexpr (FusedSiluMul) {
    if (g < m) {
      up_row = reinterpret_cast<const uint4*>(a_ptr + static_cast<int64_t>(g) * lda + k);
    }
  }

  const int chunks = k >> 3;  // k % 64 == 0 -> chunks % 8 == 0
  const int warp_chunk_base = warp * 4;
  const int num_steps = (chunks > warp_chunk_base) ? ((chunks - warp_chunk_base + 15) >> 4) : 0;
  const int c_start = warp_chunk_base + t;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if constexpr (Prepacked) {
    const int num_k32 = k >> 5;
    const int tile0 = n_tile16 * 2;
    const int tile1 = tile0 + 1;
    const uint4* b0_step_ptr = reinterpret_cast<const uint4*>(b_ptr) +
                               (static_cast<int64_t>(tile0) * num_k32 + warp) * 32 + lane;
    const uint4* b1_step_ptr =
        (n0 + 8 < n)
            ? (reinterpret_cast<const uint4*>(b_ptr) +
               (static_cast<int64_t>(tile1) * num_k32 + warp) * 32 + lane)
            : nullptr;

    if (num_steps >= 3) {
      int c = c_start;
      int b_off = 0;
      uint4 w0a = b0_step_ptr[b_off];
      uint4 w0b = load_vector<false>(b1_step_ptr, b_off);
      uint4 w1a = b0_step_ptr[b_off + 128];
      uint4 w1b = load_vector<false>(b1_step_ptr, b_off + 128);
      uint4 w2a = b0_step_ptr[b_off + 256];
      uint4 w2b = load_vector<false>(b1_step_ptr, b_off + 256);

      int s = 0;
      for (; s + 5 < num_steps; s += 3, c += 48, b_off += 384) {
        {
          const uint4 b0 = w0a;
          const uint4 b1 = w0b;
          w0a = b0_step_ptr[b_off + 384];
          w0b = load_vector<false>(b1_step_ptr, b_off + 384);
          mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c, t, b0, b1);
        }
        {
          const uint4 b0 = w1a;
          const uint4 b1 = w1b;
          w1a = b0_step_ptr[b_off + 512];
          w1b = load_vector<false>(b1_step_ptr, b_off + 512);
          mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c + 16, t, b0, b1);
        }
        {
          const uint4 b0 = w2a;
          const uint4 b1 = w2b;
          w2a = b0_step_ptr[b_off + 640];
          w2b = load_vector<false>(b1_step_ptr, b_off + 640);
          mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c + 32, t, b0, b1);
        }
      }

      const int rem = num_steps - s;  // in [3, 5]
      {
        const uint4 b0 = w0a;
        const uint4 b1 = w0b;
        if (rem > 3) {
          w0a = b0_step_ptr[b_off + 384];
          w0b = load_vector<false>(b1_step_ptr, b_off + 384);
        }
        mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c, t, b0, b1);
      }
      {
        const uint4 b0 = w1a;
        const uint4 b1 = w1b;
        if (rem > 4) {
          w1a = b0_step_ptr[b_off + 512];
          w1b = load_vector<false>(b1_step_ptr, b_off + 512);
        }
        mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c + 16, t, b0, b1);
      }
      {
        const uint4 b0 = w2a;
        const uint4 b1 = w2b;
        mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c + 32, t, b0, b1);
      }
      if (rem > 3) {
        mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c + 48, t, w0a, w0b);
      }
      if (rem > 4) {
        mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c + 64, t, w1a, w1b);
      }
    } else {
      for (int s = 0; s < num_steps; ++s) {
        const int c = c_start + s * 16;
        const int b_off = s * 128;
        const uint4 b0 = b0_step_ptr[b_off];
        const uint4 b1 = load_vector<false>(b1_step_ptr, b_off);
        mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c, t, b0, b1);
      }
    }
  } else {
    const uint4* b0_row =
        (n0 + g < n) ? reinterpret_cast<const uint4*>(b_ptr + static_cast<int64_t>(n0 + g) * k)
                     : nullptr;
    const uint4* b1_row =
        (n0 + g + 8 < n)
            ? reinterpret_cast<const uint4*>(b_ptr + static_cast<int64_t>(n0 + g + 8) * k)
            : nullptr;

    if (num_steps >= 3) {
      int c = c_start;
      uint4 w0a = load_vector<false>(b0_row, c);
      uint4 w0b = load_vector<false>(b1_row, c);
      uint4 w1a = load_vector<false>(b0_row, c + 16);
      uint4 w1b = load_vector<false>(b1_row, c + 16);
      uint4 w2a = load_vector<false>(b0_row, c + 32);
      uint4 w2b = load_vector<false>(b1_row, c + 32);

      int s = 0;
      for (; s + 5 < num_steps; s += 3, c += 48) {
        {
          const uint4 b0 = transpose_words(w0a, t);
          const uint4 b1 = transpose_words(w0b, t);
          w0a = load_vector<false>(b0_row, c + 48);
          w0b = load_vector<false>(b1_row, c + 48);
          mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c, t, b0, b1);
        }
        {
          const uint4 b0 = transpose_words(w1a, t);
          const uint4 b1 = transpose_words(w1b, t);
          w1a = load_vector<false>(b0_row, c + 64);
          w1b = load_vector<false>(b1_row, c + 64);
          mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c + 16, t, b0, b1);
        }
        {
          const uint4 b0 = transpose_words(w2a, t);
          const uint4 b1 = transpose_words(w2b, t);
          w2a = load_vector<false>(b0_row, c + 80);
          w2b = load_vector<false>(b1_row, c + 80);
          mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c + 32, t, b0, b1);
        }
      }

      const int rem = num_steps - s;  // in [3, 5]
      {
        const uint4 b0 = transpose_words(w0a, t);
        const uint4 b1 = transpose_words(w0b, t);
        if (rem > 3) {
          w0a = load_vector<false>(b0_row, c + 48);
          w0b = load_vector<false>(b1_row, c + 48);
        }
        mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c, t, b0, b1);
      }
      {
        const uint4 b0 = transpose_words(w1a, t);
        const uint4 b1 = transpose_words(w1b, t);
        if (rem > 4) {
          w1a = load_vector<false>(b0_row, c + 64);
          w1b = load_vector<false>(b1_row, c + 64);
        }
        mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c + 16, t, b0, b1);
      }
      {
        const uint4 b0 = transpose_words(w2a, t);
        const uint4 b1 = transpose_words(w2b, t);
        mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c + 32, t, b0, b1);
      }
      if (rem > 3) {
        const uint4 b0 = transpose_words(w0a, t);
        const uint4 b1 = transpose_words(w0b, t);
        mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c + 48, t, b0, b1);
      }
      if (rem > 4) {
        const uint4 b0 = transpose_words(w1a, t);
        const uint4 b1 = transpose_words(w1b, t);
        mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c + 64, t, b0, b1);
      }
    } else {
      for (int s = 0; s < num_steps; ++s) {
        const int c = c_start + s * 16;
        const uint4 b0 = transpose_words(load_vector<false>(b0_row, c), t);
        const uint4 b1 = transpose_words(load_vector<false>(b1_row, c), t);
        mma_step32_n16<FusedSiluMul>(acc, a_row, up_row, c, t, b0, b1);
      }
    }
  }

  __shared__ float s_reduce[TC_M8_K_WARPS][TC_M8_MAX_M][TC_M8_N16_SMEM_STRIDE];
  s_reduce[warp][2 * t][g] = acc[0];
  s_reduce[warp][2 * t + 1][g] = acc[1];
  s_reduce[warp][2 * t][g + 8] = acc[2];
  s_reduce[warp][2 * t + 1][g + 8] = acc[3];
  __syncthreads();

  const int r = tid >> 4;          // 0..7
  const int col_local = tid & 15;  // 0..15
  const int col = n0 + col_local;
  if (r < m && col < n) {
    const float sum =
        (s_reduce[0][r][col_local] + s_reduce[1][r][col_local]) +
        (s_reduce[2][r][col_local] + s_reduce[3][r][col_local]);
    c_ptr[static_cast<int64_t>(r) * ldc + col] = __float2bfloat16_rn(sum);
  }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(TC_M8_THREADS, 4) bf16_gemm_tc_m8_n8_cuda(
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    __nv_bfloat16* __restrict__ c_ptr,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t ldc) {
  if (!valid_args(a_ptr, b_ptr, c_ptr, m, n, k, ldc)) {
    return;
  }
  run_tc_m8_n8<false, false>(a_ptr, b_ptr, c_ptr, m, n, k, k, ldc);
}

extern "C" __global__ void __launch_bounds__(TC_M8_THREADS, 4) bf16_gemm_tc_m8_n16_cuda(
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    __nv_bfloat16* __restrict__ c_ptr,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t ldc) {
  if (!valid_args(a_ptr, b_ptr, c_ptr, m, n, k, ldc)) {
    return;
  }
  run_tc_m8_n16<false, false>(a_ptr, b_ptr, c_ptr, m, n, k, k, ldc);
}

extern "C" __global__ void __launch_bounds__(TC_M8_THREADS, 4) bf16_silu_mul_gemm_tc_m8_n8_cuda(
    const __nv_bfloat16* __restrict__ gate_up_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    __nv_bfloat16* __restrict__ c_ptr,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t lda,
    int32_t ldc) {
  if (!valid_silu_mul_args(gate_up_ptr, b_ptr, c_ptr, m, n, k, lda, ldc)) {
    return;
  }
  run_tc_m8_n8<false, true>(gate_up_ptr, b_ptr, c_ptr, m, n, k, lda, ldc);
}

extern "C" __global__ void __launch_bounds__(TC_M8_THREADS, 4) bf16_silu_mul_gemm_tc_m8_n16_cuda(
    const __nv_bfloat16* __restrict__ gate_up_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    __nv_bfloat16* __restrict__ c_ptr,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t lda,
    int32_t ldc) {
  if (!valid_silu_mul_args(gate_up_ptr, b_ptr, c_ptr, m, n, k, lda, ldc)) {
    return;
  }
  run_tc_m8_n16<false, true>(gate_up_ptr, b_ptr, c_ptr, m, n, k, lda, ldc);
}

extern "C" __global__ void __launch_bounds__(TC_M8_THREADS, 4) bf16_repack_b_tc_m8_cuda(
    const __nv_bfloat16* __restrict__ b_in_ptr,
    __nv_bfloat16* __restrict__ b_out_ptr,
    int32_t n,
    int32_t k) {
  if (!valid_repack_args(b_in_ptr, b_out_ptr, n, k)) {
    return;
  }
  const int n_tile = static_cast<int>(blockIdx.x);
  const int n0 = n_tile * TC_M8_N8_TILE;
  if (n0 >= n) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int num_k32 = k >> 5;
  const uint4* in_row =
      reinterpret_cast<const uint4*>(b_in_ptr + static_cast<int64_t>(n0 + g) * k);
  uint4* out_tile =
      reinterpret_cast<uint4*>(b_out_ptr) + static_cast<int64_t>(n_tile) * num_k32 * 32;

  for (int kb = warp; kb < num_k32; kb += TC_M8_K_WARPS) {
    const uint4 w = in_row[kb * 4 + t];
    const uint4 pt = transpose_words(w, t);
    out_tile[static_cast<int64_t>(kb) * 32 + lane] = pt;
  }
}

extern "C" __global__ void __launch_bounds__(TC_M8_THREADS, 4) bf16_gemm_tc_m8_n8_prepacked_cuda(
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    __nv_bfloat16* __restrict__ c_ptr,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t ldc) {
  if (!valid_args(a_ptr, b_ptr, c_ptr, m, n, k, ldc)) {
    return;
  }
  run_tc_m8_n8<true, false>(a_ptr, b_ptr, c_ptr, m, n, k, k, ldc);
}

extern "C" __global__ void __launch_bounds__(TC_M8_THREADS, 4)
bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda(
    const __nv_bfloat16* __restrict__ gate_up_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    __nv_bfloat16* __restrict__ c_ptr,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t lda,
    int32_t ldc) {
  if (!valid_silu_mul_args(gate_up_ptr, b_ptr, c_ptr, m, n, k, lda, ldc)) {
    return;
  }
  run_tc_m8_n8<true, true>(gate_up_ptr, b_ptr, c_ptr, m, n, k, lda, ldc);
}

// Wave V5B (--qwen-fused-shared-down-n16 + --small-gemm-prepack-b):
// Prepacked N_TILE=16 fused silu_and_mul + shared_down GEMM reading the exact same
// bf16_repack_b_tc_m8_cuda tile-major layout as n8_prepacked (0 B extra VRAM, 0 ULP
// bit-exact with bf16_silu_mul_gemm_tc_m8_n16_cuda, 160 CTAs = 2.16 waves on 74 SMs).
extern "C" __global__ void __launch_bounds__(TC_M8_THREADS, 4)
bf16_silu_mul_gemm_tc_m8_n16_prepacked_cuda(
    const __nv_bfloat16* __restrict__ gate_up_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    __nv_bfloat16* __restrict__ c_ptr,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t lda,
    int32_t ldc) {
  if (!valid_silu_mul_args(gate_up_ptr, b_ptr, c_ptr, m, n, k, lda, ldc)) {
    return;
  }
  run_tc_m8_n16<true, true>(gate_up_ptr, b_ptr, c_ptr, m, n, k, lda, ldc);
}

// Wave V5B (--qwen-small-bf16-tc): Small-N Split-K SM80 Tensor-Core BF16 GEMM for
// 1 <= M <= 8, 8 <= N <= 512 (N % 8 == 0), K >= 64 (K % 64 == 0), 1 <= split_k <= 8
// (e.g. in_proj_ba [96, 2560], ple_kv_proj [256, 2560], unfused router [512, 2560]).
// Grid: (cdiv(N, 8), split_k, 1), Block: (128, 1, 1) (4 K-warps per CTA).
// Deterministic fixed-order (0..split_k-1) self-cleaning last-CTA L2 reduction via
// atom.acq_rel.gpu.global.add.u32 + atomicExch reset (zero memset launch, 0 B spills).
extern "C" __global__ void __launch_bounds__(TC_M8_THREADS, 4)
bf16_gemm_tc_m8_small_n_sk_cuda(
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    __nv_bfloat16* __restrict__ c_ptr,
    float* __restrict__ partials_ptr,
    uint32_t* __restrict__ locks_ptr,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t ldc,
    int32_t split_k) {
  if (!valid_small_n_sk_args(a_ptr, b_ptr, c_ptr, partials_ptr, locks_ptr, m, n, k, ldc,
                             split_k)) {
    return;
  }
  const int n_tile = static_cast<int>(blockIdx.x);
  const int split_id = static_cast<int>(blockIdx.y);
  const int n0 = n_tile * TC_M8_N8_TILE;
  if (n0 >= n || split_id >= split_k) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const uint4* a_row =
      (g < m) ? reinterpret_cast<const uint4*>(a_ptr + static_cast<int64_t>(g) * k) : nullptr;
  const uint4* b_row =
      (n0 + g < n) ? reinterpret_cast<const uint4*>(b_ptr + static_cast<int64_t>(n0 + g) * k)
                   : nullptr;

  const int num_k32 = k >> 5;
  const int k32_begin = (split_id * num_k32) / split_k;
  const int k32_end = ((split_id + 1) * num_k32) / split_k;
  const int slice_k32 = k32_end - k32_begin;
  const int num_steps = (slice_k32 > warp) ? ((slice_k32 - warp + 3) >> 2) : 0;
  const int c_start = (k32_begin + warp) * 4 + t;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (num_steps >= 4) {
    int c = c_start;
    uint4 w0 = load_vector<false>(b_row, c);
    uint4 w1 = load_vector<false>(b_row, c + 16);
    uint4 w2 = load_vector<false>(b_row, c + 32);
    uint4 w3 = load_vector<false>(b_row, c + 48);

    int s = 0;
    for (; s + 7 < num_steps; s += 4, c += 64) {
      {
        const uint4 b = transpose_words(w0, t);
        w0 = load_vector<false>(b_row, c + 64);
        mma_step32_n8<false>(acc, a_row, nullptr, c, t, b);
      }
      {
        const uint4 b = transpose_words(w1, t);
        w1 = load_vector<false>(b_row, c + 80);
        mma_step32_n8<false>(acc, a_row, nullptr, c + 16, t, b);
      }
      {
        const uint4 b = transpose_words(w2, t);
        w2 = load_vector<false>(b_row, c + 96);
        mma_step32_n8<false>(acc, a_row, nullptr, c + 32, t, b);
      }
      {
        const uint4 b = transpose_words(w3, t);
        w3 = load_vector<false>(b_row, c + 112);
        mma_step32_n8<false>(acc, a_row, nullptr, c + 48, t, b);
      }
    }

    const int rem = num_steps - s;  // in [4, 7]
    {
      const uint4 b = transpose_words(w0, t);
      if (rem > 4) {
        w0 = load_vector<false>(b_row, c + 64);
      }
      mma_step32_n8<false>(acc, a_row, nullptr, c, t, b);
    }
    {
      const uint4 b = transpose_words(w1, t);
      if (rem > 5) {
        w1 = load_vector<false>(b_row, c + 80);
      }
      mma_step32_n8<false>(acc, a_row, nullptr, c + 16, t, b);
    }
    {
      const uint4 b = transpose_words(w2, t);
      if (rem > 6) {
        w2 = load_vector<false>(b_row, c + 96);
      }
      mma_step32_n8<false>(acc, a_row, nullptr, c + 32, t, b);
    }
    {
      const uint4 b = transpose_words(w3, t);
      mma_step32_n8<false>(acc, a_row, nullptr, c + 48, t, b);
    }
    if (rem > 4) {
      const uint4 b = transpose_words(w0, t);
      mma_step32_n8<false>(acc, a_row, nullptr, c + 64, t, b);
    }
    if (rem > 5) {
      const uint4 b = transpose_words(w1, t);
      mma_step32_n8<false>(acc, a_row, nullptr, c + 80, t, b);
    }
    if (rem > 6) {
      const uint4 b = transpose_words(w2, t);
      mma_step32_n8<false>(acc, a_row, nullptr, c + 96, t, b);
    }
  } else if (num_steps == 3) {
    const uint4 w0 = load_vector<false>(b_row, c_start);
    const uint4 w1 = load_vector<false>(b_row, c_start + 16);
    const uint4 w2 = load_vector<false>(b_row, c_start + 32);
    mma_step32_n8<false>(acc, a_row, nullptr, c_start, t, transpose_words(w0, t));
    mma_step32_n8<false>(acc, a_row, nullptr, c_start + 16, t, transpose_words(w1, t));
    mma_step32_n8<false>(acc, a_row, nullptr, c_start + 32, t, transpose_words(w2, t));
  } else if (num_steps == 2) {
    const uint4 w0 = load_vector<false>(b_row, c_start);
    const uint4 w1 = load_vector<false>(b_row, c_start + 16);
    mma_step32_n8<false>(acc, a_row, nullptr, c_start, t, transpose_words(w0, t));
    mma_step32_n8<false>(acc, a_row, nullptr, c_start + 16, t, transpose_words(w1, t));
  } else if (num_steps == 1) {
    const uint4 w0 = load_vector<false>(b_row, c_start);
    mma_step32_n8<false>(acc, a_row, nullptr, c_start, t, transpose_words(w0, t));
  }

  __shared__ float s_reduce[TC_M8_K_WARPS][TC_M8_MAX_M][TC_M8_N8_SMEM_STRIDE];
  __shared__ int s_is_last;
  s_reduce[warp][g][2 * t] = acc[0];
  s_reduce[warp][g][2 * t + 1] = acc[1];
  __syncthreads();

  const int total_elems = m * TC_M8_N8_TILE;
  if (split_k == 1) {
    if (tid < total_elems) {
      const int r = tid >> 3;
      const int col_local = tid & 7;
      const int col = n0 + col_local;
      if (col < n) {
        const float sum =
            (s_reduce[0][r][col_local] + s_reduce[1][r][col_local]) +
            (s_reduce[2][r][col_local] + s_reduce[3][r][col_local]);
        c_ptr[static_cast<int64_t>(r) * ldc + col] = __float2bfloat16_rn(sum);
      }
    }
    return;
  }

  if (tid < total_elems) {
    const int r = tid >> 3;
    const int col_local = tid & 7;
    const float sum =
        (s_reduce[0][r][col_local] + s_reduce[1][r][col_local]) +
        (s_reduce[2][r][col_local] + s_reduce[3][r][col_local]);
    __stcg(
        partials_ptr + (static_cast<int64_t>(n_tile) * split_k + split_id) * 64 + tid,
        sum);
    // Publish this writer thread's global partial store at GPU scope before CTA barrier
    // (PTX MCM: CTA-scope bar.sync is not transitive with another warp's fence).
    __threadfence();
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t prev = 0u;
    asm volatile(
        "atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
        : "=r"(prev)
        : "l"(locks_ptr + n_tile)
        : "memory");
    const int last = ((prev + 1u) == static_cast<uint32_t>(split_k)) ? 1 : 0;
    if (last != 0) {
      atomicExch(locks_ptr + n_tile, 0u);
    }
    s_is_last = last;
  }
  __syncthreads();

  if (s_is_last != 0 && tid < total_elems) {
    // Guarantee GPU-scope visibility of all arriving CTAs' partial stores for every reader lane.
    __threadfence();
    const float* base = partials_ptr + static_cast<int64_t>(n_tile) * split_k * 64 + tid;
    float total = 0.0f;
    for (int s = 0; s < split_k; ++s) {
      total += __ldcg(base + s * 64);
    }
    const int r = tid >> 3;
    const int col_local = tid & 7;
    const int col = n0 + col_local;
    if (col < n) {
      c_ptr[static_cast<int64_t>(r) * ldc + col] = __float2bfloat16_rn(total);
    }
  }
}

// Each CTA owns a 16x8 output tile. K partials never leave shared memory.
extern "C" __global__ void __launch_bounds__(256, 2)
bf16_gemm_tc_small_n_sk_cuda(
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    __nv_bfloat16* __restrict__ c_ptr,
    int32_t m, int32_t n, int32_t k, int32_t ldc) {
  constexpr int K_WARPS = 8;
  if (!a_ptr || !b_ptr || !c_ptr || m < 1 || m > 64 ||
      n < 8 || n % 8 || k < 64 || k % 64 || ldc < n) {
    return;
  }
  const int m0 = blockIdx.y * 16;
  const int n0 = blockIdx.x * 8;
  if (m0 >= m || n0 >= n) return;

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int g = (tid % 32) / 4;
  const int t = tid % 4;
  const int row = m0 + g;
  const auto* a0 = row < m
      ? reinterpret_cast<const uint4*>(a_ptr + static_cast<int64_t>(row) * k) : nullptr;
  const auto* a1 = row + 8 < m
      ? reinterpret_cast<const uint4*>(a_ptr + static_cast<int64_t>(row + 8) * k) : nullptr;
  const auto* b = reinterpret_cast<const uint4*>(b_ptr + static_cast<int64_t>(n0 + g) * k);

  float acc[4] = {};
  for (int chunk = warp; chunk < k / 32; chunk += K_WARPS) {
    const int offset = chunk * 4 + t;
    const uint4 lo = transpose_words(load_vector<true>(a0, offset), t);
    const uint4 hi = transpose_words(load_vector<true>(a1, offset), t);
    const uint4 w = transpose_words(b[offset], t);
    mma_m16n8k16_bf16(acc, lo.x, hi.x, lo.y, hi.y, w.x, w.y);
    mma_m16n8k16_bf16(acc, lo.z, hi.z, lo.w, hi.w, w.z, w.w);
  }

  __shared__ float partial[K_WARPS][16][8];
  partial[warp][g][2 * t] = acc[0];
  partial[warp][g][2 * t + 1] = acc[1];
  partial[warp][g + 8][2 * t] = acc[2];
  partial[warp][g + 8][2 * t + 1] = acc[3];
  __syncthreads();
  const int r = tid / 8;
  const int c = tid % 8;
  if (r < 16 && m0 + r < m) {
    const float lo = (partial[0][r][c] + partial[1][r][c]) +
                     (partial[2][r][c] + partial[3][r][c]);
    const float hi = (partial[4][r][c] + partial[5][r][c]) +
                     (partial[6][r][c] + partial[7][r][c]);
    c_ptr[static_cast<int64_t>(m0 + r) * ldc + n0 + c] = __float2bfloat16_rn(lo + hi);
  }
}
