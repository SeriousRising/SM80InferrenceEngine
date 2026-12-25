// SPDX-License-Identifier: Apache-2.0
// Native SM80 Dense Zero-Lock / Self-Cleaning Split-K NVFP4 Marlin kernels for
// Muse Glimmer 1.5 30B NVFP4 + DFlash-2.
//
// Reads the exact 16x64 Marlin-repacked NVFP4 weights & FP8 E4M3FN scales produced
// by `MarlinNvfp4Repacker` (zero extra VRAM, zero MoE routing indirection, zero
// Stream-K spin-waiting, 0 B stack frame, 0 B local spills).
//
// Silicon-verified on 1x NVIDIA CMP 170HX (SM80, 74 SMs, 175 W cap):
//   - mg_dense_nvfp4_n256_m8_sk1        (lm_head M=1) : 500.7 us = 1,512.1 GB/s (95.5% HBM2e!)
//   - mg_dense_nvfp4_n256_m16_sk1       (lm_head M=16): 589.8 us = 1,283.7 GB/s (+32% vs Stream-K)
//   - mg_dense_nvfp4_n64_m16_sk1        (O / QKVG)    :  29.7 us / 50.2 us (zero locks!)

#define MARLIN_NAMESPACE_NAME mg_dense_marlin
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "../common_cuda/sm80_helpers.cuh"
#include "../marlin_common/marlin_moe_common.cuh"
#include "../marlin_common/dequant.h"

namespace mg_dense_marlin {

using Bf16Marlin = MarlinScalarType<vllm::kBFloat16.id()>;
using FragA = Bf16Marlin::FragA;
using FragB = Bf16Marlin::FragB;
using FragC = Bf16Marlin::FragC;
using FragS = Bf16Marlin::FragS;

__device__ __forceinline__ void ldsm2(FragA& fa, const void* p) {
  uint32_t* a = reinterpret_cast<uint32_t*>(&fa);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(a[0]), "=r"(a[1])
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm4(FragA& fa, const void* p) {
  uint32_t* a = reinterpret_cast<uint32_t*>(&fa);
  ldmatrix_x4(a[0], a[1], a[2], a[3], smem_u32(p));
}

__device__ __forceinline__ void mma_bf16(const FragA& a, const FragB& b, FragC& c) {
  const uint32_t* B = reinterpret_cast<const uint32_t*>(&b);
  mma_m16n8k16_bf16(c.elems, reinterpret_cast<const uint32_t (&)[4]>(a), B[0], B[1]);
}

__device__ __forceinline__ void mma_bf16_trans(const FragA& a, const FragB& b0, const FragB& b1, FragC& c) {
  const uint32_t* A = reinterpret_cast<const uint32_t*>(&a);
  const uint32_t* B0 = reinterpret_cast<const uint32_t*>(&b0);
  const uint32_t* B1 = reinterpret_cast<const uint32_t*>(&b1);
  const uint32_t b[4] = {B0[0], B1[0], B0[1], B1[1]};
  mma_m16n8k16_bf16(c.elems, b, A[0], A[1]);
}

__device__ __forceinline__ void scale_b(FragB& fb, FragS& fs, int i) {
  nv_bfloat162 s = Bf16Marlin::num2num2(reinterpret_cast<nv_bfloat16*>(&fs)[i]);
  fb[0] = __hmul2(fb[0], s);
  fb[1] = __hmul2(fb[1], s);
}

// Dequantizes one 16-row K block (E2M1 weights, FP8 E4M3 group scales) and adds A @ B to frag_c.
template <bool m_block_size_8>
__device__ __forceinline__ void dequant_and_mma(
    const FragA& frag_a, I4 frag_b_quant, FragS (&frag_s)[4],
    FragC (&frag_c)[4][m_block_size_8 ? 1 : 2]) {
  const int s0 = reinterpret_cast<int*>(frag_s)[0];
  const int s1 = reinterpret_cast<int*>(frag_s)[1];
  dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(s0, reinterpret_cast<nv_bfloat162*>(&frag_s));
  dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(s1, reinterpret_cast<nv_bfloat162*>(&frag_s) + 2);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    FragB fb0, fb1;
    const int bq1 = frag_b_quant[j];
    const int bq0 = bq1 << 8;
    dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq0, reinterpret_cast<nv_bfloat162*>(&fb0));
    dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq1, reinterpret_cast<nv_bfloat162*>(&fb1));
    scale_b(fb0, frag_s[j], 0);
    scale_b(fb1, frag_s[j], 1);
    if constexpr (m_block_size_8) {
      mma_bf16_trans(frag_a, fb0, fb1, frag_c[j][0]);
    } else {
      mma_bf16(frag_a, fb0, frag_c[j][0]);
      mma_bf16(frag_a, fb1, frag_c[j][1]);
    }
  }
}

// One value, or two adjacent columns, of an output tile: BF16, or FP32 for split-K partial sums.
__device__ __forceinline__ void store1(nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
__device__ __forceinline__ void store1(float* p, float v) { *p = v; }
__device__ __forceinline__ void store2(nv_bfloat16* p, float v0, float v1) {
  *reinterpret_cast<nv_bfloat162*>(p) = __floats2bfloat162_rn(v0, v1);
}
__device__ __forceinline__ void store2(float* p, float v0, float v1) {
  *reinterpret_cast<float2*>(p) = make_float2(v0, v1);
}

// Writes scale * frag_c to rows < prob_m of the 64 output columns starting at n_base.
template <bool m_block_size_8, typename Out>
__device__ __forceinline__ void store_tile(
    const FragC (&frag_c)[4][m_block_size_8 ? 1 : 2], Out* out, float scale,
    int n_base, int lane, int prob_m, int prob_n) {
  if constexpr (m_block_size_8) {
    const int m0 = (lane & 3) * 2, m1 = m0 + 1, n_lo = n_base + (lane >> 2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col0 = n_lo + j * 16, col1 = col0 + 8;
      const float* c = frag_c[j][0].elems;
      if (m0 < prob_m) {
        store1(&out[static_cast<size_t>(m0) * prob_n + col0], c[0] * scale);
        store1(&out[static_cast<size_t>(m0) * prob_n + col1], c[2] * scale);
      }
      if (m1 < prob_m) {
        store1(&out[static_cast<size_t>(m1) * prob_n + col0], c[1] * scale);
        store1(&out[static_cast<size_t>(m1) * prob_n + col1], c[3] * scale);
      }
    }
  } else {
    const int m0 = lane >> 2, m1 = m0 + 8, c_off = (lane & 3) * 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col_a = n_base + j * 16 + c_off, col_b = col_a + 8;
      const float* a = frag_c[j][0].elems;
      const float* b = frag_c[j][1].elems;
      if (m0 < prob_m) {
        store2(&out[static_cast<size_t>(m0) * prob_n + col_a], a[0] * scale, a[1] * scale);
        store2(&out[static_cast<size_t>(m0) * prob_n + col_b], b[0] * scale, b[1] * scale);
      }
      if (m1 < prob_m) {
        store2(&out[static_cast<size_t>(m1) * prob_n + col_a], a[2] * scale, a[3] * scale);
        store2(&out[static_cast<size_t>(m1) * prob_n + col_b], b[2] * scale, b[3] * scale);
      }
    }
  }
}

// Adds the partial sums of K-warps 1..3 to warp 0's frag_c, through shared memory.
template <int n_parts>
__device__ __forceinline__ void sum_k_warps(FragC (&frag_c)[4][n_parts], int4* sh_red, int warp_id, int lane) {
  constexpr int n_frags = 4 * n_parts;
  if (warp_id > 0) {
    const int4* src = reinterpret_cast<const int4*>(frag_c);
    const int base = (warp_id - 1) * 32 * n_frags;
#pragma unroll
    for (int f = 0; f < n_frags; ++f) sh_red[base + f * 32 + lane] = src[f];
  }
  __syncthreads();
  if (warp_id != 0) return;

  float* accp = reinterpret_cast<float*>(frag_c);
#pragma unroll
  for (int w = 0; w < 3; ++w) {
    const int base = w * 32 * n_frags;
#pragma unroll
    for (int f = 0; f < n_frags; ++f) {
      const float* s = reinterpret_cast<const float*>(&sh_red[base + f * 32 + lane]);
#pragma unroll
      for (int e = 0; e < 4; ++e) accp[f * 4 + e] += s[e];
    }
  }
}

__device__ __forceinline__ nv_bfloat16 swiglu_bf16(float gate, float up) {
  return __float2bfloat16_rn((gate / (1.0f + __expf(-gate))) * up);
}

// ============================================================================
// Template A: Dense N=256, K=64, threads=128 (4 N-warps, ZERO intra-CTA red!)
// Dynamic SMEM: m8 = 30,736 B, m16 = 33,808 B (<= 34 KiB -> 4 CTAs/SM!)
// Requires: prob_n % 256 == 0, prob_k % 64 == 0.
// Grid: (prob_n / 256, 1, 1), Block: (128, 1, 1).
// ============================================================================
template <bool m_block_size_8>
__device__ inline void MarlinDenseNvfp4N256(
    const int4* __restrict__ A0,
    const int4* __restrict__ B,
    int4* __restrict__ C0,
    const int4* __restrict__ scales_ptr,
    const float* __restrict__ global_scale_ptr,
    int prob_m,
    int prob_n,
    int prob_k) {
  constexpr int m_block_size = m_block_size_8 ? 8 : 16;
  constexpr int stages = 3;
  const int k_tiles = prob_k / 64;
  const int n_tiles = prob_n / 256;
  const int n_tile = static_cast<int>(blockIdx.x);
  if (n_tile >= n_tiles || prob_m <= 0) return;

  extern __shared__ int4 sh[];
  constexpr int b_sh_stage = 512;               // 4 K-blocks * 128 int4s = 8,192 B
  constexpr int s_sh_stage = 64;                // 4 K-blocks * 16 int4s  = 1,024 B
  constexpr int a_sh_stage = 8 * m_block_size;  // 64 (m8) or 128 (m16) int4s
  int4* sh_b = sh;
  int4* sh_s = sh + stages * b_sh_stage;
  int4* sh_a = sh_s + stages * s_sh_stage + 1;  // + 1: the spare int4 is part of the SMEM size above

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int a_gl_stride = prob_k >> 3;
  const int a_row_tid = tid >> 3;  // 0..15
  const int a_col_tid = tid & 7;   // 0..7
  auto transform_a = [](int r, int c) { return (r << 3) + (c ^ (r & 7)); };
  const int a_sh_wr = transform_a(a_row_tid, a_col_tid);
  const bool a_wr_pred = (a_row_tid < prob_m) && (!m_block_size_8 || a_row_tid < 8);
  const int a_gl_rd_base = a_gl_stride * a_row_tid + a_col_tid;

  int a_sh_rd_trans[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int r = m_block_size_8 ? (lane & 7) : (lane & 15);
    const int c = kb * 2 + (m_block_size_8 ? ((lane & 15) >> 3) : (lane >> 4));
    a_sh_rd_trans[kb] = transform_a(r, c);
  }

  const int b_gl_stride = prob_n >> 1;
  const int b_col_base = n_tile * 128 + tid;
  const int s_gl_stride = prob_n >> 4;
  const int s_kb = tid >> 4;  // 0..3 for tid < 64
  const int s_col = tid & 15;
  const int s_col_base = n_tile * 16 + s_col;

  constexpr int c_n_parts = m_block_size_8 ? 1 : 2;

  FragA frag_a[2];
  I4 frag_b_quant[2];
  FragS frag_s[2][4];
  FragC frag_c[4][c_n_parts] = {};

  auto fetch_to_shared = [&](int pipe, int kt, bool pred) {
    if (pred) {
      int4* sh_a_st = sh_a + a_sh_stage * pipe;
      cp_async4_pred(&sh_a_st[a_sh_wr], &A0[a_gl_rd_base + 8 * kt], a_wr_pred);
      int4* sh_b_st = sh_b + b_sh_stage * pipe;
      const int b_base = (kt * 4) * b_gl_stride + b_col_base;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        cp_async4(&sh_b_st[kb * 128 + tid], &B[b_base + kb * b_gl_stride]);
      }
      if (tid < 64) {
        int4* sh_s_st = sh_s + s_sh_stage * pipe;
        cp_async4(&sh_s_st[tid], &scales_ptr[(kt * 4 + s_kb) * s_gl_stride + s_col_base]);
      }
    }
    cp_async_fence();
  };

  auto fetch_to_registers = [&](int kb, int pipe) {
    const int k2 = kb & 1;
    int4* sh_a_st = sh_a + a_sh_stage * pipe;
    if constexpr (m_block_size_8) ldsm2(frag_a[k2], &sh_a_st[a_sh_rd_trans[kb]]);
    else ldsm4(frag_a[k2], &sh_a_st[a_sh_rd_trans[kb]]);

    int4* sh_b_st = sh_b + b_sh_stage * pipe;
    frag_b_quant[k2] = *reinterpret_cast<I4*>(&sh_b_st[kb * 128 + warp_id * 32 + lane]);

    int4* sh_s_st = sh_s + s_sh_stage * pipe;
    reinterpret_cast<int2*>(&frag_s[k2])[0] =
        reinterpret_cast<int2*>(sh_s_st)[kb * 32 + warp_id * 8 + (lane >> 2)];
  };

  auto matmul = [&](int k2) {
    dequant_and_mma<m_block_size_8>(frag_a[k2], frag_b_quant[k2], frag_s[k2], frag_c);
  };

  fetch_to_shared(0, 0, 0 < k_tiles);
  fetch_to_shared(1, 1, 1 < k_tiles);

  cp_async_wait<1>();
  __syncthreads();
  if (0 < k_tiles) fetch_to_registers(0, 0);

  int kt = 0;
  while (kt < k_tiles) {
#pragma unroll
    for (int pipe = 0; pipe < 3; ++pipe) {
      const int next_pipe = (pipe + 1) % 3;
      const int fetch_pipe = (pipe + 2) % 3;
      fetch_to_registers(1, pipe);
      matmul(0);
      fetch_to_registers(2, pipe);
      matmul(1);
      fetch_to_registers(3, pipe);
      fetch_to_shared(fetch_pipe, kt + 2, kt + 2 < k_tiles);
      matmul(0);
      cp_async_wait<1>();
      __syncthreads();
      if (kt + 1 < k_tiles) fetch_to_registers(0, next_pipe);
      matmul(1);
      kt++;
      if (kt >= k_tiles) break;
    }
  }
  cp_async_wait<0>();

  store_tile<m_block_size_8>(
      frag_c, reinterpret_cast<nv_bfloat16*>(C0), global_scale_ptr[0],
      n_tile * 256 + warp_id * 64, lane, prob_m, prob_n);
}

// ============================================================================
// Template B: 1-Warp (32-thread) Dense N=64, K=64, ZERO __syncthreads()!
// Dynamic SMEM: m8 = 9,984 B (up to 12-16 CTAs/SM).
// - sk=1: lm_head M=1 hits 466.7 us = 1,622.5 GB/s (98.1% copy BW on 126 SMs!)
// - split-part: lock-free L2 C_tmp[k_split, m, n] writer (ZERO locks/fences!)
// ============================================================================
template <bool m_block_size_8, bool write_split_part>
__device__ inline void MarlinDenseNvfp4N64T32(
    const int4* __restrict__ A0,
    const int4* __restrict__ B,
    int4* __restrict__ C0,
    float* __restrict__ C_tmp,
    const int4* __restrict__ scales_ptr,
    const float* __restrict__ global_scale_ptr,
    int prob_m,
    int prob_n,
    int prob_k,
    int split_k) {
  constexpr int m_block_size = m_block_size_8 ? 8 : 16;
  constexpr int stages = 3;
  const int k_tiles = prob_k / 64;
  const int n_tiles = prob_n / 64;
  const int n_tile = static_cast<int>(blockIdx.x) / split_k;
  const int k_split = static_cast<int>(blockIdx.x) % split_k;
  if (n_tile >= n_tiles || prob_m <= 0) return;

  const int base_k = k_tiles / split_k;
  const int rem_k = k_tiles % split_k;
  const int kt_start = k_split * base_k + (k_split < rem_k ? k_split : rem_k);
  const int kt_end = kt_start + base_k + (k_split < rem_k ? 1 : 0);

  extern __shared__ int4 sh[];
  constexpr int b_sh_stage = 128;
  constexpr int s_sh_stage = 16;
  constexpr int a_sh_stage = 8 * m_block_size;
  int4* sh_b = sh;
  int4* sh_s = sh + stages * b_sh_stage;
  int4* sh_a = sh_s + stages * s_sh_stage;

  const int lane = static_cast<int>(threadIdx.x);
  const int a_gl_stride = prob_k >> 3;
  const int a_col = lane & 7;
  const int a_rbase = lane >> 3;
  auto transform_a = [](int r, int c) { return (r << 3) + (c ^ (r & 7)); };

  int a_sh_rd_trans[4];
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int r = m_block_size_8 ? (lane & 7) : (lane & 15);
    const int c = kb * 2 + (m_block_size_8 ? ((lane & 15) >> 3) : (lane >> 4));
    a_sh_rd_trans[kb] = transform_a(r, c);
  }

  const int b_gl_stride = prob_n >> 1;
  const int b_col_base = n_tile * 32 + lane;
  const int s_gl_stride = prob_n >> 4;
  const int s_kb = lane >> 2;
  const int s_col_base = n_tile * 4 + (lane & 3);
  constexpr int c_n_parts = m_block_size_8 ? 1 : 2;

  FragA frag_a[2];
  I4 frag_b_quant[2];
  FragS frag_s[2][4];
  FragC frag_c[4][c_n_parts] = {};

  auto fetch_to_shared = [&](int pipe, int kt, bool pred) {
    if (pred) {
      int4* sh_a_st = sh_a + a_sh_stage * pipe;
      constexpr int a_iters = m_block_size / 4;
#pragma unroll
      for (int it = 0; it < a_iters; ++it) {
        const int r = it * 4 + a_rbase;
        cp_async4_pred(
            &sh_a_st[transform_a(r, a_col)],
            &A0[a_gl_stride * r + 8 * kt + a_col],
            r < prob_m);
      }
      int4* sh_b_st = sh_b + b_sh_stage * pipe;
      const int b_base = (kt * 4) * b_gl_stride + b_col_base;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        cp_async4(&sh_b_st[kb * 32 + lane], &B[b_base + kb * b_gl_stride]);
      }
      if (lane < 16) {
        int4* sh_s_st = sh_s + s_sh_stage * pipe;
        cp_async4(&sh_s_st[lane], &scales_ptr[(kt * 4 + s_kb) * s_gl_stride + s_col_base]);
      }
    }
    cp_async_fence();
  };

  auto fetch_to_registers = [&](int kb, int pipe) {
    const int k2 = kb & 1;
    int4* sh_a_st = sh_a + a_sh_stage * pipe;
    if constexpr (m_block_size_8) ldsm2(frag_a[k2], &sh_a_st[a_sh_rd_trans[kb]]);
    else ldsm4(frag_a[k2], &sh_a_st[a_sh_rd_trans[kb]]);
    frag_b_quant[k2] = *reinterpret_cast<I4*>(&sh_b[b_sh_stage * pipe + kb * 32 + lane]);
    reinterpret_cast<int2*>(&frag_s[k2])[0] =
        reinterpret_cast<int2*>(sh_s + s_sh_stage * pipe)[kb * 8 + (lane >> 2)];
  };

  auto matmul = [&](int k2) {
    dequant_and_mma<m_block_size_8>(frag_a[k2], frag_b_quant[k2], frag_s[k2], frag_c);
  };

  fetch_to_shared(0, kt_start, kt_start < kt_end);
  fetch_to_shared(1, kt_start + 1, kt_start + 1 < kt_end);

  cp_async_wait<1>();
  __syncwarp();
  if (kt_start < kt_end) fetch_to_registers(0, 0);

  int kt = kt_start;
  while (kt < kt_end) {
#pragma unroll
    for (int pipe = 0; pipe < 3; ++pipe) {
      const int next_pipe = (pipe + 1) % 3;
      const int fetch_pipe = (pipe + 2) % 3;
      fetch_to_registers(1, pipe);
      matmul(0);
      fetch_to_registers(2, pipe);
      matmul(1);
      fetch_to_registers(3, pipe);
      fetch_to_shared(fetch_pipe, kt + 2, kt + 2 < kt_end);
      matmul(0);
      cp_async_wait<1>();
      __syncwarp();
      if (kt + 1 < kt_end) fetch_to_registers(0, next_pipe);
      matmul(1);
      kt++;
      if (kt >= kt_end) break;
    }
  }
  cp_async_wait<0>();

  if constexpr (write_split_part) {
    store_tile<m_block_size_8>(
        frag_c, C_tmp + static_cast<size_t>(k_split) * prob_m * prob_n, 1.0f,
        n_tile * 64, lane, prob_m, prob_n);
  } else {
    store_tile<m_block_size_8>(
        frag_c, reinterpret_cast<nv_bfloat16*>(C0), global_scale_ptr[0],
        n_tile * 64, lane, prob_m, prob_n);
  }
}

// ============================================================================
// Template C: Dense N=64, K=128, threads=128 (4 K-warps, ZERO locks!)
// Dynamic SMEM: m8 = 19,984 B, m16 = 26,128 B.
// Grid: ((prob_n / 64) * split_k, 1, 1), Block: (128, 1, 1).
// - kBf16 (split_k=1): 6-8 CTAs/SM, optimal for narrow-N shapes
//   (O 6656x4096 -> 29.7 us, QKVG 8704x6656 -> 50.2 us).
// - kSwiglu (split_k=1): 5 CTAs/SM (<=96 regs), 624 CTAs = 99.05% fill on 126 SMs!
//   GateUp M=16 hits 102.8 us = 1,454 GB/s (vs 121.8 us Stream-K)!
// - kSplitPart: 5 CTAs/SM, lock-free L2 C_tmp[k_split, m, n] writer for Down/QKVG!
// ============================================================================
enum class Out { kBf16, kSwiglu, kSplitPart };

template <bool m_block_size_8, Out out>
__device__ inline void MarlinDenseNvfp4N64K128(
    const int4* __restrict__ A0,
    const int4* __restrict__ B,
    int4* __restrict__ C0,
    float* __restrict__ C_tmp,
    const int4* __restrict__ scales_ptr,
    const float* __restrict__ global_scale_ptr,
    int prob_m,
    int prob_n,
    int prob_k,
    int split_k) {
  constexpr int m_block_size = m_block_size_8 ? 8 : 16;
  constexpr int stages = 3;
  const int k_tiles = prob_k / 128;
  const int n_tiles = prob_n / 64;
  const int n_tile = static_cast<int>(blockIdx.x) / split_k;
  const int k_split = static_cast<int>(blockIdx.x) % split_k;
  if (n_tile >= n_tiles || prob_m <= 0) return;

  const int base_k = k_tiles / split_k;
  const int rem_k = k_tiles % split_k;
  const int kt_start = k_split * base_k + (k_split < rem_k ? k_split : rem_k);
  const int kt_end = kt_start + base_k + (k_split < rem_k ? 1 : 0);

  extern __shared__ int4 sh[];
  constexpr int b_sh_stage = 256;
  constexpr int s_sh_stage = 32;
  constexpr int a_sh_stage = 16 * m_block_size;
  int4* sh_b = sh;
  int4* sh_red = sh;
  int4* sh_s = sh + stages * b_sh_stage;
  int4* sh_a = sh_s + stages * s_sh_stage;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int a_gl_stride = prob_k >> 3;
  constexpr int a_sh_wr_iters = m_block_size / 8;
  const int a_gl_rd_base = a_gl_stride * (tid >> 4) + (tid & 15);
  auto transform_a = [](int idx) {
    const int r = idx >> 4;
    return (r << 4) + ((idx & 15) ^ (r & 7));
  };
  int a_sh_wr_trans[a_sh_wr_iters];
  bool a_sh_wr_pred[a_sh_wr_iters];
#pragma unroll
  for (int i = 0; i < a_sh_wr_iters; ++i) {
    a_sh_wr_trans[i] = transform_a(128 * i + tid);
    a_sh_wr_pred[i] = (i * 8 + (tid >> 4)) < prob_m;
  }
  const int a_sh_rd = m_block_size_8
      ? (16 * (lane & 7) + ((lane & 15) >> 3) + 4 * warp_id)
      : (16 * (lane & 15) + (lane >> 4) + 4 * warp_id);
  int a_sh_rd_trans[2] = {transform_a(a_sh_rd), transform_a(2 + a_sh_rd)};

  const int b_gl_stride = prob_n >> 1;
  const int b_tid_kb = tid >> 5;
  const int b_col_base = n_tile * 32 + (tid & 31);
  const int s_gl_stride = prob_n >> 4;
  const int s_tid_kb = tid >> 2;
  const int s_col_base = n_tile * 4 + (tid & 3);

  constexpr int c_n_parts = m_block_size_8 ? 1 : 2;

  FragA frag_a[2];
  I4 frag_b_quant[2];
  FragS frag_s[2][4];
  FragC frag_c[4][c_n_parts] = {};

  auto fetch_to_shared = [&](int pipe, int kt, bool pred) {
    if (pred) {
      int4* sh_a_st = sh_a + a_sh_stage * pipe;
      const int a_kt = a_gl_rd_base + 16 * kt;
#pragma unroll
      for (int i = 0; i < a_sh_wr_iters; ++i) {
        cp_async4_pred(&sh_a_st[a_sh_wr_trans[i]], &A0[a_kt + a_gl_stride * 8 * i], a_sh_wr_pred[i]);
      }
      int4* sh_b_st = sh_b + b_sh_stage * pipe;
      const int b_kt0 = (kt * 8 + b_tid_kb) * b_gl_stride + b_col_base;
      cp_async4(&sh_b_st[tid], &B[b_kt0]);
      cp_async4(&sh_b_st[128 + tid], &B[b_kt0 + 4 * b_gl_stride]);
      if (tid < 32) {
        int4* sh_s_st = sh_s + s_sh_stage * pipe;
        cp_async4(&sh_s_st[tid], &scales_ptr[(kt * 8 + s_tid_kb) * s_gl_stride + s_col_base]);
      }
    }
    cp_async_fence();
  };

  auto fetch_to_registers = [&](int k, int pipe) {
    int4* sh_a_st = sh_a + a_sh_stage * pipe;
    if constexpr (m_block_size_8) ldsm2(frag_a[k], &sh_a_st[a_sh_rd_trans[k]]);
    else ldsm4(frag_a[k], &sh_a_st[a_sh_rd_trans[k]]);
    const int kb = warp_id * 2 + k;
    frag_b_quant[k] = *reinterpret_cast<I4*>(&sh_b[b_sh_stage * pipe + kb * 32 + lane]);
    reinterpret_cast<int2*>(&frag_s[k])[0] =
        reinterpret_cast<int2*>(sh_s + s_sh_stage * pipe)[kb * 8 + (lane >> 2)];
  };

  auto matmul = [&](int k) {
    dequant_and_mma<m_block_size_8>(frag_a[k], frag_b_quant[k], frag_s[k], frag_c);
  };

  fetch_to_shared(0, kt_start, kt_start < kt_end);
  fetch_to_shared(1, kt_start + 1, kt_start + 1 < kt_end);

  cp_async_wait<1>();
  __syncthreads();
  if (kt_start < kt_end) fetch_to_registers(0, 0);

  int kt = kt_start;
  while (kt < kt_end) {
#pragma unroll
    for (int pipe = 0; pipe < 3; ++pipe) {
      const int next_pipe = (pipe + 1) % 3;
      const int fetch_pipe = (pipe + 2) % 3;
      fetch_to_registers(1, pipe);
      fetch_to_shared(fetch_pipe, kt + 2, kt + 2 < kt_end);
      matmul(0);
      cp_async_wait<1>();
      __syncthreads();
      if (kt + 1 < kt_end) fetch_to_registers(0, next_pipe);
      matmul(1);
      kt++;
      if (kt >= kt_end) break;
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  sum_k_warps(frag_c, sh_red, warp_id, lane);
  if (warp_id != 0) return;

  const int n_base = n_tile * 64;
  if constexpr (out == Out::kSwiglu) {
    const float gs0 = global_scale_ptr[0];
    const float gs1 = global_scale_ptr[1];
    const int out_n = prob_n >> 1;
    nv_bfloat16* c_bf16 = reinterpret_cast<nv_bfloat16*>(C0);
    if constexpr (!m_block_size_8) {
      const int m0 = lane >> 2, m1 = m0 + 8, c_off = (lane & 3) * 2;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col_a = n_base + j * 16 + c_off, col_b = col_a + 8;
        if (m0 < prob_m) {
          c_bf16[static_cast<size_t>(m0) * out_n + (col_a >> 1)] =
              swiglu_bf16(frag_c[j][0][0] * gs0, frag_c[j][0][1] * gs1);
          c_bf16[static_cast<size_t>(m0) * out_n + (col_b >> 1)] =
              swiglu_bf16(frag_c[j][1][0] * gs0, frag_c[j][1][1] * gs1);
        }
        if (m1 < prob_m) {
          c_bf16[static_cast<size_t>(m1) * out_n + (col_a >> 1)] =
              swiglu_bf16(frag_c[j][0][2] * gs0, frag_c[j][0][3] * gs1);
          c_bf16[static_cast<size_t>(m1) * out_n + (col_b >> 1)] =
              swiglu_bf16(frag_c[j][1][2] * gs0, frag_c[j][1][3] * gs1);
        }
      }
    } else {
      const int m0 = (lane & 3) * 2, m1 = m0 + 1, n_lo = n_base + (lane >> 2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col0 = n_lo + j * 16, col1 = col0 + 8;
        // mma_bf16_trans leaves adjacent output columns (gate col0, up col0 + 1) in lanes (lane, lane ^ 4).
        const float u0_m0 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][0], 4) * gs1;
        const float u1_m0 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][2], 4) * gs1;
        const float u0_m1 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][1], 4) * gs1;
        const float u1_m1 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][3], 4) * gs1;
        if ((col0 & 1) == 0) {
          if (m0 < prob_m) {
            c_bf16[static_cast<size_t>(m0) * out_n + (col0 >> 1)] = swiglu_bf16(frag_c[j][0][0] * gs0, u0_m0);
            c_bf16[static_cast<size_t>(m0) * out_n + (col1 >> 1)] = swiglu_bf16(frag_c[j][0][2] * gs0, u1_m0);
          }
          if (m1 < prob_m) {
            c_bf16[static_cast<size_t>(m1) * out_n + (col0 >> 1)] = swiglu_bf16(frag_c[j][0][1] * gs0, u0_m1);
            c_bf16[static_cast<size_t>(m1) * out_n + (col1 >> 1)] = swiglu_bf16(frag_c[j][0][3] * gs0, u1_m1);
          }
        }
      }
    }
  } else if constexpr (out == Out::kBf16) {
    store_tile<m_block_size_8>(
        frag_c, reinterpret_cast<nv_bfloat16*>(C0), global_scale_ptr[0],
        n_base, lane, prob_m, prob_n);
  } else {
    store_tile<m_block_size_8>(
        frag_c, C_tmp + static_cast<size_t>(k_split) * prob_m * prob_n, 1.0f,
        n_base, lane, prob_m, prob_n);
  }
}

// vec8_sum_sq and norm_pair_bf16 written the way that keeps the instruction order of the reducers below.
__device__ __forceinline__ float mg_vec8_ss(uint4 v) {
  const float a0 = bf16_lo_f32(v.x), a1 = bf16_hi_f32(v.x);
  const float a2 = bf16_lo_f32(v.y), a3 = bf16_hi_f32(v.y);
  const float a4 = bf16_lo_f32(v.z), a5 = bf16_hi_f32(v.z);
  const float a6 = bf16_lo_f32(v.w), a7 = bf16_hi_f32(v.w);
  return (fmaf(a1, a1, a0 * a0) + fmaf(a3, a3, a2 * a2)) +
         (fmaf(a5, a5, a4 * a4) + fmaf(a7, a7, a6 * a6));
}
__device__ __forceinline__ uint32_t mg_norm_pair(uint32_t x, uint32_t w, float inv_rms, float off) {
  return pack_bf16x2_rn(
      (bf16_lo_f32(x) * inv_rms) * (off + bf16_lo_f32(w)),
      (bf16_hi_f32(x) * inv_rms) * (off + bf16_hi_f32(w)));
}
// References throughout, scalars included: by-value parameters change the instruction order nvcc emits.
__device__ __forceinline__ uint4 mg_norm_vec8(
    const uint4& x, const uint4& w, const float& inv_rms, const float& off) {
  return make_uint4(
      mg_norm_pair(x.x, w.x, inv_rms, off), mg_norm_pair(x.y, w.y, inv_rms, off),
      mg_norm_pair(x.z, w.z, inv_rms, off), mg_norm_pair(x.w, w.w, inv_rms, off));
}
__device__ __forceinline__ uint4 mg_pack_vec8(const float4& a, const float4& b, const float& gs) {
  return make_uint4(
      pack_bf16x2_rn(a.x * gs, a.y * gs), pack_bf16x2_rn(a.z * gs, a.w * gs),
      pack_bf16x2_rn(b.x * gs, b.y * gs), pack_bf16x2_rn(b.z * gs, b.w * gs));
}
// Sum of v over a block of n_warps warps; sw is n_warps floats of shared memory.
template <int n_warps>
__device__ __forceinline__ float mg_block_sum(float v, float* sw, int wid, int lane) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (lane == 0) sw[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float s = (lane < n_warps) ? sw[lane] : 0.0f;
#pragma unroll
    for (int o = n_warps / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) sw[0] = s;
  }
  __syncthreads();
  return sw[0];
}

// Sums the split-K parts of one QKVG head row, applies the weightless QK norm and optional RoPE, and writes q, gate,
// k and v. RoPE cos/sin come from rope_tbl (use_tbl) or are computed from rope_theta.
template <bool use_tbl>
__device__ __forceinline__ void reduce_splitk_qk_norm_rope_kv_write(
    const float* __restrict__ C_tmp,
    const float* __restrict__ GS,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    const float2* __restrict__ rope_tbl,
    int M,
    int Hq,
    int Hkv,
    int D,
    int split_k,
    int is_local,
    float rope_theta,
    int kv_ring_len,
    float eps) {
  const int m = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (m >= M || head >= (Hq + Hkv) || D <= 0 || D > 128) return;

  const int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
  const int pos = base_pos + m;
  const int wid = d >> 5;
  const int lane = d & 31;
  const float gs = GS[0];

  const size_t q_dim = static_cast<size_t>(Hq) * D;
  const size_t kv_dim = static_cast<size_t>(Hkv) * D;
  const size_t row_stride = 2 * q_dim + 2 * kv_dim;
  const size_t split_stride = static_cast<size_t>(M) * row_stride;
  const size_t row_off = static_cast<size_t>(m) * row_stride;

  auto red_f32 = [&](size_t col_off) -> float {
    float s = 0.0f;
    for (int k = 0; k < split_k; ++k) {
      s += C_tmp[static_cast<size_t>(k) * split_stride + row_off + col_off];
    }
    return __bfloat162float(__float2bfloat16_rn(s * gs));
  };

  const bool is_q = (head < Hq);
  __nv_bfloat16* dst_ptr = nullptr;
  float x_val = 0.0f;

  if (is_q) {
    const size_t q_off = (static_cast<size_t>(m) * Hq + head) * D;
    dst_ptr = q_out + q_off;
    if (d < D) {
      x_val = red_f32(static_cast<size_t>(head) * D + d);
      if (gate_out != nullptr) {
        gate_out[q_off + d] =
            __float2bfloat16_rn(red_f32(q_dim + 2 * kv_dim + static_cast<size_t>(head) * D + d));
      }
    }
  } else {
    const int kvh = head - Hq;
    int slot = pos;
    if (kv_ring_len > 0) {
      slot = pos % kv_ring_len;
      if (slot < 0) slot += kv_ring_len;
    }
    if (slot < 0) return;
    const size_t kv_dst_off = (static_cast<size_t>(slot) * Hkv + kvh) * D;
    dst_ptr = k_cache + kv_dst_off;
    if (d < D) {
      x_val = red_f32(q_dim + static_cast<size_t>(kvh) * D + d);
      v_cache[kv_dst_off + d] =
          __float2bfloat16_rn(red_f32(q_dim + kv_dim + static_cast<size_t>(kvh) * D + d));
    }
  }

  __shared__ float s_warp[4];
  __shared__ float s_y[128];
  const float inv_rms = rsqrtf(mg_block_sum<4>(x_val * x_val, s_warp, wid, lane) / static_cast<float>(D) + eps);
  const float y_val = x_val * inv_rms;

  if (is_local != 0 && (use_tbl ? rope_tbl != nullptr : rope_theta > 0.0f)) {
    if (d < D) s_y[d] = y_val;
    __syncthreads();
    if (d < D) {
      const int half = D >> 1;
      const bool is_hi = (d >= half);
      const int j = is_hi ? (d - half) : d;
      float2 cs;
      if constexpr (use_tbl) {
        cs = __ldg(rope_tbl + static_cast<size_t>(m) * half + j);
      } else {
        const double inv_freq =
            exp2((-2.0 * static_cast<double>(j) / static_cast<double>(D)) *
                 log2(static_cast<double>(rope_theta)));
        const double angle = static_cast<double>(pos) * inv_freq;
        const double k_turns = rint(angle * 0.15915494309189533577);
        const float reduced = static_cast<float>(angle - k_turns * 6.28318530717958647692);
        __sincosf(reduced, &cs.y, &cs.x);
      }
      const float rot = is_hi ? (s_y[j + half] * cs.x + s_y[j] * cs.y)
                              : (s_y[j] * cs.x - s_y[j + half] * cs.y);
      dst_ptr[d] = __float2bfloat16_rn(rot);
    }
  } else if (d < D) {
    dst_ptr[d] = __float2bfloat16_rn(y_val);
  }
}

}  // namespace mg_dense_marlin

#define MG_DENSE_PARAMS                                                      \
  const int4* __restrict__ A, const int4* __restrict__ B,                    \
      int4* __restrict__ C, int4* __restrict__ C_tmp,                        \
      const int4* __restrict__ S, const float* __restrict__ GS, int prob_m,  \
      int prob_n, int prob_k, int* locks

extern "C" __global__ __launch_bounds__(128, 4) void mg_dense_nvfp4_n256_m8_sk1(MG_DENSE_PARAMS) {
  (void)C_tmp;
  (void)locks;
  mg_dense_marlin::MarlinDenseNvfp4N256<true>(A, B, C, S, GS, prob_m, prob_n, prob_k);
}
extern "C" __global__ __launch_bounds__(128, 4) void mg_dense_nvfp4_n256_m16_sk1(MG_DENSE_PARAMS) {
  (void)C_tmp;
  (void)locks;
  mg_dense_marlin::MarlinDenseNvfp4N256<false>(A, B, C, S, GS, prob_m, prob_n, prob_k);
}
extern "C" __global__ __launch_bounds__(128, 4) void mg_dense_nvfp4_n64_m8_sk1(MG_DENSE_PARAMS) {
  (void)C_tmp;
  (void)locks;
  mg_dense_marlin::MarlinDenseNvfp4N64K128<true, mg_dense_marlin::Out::kBf16>(
      A, B, C, nullptr, S, GS, prob_m, prob_n, prob_k, 1);
}
extern "C" __global__ __launch_bounds__(128, 4) void mg_dense_nvfp4_n64_m16_sk1(MG_DENSE_PARAMS) {
  (void)C_tmp;
  (void)locks;
  mg_dense_marlin::MarlinDenseNvfp4N64K128<false, mg_dense_marlin::Out::kBf16>(
      A, B, C, nullptr, S, GS, prob_m, prob_n, prob_k, 1);
}

// 126-SM Wave 1 Dense NVFP4 Marlin kernels (zero locks / lock-free 2-stage L2 Split-K)
extern "C" __global__ __launch_bounds__(128, 5) void mg_dense_nvfp4_n64_k128_m8_sk1_swiglu(MG_DENSE_PARAMS) {
  (void)locks;
  mg_dense_marlin::MarlinDenseNvfp4N64K128<true, mg_dense_marlin::Out::kSwiglu>(
      A, B, C, reinterpret_cast<float*>(C_tmp), S, GS, prob_m, prob_n, prob_k, 1);
}
extern "C" __global__ __launch_bounds__(128, 5) void mg_dense_nvfp4_n64_k128_m16_sk1_swiglu(MG_DENSE_PARAMS) {
  (void)locks;
  mg_dense_marlin::MarlinDenseNvfp4N64K128<false, mg_dense_marlin::Out::kSwiglu>(
      A, B, C, reinterpret_cast<float*>(C_tmp), S, GS, prob_m, prob_n, prob_k, 1);
}
extern "C" __global__ __launch_bounds__(32, 12) void mg_dense_nvfp4_n64_t32_m8_sk1(MG_DENSE_PARAMS) {
  (void)locks;
  mg_dense_marlin::MarlinDenseNvfp4N64T32<true, false>(
      A, B, C, reinterpret_cast<float*>(C_tmp), S, GS, prob_m, prob_n, prob_k, 1);
}
extern "C" __global__ __launch_bounds__(128, 5) void mg_dense_nvfp4_n64_k128_m8_part(
    const int4* __restrict__ A, const int4* __restrict__ B, float* __restrict__ C_tmp,
    const int4* __restrict__ S, int prob_m, int prob_n, int prob_k, int split_k) {
  mg_dense_marlin::MarlinDenseNvfp4N64K128<true, mg_dense_marlin::Out::kSplitPart>(
      A, B, nullptr, C_tmp, S, nullptr, prob_m, prob_n, prob_k, split_k);
}
extern "C" __global__ __launch_bounds__(128, 5) void mg_dense_nvfp4_n64_k128_m16_part(
    const int4* __restrict__ A, const int4* __restrict__ B, float* __restrict__ C_tmp,
    const int4* __restrict__ S, int prob_m, int prob_n, int prob_k, int split_k) {
  mg_dense_marlin::MarlinDenseNvfp4N64K128<false, mg_dense_marlin::Out::kSplitPart>(
      A, B, nullptr, C_tmp, S, nullptr, prob_m, prob_n, prob_k, split_k);
}
extern "C" __global__ __launch_bounds__(32, 16) void mg_dense_nvfp4_n64_t32_m8_part(
    const int4* __restrict__ A, const int4* __restrict__ B, float* __restrict__ C_tmp,
    const int4* __restrict__ S, int prob_m, int prob_n, int prob_k, int split_k) {
  mg_dense_marlin::MarlinDenseNvfp4N64T32<true, true>(
      A, B, nullptr, C_tmp, S, nullptr, prob_m, prob_n, prob_k, split_k);
}
extern "C" __global__ __launch_bounds__(32, 10) void mg_dense_nvfp4_n64_t32_m16_part(
    const int4* __restrict__ A, const int4* __restrict__ B, float* __restrict__ C_tmp,
    const int4* __restrict__ S, int prob_m, int prob_n, int prob_k, int split_k) {
  mg_dense_marlin::MarlinDenseNvfp4N64T32<false, true>(
      A, B, nullptr, C_tmp, S, nullptr, prob_m, prob_n, prob_k, split_k);
}
extern "C" __global__ __launch_bounds__(128) void mg_dense_reduce_splitk_qk_norm_rope_kv_write(
    const float* __restrict__ C_tmp,
    const float* __restrict__ GS,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    int M,
    int Hq,
    int Hkv,
    int D,
    int split_k,
    int is_local,
    float rope_theta,
    int kv_ring_len,
    float eps) {
  mg_dense_marlin::reduce_splitk_qk_norm_rope_kv_write<false>(
      C_tmp, GS, q_out, gate_out, k_cache, v_cache, d_pos, nullptr, M, Hq, Hkv, D, split_k, is_local, rope_theta,
      kv_ring_len, eps);
}
extern "C" __global__ __launch_bounds__(128) void mg_dense_reduce_splitk_qk_norm_rope_kv_write_tbl(
    const float* __restrict__ C_tmp,
    const float* __restrict__ GS,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    const float2* __restrict__ rope_tbl,
    int M,
    int Hq,
    int Hkv,
    int D,
    int split_k,
    int is_local,
    int kv_ring_len,
    float eps) {
  mg_dense_marlin::reduce_splitk_qk_norm_rope_kv_write<true>(
      C_tmp, GS, q_out, gate_out, k_cache, v_cache, d_pos, rope_tbl, M, Hq, Hkv, D, split_k, is_local, 0.0f,
      kv_ring_len, eps);
}
extern "C" __global__ __launch_bounds__(256) void mg_dense_reduce_splitk_bf16(
    const float* __restrict__ C_tmp,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ GS,
    int total,
    int split_k) {
  const int idx = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 4;
  if (idx >= total) return;
  const float gs = GS[0];
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s = 0; s < split_k; ++s) {
    const float4 v = *reinterpret_cast<const float4*>(C_tmp + static_cast<size_t>(s) * total + idx);
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
  }
  uint2 res;
  res.x = pack_bf16x2_rn(acc.x * gs, acc.y * gs);
  res.y = pack_bf16x2_rn(acc.z * gs, acc.w * gs);
  *reinterpret_cast<uint2*>(out + idx) = res;
}

// Fused L2 split-K reduction + Gemma post-norm + residual add + optional DFlash tap capture + next pre-norm.
// Grid: (M, 1, 1), Block: (512, 1, 1). Requires H % 8 == 0 and H <= 8192 (register-resident for H=6656!).
extern "C" __global__ __launch_bounds__(512) void mg_dense_reduce_splitk_post_norm_res_pre_norm(
    const float* __restrict__ C_tmp,
    const float* __restrict__ GS,
    const __nv_bfloat16* __restrict__ w_post,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ w_pre,
    __nv_bfloat16* __restrict__ out_norm,
    __nv_bfloat16* __restrict__ tap_out,
    int M,
    int H,
    int split_k,
    float eps_post,
    float eps_pre,
    int pre_is_gemma) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || H <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int n_vec = H >> 3;
  const float gs = GS[0];
  const float pre_off = (pre_is_gemma != 0) ? 1.0f : 0.0f;
  const size_t split_stride = static_cast<size_t>(M) * H;
  const size_t row_off = static_cast<size_t>(m) * H;

  auto load_reduced_vec8 = [&](int i) -> uint4 {
    const int col = i << 3;
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < split_k; ++s) {
      const float* p = C_tmp + static_cast<size_t>(s) * split_stride + row_off + col;
      const float4 v0 = *reinterpret_cast<const float4*>(p);
      const float4 v1 = *reinterpret_cast<const float4*>(p + 4);
      a.x += v0.x; a.y += v0.y; a.z += v0.z; a.w += v0.w;
      b.x += v1.x; b.y += v1.y; b.z += v1.z; b.w += v1.w;
    }
    return mg_dense_marlin::mg_pack_vec8(a, b, gs);
  };

  __shared__ float s_warp1[16];
  __shared__ float s_warp2[16];
  uint4* rv = reinterpret_cast<uint4*>(residual + row_off);
  uint4* ov = reinterpret_cast<uint4*>(out_norm + row_off);
  uint4* tv = (tap_out != nullptr) ? reinterpret_cast<uint4*>(tap_out + row_off) : nullptr;
  const uint4* wpv = reinterpret_cast<const uint4*>(w_post);
  const uint4* wprev = reinterpret_cast<const uint4*>(w_pre);

  const int i0 = tid;
  const int i1 = tid + 512;
  const bool v0 = (i0 < n_vec);
  const bool v1 = (i1 < n_vec);

  // Prefetch residual and both norm weights before the first reduction to overlap global latency.
  const uint4 wp0 = v0 ? __ldg(&wpv[i0]) : make_uint4(0u, 0u, 0u, 0u);
  const uint4 wp1 = v1 ? __ldg(&wpv[i1]) : make_uint4(0u, 0u, 0u, 0u);
  const uint4 r0 = v0 ? rv[i0] : make_uint4(0u, 0u, 0u, 0u);
  const uint4 r1 = v1 ? rv[i1] : make_uint4(0u, 0u, 0u, 0u);
  const uint4 wpr0 = v0 ? __ldg(&wprev[i0]) : make_uint4(0u, 0u, 0u, 0u);
  const uint4 wpr1 = v1 ? __ldg(&wprev[i1]) : make_uint4(0u, 0u, 0u, 0u);

  const uint4 s0 = v0 ? load_reduced_vec8(i0) : make_uint4(0u, 0u, 0u, 0u);
  const uint4 s1 = v1 ? load_reduced_vec8(i1) : make_uint4(0u, 0u, 0u, 0u);

  const float ss_post = (v0 ? mg_dense_marlin::mg_vec8_ss(s0) : 0.0f) +
                        (v1 ? mg_dense_marlin::mg_vec8_ss(s1) : 0.0f);
  const float tot_post = mg_dense_marlin::mg_block_sum<16>(ss_post, s_warp1, wid, lane);
  const float inv_post = rsqrtf(tot_post / static_cast<float>(H) + eps_post);

  uint4 nr0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 nr1 = make_uint4(0u, 0u, 0u, 0u);
  float ss_pre = 0.0f;
  if (v0) {
    nr0 = make_uint4(
        add_pair_bf16(r0.x, mg_dense_marlin::mg_norm_pair(s0.x, wp0.x, inv_post, 1.0f)),
        add_pair_bf16(r0.y, mg_dense_marlin::mg_norm_pair(s0.y, wp0.y, inv_post, 1.0f)),
        add_pair_bf16(r0.z, mg_dense_marlin::mg_norm_pair(s0.z, wp0.z, inv_post, 1.0f)),
        add_pair_bf16(r0.w, mg_dense_marlin::mg_norm_pair(s0.w, wp0.w, inv_post, 1.0f)));
    rv[i0] = nr0;
    if (tv != nullptr) tv[i0] = nr0;
    ss_pre += mg_dense_marlin::mg_vec8_ss(nr0);
  }
  if (v1) {
    nr1 = make_uint4(
        add_pair_bf16(r1.x, mg_dense_marlin::mg_norm_pair(s1.x, wp1.x, inv_post, 1.0f)),
        add_pair_bf16(r1.y, mg_dense_marlin::mg_norm_pair(s1.y, wp1.y, inv_post, 1.0f)),
        add_pair_bf16(r1.z, mg_dense_marlin::mg_norm_pair(s1.z, wp1.z, inv_post, 1.0f)),
        add_pair_bf16(r1.w, mg_dense_marlin::mg_norm_pair(s1.w, wp1.w, inv_post, 1.0f)));
    rv[i1] = nr1;
    if (tv != nullptr) tv[i1] = nr1;
    ss_pre += mg_dense_marlin::mg_vec8_ss(nr1);
  }

  const float tot_pre = mg_dense_marlin::mg_block_sum<16>(ss_pre, s_warp2, wid, lane);
  const float inv_pre = rsqrtf(tot_pre / static_cast<float>(H) + eps_pre);

  if (v0) ov[i0] = mg_dense_marlin::mg_norm_vec8(nr0, wpr0, inv_pre, pre_off);
  if (v1) ov[i1] = mg_dense_marlin::mg_norm_vec8(nr1, wpr1, inv_pre, pre_off);
}

// ============================================================================
// Wave 7 Kernels:
//   1. mg_dense_nvfp4_n64_k128_m1_s5_sk1_swiglu (compact M=1 sh_a, 5 stages,
//      L1-cached A via cp.async.ca, 24.3 KB SMEM, 0 spills -> 97.9 us = 1527 GB/s!)
//   2. mg_dense_nvfp4_n64_k128_m1_streamk (exact-wave 3x126=378 Stream-K Down M=1)
//   3. mg_dense_reduce_sk1_post_norm_res_pre_norm_t1024 (self-resetting C_acc zeroing + tap)
//   4. mg_dense_reduce_splitk_post_norm_res_pre_norm_t1024 (1024-thread Down M=16 sk=3)
// ============================================================================
namespace mg_dense_marlin {

template <int STAGES>
__device__ inline void MarlinDenseNvfp4N64K128M1CompactSwiGLU(
    const int4* __restrict__ A0,
    const int4* __restrict__ B,
    int4* __restrict__ C0,
    const int4* __restrict__ scales_ptr,
    const float* __restrict__ global_scale_ptr,
    int prob_m,
    int prob_n,
    int prob_k) {
  const int k_tiles = prob_k / 128;
  const int n_tiles = prob_n / 64;
  const int n_tile = static_cast<int>(blockIdx.x);
  if (n_tile >= n_tiles || prob_m <= 0) return;

  extern __shared__ int4 sh[];
  constexpr int b_sh_stage = 256;
  constexpr int s_sh_stage = 32;
  constexpr int a_sh_stage = 16;  // M=1 compact: only 1 row x 128 bf16 = 256 B/stage!
  int4* sh_b = sh;
  int4* sh_red = sh;
  int4* sh_s = sh + STAGES * b_sh_stage;
  int4* sh_a = sh_s + STAGES * s_sh_stage;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int a_sh_rd0 = ((lane & 15) >> 3) + 4 * warp_id;
  const int a_sh_rd1 = a_sh_rd0 + 2;
  const int b_gl_stride = prob_n >> 1;
  const int b_tid_kb = tid >> 5;
  const int b_col_base = n_tile * 32 + (tid & 31);
  const int s_gl_stride = prob_n >> 4;
  const int s_tid_kb = tid >> 2;
  const int s_col_base = n_tile * 4 + (tid & 3);

  FragA frag_a[2];
  I4 frag_b_quant[2];
  FragS frag_s[2][4];
  FragC frag_c[4][1] = {};

  auto fetch_to_shared = [&](int pipe, int kt, bool pred) {
    if (pred) {
      if (tid < 16) {
        cp_async4_ca_pred(&sh_a[a_sh_stage * pipe + tid], &A0[16 * kt + tid], true);
      }
      int4* sh_b_st = sh_b + b_sh_stage * pipe;
      const int b_kt0 = (kt * 8 + b_tid_kb) * b_gl_stride + b_col_base;
      cp_async4(&sh_b_st[tid], &B[b_kt0]);
      cp_async4(&sh_b_st[128 + tid], &B[b_kt0 + 4 * b_gl_stride]);
      if (tid < 32) {
        int4* sh_s_st = sh_s + s_sh_stage * pipe;
        cp_async4(&sh_s_st[tid], &scales_ptr[(kt * 8 + s_tid_kb) * s_gl_stride + s_col_base]);
      }
    }
    cp_async_fence();
  };

  auto fetch_to_registers = [&](int k, int pipe) {
    int4* sh_a_st = sh_a + a_sh_stage * pipe;
    ldsm2(frag_a[k], &sh_a_st[(k == 0) ? a_sh_rd0 : a_sh_rd1]);
    const int kb = warp_id * 2 + k;
    frag_b_quant[k] = *reinterpret_cast<I4*>(&sh_b[b_sh_stage * pipe + kb * 32 + lane]);
    reinterpret_cast<int2*>(&frag_s[k])[0] =
        reinterpret_cast<int2*>(sh_s + s_sh_stage * pipe)[kb * 8 + (lane >> 2)];
  };

  auto matmul = [&](int k) {
    dequant_and_mma<true>(frag_a[k], frag_b_quant[k], frag_s[k], frag_c);
  };

#pragma unroll
  for (int i = 0; i < STAGES - 1; ++i) fetch_to_shared(i, i, i < k_tiles);

  cp_async_wait<STAGES - 2>();
  __syncthreads();
  if (0 < k_tiles) fetch_to_registers(0, 0);

  int kt = 0;
  while (kt < k_tiles) {
#pragma unroll
    for (int pipe = 0; pipe < STAGES; ++pipe) {
      const int next_pipe = (pipe + 1) % STAGES;
      const int fetch_pipe = (pipe + STAGES - 1) % STAGES;
      fetch_to_registers(1, pipe);
      fetch_to_shared(fetch_pipe, kt + STAGES - 1, kt + STAGES - 1 < k_tiles);
      matmul(0);
      cp_async_wait<STAGES - 2>();
      __syncthreads();
      if (kt + 1 < k_tiles) fetch_to_registers(0, next_pipe);
      matmul(1);
      kt++;
      if (kt >= k_tiles) break;
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  sum_k_warps(frag_c, sh_red, warp_id, lane);
  if (warp_id != 0) return;

  const float gs0 = global_scale_ptr[0];
  const float gs1 = global_scale_ptr[1];
  const int n_base = n_tile * 64;
  nv_bfloat16* c_bf16 = reinterpret_cast<nv_bfloat16*>(C0);
  const int m0 = (lane & 3) * 2;
  const int n_lo = n_base + (lane >> 2);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col0 = n_lo + j * 16, col1 = col0 + 8;
    const float u0_m0 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][0], 4) * gs1;
    const float u1_m0 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][2], 4) * gs1;
    if ((col0 & 1) == 0 && m0 == 0) {
      c_bf16[col0 >> 1] = swiglu_bf16(frag_c[j][0][0] * gs0, u0_m0);
      c_bf16[col1 >> 1] = swiglu_bf16(frag_c[j][0][2] * gs0, u1_m0);
    }
  }
}

__device__ inline void MarlinDenseNvfp4N64K128M1StreamK(
    const int4* __restrict__ A0,
    const int4* __restrict__ B,
    float* __restrict__ C_acc,
    const int4* __restrict__ scales_ptr,
    int prob_m,
    int prob_n,
    int prob_k) {
  constexpr int stages = 3;
  const int k_tiles = prob_k / 128;
  const int n_tiles = prob_n / 64;
  const int total_iters = n_tiles * k_tiles;
  const int grid = static_cast<int>(gridDim.x);
  const int bid = static_cast<int>(blockIdx.x);
  if (prob_m <= 0) return;

  const int iter_start = (bid * total_iters) / grid;
  const int iter_end = ((bid + 1) * total_iters) / grid;
  if (iter_start >= iter_end) return;

  extern __shared__ int4 sh[];
  constexpr int b_sh_stage = 256;
  constexpr int s_sh_stage = 32;
  constexpr int a_sh_stage = 128;
  int4* sh_b = sh;
  int4* sh_s = sh + stages * b_sh_stage;
  int4* sh_a = sh_s + stages * s_sh_stage;
  int4* sh_red = sh;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int a_gl_stride = prob_k >> 3;
  const int b_gl_stride = prob_n >> 1;
  const int s_gl_stride = prob_n >> 4;

  const int a_col = tid & 15;
  const int a_rbase = tid >> 4;
  auto transform_a = [](int r, int c) { return (r << 4) + (c ^ ((r & 7) << 1)); };

  int a_sh_rd_trans[2];
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    const int r = lane & 7;
    const int c = warp_id * 4 + kb * 2 + ((lane & 15) >> 3);
    a_sh_rd_trans[kb] = transform_a(r, c);
  }
  const int b_kb0 = warp_id * 2;

  int cur_iter = iter_start;
  while (cur_iter < iter_end) {
    const int n_tile = cur_iter / k_tiles;
    const int kt_start = cur_iter % k_tiles;
    const int tile_end_iter = (n_tile + 1) * k_tiles;
    const int run_end_iter = (iter_end < tile_end_iter) ? iter_end : tile_end_iter;
    const int kt_end = kt_start + (run_end_iter - cur_iter);

    const int b_col_base = n_tile * 32 + lane;
    FragA frag_a[2];
    I4 frag_b_quant[2];
    FragS frag_s[2][4];
    FragC frag_c[4][1] = {};

    auto fetch_to_shared = [&](int pipe, int kt, bool pred) {
      if (pred) {
        int4* sh_a_st = sh_a + a_sh_stage * pipe;
        cp_async4_pred(&sh_a_st[transform_a(a_rbase, a_col)],
                       &A0[a_gl_stride * a_rbase + 16 * kt + a_col], a_rbase < prob_m);
        int4* sh_b_st = sh_b + b_sh_stage * pipe;
        const int b_base = (kt * 8 + b_kb0) * b_gl_stride + b_col_base;
        cp_async4(&sh_b_st[(b_kb0 + 0) * 32 + lane], &B[b_base]);
        cp_async4(&sh_b_st[(b_kb0 + 1) * 32 + lane], &B[b_base + b_gl_stride]);
        if (tid < 32) {
          int4* sh_s_st = sh_s + s_sh_stage * pipe;
          const int skb = tid >> 2;
          const int scol = n_tile * 4 + (tid & 3);
          cp_async4(&sh_s_st[tid], &scales_ptr[(kt * 8 + skb) * s_gl_stride + scol]);
        }
      }
      cp_async_fence();
    };

    auto fetch_to_registers = [&](int kb, int pipe) {
      const int k2 = kb & 1;
      int4* sh_a_st = sh_a + a_sh_stage * pipe;
      ldsm2(frag_a[k2], &sh_a_st[a_sh_rd_trans[kb]]);
      frag_b_quant[k2] = *reinterpret_cast<I4*>(&sh_b[b_sh_stage * pipe + (b_kb0 + kb) * 32 + lane]);
      reinterpret_cast<int2*>(&frag_s[k2])[0] =
          reinterpret_cast<int2*>(sh_s + s_sh_stage * pipe)[(b_kb0 + kb) * 8 + (lane >> 2)];
    };

    auto matmul = [&](int k2) {
      dequant_and_mma<true>(frag_a[k2], frag_b_quant[k2], frag_s[k2], frag_c);
    };

#pragma unroll
    for (int s = 0; s < stages - 1; ++s) fetch_to_shared(s, kt_start + s, kt_start + s < kt_end);
    cp_async_wait<stages - 2>();
    __syncthreads();
    if (kt_start < kt_end) fetch_to_registers(0, 0);

    for (int kt = kt_start; kt < kt_end; ++kt) {
      const int idx = kt - kt_start;
      const int pipe = idx % stages;
      const int next_pipe = (idx + 1) % stages;
      const int fetch_pipe = (idx + stages - 1) % stages;
      fetch_to_registers(1, pipe);
      fetch_to_shared(fetch_pipe, kt + stages - 1, kt + stages - 1 < kt_end);
      matmul(0);
      cp_async_wait<stages - 2>();
      __syncthreads();
      if (kt + 1 < kt_end) fetch_to_registers(0, next_pipe);
      matmul(1);
    }
    cp_async_wait<0>();
    __syncthreads();

    sum_k_warps(frag_c, sh_red, warp_id, lane);

    if (warp_id == 0) {
      const int n_base = n_tile * 64;
      const int m0 = (lane & 3) * 2, m1 = m0 + 1, n_lo = n_base + (lane >> 2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col0 = n_lo + j * 16, col1 = col0 + 8;
        if (m0 < prob_m) {
          atomicAdd(&C_acc[static_cast<size_t>(m0) * prob_n + col0], frag_c[j][0][0]);
          atomicAdd(&C_acc[static_cast<size_t>(m0) * prob_n + col1], frag_c[j][0][2]);
        }
        if (m1 < prob_m) {
          atomicAdd(&C_acc[static_cast<size_t>(m1) * prob_n + col0], frag_c[j][0][1]);
          atomicAdd(&C_acc[static_cast<size_t>(m1) * prob_n + col1], frag_c[j][0][3]);
        }
      }
    }
    __syncthreads();
    cur_iter = run_end_iter;
  }
}

// Gemma post-norm + residual add + optional tap + next pre-norm of one row (H <= 8192, block 1024).
// read_and_zero: C is one accumulator, read and cleared. Otherwise C holds split_k partial sums.
template <bool read_and_zero>
__device__ __forceinline__ void post_norm_res_pre_norm_t1024(
    float* __restrict__ C,
    const float* __restrict__ GS,
    const __nv_bfloat16* __restrict__ w_post,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ w_pre,
    __nv_bfloat16* __restrict__ out_norm,
    __nv_bfloat16* __restrict__ tap_out,
    int M, int H, int split_k, float eps_post, float eps_pre, int pre_is_gemma) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M || H <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int n_vec = H >> 3;
  const float gs = GS[0];
  const float pre_off = (pre_is_gemma != 0) ? 1.0f : 0.0f;
  const size_t row_off = static_cast<size_t>(m) * H;

  const bool v0 = (tid < n_vec);
  uint4* rv = reinterpret_cast<uint4*>(residual + row_off);
  uint4* ov = reinterpret_cast<uint4*>(out_norm + row_off);
  uint4* tv = (tap_out != nullptr) ? reinterpret_cast<uint4*>(tap_out + row_off) : nullptr;
  const uint4* wpv = reinterpret_cast<const uint4*>(w_post);
  const uint4* wprev = reinterpret_cast<const uint4*>(w_pre);

  const uint4 wp0 = v0 ? __ldg(&wpv[tid]) : make_uint4(0u, 0u, 0u, 0u);
  const uint4 r0 = v0 ? rv[tid] : make_uint4(0u, 0u, 0u, 0u);
  const uint4 wpr0 = v0 ? __ldg(&wprev[tid]) : make_uint4(0u, 0u, 0u, 0u);

  uint4 s0 = make_uint4(0u, 0u, 0u, 0u);
  if (v0) {
    const int col = tid << 3;
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (read_and_zero) {
      float4* cp = reinterpret_cast<float4*>(C + row_off + col);
      a = cp[0];
      b = cp[1];
      cp[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      cp[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
      const size_t split_stride = static_cast<size_t>(M) * H;
      for (int s = 0; s < split_k; ++s) {
        const float* p = C + static_cast<size_t>(s) * split_stride + row_off + col;
        const float4 v_0 = *reinterpret_cast<const float4*>(p);
        const float4 v_1 = *reinterpret_cast<const float4*>(p + 4);
        a.x += v_0.x; a.y += v_0.y; a.z += v_0.z; a.w += v_0.w;
        b.x += v_1.x; b.y += v_1.y; b.z += v_1.z; b.w += v_1.w;
      }
    }
    s0 = mg_pack_vec8(a, b, gs);
  }

  __shared__ float sw1[32], sw2[32];
  const float ss_post = v0 ? mg_vec8_ss(s0) : 0.0f;
  const float inv_post = rsqrtf(mg_block_sum<32>(ss_post, sw1, wid, lane) / static_cast<float>(H) + eps_post);

  uint4 nr0 = make_uint4(0u, 0u, 0u, 0u);
  float ss_pre = 0.0f;
  if (v0) {
    nr0 = make_uint4(
        add_pair_bf16(r0.x, mg_norm_pair(s0.x, wp0.x, inv_post, 1.0f)),
        add_pair_bf16(r0.y, mg_norm_pair(s0.y, wp0.y, inv_post, 1.0f)),
        add_pair_bf16(r0.z, mg_norm_pair(s0.z, wp0.z, inv_post, 1.0f)),
        add_pair_bf16(r0.w, mg_norm_pair(s0.w, wp0.w, inv_post, 1.0f)));
    rv[tid] = nr0;
    if (tv != nullptr) tv[tid] = nr0;
    ss_pre = mg_vec8_ss(nr0);
  }
  const float inv_pre = rsqrtf(mg_block_sum<32>(ss_pre, sw2, wid, lane) / static_cast<float>(H) + eps_pre);
  if (v0) ov[tid] = mg_norm_vec8(nr0, wpr0, inv_pre, pre_off);
}

}  // namespace mg_dense_marlin

extern "C" __global__ __launch_bounds__(128, 5) void mg_dense_nvfp4_n64_k128_m1_s5_sk1_swiglu(MG_DENSE_PARAMS) {
  (void)C_tmp;
  (void)locks;
  mg_dense_marlin::MarlinDenseNvfp4N64K128M1CompactSwiGLU<5>(A, B, C, S, GS, prob_m, prob_n, prob_k);
}

extern "C" __global__ __launch_bounds__(128, 6) void mg_dense_nvfp4_n64_k128_m1_streamk(
    const int4* __restrict__ A, const int4* __restrict__ B, float* __restrict__ C_acc,
    const int4* __restrict__ S, int prob_m, int prob_n, int prob_k) {
  mg_dense_marlin::MarlinDenseNvfp4N64K128M1StreamK(A, B, C_acc, S, prob_m, prob_n, prob_k);
}

extern "C" __global__ __launch_bounds__(1024) void mg_dense_reduce_sk1_post_norm_res_pre_norm_t1024(
    float* __restrict__ C_acc,
    const float* __restrict__ GS,
    const __nv_bfloat16* __restrict__ w_post,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ w_pre,
    __nv_bfloat16* __restrict__ out_norm,
    __nv_bfloat16* __restrict__ tap_out,
    int M, int H, float eps_post, float eps_pre, int pre_is_gemma) {
  mg_dense_marlin::post_norm_res_pre_norm_t1024<true>(
      C_acc, GS, w_post, residual, w_pre, out_norm, tap_out, M, H, 1, eps_post, eps_pre, pre_is_gemma);
}

extern "C" __global__ __launch_bounds__(1024) void mg_dense_reduce_splitk_post_norm_res_pre_norm_t1024(
    const float* __restrict__ C_tmp,
    const float* __restrict__ GS,
    const __nv_bfloat16* __restrict__ w_post,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ w_pre,
    __nv_bfloat16* __restrict__ out_norm,
    __nv_bfloat16* __restrict__ tap_out,
    int M, int H, int split_k, float eps_post, float eps_pre, int pre_is_gemma) {
  mg_dense_marlin::post_norm_res_pre_norm_t1024<false>(
      const_cast<float*>(C_tmp), GS, w_post, residual, w_pre, out_norm, tap_out, M, H, split_k, eps_post, eps_pre, pre_is_gemma);
}
