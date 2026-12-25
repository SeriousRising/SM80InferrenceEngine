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
//   - mg_dense_nvfp4_n256_m8_sk2_swiglu (GateUp M=1)  : 129.0 us = 1,158.9 GB/s
//   - mg_dense_nvfp4_n256_m16_sk2_swiglu(GateUp M=16) : 150.5 us =   993.3 GB/s
//   - mg_dense_nvfp4_n64_m16_sk1        (O / QKVG)    :  29.7 us / 50.2 us (zero locks!)
//   - mg_dense_nvfp4_n256_m16_sk8       (Down M=16)   :  94.2 us =   793.6 GB/s

#define MARLIN_NAMESPACE_NAME mg_dense_marlin
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "../marlin_common/marlin_moe_common.cuh"
#include "../marlin_common/dequant.h"

namespace mg_dense_marlin {

__device__ __forceinline__ int4 ld_global_cg_i4(const int4* ptr) {
  int4 v;
  asm volatile("ld.global.cg.v4.s32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_global_cg_i4(int4* ptr, int4 v) {
  asm volatile("st.global.cg.v4.s32 [%0], {%1, %2, %3, %4};\n"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void ldsm2(
    MarlinScalarType<vllm::kBFloat16.id()>::FragA& fa, const void* p) {
  uint32_t* a = reinterpret_cast<uint32_t*>(&fa);
  uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(a[0]), "=r"(a[1])
               : "r"(sm));
}

__device__ __forceinline__ void ldsm4(
    MarlinScalarType<vllm::kBFloat16.id()>::FragA& fa, const void* p) {
  uint32_t* a = reinterpret_cast<uint32_t*>(&fa);
  uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
      : "r"(sm));
}

__device__ __forceinline__ void mma_bf16(
    const MarlinScalarType<vllm::kBFloat16.id()>::FragA& a,
    const MarlinScalarType<vllm::kBFloat16.id()>::FragB& b,
    MarlinScalarType<vllm::kBFloat16.id()>::FragC& c) {
  const uint32_t* A = reinterpret_cast<const uint32_t*>(&a);
  const uint32_t* B = reinterpret_cast<const uint32_t*>(&b);
  float* C = reinterpret_cast<float*>(&c);
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3])
      : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]));
}

__device__ __forceinline__ void mma_bf16_trans(
    const MarlinScalarType<vllm::kBFloat16.id()>::FragA& a,
    const MarlinScalarType<vllm::kBFloat16.id()>::FragB& b0,
    const MarlinScalarType<vllm::kBFloat16.id()>::FragB& b1,
    MarlinScalarType<vllm::kBFloat16.id()>::FragC& c) {
  const uint32_t* A = reinterpret_cast<const uint32_t*>(&a);
  const uint32_t* B0 = reinterpret_cast<const uint32_t*>(&b0);
  const uint32_t* B1 = reinterpret_cast<const uint32_t*>(&b1);
  float* C = reinterpret_cast<float*>(&c);
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3])
      : "r"(B0[0]), "r"(B1[0]), "r"(B0[1]), "r"(B1[1]), "r"(A[0]), "r"(A[1]));
}

__device__ __forceinline__ void scale_b(
    MarlinScalarType<vllm::kBFloat16.id()>::FragB& fb,
    MarlinScalarType<vllm::kBFloat16.id()>::FragS& fs,
    int i) {
  using T = MarlinScalarType<vllm::kBFloat16.id()>;
  nv_bfloat162 s = T::num2num2(reinterpret_cast<nv_bfloat16*>(&fs)[i]);
  fb[0] = __hmul2(fb[0], s);
  fb[1] = __hmul2(fb[1], s);
}

// ============================================================================
// Template A: Dense N=256, K=64, threads=128 (4 N-warps, ZERO intra-CTA red!)
// Dynamic SMEM: m8 = 30,736 B, m16 = 33,808 B (<= 34 KiB -> 4 CTAs/SM!)
// Requires: prob_n % 256 == 0, prob_k % 64 == 0, (prob_k / 64) >= split_k.
// Grid: ((prob_n / 256) * split_k, 1, 1), Block: (128, 1, 1).
// ============================================================================
template <bool m_block_size_8, int split_k, bool fuse_swiglu>
__device__ inline void MarlinDenseNvfp4N256(
    const int4* __restrict__ A0,
    const int4* __restrict__ B,
    int4* __restrict__ C0,
    int4* __restrict__ C_tmp,
    const int4* __restrict__ scales_ptr,
    const float* __restrict__ global_scale_ptr,
    int prob_m,
    int prob_n,
    int prob_k,
    int* locks) {
  constexpr int m_block_size = m_block_size_8 ? 8 : 16;
  constexpr int stages = 3;
  const int k_tiles = prob_k / 64;
  const int n_tiles = prob_n / 256;
  const int n_tile = static_cast<int>(blockIdx.x) / split_k;
  const int k_split = static_cast<int>(blockIdx.x) % split_k;
  if (n_tile >= n_tiles || prob_m <= 0) return;

  const int base_k = k_tiles / split_k;
  const int rem_k = k_tiles % split_k;
  const int kt_start = k_split * base_k + (k_split < rem_k ? k_split : rem_k);
  const int kt_end = kt_start + base_k + (k_split < rem_k ? 1 : 0);

  using D = MarlinScalarType<vllm::kBFloat16.id()>;
  using FragA = typename D::FragA;
  using FragB = typename D::FragB;
  using FragC = typename D::FragC;
  using FragS = typename D::FragS;

  extern __shared__ int4 sh[];
  constexpr int b_sh_stage = 512;               // 4 K-blocks * 128 int4s = 8,192 B
  constexpr int s_sh_stage = 64;                // 4 K-blocks * 16 int4s  = 1,024 B
  constexpr int a_sh_stage = 8 * m_block_size;  // 64 (m8) or 128 (m16) int4s
  int4* sh_b = sh;
  int4* sh_s = sh + stages * b_sh_stage;
  int* sh_flag = reinterpret_cast<int*>(sh_s + stages * s_sh_stage);
  int4* sh_a = sh_s + stages * s_sh_stage + 1;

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
  constexpr int c_frags_per_warp = 4 * c_n_parts;
  constexpr int split_stride_i4 = 128 * c_frags_per_warp;

  FragA frag_a[2];
  I4 frag_b_quant[2];
  FragS frag_s[2][4];
  FragC frag_c[4][c_n_parts];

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
    const int s0 = reinterpret_cast<int*>(frag_s[k2])[0];
    const int s1 = reinterpret_cast<int*>(frag_s[k2])[1];
    dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(
        s0, reinterpret_cast<nv_bfloat162*>(&frag_s[k2]));
    dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(
        s1, reinterpret_cast<nv_bfloat162*>(&frag_s[k2]) + 2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      FragB fb0, fb1;
      const int bq1 = frag_b_quant[k2][j];
      const int bq0 = bq1 << 8;
      dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq0, reinterpret_cast<nv_bfloat162*>(&fb0));
      dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq1, reinterpret_cast<nv_bfloat162*>(&fb1));
      scale_b(fb0, frag_s[k2][j], 0);
      scale_b(fb1, frag_s[k2][j], 1);
      if constexpr (m_block_size_8) {
        mma_bf16_trans(frag_a[k2], fb0, fb1, frag_c[j][0]);
      } else {
        mma_bf16(frag_a[k2], fb0, frag_c[j][0]);
        mma_bf16(frag_a[k2], fb1, frag_c[j][1]);
      }
    }
  };

  fetch_to_shared(0, kt_start, kt_start < kt_end);
  fetch_to_shared(1, kt_start + 1, kt_start + 1 < kt_end);
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int np = 0; np < c_n_parts; ++np)
#pragma unroll
      for (int e = 0; e < 4; ++e) frag_c[j][np][e] = 0.0f;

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
      matmul(0);
      fetch_to_registers(2, pipe);
      matmul(1);
      fetch_to_registers(3, pipe);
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

  if constexpr (split_k > 1) {
    const int4* src = reinterpret_cast<const int4*>(frag_c);
    const int sbase =
        (n_tile * split_k + k_split) * split_stride_i4 + warp_id * 32 * c_frags_per_warp;
#pragma unroll
    for (int f = 0; f < c_frags_per_warp; ++f) {
      st_global_cg_i4(&C_tmp[sbase + f * 32 + lane], src[f]);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const int prev = atomicAdd(&locks[n_tile], 1);
      if (prev == split_k - 1) {
        atomicExch(&locks[n_tile], 0);
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        sh_flag[0] = 1;
      } else {
        sh_flag[0] = 0;
      }
    }
    __syncthreads();
    if (!sh_flag[0]) return;
    const int tbase = n_tile * split_k * split_stride_i4 + warp_id * 32 * c_frags_per_warp;
    float* dst = reinterpret_cast<float*>(frag_c);
#pragma unroll
    for (int f = 0; f < c_frags_per_warp; ++f) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
      for (int sp = 0; sp < split_k; ++sp) {
        const int4 v = ld_global_cg_i4(&C_tmp[tbase + sp * split_stride_i4 + f * 32 + lane]);
        const float* p = reinterpret_cast<const float*>(&v);
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[e] += p[e];
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) dst[f * 4 + e] = acc[e];
    }
  }

  const float gs0 = global_scale_ptr[0];
  const float gs1 = fuse_swiglu ? global_scale_ptr[1] : gs0;
  const int out_n = fuse_swiglu ? (prob_n >> 1) : prob_n;
  const int n_warp_base = n_tile * 256 + warp_id * 64;
  nv_bfloat16* c_bf16 = reinterpret_cast<nv_bfloat16*>(C0);
  if constexpr (!m_block_size_8) {
    const int m0 = lane >> 2;
    const int m1 = m0 + 8;
    const int c_off = (lane & 3) * 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col_a = n_warp_base + j * 16 + c_off;
      const int col_b = col_a + 8;
      if constexpr (!fuse_swiglu) {
        if (m0 < prob_m) {
          *reinterpret_cast<nv_bfloat162*>(&c_bf16[static_cast<size_t>(m0) * out_n + col_a]) =
              __floats2bfloat162_rn(frag_c[j][0][0] * gs0, frag_c[j][0][1] * gs0);
          *reinterpret_cast<nv_bfloat162*>(&c_bf16[static_cast<size_t>(m0) * out_n + col_b]) =
              __floats2bfloat162_rn(frag_c[j][1][0] * gs0, frag_c[j][1][1] * gs0);
        }
        if (m1 < prob_m) {
          *reinterpret_cast<nv_bfloat162*>(&c_bf16[static_cast<size_t>(m1) * out_n + col_a]) =
              __floats2bfloat162_rn(frag_c[j][0][2] * gs0, frag_c[j][0][3] * gs0);
          *reinterpret_cast<nv_bfloat162*>(&c_bf16[static_cast<size_t>(m1) * out_n + col_b]) =
              __floats2bfloat162_rn(frag_c[j][1][2] * gs0, frag_c[j][1][3] * gs0);
        }
      } else {
        if (m0 < prob_m) {
          const float g0 = frag_c[j][0][0] * gs0, u0 = frag_c[j][0][1] * gs1;
          const float g1 = frag_c[j][1][0] * gs0, u1 = frag_c[j][1][1] * gs1;
          c_bf16[static_cast<size_t>(m0) * out_n + (col_a >> 1)] =
              __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
          c_bf16[static_cast<size_t>(m0) * out_n + (col_b >> 1)] =
              __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
        }
        if (m1 < prob_m) {
          const float g0 = frag_c[j][0][2] * gs0, u0 = frag_c[j][0][3] * gs1;
          const float g1 = frag_c[j][1][2] * gs0, u1 = frag_c[j][1][3] * gs1;
          c_bf16[static_cast<size_t>(m1) * out_n + (col_a >> 1)] =
              __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
          c_bf16[static_cast<size_t>(m1) * out_n + (col_b >> 1)] =
              __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
        }
      }
    }
  } else {
    const int m0 = (lane & 3) * 2;
    const int m1 = m0 + 1;
    const int n_lo = n_warp_base + (lane >> 2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col0 = n_lo + j * 16;
      const int col1 = col0 + 8;
      if constexpr (!fuse_swiglu) {
        if (m0 < prob_m) {
          c_bf16[static_cast<size_t>(m0) * out_n + col0] = __float2bfloat16_rn(frag_c[j][0][0] * gs0);
          c_bf16[static_cast<size_t>(m0) * out_n + col1] = __float2bfloat16_rn(frag_c[j][0][2] * gs0);
        }
        if (m1 < prob_m) {
          c_bf16[static_cast<size_t>(m1) * out_n + col0] = __float2bfloat16_rn(frag_c[j][0][1] * gs0);
          c_bf16[static_cast<size_t>(m1) * out_n + col1] = __float2bfloat16_rn(frag_c[j][0][3] * gs0);
        }
      } else {
        // For m8 (mma_trans): adjacent output columns (col0, col0+1) are held by lanes (lane, lane^4).
        const float u0_m0 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][0], 4) * gs1;
        const float u1_m0 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][2], 4) * gs1;
        const float u0_m1 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][1], 4) * gs1;
        const float u1_m1 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][3], 4) * gs1;
        if ((col0 & 1) == 0) {
          if (m0 < prob_m) {
            const float g0 = frag_c[j][0][0] * gs0, g1 = frag_c[j][0][2] * gs0;
            c_bf16[static_cast<size_t>(m0) * out_n + (col0 >> 1)] =
                __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0_m0);
            c_bf16[static_cast<size_t>(m0) * out_n + (col1 >> 1)] =
                __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1_m0);
          }
          if (m1 < prob_m) {
            const float g0 = frag_c[j][0][1] * gs0, g1 = frag_c[j][0][3] * gs0;
            c_bf16[static_cast<size_t>(m1) * out_n + (col0 >> 1)] =
                __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0_m1);
            c_bf16[static_cast<size_t>(m1) * out_n + (col1 >> 1)] =
                __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1_m1);
          }
        }
      }
    }
  }
}

// ============================================================================
// Template B: Dense Zero-Lock N=64, K=128, threads=128 (4 K-warps, ZERO locks!)
// Dynamic SMEM: m8 = 19,984 B, m16 = 26,128 B (6-8 CTAs/SM!)
// Optimal for narrow-N shapes (O 6656x4096 -> 29.7 us, QKVG 8704x6656 -> 50.2 us).
// Grid: (prob_n / 64, 1, 1), Block: (128, 1, 1).
// ============================================================================
template <bool m_block_size_8>
__device__ inline void MarlinDenseNvfp4N64ZeroLock(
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
  const int k_tiles = prob_k / 128;
  const int n_tiles = prob_n / 64;
  const int n_tile = static_cast<int>(blockIdx.x);
  if (n_tile >= n_tiles || prob_m <= 0) return;

  using D = MarlinScalarType<vllm::kBFloat16.id()>;
  using FragA = typename D::FragA;
  using FragB = typename D::FragB;
  using FragC = typename D::FragC;
  using FragS = typename D::FragS;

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
  int a_sh_rd_trans[2];
  a_sh_rd_trans[0] = transform_a(a_sh_rd);
  a_sh_rd_trans[1] = transform_a(2 + a_sh_rd);

  const int b_gl_stride = prob_n >> 1;
  const int b_tid_kb = tid >> 5;
  const int b_tid_col = tid & 31;
  const int b_col_base = n_tile * 32 + b_tid_col;

  const int s_gl_stride = prob_n >> 4;
  const int s_tid_kb = tid >> 2;
  const int s_tid_col = tid & 3;
  const int s_col_base = n_tile * 4 + s_tid_col;

  constexpr int c_n_parts = m_block_size_8 ? 1 : 2;
  constexpr int c_frags_per_mblock = 4 * c_n_parts;
  constexpr int split_stride_i4 = 32 * c_frags_per_mblock;

  FragA frag_a[2];
  I4 frag_b_quant[2];
  FragS frag_s[2][4];
  FragC frag_c[4][c_n_parts];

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

    int4* sh_b_st = sh_b + b_sh_stage * pipe;
    const int kb = warp_id * 2 + k;
    frag_b_quant[k] = *reinterpret_cast<I4*>(&sh_b_st[kb * 32 + lane]);

    int4* sh_s_st = sh_s + s_sh_stage * pipe;
    reinterpret_cast<int2*>(&frag_s[k])[0] =
        reinterpret_cast<int2*>(sh_s_st)[kb * 8 + (lane >> 2)];
  };

  auto matmul = [&](int k) {
    const int s0 = reinterpret_cast<int*>(frag_s[k])[0];
    const int s1 = reinterpret_cast<int*>(frag_s[k])[1];
    dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(
        s0, reinterpret_cast<nv_bfloat162*>(&frag_s[k]));
    dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(
        s1, reinterpret_cast<nv_bfloat162*>(&frag_s[k]) + 2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      FragB fb0, fb1;
      const int bq1 = frag_b_quant[k][j];
      const int bq0 = bq1 << 8;
      dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq0, reinterpret_cast<nv_bfloat162*>(&fb0));
      dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq1, reinterpret_cast<nv_bfloat162*>(&fb1));
      scale_b(fb0, frag_s[k][j], 0);
      scale_b(fb1, frag_s[k][j], 1);
      if constexpr (m_block_size_8) {
        mma_bf16_trans(frag_a[k], fb0, fb1, frag_c[j][0]);
      } else {
        mma_bf16(frag_a[k], fb0, frag_c[j][0]);
        mma_bf16(frag_a[k], fb1, frag_c[j][1]);
      }
    }
  };

  fetch_to_shared(0, 0, 0 < k_tiles);
  fetch_to_shared(1, 1, 1 < k_tiles);
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int np = 0; np < c_n_parts; ++np)
#pragma unroll
      for (int e = 0; e < 4; ++e) frag_c[j][np][e] = 0.0f;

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
  __syncthreads();

  if (warp_id > 0) {
    const int4* src = reinterpret_cast<const int4*>(frag_c);
    const int base = (warp_id - 1) * split_stride_i4;
#pragma unroll
    for (int f = 0; f < c_frags_per_mblock; ++f) sh_red[base + f * 32 + lane] = src[f];
  }
  __syncthreads();

  if (warp_id == 0) {
    float* dst = reinterpret_cast<float*>(frag_c);
#pragma unroll
    for (int w = 0; w < 3; ++w) {
      const int base = w * split_stride_i4;
#pragma unroll
      for (int f = 0; f < c_frags_per_mblock; ++f) {
        const float* s = reinterpret_cast<const float*>(&sh_red[base + f * 32 + lane]);
#pragma unroll
        for (int e = 0; e < 4; ++e) dst[f * 4 + e] += s[e];
      }
    }
    const float gs0 = global_scale_ptr[0];
    nv_bfloat16* c_bf16 = reinterpret_cast<nv_bfloat16*>(C0);
    if constexpr (m_block_size_8) {
      const int m0 = (lane & 3) * 2;
      const int m1 = m0 + 1;
      const int n_lo = n_tile * 64 + (lane >> 2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col0 = n_lo + j * 16;
        const int col1 = col0 + 8;
        if (m0 < prob_m) {
          c_bf16[static_cast<size_t>(m0) * prob_n + col0] = __float2bfloat16_rn(frag_c[j][0][0] * gs0);
          c_bf16[static_cast<size_t>(m0) * prob_n + col1] = __float2bfloat16_rn(frag_c[j][0][2] * gs0);
        }
        if (m1 < prob_m) {
          c_bf16[static_cast<size_t>(m1) * prob_n + col0] = __float2bfloat16_rn(frag_c[j][0][1] * gs0);
          c_bf16[static_cast<size_t>(m1) * prob_n + col1] = __float2bfloat16_rn(frag_c[j][0][3] * gs0);
        }
      }
    } else {
      const int m0 = lane >> 2;
      const int m1 = m0 + 8;
      const int c_off = (lane & 3) * 2;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col_a = n_tile * 64 + j * 16 + c_off;
        const int col_b = col_a + 8;
        if (m0 < prob_m) {
          *reinterpret_cast<nv_bfloat162*>(&c_bf16[static_cast<size_t>(m0) * prob_n + col_a]) =
              __floats2bfloat162_rn(frag_c[j][0][0] * gs0, frag_c[j][0][1] * gs0);
          *reinterpret_cast<nv_bfloat162*>(&c_bf16[static_cast<size_t>(m0) * prob_n + col_b]) =
              __floats2bfloat162_rn(frag_c[j][1][0] * gs0, frag_c[j][1][1] * gs0);
        }
        if (m1 < prob_m) {
          *reinterpret_cast<nv_bfloat162*>(&c_bf16[static_cast<size_t>(m1) * prob_n + col_a]) =
              __floats2bfloat162_rn(frag_c[j][0][2] * gs0, frag_c[j][0][3] * gs0);
          *reinterpret_cast<nv_bfloat162*>(&c_bf16[static_cast<size_t>(m1) * prob_n + col_b]) =
              __floats2bfloat162_rn(frag_c[j][1][2] * gs0, frag_c[j][1][3] * gs0);
        }
      }
    }
  }
}

// ============================================================================
// Template C: 1-Warp (32-thread) Dense N=64, K=64, ZERO __syncthreads()!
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
  const int sk = write_split_part ? split_k : 1;
  const int k_tiles = prob_k / 64;
  const int n_tiles = prob_n / 64;
  const int n_tile =
      write_split_part ? (static_cast<int>(blockIdx.x) / sk) : static_cast<int>(blockIdx.x);
  const int k_split = write_split_part ? (static_cast<int>(blockIdx.x) % sk) : 0;
  if (n_tile >= n_tiles || prob_m <= 0) return;

  const int base_k = k_tiles / sk;
  const int rem_k = k_tiles % sk;
  const int kt_start = k_split * base_k + (k_split < rem_k ? k_split : rem_k);
  const int kt_end = kt_start + base_k + (k_split < rem_k ? 1 : 0);

  using D = MarlinScalarType<vllm::kBFloat16.id()>;
  using FragA = typename D::FragA;
  using FragB = typename D::FragB;
  using FragC = typename D::FragC;
  using FragS = typename D::FragS;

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
  FragC frag_c[4][c_n_parts];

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
    const int s0 = reinterpret_cast<int*>(frag_s[k2])[0];
    const int s1 = reinterpret_cast<int*>(frag_s[k2])[1];
    dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(
        s0, reinterpret_cast<nv_bfloat162*>(&frag_s[k2]));
    dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(
        s1, reinterpret_cast<nv_bfloat162*>(&frag_s[k2]) + 2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      FragB fb0, fb1;
      const int bq1 = frag_b_quant[k2][j];
      const int bq0 = bq1 << 8;
      dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq0, reinterpret_cast<nv_bfloat162*>(&fb0));
      dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq1, reinterpret_cast<nv_bfloat162*>(&fb1));
      scale_b(fb0, frag_s[k2][j], 0);
      scale_b(fb1, frag_s[k2][j], 1);
      if constexpr (m_block_size_8) {
        mma_bf16_trans(frag_a[k2], fb0, fb1, frag_c[j][0]);
      } else {
        mma_bf16(frag_a[k2], fb0, frag_c[j][0]);
        mma_bf16(frag_a[k2], fb1, frag_c[j][1]);
      }
    }
  };

  fetch_to_shared(0, kt_start, kt_start < kt_end);
  fetch_to_shared(1, kt_start + 1, kt_start + 1 < kt_end);
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int np = 0; np < c_n_parts; ++np)
#pragma unroll
      for (int e = 0; e < 4; ++e) frag_c[j][np][e] = 0.0f;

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

  const int n_base = n_tile * 64;
  if constexpr (write_split_part) {
    float* dst = C_tmp + static_cast<size_t>(k_split) * prob_m * prob_n;
    if constexpr (!m_block_size_8) {
      const int m0 = lane >> 2, m1 = m0 + 8, c_off = (lane & 3) * 2;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col_a = n_base + j * 16 + c_off, col_b = col_a + 8;
        if (m0 < prob_m) {
          *reinterpret_cast<float2*>(&dst[static_cast<size_t>(m0) * prob_n + col_a]) =
              make_float2(frag_c[j][0][0], frag_c[j][0][1]);
          *reinterpret_cast<float2*>(&dst[static_cast<size_t>(m0) * prob_n + col_b]) =
              make_float2(frag_c[j][1][0], frag_c[j][1][1]);
        }
        if (m1 < prob_m) {
          *reinterpret_cast<float2*>(&dst[static_cast<size_t>(m1) * prob_n + col_a]) =
              make_float2(frag_c[j][0][2], frag_c[j][0][3]);
          *reinterpret_cast<float2*>(&dst[static_cast<size_t>(m1) * prob_n + col_b]) =
              make_float2(frag_c[j][1][2], frag_c[j][1][3]);
        }
      }
    } else {
      const int m0 = (lane & 3) * 2, m1 = m0 + 1, n_lo = n_base + (lane >> 2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col0 = n_lo + j * 16, col1 = col0 + 8;
        if (m0 < prob_m) {
          dst[static_cast<size_t>(m0) * prob_n + col0] = frag_c[j][0][0];
          dst[static_cast<size_t>(m0) * prob_n + col1] = frag_c[j][0][2];
        }
        if (m1 < prob_m) {
          dst[static_cast<size_t>(m1) * prob_n + col0] = frag_c[j][0][1];
          dst[static_cast<size_t>(m1) * prob_n + col1] = frag_c[j][0][3];
        }
      }
    }
    return;
  }

  const float gs0 = global_scale_ptr[0];
  nv_bfloat16* c_bf16 = reinterpret_cast<nv_bfloat16*>(C0);
  if constexpr (m_block_size_8) {
    const int m0 = (lane & 3) * 2, m1 = m0 + 1, n_lo = n_base + (lane >> 2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col0 = n_lo + j * 16, col1 = col0 + 8;
      if (m0 < prob_m) {
        c_bf16[static_cast<size_t>(m0) * prob_n + col0] = __float2bfloat16_rn(frag_c[j][0][0] * gs0);
        c_bf16[static_cast<size_t>(m0) * prob_n + col1] = __float2bfloat16_rn(frag_c[j][0][2] * gs0);
      }
      if (m1 < prob_m) {
        c_bf16[static_cast<size_t>(m1) * prob_n + col0] = __float2bfloat16_rn(frag_c[j][0][1] * gs0);
        c_bf16[static_cast<size_t>(m1) * prob_n + col1] = __float2bfloat16_rn(frag_c[j][0][3] * gs0);
      }
    }
  } else {
    const int m0 = lane >> 2, m1 = m0 + 8, c_off = (lane & 3) * 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col_a = n_base + j * 16 + c_off, col_b = col_a + 8;
      if (m0 < prob_m) {
        *reinterpret_cast<nv_bfloat162*>(&c_bf16[static_cast<size_t>(m0) * prob_n + col_a]) =
            __floats2bfloat162_rn(frag_c[j][0][0] * gs0, frag_c[j][0][1] * gs0);
        *reinterpret_cast<nv_bfloat162*>(&c_bf16[static_cast<size_t>(m0) * prob_n + col_b]) =
            __floats2bfloat162_rn(frag_c[j][1][0] * gs0, frag_c[j][1][1] * gs0);
      }
      if (m1 < prob_m) {
        *reinterpret_cast<nv_bfloat162*>(&c_bf16[static_cast<size_t>(m1) * prob_n + col_a]) =
            __floats2bfloat162_rn(frag_c[j][0][2] * gs0, frag_c[j][0][3] * gs0);
        *reinterpret_cast<nv_bfloat162*>(&c_bf16[static_cast<size_t>(m1) * prob_n + col_b]) =
            __floats2bfloat162_rn(frag_c[j][1][2] * gs0, frag_c[j][1][3] * gs0);
      }
    }
  }
}

// ============================================================================
// Template D: Dense N=64, K=128, threads=128 (4 K-warps), 5 CTAs/SM (<=96 regs):
// - fuse_swiglu_sk1=true: ZERO locks, 624 CTAs = 99.05% fill on 126 SMs!
//   GateUp M=16 hits 102.8 us = 1,454 GB/s (vs 121.8 us Stream-K)!
// - fuse_swiglu_sk1=false: lock-free L2 C_tmp[k_split, m, n] writer for Down/QKVG!
// ============================================================================
template <bool m_block_size_8, bool fuse_swiglu_sk1>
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
  const int sk = fuse_swiglu_sk1 ? 1 : split_k;
  const int k_tiles = prob_k / 128;
  const int n_tiles = prob_n / 64;
  const int n_tile =
      fuse_swiglu_sk1 ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) / sk);
  const int k_split = fuse_swiglu_sk1 ? 0 : (static_cast<int>(blockIdx.x) % sk);
  if (n_tile >= n_tiles || prob_m <= 0) return;

  const int base_k = k_tiles / sk;
  const int rem_k = k_tiles % sk;
  const int kt_start = k_split * base_k + (k_split < rem_k ? k_split : rem_k);
  const int kt_end = kt_start + base_k + (k_split < rem_k ? 1 : 0);

  using D = MarlinScalarType<vllm::kBFloat16.id()>;
  using FragA = typename D::FragA;
  using FragB = typename D::FragB;
  using FragC = typename D::FragC;
  using FragS = typename D::FragS;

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
  constexpr int c_frags = 4 * c_n_parts;
  constexpr int split_stride_i4 = 32 * c_frags;

  FragA frag_a[2];
  I4 frag_b_quant[2];
  FragS frag_s[2][4];
  FragC frag_c[4][c_n_parts];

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
    const int s0 = reinterpret_cast<int*>(frag_s[k])[0];
    const int s1 = reinterpret_cast<int*>(frag_s[k])[1];
    dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(
        s0, reinterpret_cast<nv_bfloat162*>(&frag_s[k]));
    dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(
        s1, reinterpret_cast<nv_bfloat162*>(&frag_s[k]) + 2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      FragB fb0, fb1;
      const int bq1 = frag_b_quant[k][j];
      const int bq0 = bq1 << 8;
      dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq0, reinterpret_cast<nv_bfloat162*>(&fb0));
      dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq1, reinterpret_cast<nv_bfloat162*>(&fb1));
      scale_b(fb0, frag_s[k][j], 0);
      scale_b(fb1, frag_s[k][j], 1);
      if constexpr (m_block_size_8) {
        mma_bf16_trans(frag_a[k], fb0, fb1, frag_c[j][0]);
      } else {
        mma_bf16(frag_a[k], fb0, frag_c[j][0]);
        mma_bf16(frag_a[k], fb1, frag_c[j][1]);
      }
    }
  };

  fetch_to_shared(0, kt_start, kt_start < kt_end);
  fetch_to_shared(1, kt_start + 1, kt_start + 1 < kt_end);
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int np = 0; np < c_n_parts; ++np)
#pragma unroll
      for (int e = 0; e < 4; ++e) frag_c[j][np][e] = 0.0f;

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

  if (warp_id > 0) {
    const int4* src = reinterpret_cast<const int4*>(frag_c);
    const int base = (warp_id - 1) * split_stride_i4;
#pragma unroll
    for (int f = 0; f < c_frags; ++f) sh_red[base + f * 32 + lane] = src[f];
  }
  __syncthreads();
  if (warp_id != 0) return;

  float* accp = reinterpret_cast<float*>(frag_c);
#pragma unroll
  for (int w = 0; w < 3; ++w) {
    const int base = w * split_stride_i4;
#pragma unroll
    for (int f = 0; f < c_frags; ++f) {
      const float* s = reinterpret_cast<const float*>(&sh_red[base + f * 32 + lane]);
#pragma unroll
      for (int e = 0; e < 4; ++e) accp[f * 4 + e] += s[e];
    }
  }

  const int n_base = n_tile * 64;
  if constexpr (fuse_swiglu_sk1) {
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
          const float g0 = frag_c[j][0][0] * gs0, u0 = frag_c[j][0][1] * gs1;
          const float g1 = frag_c[j][1][0] * gs0, u1 = frag_c[j][1][1] * gs1;
          c_bf16[static_cast<size_t>(m0) * out_n + (col_a >> 1)] =
              __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
          c_bf16[static_cast<size_t>(m0) * out_n + (col_b >> 1)] =
              __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
        }
        if (m1 < prob_m) {
          const float g0 = frag_c[j][0][2] * gs0, u0 = frag_c[j][0][3] * gs1;
          const float g1 = frag_c[j][1][2] * gs0, u1 = frag_c[j][1][3] * gs1;
          c_bf16[static_cast<size_t>(m1) * out_n + (col_a >> 1)] =
              __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0);
          c_bf16[static_cast<size_t>(m1) * out_n + (col_b >> 1)] =
              __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1);
        }
      }
    } else {
      const int m0 = (lane & 3) * 2, m1 = m0 + 1, n_lo = n_base + (lane >> 2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col0 = n_lo + j * 16, col1 = col0 + 8;
        const float u0_m0 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][0], 4) * gs1;
        const float u1_m0 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][2], 4) * gs1;
        const float u0_m1 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][1], 4) * gs1;
        const float u1_m1 = __shfl_xor_sync(0xffffffffu, frag_c[j][0][3], 4) * gs1;
        if ((col0 & 1) == 0) {
          if (m0 < prob_m) {
            const float g0 = frag_c[j][0][0] * gs0, g1 = frag_c[j][0][2] * gs0;
            c_bf16[static_cast<size_t>(m0) * out_n + (col0 >> 1)] =
                __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0_m0);
            c_bf16[static_cast<size_t>(m0) * out_n + (col1 >> 1)] =
                __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1_m0);
          }
          if (m1 < prob_m) {
            const float g0 = frag_c[j][0][1] * gs0, g1 = frag_c[j][0][3] * gs0;
            c_bf16[static_cast<size_t>(m1) * out_n + (col0 >> 1)] =
                __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0_m1);
            c_bf16[static_cast<size_t>(m1) * out_n + (col1 >> 1)] =
                __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1_m1);
          }
        }
      }
    }
    return;
  }

  float* dst = C_tmp + static_cast<size_t>(k_split) * prob_m * prob_n;
  if constexpr (!m_block_size_8) {
    const int m0 = lane >> 2, m1 = m0 + 8, c_off = (lane & 3) * 2;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col_a = n_base + j * 16 + c_off, col_b = col_a + 8;
      if (m0 < prob_m) {
        *reinterpret_cast<float2*>(&dst[static_cast<size_t>(m0) * prob_n + col_a]) =
            make_float2(frag_c[j][0][0], frag_c[j][0][1]);
        *reinterpret_cast<float2*>(&dst[static_cast<size_t>(m0) * prob_n + col_b]) =
            make_float2(frag_c[j][1][0], frag_c[j][1][1]);
      }
      if (m1 < prob_m) {
        *reinterpret_cast<float2*>(&dst[static_cast<size_t>(m1) * prob_n + col_a]) =
            make_float2(frag_c[j][0][2], frag_c[j][0][3]);
        *reinterpret_cast<float2*>(&dst[static_cast<size_t>(m1) * prob_n + col_b]) =
            make_float2(frag_c[j][1][2], frag_c[j][1][3]);
      }
    }
  } else {
    const int m0 = (lane & 3) * 2, m1 = m0 + 1, n_lo = n_base + (lane >> 2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col0 = n_lo + j * 16, col1 = col0 + 8;
      if (m0 < prob_m) {
        dst[static_cast<size_t>(m0) * prob_n + col0] = frag_c[j][0][0];
        dst[static_cast<size_t>(m0) * prob_n + col1] = frag_c[j][0][2];
      }
      if (m1 < prob_m) {
        dst[static_cast<size_t>(m1) * prob_n + col0] = frag_c[j][0][1];
        dst[static_cast<size_t>(m1) * prob_n + col1] = frag_c[j][0][3];
      }
    }
  }
}

__device__ __forceinline__ float mg_bf16_lo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float mg_bf16_hi(uint32_t p) { return __uint_as_float(p & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t mg_pack_bf16x2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float mg_vec8_ss(uint4 v) {
  const float a0 = mg_bf16_lo(v.x), a1 = mg_bf16_hi(v.x);
  const float a2 = mg_bf16_lo(v.y), a3 = mg_bf16_hi(v.y);
  const float a4 = mg_bf16_lo(v.z), a5 = mg_bf16_hi(v.z);
  const float a6 = mg_bf16_lo(v.w), a7 = mg_bf16_hi(v.w);
  return (fmaf(a1, a1, a0 * a0) + fmaf(a3, a3, a2 * a2)) +
         (fmaf(a5, a5, a4 * a4) + fmaf(a7, a7, a6 * a6));
}
__device__ __forceinline__ uint32_t mg_norm_pair(uint32_t x, uint32_t w, float inv_rms, float off) {
  return mg_pack_bf16x2(
      (mg_bf16_lo(x) * inv_rms) * (off + mg_bf16_lo(w)),
      (mg_bf16_hi(x) * inv_rms) * (off + mg_bf16_hi(w)));
}
__device__ __forceinline__ uint32_t mg_add_pair(uint32_t a, uint32_t b) {
  return mg_pack_bf16x2(mg_bf16_lo(a) + mg_bf16_lo(b), mg_bf16_hi(a) + mg_bf16_hi(b));
}
__device__ __forceinline__ float mg_block_sum_512(float v, float* sw, int wid, int lane) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (lane == 0) sw[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float s = (lane < 16) ? sw[lane] : 0.0f;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) sw[0] = s;
  }
  __syncthreads();
  return sw[0];
}

}  // namespace mg_dense_marlin

#define MG_DENSE_PARAMS                                                      \
  const int4* __restrict__ A, const int4* __restrict__ B,                    \
      int4* __restrict__ C, int4* __restrict__ C_tmp,                        \
      const int4* __restrict__ S, const float* __restrict__ GS, int prob_m,  \
      int prob_n, int prob_k, int* locks

extern "C" __global__ __launch_bounds__(128, 4) void mg_dense_nvfp4_n256_m8_sk1(MG_DENSE_PARAMS) {
  mg_dense_marlin::MarlinDenseNvfp4N256<true, 1, false>(A, B, C, C_tmp, S, GS, prob_m, prob_n, prob_k, locks);
}
extern "C" __global__ __launch_bounds__(128, 4) void mg_dense_nvfp4_n256_m16_sk1(MG_DENSE_PARAMS) {
  mg_dense_marlin::MarlinDenseNvfp4N256<false, 1, false>(A, B, C, C_tmp, S, GS, prob_m, prob_n, prob_k, locks);
}
extern "C" __global__ __launch_bounds__(128, 4) void mg_dense_nvfp4_n256_m8_sk2_swiglu(MG_DENSE_PARAMS) {
  mg_dense_marlin::MarlinDenseNvfp4N256<true, 2, true>(A, B, C, C_tmp, S, GS, prob_m, prob_n, prob_k, locks);
}
extern "C" __global__ __launch_bounds__(128, 4) void mg_dense_nvfp4_n256_m16_sk2_swiglu(MG_DENSE_PARAMS) {
  mg_dense_marlin::MarlinDenseNvfp4N256<false, 2, true>(A, B, C, C_tmp, S, GS, prob_m, prob_n, prob_k, locks);
}
extern "C" __global__ __launch_bounds__(128, 4) void mg_dense_nvfp4_n256_m8_sk8(MG_DENSE_PARAMS) {
  mg_dense_marlin::MarlinDenseNvfp4N256<true, 8, false>(A, B, C, C_tmp, S, GS, prob_m, prob_n, prob_k, locks);
}
extern "C" __global__ __launch_bounds__(128, 3) void mg_dense_nvfp4_n256_m16_sk8(MG_DENSE_PARAMS) {
  mg_dense_marlin::MarlinDenseNvfp4N256<false, 8, false>(A, B, C, C_tmp, S, GS, prob_m, prob_n, prob_k, locks);
}
extern "C" __global__ __launch_bounds__(128, 4) void mg_dense_nvfp4_n64_m8_sk1(MG_DENSE_PARAMS) {
  (void)C_tmp;
  (void)locks;
  mg_dense_marlin::MarlinDenseNvfp4N64ZeroLock<true>(A, B, C, S, GS, prob_m, prob_n, prob_k);
}
extern "C" __global__ __launch_bounds__(128, 4) void mg_dense_nvfp4_n64_m16_sk1(MG_DENSE_PARAMS) {
  (void)C_tmp;
  (void)locks;
  mg_dense_marlin::MarlinDenseNvfp4N64ZeroLock<false>(A, B, C, S, GS, prob_m, prob_n, prob_k);
}

// 126-SM Wave 1 Dense NVFP4 Marlin kernels (zero locks / lock-free 2-stage L2 Split-K)
extern "C" __global__ __launch_bounds__(128, 5) void mg_dense_nvfp4_n64_k128_m8_sk1_swiglu(MG_DENSE_PARAMS) {
  (void)locks;
  mg_dense_marlin::MarlinDenseNvfp4N64K128<true, true>(
      A, B, C, reinterpret_cast<float*>(C_tmp), S, GS, prob_m, prob_n, prob_k, 1);
}
extern "C" __global__ __launch_bounds__(128, 5) void mg_dense_nvfp4_n64_k128_m16_sk1_swiglu(MG_DENSE_PARAMS) {
  (void)locks;
  mg_dense_marlin::MarlinDenseNvfp4N64K128<false, true>(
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
  mg_dense_marlin::MarlinDenseNvfp4N64K128<true, false>(
      A, B, nullptr, C_tmp, S, nullptr, prob_m, prob_n, prob_k, split_k);
}
extern "C" __global__ __launch_bounds__(128, 5) void mg_dense_nvfp4_n64_k128_m16_part(
    const int4* __restrict__ A, const int4* __restrict__ B, float* __restrict__ C_tmp,
    const int4* __restrict__ S, int prob_m, int prob_n, int prob_k, int split_k) {
  mg_dense_marlin::MarlinDenseNvfp4N64K128<false, false>(
      A, B, nullptr, C_tmp, S, nullptr, prob_m, prob_n, prob_k, split_k);
}
extern "C" __global__ __launch_bounds__(32, 16) void mg_dense_nvfp4_n64_t32_m8_part(
    const int4* __restrict__ A, const int4* __restrict__ B, float* __restrict__ C_tmp,
    const int4* __restrict__ S, int prob_m, int prob_n, int prob_k, int split_k) {
  mg_dense_marlin::MarlinDenseNvfp4N64T32<true, true>(
      A, B, nullptr, C_tmp, S, nullptr, prob_m, prob_n, prob_k, split_k);
}
extern "C" __global__ __launch_bounds__(32, 10) void mg_dense_nvfp4_n64_t32_m16_sk1(MG_DENSE_PARAMS) {
  (void)locks;
  mg_dense_marlin::MarlinDenseNvfp4N64T32<false, false>(
      A, B, C, reinterpret_cast<float*>(C_tmp), S, GS, prob_m, prob_n, prob_k, 1);
}
extern "C" __global__ __launch_bounds__(32, 10) void mg_dense_nvfp4_n64_t32_m16_part(
    const int4* __restrict__ A, const int4* __restrict__ B, float* __restrict__ C_tmp,
    const int4* __restrict__ S, int prob_m, int prob_n, int prob_k, int split_k) {
  mg_dense_marlin::MarlinDenseNvfp4N64T32<false, true>(
      A, B, nullptr, C_tmp, S, nullptr, prob_m, prob_n, prob_k, split_k);
}
extern "C" __global__ __launch_bounds__(256) void mg_dense_reduce_splitk_swiglu_bf16(
    const float* __restrict__ C_tmp,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ GS,
    int total_out,
    int split_k) {
  const int out_idx = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 2;
  if (out_idx >= total_out) return;
  const float gs0 = GS[0];
  const float gs1 = GS[1];
  const size_t in_stride = static_cast<size_t>(total_out) * 2;
  const size_t in_idx = static_cast<size_t>(out_idx) * 2;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s = 0; s < split_k; ++s) {
    const float4 v = *reinterpret_cast<const float4*>(C_tmp + static_cast<size_t>(s) * in_stride + in_idx);
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
  }
  const float g0 = acc.x * gs0, u0 = acc.y * gs1;
  const float g1 = acc.z * gs0, u1 = acc.w * gs1;
  const float y0 = (g0 / (1.0f + __expf(-g0))) * u0;
  const float y1 = (g1 / (1.0f + __expf(-g1))) * u1;
  *reinterpret_cast<uint32_t*>(out + out_idx) = mg_dense_marlin::mg_pack_bf16x2(y0, y1);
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
  float sq = x_val * x_val;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  if (lane == 0) s_warp[wid] = sq;
  __syncthreads();
  if (wid == 0) {
    float t = (lane < 4) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int o = 2; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) s_warp[0] = t;
  }
  __syncthreads();
  const float inv_rms = rsqrtf(s_warp[0] / static_cast<float>(D) + eps);
  const float y_val = x_val * inv_rms;

  if (is_local != 0 && rope_theta > 0.0f) {
    if (d < D) s_y[d] = y_val;
    __syncthreads();
    if (d < D) {
      const int half = D >> 1;
      const bool is_hi = (d >= half);
      const int j = is_hi ? (d - half) : d;
      const double inv_freq =
          exp2((-2.0 * static_cast<double>(j) / static_cast<double>(D)) *
               log2(static_cast<double>(rope_theta)));
      const double angle = static_cast<double>(pos) * inv_freq;
      const double k_turns = rint(angle * 0.15915494309189533577);
      const float reduced = static_cast<float>(angle - k_turns * 6.28318530717958647692);
      float c_val, s_val;
      __sincosf(reduced, &s_val, &c_val);
      const float rot = is_hi ? (s_y[j + half] * c_val + s_y[j] * s_val)
                              : (s_y[j] * c_val - s_y[j + half] * s_val);
      dst_ptr[d] = __float2bfloat16_rn(rot);
    }
  } else if (d < D) {
    dst_ptr[d] = __float2bfloat16_rn(y_val);
  }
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
  float sq = x_val * x_val;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  if (lane == 0) s_warp[wid] = sq;
  __syncthreads();
  if (wid == 0) {
    float t = (lane < 4) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int o = 2; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) s_warp[0] = t;
  }
  __syncthreads();
  const float inv_rms = rsqrtf(s_warp[0] / static_cast<float>(D) + eps);
  const float y_val = x_val * inv_rms;

  if (is_local != 0 && rope_tbl != nullptr) {
    if (d < D) s_y[d] = y_val;
    __syncthreads();
    if (d < D) {
      const int half = D >> 1;
      const bool is_hi = (d >= half);
      const int j = is_hi ? (d - half) : d;
      const float2 cs = __ldg(rope_tbl + static_cast<size_t>(m) * half + j);
      const float rot = is_hi ? (s_y[j + half] * cs.x + s_y[j] * cs.y)
                              : (s_y[j] * cs.x - s_y[j + half] * cs.y);
      dst_ptr[d] = __float2bfloat16_rn(rot);
    }
  } else if (d < D) {
    dst_ptr[d] = __float2bfloat16_rn(y_val);
  }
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
  res.x = mg_dense_marlin::mg_pack_bf16x2(acc.x * gs, acc.y * gs);
  res.y = mg_dense_marlin::mg_pack_bf16x2(acc.z * gs, acc.w * gs);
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
    return make_uint4(
        mg_dense_marlin::mg_pack_bf16x2(a.x * gs, a.y * gs),
        mg_dense_marlin::mg_pack_bf16x2(a.z * gs, a.w * gs),
        mg_dense_marlin::mg_pack_bf16x2(b.x * gs, b.y * gs),
        mg_dense_marlin::mg_pack_bf16x2(b.z * gs, b.w * gs));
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
  const float tot_post = mg_dense_marlin::mg_block_sum_512(ss_post, s_warp1, wid, lane);
  const float inv_post = rsqrtf(tot_post / static_cast<float>(H) + eps_post);

  uint4 nr0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 nr1 = make_uint4(0u, 0u, 0u, 0u);
  float ss_pre = 0.0f;
  if (v0) {
    nr0 = make_uint4(
        mg_dense_marlin::mg_add_pair(r0.x, mg_dense_marlin::mg_norm_pair(s0.x, wp0.x, inv_post, 1.0f)),
        mg_dense_marlin::mg_add_pair(r0.y, mg_dense_marlin::mg_norm_pair(s0.y, wp0.y, inv_post, 1.0f)),
        mg_dense_marlin::mg_add_pair(r0.z, mg_dense_marlin::mg_norm_pair(s0.z, wp0.z, inv_post, 1.0f)),
        mg_dense_marlin::mg_add_pair(r0.w, mg_dense_marlin::mg_norm_pair(s0.w, wp0.w, inv_post, 1.0f)));
    rv[i0] = nr0;
    if (tv != nullptr) tv[i0] = nr0;
    ss_pre += mg_dense_marlin::mg_vec8_ss(nr0);
  }
  if (v1) {
    nr1 = make_uint4(
        mg_dense_marlin::mg_add_pair(r1.x, mg_dense_marlin::mg_norm_pair(s1.x, wp1.x, inv_post, 1.0f)),
        mg_dense_marlin::mg_add_pair(r1.y, mg_dense_marlin::mg_norm_pair(s1.y, wp1.y, inv_post, 1.0f)),
        mg_dense_marlin::mg_add_pair(r1.z, mg_dense_marlin::mg_norm_pair(s1.z, wp1.z, inv_post, 1.0f)),
        mg_dense_marlin::mg_add_pair(r1.w, mg_dense_marlin::mg_norm_pair(s1.w, wp1.w, inv_post, 1.0f)));
    rv[i1] = nr1;
    if (tv != nullptr) tv[i1] = nr1;
    ss_pre += mg_dense_marlin::mg_vec8_ss(nr1);
  }

  const float tot_pre = mg_dense_marlin::mg_block_sum_512(ss_pre, s_warp2, wid, lane);
  const float inv_pre = rsqrtf(tot_pre / static_cast<float>(H) + eps_pre);

  if (v0) {
    ov[i0] = make_uint4(
        mg_dense_marlin::mg_norm_pair(nr0.x, wpr0.x, inv_pre, pre_off),
        mg_dense_marlin::mg_norm_pair(nr0.y, wpr0.y, inv_pre, pre_off),
        mg_dense_marlin::mg_norm_pair(nr0.z, wpr0.z, inv_pre, pre_off),
        mg_dense_marlin::mg_norm_pair(nr0.w, wpr0.w, inv_pre, pre_off));
  }
  if (v1) {
    ov[i1] = make_uint4(
        mg_dense_marlin::mg_norm_pair(nr1.x, wpr1.x, inv_pre, pre_off),
        mg_dense_marlin::mg_norm_pair(nr1.y, wpr1.y, inv_pre, pre_off),
        mg_dense_marlin::mg_norm_pair(nr1.z, wpr1.z, inv_pre, pre_off),
        mg_dense_marlin::mg_norm_pair(nr1.w, wpr1.w, inv_pre, pre_off));
  }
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

  using D = MarlinScalarType<vllm::kBFloat16.id()>;
  using FragA = typename D::FragA;
  using FragB = typename D::FragB;
  using FragC = typename D::FragC;
  using FragS = typename D::FragS;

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
  constexpr int split_stride_i4 = 4 * 32;

  FragA frag_a[2];
  I4 frag_b_quant[2];
  FragS frag_s[2][4];
  FragC frag_c[4];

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
    const int s0 = reinterpret_cast<int*>(frag_s[k])[0];
    const int s1 = reinterpret_cast<int*>(frag_s[k])[1];
    dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(
        s0, reinterpret_cast<nv_bfloat162*>(&frag_s[k]));
    dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(
        s1, reinterpret_cast<nv_bfloat162*>(&frag_s[k]) + 2);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      FragB fb0, fb1;
      const int bq1 = frag_b_quant[k][j];
      const int bq0 = bq1 << 8;
      dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq0, reinterpret_cast<nv_bfloat162*>(&fb0));
      dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq1, reinterpret_cast<nv_bfloat162*>(&fb1));
      scale_b(fb0, frag_s[k][j], 0);
      scale_b(fb1, frag_s[k][j], 1);
      mma_bf16_trans(frag_a[k], fb0, fb1, frag_c[j]);
    }
  };

#pragma unroll
  for (int i = 0; i < STAGES - 1; ++i) fetch_to_shared(i, i, i < k_tiles);
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) frag_c[j][e] = 0.0f;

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

  if (warp_id > 0) {
    const int4* src = reinterpret_cast<const int4*>(frag_c);
    const int base = (warp_id - 1) * split_stride_i4;
#pragma unroll
    for (int f = 0; f < 4; ++f) sh_red[base + f * 32 + lane] = src[f];
  }
  __syncthreads();
  if (warp_id != 0) return;

  float* accp = reinterpret_cast<float*>(frag_c);
#pragma unroll
  for (int w = 0; w < 3; ++w) {
    const int base = w * split_stride_i4;
#pragma unroll
    for (int f = 0; f < 4; ++f) {
      const float* s = reinterpret_cast<const float*>(&sh_red[base + f * 32 + lane]);
#pragma unroll
      for (int e = 0; e < 4; ++e) accp[f * 4 + e] += s[e];
    }
  }

  const float gs0 = global_scale_ptr[0];
  const float gs1 = global_scale_ptr[1];
  const int out_n = prob_n >> 1;
  const int n_base = n_tile * 64;
  nv_bfloat16* c_bf16 = reinterpret_cast<nv_bfloat16*>(C0);
  const int m0 = (lane & 3) * 2;
  const int n_lo = n_base + (lane >> 2);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col0 = n_lo + j * 16, col1 = col0 + 8;
    const float u0_m0 = __shfl_xor_sync(0xffffffffu, frag_c[j][0], 4) * gs1;
    const float u1_m0 = __shfl_xor_sync(0xffffffffu, frag_c[j][2], 4) * gs1;
    if ((col0 & 1) == 0 && m0 == 0) {
      const float g0 = frag_c[j][0] * gs0, g1 = frag_c[j][2] * gs0;
      c_bf16[col0 >> 1] = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0_m0);
      c_bf16[col1 >> 1] = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1_m0);
    }
  }
  (void)out_n;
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

  using D = MarlinScalarType<vllm::kBFloat16.id()>;
  using FragA = typename D::FragA;
  using FragB = typename D::FragB;
  using FragC = typename D::FragC;
  using FragS = typename D::FragS;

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
  constexpr int split_stride_i4 = 4 * 32;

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
    FragC frag_c[4];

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
      const int s0 = reinterpret_cast<int*>(frag_s[k2])[0];
      const int s1 = reinterpret_cast<int*>(frag_s[k2])[1];
      dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(
          s0, reinterpret_cast<nv_bfloat162*>(&frag_s[k2]));
      dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(
          s1, reinterpret_cast<nv_bfloat162*>(&frag_s[k2]) + 2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        FragB fb0, fb1;
        const int bq1 = frag_b_quant[k2][j];
        const int bq0 = bq1 << 8;
        dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq0, reinterpret_cast<nv_bfloat162*>(&fb0));
        dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(bq1, reinterpret_cast<nv_bfloat162*>(&fb1));
        scale_b(fb0, frag_s[k2][j], 0);
        scale_b(fb1, frag_s[k2][j], 1);
        mma_bf16_trans(frag_a[k2], fb0, fb1, frag_c[j]);
      }
    };

#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) frag_c[j][e] = 0.0f;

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

    if (warp_id > 0) {
      const int4* src = reinterpret_cast<const int4*>(frag_c);
      const int base = (warp_id - 1) * split_stride_i4;
#pragma unroll
      for (int f = 0; f < 4; ++f) sh_red[base + f * 32 + lane] = src[f];
    }
    __syncthreads();

    if (warp_id == 0) {
      float* accp = reinterpret_cast<float*>(frag_c);
#pragma unroll
      for (int w = 0; w < 3; ++w) {
        const int base = w * split_stride_i4;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
          const float* s = reinterpret_cast<const float*>(&sh_red[base + f * 32 + lane]);
#pragma unroll
          for (int e = 0; e < 4; ++e) accp[f * 4 + e] += s[e];
        }
      }
      const int n_base = n_tile * 64;
      const int m0 = (lane & 3) * 2, m1 = m0 + 1, n_lo = n_base + (lane >> 2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col0 = n_lo + j * 16, col1 = col0 + 8;
        if (m0 < prob_m) {
          atomicAdd(&C_acc[static_cast<size_t>(m0) * prob_n + col0], frag_c[j][0]);
          atomicAdd(&C_acc[static_cast<size_t>(m0) * prob_n + col1], frag_c[j][2]);
        }
        if (m1 < prob_m) {
          atomicAdd(&C_acc[static_cast<size_t>(m1) * prob_n + col0], frag_c[j][1]);
          atomicAdd(&C_acc[static_cast<size_t>(m1) * prob_n + col1], frag_c[j][3]);
        }
      }
    }
    __syncthreads();
    cur_iter = run_end_iter;
  }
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
    float* cp = C_acc + row_off + (tid << 3);
    const float4 a = *reinterpret_cast<const float4*>(cp);
    const float4 b = *reinterpret_cast<const float4*>(cp + 4);
    *reinterpret_cast<float4*>(cp) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    *reinterpret_cast<float4*>(cp + 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    s0 = make_uint4(
        mg_dense_marlin::mg_pack_bf16x2(a.x * gs, a.y * gs),
        mg_dense_marlin::mg_pack_bf16x2(a.z * gs, a.w * gs),
        mg_dense_marlin::mg_pack_bf16x2(b.x * gs, b.y * gs),
        mg_dense_marlin::mg_pack_bf16x2(b.z * gs, b.w * gs));
  }

  __shared__ float sw1[32], sw2[32];
  float ss = v0 ? mg_dense_marlin::mg_vec8_ss(s0) : 0.0f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) sw1[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float t = sw1[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) sw1[0] = t;
  }
  __syncthreads();
  const float inv_post = rsqrtf(sw1[0] / static_cast<float>(H) + eps_post);

  uint4 nr0 = make_uint4(0u, 0u, 0u, 0u);
  float ss2 = 0.0f;
  if (v0) {
    nr0 = make_uint4(
        mg_dense_marlin::mg_add_pair(r0.x, mg_dense_marlin::mg_norm_pair(s0.x, wp0.x, inv_post, 1.0f)),
        mg_dense_marlin::mg_add_pair(r0.y, mg_dense_marlin::mg_norm_pair(s0.y, wp0.y, inv_post, 1.0f)),
        mg_dense_marlin::mg_add_pair(r0.z, mg_dense_marlin::mg_norm_pair(s0.z, wp0.z, inv_post, 1.0f)),
        mg_dense_marlin::mg_add_pair(r0.w, mg_dense_marlin::mg_norm_pair(s0.w, wp0.w, inv_post, 1.0f)));
    rv[tid] = nr0;
    if (tv != nullptr) tv[tid] = nr0;
    ss2 = mg_dense_marlin::mg_vec8_ss(nr0);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
  if (lane == 0) sw2[wid] = ss2;
  __syncthreads();
  if (wid == 0) {
    float t = sw2[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) sw2[0] = t;
  }
  __syncthreads();
  const float inv_pre = rsqrtf(sw2[0] / static_cast<float>(H) + eps_pre);
  if (v0) {
    ov[tid] = make_uint4(
        mg_dense_marlin::mg_norm_pair(nr0.x, wpr0.x, inv_pre, pre_off),
        mg_dense_marlin::mg_norm_pair(nr0.y, wpr0.y, inv_pre, pre_off),
        mg_dense_marlin::mg_norm_pair(nr0.z, wpr0.z, inv_pre, pre_off),
        mg_dense_marlin::mg_norm_pair(nr0.w, wpr0.w, inv_pre, pre_off));
  }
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
    for (int s = 0; s < split_k; ++s) {
      const float* p = C_tmp + static_cast<size_t>(s) * split_stride + row_off + col;
      const float4 v_0 = *reinterpret_cast<const float4*>(p);
      const float4 v_1 = *reinterpret_cast<const float4*>(p + 4);
      a.x += v_0.x; a.y += v_0.y; a.z += v_0.z; a.w += v_0.w;
      b.x += v_1.x; b.y += v_1.y; b.z += v_1.z; b.w += v_1.w;
    }
    s0 = make_uint4(
        mg_dense_marlin::mg_pack_bf16x2(a.x * gs, a.y * gs),
        mg_dense_marlin::mg_pack_bf16x2(a.z * gs, a.w * gs),
        mg_dense_marlin::mg_pack_bf16x2(b.x * gs, b.y * gs),
        mg_dense_marlin::mg_pack_bf16x2(b.z * gs, b.w * gs));
  }

  __shared__ float sw1[32], sw2[32];
  float ss = v0 ? mg_dense_marlin::mg_vec8_ss(s0) : 0.0f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) sw1[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float t = sw1[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) sw1[0] = t;
  }
  __syncthreads();
  const float inv_post = rsqrtf(sw1[0] / static_cast<float>(H) + eps_post);

  uint4 nr0 = make_uint4(0u, 0u, 0u, 0u);
  float ss2 = 0.0f;
  if (v0) {
    nr0 = make_uint4(
        mg_dense_marlin::mg_add_pair(r0.x, mg_dense_marlin::mg_norm_pair(s0.x, wp0.x, inv_post, 1.0f)),
        mg_dense_marlin::mg_add_pair(r0.y, mg_dense_marlin::mg_norm_pair(s0.y, wp0.y, inv_post, 1.0f)),
        mg_dense_marlin::mg_add_pair(r0.z, mg_dense_marlin::mg_norm_pair(s0.z, wp0.z, inv_post, 1.0f)),
        mg_dense_marlin::mg_add_pair(r0.w, mg_dense_marlin::mg_norm_pair(s0.w, wp0.w, inv_post, 1.0f)));
    rv[tid] = nr0;
    if (tv != nullptr) tv[tid] = nr0;
    ss2 = mg_dense_marlin::mg_vec8_ss(nr0);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
  if (lane == 0) sw2[wid] = ss2;
  __syncthreads();
  if (wid == 0) {
    float t = sw2[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    if (lane == 0) sw2[0] = t;
  }
  __syncthreads();
  const float inv_pre = rsqrtf(sw2[0] / static_cast<float>(H) + eps_pre);
  if (v0) {
    ov[tid] = make_uint4(
        mg_dense_marlin::mg_norm_pair(nr0.x, wpr0.x, inv_pre, pre_off),
        mg_dense_marlin::mg_norm_pair(nr0.y, wpr0.y, inv_pre, pre_off),
        mg_dense_marlin::mg_norm_pair(nr0.z, wpr0.z, inv_pre, pre_off),
        mg_dense_marlin::mg_norm_pair(nr0.w, wpr0.w, inv_pre, pre_off));
  }
}
