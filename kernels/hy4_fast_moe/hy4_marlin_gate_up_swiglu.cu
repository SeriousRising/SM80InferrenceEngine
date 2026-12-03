// SPDX-License-Identifier: Apache-2.0
// Fused SM80 NVFP4 Marlin MoE Gate + Up + Capped SwiGLU Prefill Kernels.
//
// Reads the ALREADY-RESIDENT Marlin NVFP4 repacked weights (`B_gate`, `B_up`),
// raw E4M3FN scales (`scales_gate`, `scales_up`), and per-expert FP32 global scales
// (`global_scale_gate`, `global_scale_up`) with ZERO weight repacking changes.
//
// Design (zero extra register pressure, zero spills, full SM80 CTA occupancy):
//   - Persistent zero-lock data-parallel (DP) tile assignment across [0, parallel * n_tiles):
//     each CTA owns full-K (par_id, slice_col) tiles with k_splits == 1, zero spin-locks,
//     and zero C_tmp global traffic.
//   - 2-stage fully overlapped cp.async pipeline (STAGES = 2): issues next K-tile cp.async
//     at the start of each K-tile and overlaps it with all 32 HMMA.16816 + NVFP4 dequant ops.
//   - Two sequential K-passes inside a single `for (int pass = 0; pass < 2; ++pass)` loop:
//       * Pass 0 (gate): runs full K-loop on (B_gate, scales_gate, global_scale_gate),
//         rounds scaled BF16 fragments and stores them in conflict-free per-thread layout
//         into dedicated `sh_gate` (16 KiB for m32, 32 KiB for m64).
//       * Pass 1 (up + fused SwiGLU): runs full K-loop on (B_up, scales_up, global_scale_up)
//         hitting A in L2, fuses `sh_gate` with BF16-rounded up via bit-exact Hy4 SwiGLU
//         (`hy4::limit = 10.0f` when `capped != 0`), reshuffles through `sh_red` (aliasing
//         the dead `sh_pipe` buffer), and writes ONLY the final BF16 activation to `C`.
//
// Entry points:
//   1. hy4_marlin_m32_n256_gate_up_swiglu_s3:
//        128 threads (4 warps), m32 x n256 x k64, 43,264 B (42.25 KiB <= 48 KiB) smem -> 3 CTAs/SM.
//   2. hy4_marlin_m64_n256_gate_up_swiglu_s3:
//        256 threads (8 warps, two 4-warp groups sharing B/scales across 32-row halves),
//        m64 x n256 x k64, 68,096 B (66.50 KiB) smem -> 2 CTAs/SM.

#define MARLIN_NAMESPACE_NAME hy4_marlin_fused_wna16

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "../hy4_moe_cuda/shape.hpp"
#include "../marlin_moe_fast/marlin.cuh"
#include "../marlin_common/marlin_dtypes.cuh"
#include "../marlin_common/dequant.h"
#include "../marlin_common/marlin_mma.h"
#include "../marlin_common/scalar_type.hpp"
#include "marlin_dp_prefill.cuh"

namespace {

// Branchless bit-exact raw FP8 E4M3FN -> BF16x2 decoder (identical to hy4_marlin_fast.cu).
struct RawE4m3 {
  __device__ static __forceinline__ __nv_bfloat162 decode_hi_bytes(unsigned v) {
    const unsigned mag = (v & 0x7F007F00u) >> 4;
    const unsigned nan_bit = (mag + 0x00100010u) & 0x08000800u;
    const unsigned body = mag + nan_bit * 15u;
    const unsigned raw = (v & 0x80008000u) | body;
    constexpr unsigned kBiasBits = 0x7B807B80u;  // bfloat162(2^120, 2^120)
    return __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw),
                   *reinterpret_cast<const __nv_bfloat162*>(&kBiasBits));
  }

  __device__ static __forceinline__ void decode(unsigned q, __nv_bfloat162* out) {
    out[1] = decode_hi_bytes(q);
    out[0] = decode_hi_bytes(q << 8);
  }
};

__device__ __forceinline__ __nv_bfloat16 swiglu_elem_bf16(
    __nv_bfloat16 g_bf, __nv_bfloat16 u_bf, int32_t capped) {
  float g = __bfloat162float(g_bf);
  float u = __bfloat162float(u_bf);
  if (capped) {
    g = fminf(g, hy4::limit);
    u = fminf(fmaxf(u, -hy4::limit), hy4::limit);
  }
  // Eager BF16 SiLU rounds before the multiply (bit-exact match to moe.cu:98 & hy4_epilogue_fast.cu:17).
  return __hmul(__float2bfloat16_rn(g / (1.0f + expf(-g))), __float2bfloat16_rn(u));
}

__device__ __forceinline__ __nv_bfloat162 swiglu_pair_bf16x2(
    __nv_bfloat162 g2, float u0, float u1, float gs_up, int32_t capped) {
  const __nv_bfloat16 u0_bf = __float2bfloat16_rn(u0 * gs_up);
  const __nv_bfloat16 u1_bf = __float2bfloat16_rn(u1 * gs_up);
  return __halves2bfloat162(
      swiglu_elem_bf16(__low2bfloat16(g2), u0_bf, capped),
      swiglu_elem_bf16(__high2bfloat16(g2), u1_bf, capped));
}

__device__ __forceinline__ __nv_bfloat162 swiglu_bf16x2(
    __nv_bfloat162 g2, __nv_bfloat162 u2, int32_t capped) {
  return __halves2bfloat162(
      swiglu_elem_bf16(__low2bfloat16(g2), __low2bfloat16(u2), capped),
      swiglu_elem_bf16(__high2bfloat16(g2), __high2bfloat16(u2), capped));
}

template <vllm::ScalarTypeId type_id>
__device__ __forceinline__ void ldsm4(
    typename hy4_marlin_fused_wna16::MarlinScalarType<type_id>::FragA& frag_a,
    const void* smem_ptr) {
  uint32_t* a = reinterpret_cast<uint32_t*>(&frag_a);
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
      : "r"(smem));
}

template <vllm::ScalarTypeId type_id>
__device__ __forceinline__ void scale_frag(
    typename hy4_marlin_fused_wna16::MarlinScalarType<type_id>::FragB& frag_b,
    typename hy4_marlin_fused_wna16::MarlinScalarType<type_id>::FragS& frag_s,
    int i) {
  using scalar_t = typename hy4_marlin_fused_wna16::MarlinScalarType<type_id>::scalar_t;
  using scalar_t2 = typename hy4_marlin_fused_wna16::MarlinScalarType<type_id>::scalar_t2;
  scalar_t2 s = hy4_marlin_fused_wna16::MarlinScalarType<type_id>::num2num2(
      reinterpret_cast<scalar_t*>(&frag_s)[i]);
  frag_b[0] = __hmul2(frag_b[0], s);
  frag_b[1] = __hmul2(frag_b[1], s);
}

// Exact shared-memory size in bytes for the fused 2-stage DP Gate+Up+SwiGLU kernel.
template <int threads, int thread_m_blocks>
constexpr int fused_gate_up_smem_bytes() {
  constexpr int moe_block_size = 16 * thread_m_blocks;
  constexpr int stages = 2;
  constexpr int meta_int4s = moe_block_size / 2;   // sorted_ids + rd_sorted_ids
  constexpr int b_sh_stage = 128 * 4;              // 512 int4s = 8,192 B (64K x 256N NVFP4)
  constexpr int s_sh_stage = 4 * 16;               // 64 int4s = 1,024 B (4 groups x 256N E4M3)
  constexpr int a_sh_stage = 8 * moe_block_size;   // 256 (m32) or 512 (m64) int4s
  constexpr int pipe_int4s = stages * (b_sh_stage + s_sh_stage + a_sh_stage);
  constexpr int red_int4s = (2 * 16 + 1) * moe_block_size;  // 33 * moe_block_size
  static_assert(pipe_int4s >= red_int4s, "sh_red must fit inside dead sh_pipe");
  constexpr int gate_int4s = 8 * threads;          // 128 B/thread (16 KiB m32, 32 KiB m64)
  return (meta_int4s + pipe_int4s + gate_int4s) * 16;
}

static_assert(fused_gate_up_smem_bytes<128, 2>() == 43264, "m32 fused smem must match build.py");
static_assert(fused_gate_up_smem_bytes<256, 4>() == 68096, "m64 fused smem must match build.py");

template <int threads, int thread_m_blocks>
__device__ __forceinline__ void marlin_nvfp4_gate_up_swiglu_impl(
    const int4* __restrict__ A,
    const int4* __restrict__ B_gate,
    const int4* __restrict__ scales_gate,
    const float* __restrict__ global_scale_gate,
    const int4* __restrict__ B_up,
    const int4* __restrict__ scales_up,
    const float* __restrict__ global_scale_up,
    int4* __restrict__ C,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_past_padded,
    int32_t top_k,
    int32_t prob_m,
    int32_t prob_n,
    int32_t prob_k,
    int32_t capped) {
  using namespace hy4_marlin_fused_wna16;

  static_assert(
      (threads == 128 && thread_m_blocks == 2) || (threads == 256 && thread_m_blocks == 4),
      "only m32 (128 threads) and m64 (256 threads) with n256/k64 are supported");

  if ((prob_k & 63) || (prob_n & 255)) __trap();

  constexpr vllm::ScalarTypeId kBF16 = vllm::kBFloat16.id();
  constexpr vllm::ScalarTypeId kFP4 = vllm::kFE2M1f.id();
  constexpr int moe_block_size = 16 * thread_m_blocks;
  constexpr int thread_n_blocks = 16;
  constexpr int thread_k_blocks = 4;
  constexpr int stages = 2;
  constexpr bool is_m64 = (thread_m_blocks == 4);
  constexpr int warp_m_blocks = 2;
  constexpr int tb_n_warps = 4;
  constexpr int warp_group_threads = 128;

  using FragA = typename MarlinScalarType<kBF16>::FragA;
  using FragB = typename MarlinScalarType<kBF16>::FragB;
  using FragC = typename MarlinScalarType<kBF16>::FragC;
  using FragS = typename MarlinScalarType<kBF16>::FragS;
  using scalar_32bit_t = typename MarlinScalarType<kBF16>::scalar_32bit_t;

  const int total_padded = num_tokens_past_padded[0];
  const int parallel = total_padded / moe_block_size;
  const int k_tiles = prob_k / (16 * thread_k_blocks);
  const int n_tiles = prob_n / (16 * thread_n_blocks);
  const int global_mn_tiles = parallel * n_tiles;
  if (global_mn_tiles <= 0 || k_tiles <= 0) {
    return;
  }

  // Persistent zero-lock DP partition: balanced contiguous slices of [0, global_mn_tiles).
  // Consecutive tiles walk slice_col for the same par_id (reusing A rows & skipping metadata reloads).
  const int dp_base = global_mn_tiles / static_cast<int>(gridDim.x);
  const int dp_rem = global_mn_tiles % static_cast<int>(gridDim.x);
  const int bid = static_cast<int>(blockIdx.x);
  const int dp_count = dp_base + (bid < dp_rem ? 1 : 0);
  int dp_mn_tile = bid * dp_base + (bid < dp_rem ? bid : dp_rem);
  const int dp_mn_end = dp_mn_tile + dp_count;
  if (dp_mn_tile >= dp_mn_end) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int mma_thread = is_m64 ? (tid % warp_group_threads) : tid;
  const int mma_row = is_m64 ? ((tid / warp_group_threads) * (16 * warp_m_blocks)) : 0;

  // Shared memory partitioning (zero overlap between sh_pipe and sh_gate; sh_red aliases dead sh_pipe):
  //   [meta: moe_block_size/2 int4s] | [sh_pipe: sh_b + sh_s + sh_a] | [sh_gate: 8*threads int4s]
  extern __shared__ int4 sh[];
  int4* sh_block_sorted_ids_int4 = sh;
  int4* sh_rd_block_sorted_ids_int4 = sh_block_sorted_ids_int4 + moe_block_size / 4;
  int4* sh_pipe = sh_rd_block_sorted_ids_int4 + moe_block_size / 4;
  int32_t* sh_block_sorted_ids = reinterpret_cast<int32_t*>(sh_block_sorted_ids_int4);
  int32_t* sh_rd_block_sorted_ids = reinterpret_cast<int32_t*>(sh_rd_block_sorted_ids_int4);

  constexpr int a_sh_stride = 8;                        // 64 BF16s = 8 int4s
  constexpr int a_gl_rd_delta_o = 8;
  constexpr int a_sh_wr_delta = threads;                // 128 (m32) or 256 (m64) int4s
  constexpr int a_sh_rd_delta_i = a_sh_stride * 16;     // 128 int4s
  constexpr int a_sh_stage = a_sh_stride * moe_block_size;
  constexpr int a_sh_wr_iters = a_sh_stage / a_sh_wr_delta;  // 2

  constexpr int b_sh_stride = 128;                      // 16K x 256N NVFP4 = 128 int4s
  constexpr int b_sh_stage = b_sh_stride * thread_k_blocks;  // 512 int4s
  constexpr int b_sh_load_iters = b_sh_stage / threads; // 4 (m32) or 2 (m64)
  constexpr int b_sh_wr_iters = 4;                      // 4 K=16 sub-tiles per K=64 tile

  constexpr int s_sh_stride = 16;                       // 256 E4M3 scales = 16 int4s
  constexpr int s_tb_groups = 4;
  constexpr int s_sh_stage = s_tb_groups * s_sh_stride; // 64 int4s

  int4* sh_b = sh_pipe;
  int4* sh_s = sh_b + stages * b_sh_stage;
  int4* sh_a = sh_s + stages * s_sh_stage;
  int4* sh_red = sh_pipe;
  int4* sh_gate = sh_a + stages * a_sh_stage;

  // Strides in global memory (int4 units).
  const int a_gl_stride = prob_k / 8;
  const int b_gl_stride = prob_n / 2;
  const int b_gl_rd_delta_o = b_gl_stride * thread_k_blocks;
  const int s_gl_stride = prob_n / 16;
  const int64_t b_expert_stride = (static_cast<int64_t>(prob_n) * prob_k) / 32;
  const int64_t s_expert_stride = (static_cast<int64_t>(prob_n) * (prob_k / 16)) / 16;
  const int prob_m_top_k = prob_m * top_k;

  // Precomputed bank-conflict-free XOR-swizzled A shared-memory offsets (exact Marlin layout).
  auto transform_a = [](int i) {
    int row = i / a_gl_rd_delta_o;
    return a_gl_rd_delta_o * row + ((i % a_gl_rd_delta_o) ^ (row % 8));
  };

  const int a_gl_rd_row = tid / a_gl_rd_delta_o;
  const int a_gl_rd_col_base = tid % a_gl_rd_delta_o;
  const int a_sh_wr = tid;
  const int a_sh_rd =
      a_sh_stride * ((tid % 32) % 16) + ((tid % 32) / 16) + mma_row * a_sh_stride;

  int a_sh_wr_trans[a_sh_wr_iters];
#pragma unroll
  for (int i = 0; i < a_sh_wr_iters; ++i) {
    a_sh_wr_trans[i] = transform_a(a_sh_wr_delta * i + a_sh_wr);
  }
  int a_sh_rd_trans[b_sh_wr_iters][warp_m_blocks];
#pragma unroll
  for (int i = 0; i < b_sh_wr_iters; ++i) {
#pragma unroll
    for (int j = 0; j < warp_m_blocks; ++j) {
      a_sh_rd_trans[i][j] = transform_a(2 * i + a_sh_rd_delta_i * j + a_sh_rd);
    }
  }

  const int b_gl_rd_thread = is_m64
      ? (b_gl_stride * (tid / b_sh_stride) + (tid % b_sh_stride))
      : tid;
  const int b_sh_rd = mma_thread;
  const int s_sh_wr = tid;
  const bool s_sh_wr_pred = (tid < s_sh_stage);
  const int s_sh_rd = 8 * ((mma_thread / 32) % tb_n_warps) + (tid % 32) / 4;

  // Register buffers (reused across Pass 0 and Pass 1 -> identical register pressure to single-pass Marlin).
  FragA frag_a[2][warp_m_blocks];
  I4 frag_b_quant[2];
  FragC frag_c[warp_m_blocks][4][2];
  FragS frag_s[2][4];

  int block_id = -1;
  int64_t expert_id = 0;
  int32_t block_num_valid_tokens = 0;

  auto read_moe_block_data = [&](int new_block_id) {
    cp_async4_pred(
        sh_block_sorted_ids_int4 + tid,
        reinterpret_cast<const int4*>(sorted_token_ids) + (new_block_id * (moe_block_size / 4) + tid),
        tid < moe_block_size / 4);
    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();

    if (tid >= threads - 32) {
      constexpr int size_per_thread = div_ceil(moe_block_size, 32);
      const int lane_id = tid - (threads - 32);
      int local_count = 0;
#pragma unroll
      for (int i = 0; i < size_per_thread; ++i) {
        const int j = lane_id * size_per_thread + i;
        if (j < moe_block_size) {
          if (sh_block_sorted_ids[j] < prob_m_top_k) {
            local_count++;
          }
        }
      }
      const int valid_cnt = __reduce_add_sync(0xffffffffu, local_count);
      if (lane_id == 0) {
        reinterpret_cast<int32_t*>(sh_pipe)[0] = valid_cnt;
      }
    }

    if (tid < moe_block_size) {
      sh_rd_block_sorted_ids[tid] = sh_block_sorted_ids[tid] / top_k;
    }
    __syncthreads();
    block_num_valid_tokens = reinterpret_cast<int32_t*>(sh_pipe)[0];
    __syncthreads();
  };

  auto fetch_to_registers = [&](int k, int pipe) {
    int4* sh_a_stage = sh_a + a_sh_stage * pipe;
#pragma unroll
    for (int i = 0; i < warp_m_blocks; ++i) {
      ldsm4<kBF16>(frag_a[k & 1][i], &sh_a_stage[a_sh_rd_trans[k & 3][i]]);
    }
    int4* sh_b_stage = sh_b + b_sh_stage * pipe;
    frag_b_quant[k & 1] = *reinterpret_cast<I4*>(&sh_b_stage[b_sh_stride * (k & 3) + b_sh_rd]);
  };

  auto fetch_scales_to_registers = [&](int k, int pipe) {
    int4* sh_s_stage = sh_s + s_sh_stage * pipe;
    reinterpret_cast<int2*>(&frag_s[k & 1])[0] =
        reinterpret_cast<int2*>(sh_s_stage)[s_sh_rd + (k & 3) * (2 * s_sh_stride)];
  };

  auto matmul_step = [&](int k) {
    const int k2 = k & 1;
    const int s_quant_0 = reinterpret_cast<int*>(frag_s[k2])[0];
    const int s_quant_1 = reinterpret_cast<int*>(frag_s[k2])[1];
    auto* dst = reinterpret_cast<__nv_bfloat162*>(&frag_s[k2]);
    RawE4m3::decode(static_cast<unsigned>(s_quant_0), dst);
    RawE4m3::decode(static_cast<unsigned>(s_quant_1), dst + 2);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      FragB frag_b0;
      FragB frag_b1;
      const int b_quant_1 = frag_b_quant[k2][j];
      const int b_quant_0 = b_quant_1 << 8;

      dequant<scalar_32bit_t, kFP4, false>(b_quant_0, reinterpret_cast<scalar_32bit_t*>(&frag_b0));
      dequant<scalar_32bit_t, kFP4, false>(b_quant_1, reinterpret_cast<scalar_32bit_t*>(&frag_b1));
      scale_frag<kBF16>(frag_b0, frag_s[k2][j], 0);
      scale_frag<kBF16>(frag_b1, frag_s[k2][j], 1);

#pragma unroll
      for (int i = 0; i < warp_m_blocks; ++i) {
        mma<kBF16, false>(frag_a[k2][i], frag_b0, frag_c[i][j][0]);
        mma<kBF16, false>(frag_a[k2][i], frag_b1, frag_c[i][j][1]);
      }
    }
  };

  // Persistent loop over this CTA's assigned (par_id, slice_col) output tiles.
  for (; dp_mn_tile < dp_mn_end; ++dp_mn_tile) {
    const int par_id = dp_mn_tile / n_tiles;
    const int slice_col = dp_mn_tile % n_tiles;

    if (par_id != block_id) {
      block_id = par_id;
      expert_id = expert_ids[block_id];
      read_moe_block_data(block_id);
    }

    const int64_t b_tile_base =
        expert_id * b_expert_stride + static_cast<int64_t>(b_sh_stride) * slice_col + b_gl_rd_thread;
    const int64_t s_tile_base =
        expert_id * s_expert_stride +
        static_cast<int64_t>(s_gl_stride) * (tid / s_sh_stride) +
        s_sh_stride * slice_col + (tid % s_sh_stride);

    // Single K-loop body executed twice: pass 0 = gate -> sh_gate, pass 1 = up + SwiGLU -> C.
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      const int4* __restrict__ B_cur = (pass == 0) ? B_gate : B_up;
      const int4* __restrict__ S_cur = (pass == 0) ? scales_gate : scales_up;

      auto fetch_to_shared = [&](int pipe, int k_tile) {
        int4* sh_a_stage = sh_a + a_sh_stage * pipe;
        const int a_col = a_gl_rd_col_base + a_gl_rd_delta_o * k_tile;
#pragma unroll
        for (int i = 0; i < a_sh_wr_iters; ++i) {
          const int row = (threads / a_gl_rd_delta_o) * i + a_gl_rd_row;
          const int64_t sorted_row = sh_rd_block_sorted_ids[row];
          const int64_t true_idx = sorted_row * a_gl_stride + a_col;
          cp_async4_pred(&sh_a_stage[a_sh_wr_trans[i]], &A[true_idx], row < block_num_valid_tokens);
        }

        int4* sh_b_stage = sh_b + b_sh_stage * pipe;
        const int64_t b_k_base = b_tile_base + static_cast<int64_t>(b_gl_rd_delta_o) * k_tile;
#pragma unroll
        for (int i = 0; i < b_sh_load_iters; ++i) {
          const int64_t b_gl_idx = b_k_base + static_cast<int64_t>(b_gl_stride) * (i * (threads / b_sh_stride));
          cp_async4(&sh_b_stage[threads * i + tid], &B_cur[b_gl_idx]);
        }

        if (s_sh_wr_pred) {
          int4* sh_s_stage = sh_s + s_sh_stage * pipe;
          const int64_t s_gl_idx = s_tile_base + static_cast<int64_t>(s_gl_stride) * (s_tb_groups * k_tile);
          cp_async4(&sh_s_stage[s_sh_wr], &S_cur[s_gl_idx]);
        }
        cp_async_fence();
      };

      // Prologue: fetch k_tile = 0 into stage 0 and zero accumulators while waiting.
      fetch_to_shared(0, 0);
#pragma unroll
      for (int idx = 0; idx < warp_m_blocks * 4 * 2 * 4; ++idx) {
        reinterpret_cast<float*>(frag_c)[idx] = 0.0f;
      }
      cp_async_wait<0>();
      __syncthreads();
      fetch_to_registers(0, 0);
      fetch_scales_to_registers(0, 0);

      // Overlapped 2-stage K-tile pipeline: fetch next K-tile before running all 4 K=16 sub-tiles.
      int t = 0;
      while (t < k_tiles) {
        // Stage 0 compute (overlaps cp.async of t+1 into stage 1).
        if (t + 1 < k_tiles) {
          fetch_to_shared(1, t + 1);
        }
#pragma unroll
        for (int k = 0; k < b_sh_wr_iters; ++k) {
          if (k + 1 < b_sh_wr_iters) {
            fetch_to_registers(k + 1, 0);
            fetch_scales_to_registers(k + 1, 0);
          }
          matmul_step(k);
        }
        if (++t >= k_tiles) {
          break;
        }
        cp_async_wait<0>();
        __syncthreads();
        fetch_to_registers(0, 1);
        fetch_scales_to_registers(0, 1);

        // Stage 1 compute (overlaps cp.async of t+1 into stage 0).
        if (t + 1 < k_tiles) {
          fetch_to_shared(0, t + 1);
        }
#pragma unroll
        for (int k = 0; k < b_sh_wr_iters; ++k) {
          if (k + 1 < b_sh_wr_iters) {
            fetch_to_registers(k + 1, 1);
            fetch_scales_to_registers(k + 1, 1);
          }
          matmul_step(k);
        }
        if (++t >= k_tiles) {
          break;
        }
        cp_async_wait<0>();
        __syncthreads();
        fetch_to_registers(0, 0);
        fetch_scales_to_registers(0, 0);
      }

      if (pass == 0) {
        // Pass 0 epilogue: scale gate fragments by global_scale_gate[2*expert_id], round to BF16,
        // and store in bank-conflict-free per-thread order into dedicated sh_gate.
        const float gs_gate = global_scale_gate[2 * expert_id];
#pragma unroll
        for (int i = 0; i < warp_m_blocks; ++i) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 packed[4];
            packed[0] = __floats2bfloat162_rn(frag_c[i][j][0][0] * gs_gate, frag_c[i][j][0][1] * gs_gate);
            packed[1] = __floats2bfloat162_rn(frag_c[i][j][0][2] * gs_gate, frag_c[i][j][0][3] * gs_gate);
            packed[2] = __floats2bfloat162_rn(frag_c[i][j][1][0] * gs_gate, frag_c[i][j][1][1] * gs_gate);
            packed[3] = __floats2bfloat162_rn(frag_c[i][j][1][2] * gs_gate, frag_c[i][j][1][3] * gs_gate);
            sh_gate[(i * 4 + j) * threads + tid] = *reinterpret_cast<const int4*>(packed);
          }
        }
        // Ensure all warps finish reading sh_pipe before Pass 1 overwrites sh_pipe.
        __syncthreads();
      } else {
        // Ensure all warps finish reading sh_pipe before sh_red (aliasing sh_pipe) is written.
        __syncthreads();

        // Pass 1 epilogue: fuse sh_gate with BF16-rounded up via exact Hy4 SwiGLU and reshuffle in sh_red.
        const float gs_up = global_scale_up[2 * expert_id];
        constexpr int c_sh_stride = 2 * thread_n_blocks + 1;  // 33 int4s/row
        int c_sh_wr =
            (4 * c_sh_stride) * (mma_row + (tid % 32) / 4) +
            (tid % 32) % 4 +
            32 * (mma_thread / 32);

        __nv_bfloat162* sh_red_bf2 = reinterpret_cast<__nv_bfloat162*>(sh_red);
#pragma unroll
        for (int i = 0; i < warp_m_blocks; ++i) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int4 g_vec = sh_gate[(i * 4 + j) * threads + tid];
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g_vec);
            const int wr = c_sh_wr + 8 * j;
            sh_red_bf2[wr + (4 * c_sh_stride) * 0 + 0] =
                swiglu_pair_bf16x2(g2[0], frag_c[i][j][0][0], frag_c[i][j][0][1], gs_up, capped);
            sh_red_bf2[wr + (4 * c_sh_stride) * 8 + 0] =
                swiglu_pair_bf16x2(g2[1], frag_c[i][j][0][2], frag_c[i][j][0][3], gs_up, capped);
            sh_red_bf2[wr + (4 * c_sh_stride) * 0 + 4] =
                swiglu_pair_bf16x2(g2[2], frag_c[i][j][1][0], frag_c[i][j][1][1], gs_up, capped);
            sh_red_bf2[wr + (4 * c_sh_stride) * 8 + 4] =
                swiglu_pair_bf16x2(g2[3], frag_c[i][j][1][2], frag_c[i][j][1][3], gs_up, capped);
          }
          c_sh_wr += 16 * (4 * c_sh_stride);
        }
        __syncthreads();

        // Coalesced 16-byte global stores of final SwiGLU activation to C.
        const int c_gl_stride = prob_n / 8;
        constexpr int rows_per_iter = threads / (2 * thread_n_blocks);  // 4 (m32) or 8 (m64)
        constexpr int c_sh_rd_delta = c_sh_stride * rows_per_iter;
        const int base_row = tid / (2 * thread_n_blocks);
        const int col = 2 * thread_n_blocks * slice_col + (tid % (2 * thread_n_blocks));
        int c_sh_rd = c_sh_stride * base_row + (tid % (2 * thread_n_blocks));

#pragma unroll
        for (int i = 0; i < moe_block_size / rows_per_iter; ++i) {
          const int row = base_row + i * rows_per_iter;
          if (row < block_num_valid_tokens) {
            const int64_t sorted_row = sh_block_sorted_ids[row];
            C[sorted_row * c_gl_stride + col] = sh_red[c_sh_rd];
          }
          c_sh_rd += c_sh_rd_delta;
        }
        // Ensure all warps finish reading sh_red before next tile's metadata or Pass 0 writes sh_pipe.
        __syncthreads();
      }
    }
  }
}

// Wave N13-D: Single-pass 3-stage zero-lock DP fused Gate + Up + Capped SwiGLU (m32, 128 output cols =
// 256 weight cols = 128 gate + 128 up, 128 threads / 4 warps, 40,192 B smem, <=128 regs -> 4 CTAs/SM).
// Warps 0..1 compute gate[0..127] and Warps 2..3 compute up[0..127] concurrently while sharing A in SMEM.
// In epilogue, Warps 0..1 exchange m_blk=1 gate and Warps 2..3 exchange m_blk=0 up through dead sh_b
// so all 128 threads compute exact BF16 Hy4 SwiGLU in parallel with zero extra smem or registers.
constexpr int fused_dp_m32_smem_bytes() {
  constexpr int moe_block_size = 32;
  constexpr int stages = 3;
  constexpr int meta_int4s = moe_block_size / 2;  // 16 int4s
  constexpr int b_sh_stage = 128 * 4;             // 512 int4s (128 gate + 128 up cols x 64K)
  constexpr int s_sh_stage = 4 * 16;              // 64 int4s  (4 groups x (128 gate + 128 up))
  constexpr int a_sh_stage = 8 * moe_block_size;  // 256 int4s (32M x 64K BF16, read once)
  constexpr int sh_b_int4s = stages * b_sh_stage; // 1536 int4s
  constexpr int exch_and_red_int4s = 256 + 256 + (2 * 8 + 1) * moe_block_size;  // 1056 int4s
  static_assert(sh_b_int4s >= exch_and_red_int4s, "sh_exch + sh_red must fit inside dead sh_b");
  return (meta_int4s + stages * (b_sh_stage + s_sh_stage + a_sh_stage)) * 16;
}

static_assert(fused_dp_m32_smem_bytes() == 40192, "m32 fused DP smem must be 40,192 B");

__device__ __forceinline__ void marlin_dp_gate_up_swiglu_m32_impl(
    const int4* __restrict__ A,
    const int4* __restrict__ B_gate,
    const int4* __restrict__ scales_gate,
    const float* __restrict__ global_scale_gate,
    const int4* __restrict__ B_up,
    const int4* __restrict__ scales_up,
    const float* __restrict__ global_scale_up,
    int4* __restrict__ C,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_past_padded,
    int32_t top_k,
    int32_t prob_m,
    int32_t prob_n,
    int32_t prob_k,
    int32_t capped) {
  using namespace hy4_marlin_fused_wna16;
  using namespace hy4_marlin_dp_prefill;

  if ((prob_k & 63) || (prob_n & 127)) __trap();

  constexpr vllm::ScalarTypeId kBF16 = vllm::kBFloat16.id();
  constexpr int threads = 128;
  constexpr int warp_m_blocks = 2;
  constexpr int moe_block_size = 32;
  constexpr int thread_k_blocks = 4;
  constexpr int stages = 3;
  constexpr int k_sub_iters = 4;

  using FragA = typename MarlinScalarType<kBF16>::FragA;
  using FragB = typename MarlinScalarType<kBF16>::FragB;
  using FragC = typename MarlinScalarType<kBF16>::FragC;

  const int total_padded = num_tokens_past_padded[0];
  const int parallel = total_padded / moe_block_size;
  const int k_tiles = prob_k >> 6;
  const int n_tiles = prob_n >> 7;  // 128 output cols (= 128 gate + 128 up weight cols) per CTA
  const int global_mn_tiles = parallel * n_tiles;
  if (global_mn_tiles <= 0 || k_tiles <= 0) {
    return;
  }

  const int bid = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  if (bid >= global_mn_tiles) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const bool is_up_warp = (tid >= 64);
  const int pair_tid = tid & 63;
  const int pair_warp = pair_tid >> 5;

  extern __shared__ int4 sh[];
  int4* sh_block_sorted_ids_int4 = sh;
  int4* sh_rd_block_sorted_ids_int4 = sh_block_sorted_ids_int4 + (moe_block_size / 4);
  int4* sh_pipe = sh_rd_block_sorted_ids_int4 + (moe_block_size / 4);
  int32_t* sh_block_sorted_ids = reinterpret_cast<int32_t*>(sh_block_sorted_ids_int4);
  int32_t* sh_rd_block_sorted_ids = reinterpret_cast<int32_t*>(sh_rd_block_sorted_ids_int4);

  constexpr int a_sh_stage = 8 * moe_block_size;             // 256 int4s
  constexpr int a_sh_wr_iters = a_sh_stage / threads;        // 2
  constexpr uint32_t a_stage_bytes = static_cast<uint32_t>(a_sh_stage * 16);

  constexpr int b_sh_stride = 128;                           // 64 gate + 64 up int4s
  constexpr int b_sh_stage = b_sh_stride * thread_k_blocks;  // 512 int4s
  constexpr uint32_t b_stage_bytes = static_cast<uint32_t>(b_sh_stage * 16);

  constexpr int s_sh_stride = 16;                            // 8 gate + 8 up int4s
  constexpr int s_tb_groups = 4;
  constexpr int s_sh_stage = s_tb_groups * s_sh_stride;      // 64 int4s
  constexpr uint32_t s_stage_bytes = static_cast<uint32_t>(s_sh_stage * 16);

  int4* sh_b = sh_pipe;
  int4* sh_s = sh_b + stages * b_sh_stage;
  int4* sh_a = sh_s + stages * s_sh_stage;

  // Epilogue buffers aliasing dead sh_b (256 + 256 + 544 = 1056 <= 1536 int4s).
  int4* sh_exch_gate = sh_b;
  int4* sh_exch_up = sh_b + 256;
  int4* sh_red = sh_b + 512;

  const uint32_t sh_a_base = static_cast<uint32_t>(__cvta_generic_to_shared(sh_a));
  const uint32_t sh_b_base = static_cast<uint32_t>(__cvta_generic_to_shared(sh_b));
  const uint32_t sh_s_base = static_cast<uint32_t>(__cvta_generic_to_shared(sh_s));

  const int a_wr_row0 = tid >> 3;
  const int a_wr_col0 = (tid & 7) ^ (a_wr_row0 & 7);
  const uint32_t a_wr_smem0 = sh_a_base + static_cast<uint32_t>((a_wr_row0 * 8 + a_wr_col0) << 4);

  const int a_rd_row0 = lane_id & 15;
  const int a_rd_col0 = (lane_id >> 4) ^ (a_rd_row0 & 7);
  const uint32_t a_rd_off0 = static_cast<uint32_t>((a_rd_row0 * 8 + a_rd_col0) << 4);
  uint32_t a_rd_smem[k_sub_iters];
#pragma unroll
  for (int k = 0; k < k_sub_iters; ++k) {
    a_rd_smem[k] = sh_a_base + (a_rd_off0 ^ static_cast<uint32_t>(k << 5));
  }

  const uint32_t b_wr_smem0 = sh_b_base + static_cast<uint32_t>(tid << 4);
  const uint32_t s_wr_smem0 = sh_s_base + static_cast<uint32_t>(tid << 4);
  const bool s_sh_wr_pred = (tid < s_sh_stage);
  const int s_sh_rd = 8 * warp_id + (lane_id >> 2);

  const int b_gl_stride = prob_n >> 1;
  const int b_gl_rd_delta_o = b_gl_stride * thread_k_blocks;
  const int s_gl_stride = prob_n >> 4;
  const int s_gl_rd_delta_o = s_gl_stride * s_tb_groups;

  FragA frag_a[2][warp_m_blocks];
  I4 frag_b_quant[2];
  FragC frag_c[warp_m_blocks][4][2];
  int2 frag_s_quant[2];

  int block_id = -1;
  int32_t expert_id = 0;
  int32_t block_num_valid_tokens = 0;

  auto load_moe_block = [&](int new_block_id) {
    const int prob_m_top_k = prob_m * top_k;
    cp_async4_pred_smem(
        static_cast<uint32_t>(__cvta_generic_to_shared(sh_block_sorted_ids_int4 + tid)),
        reinterpret_cast<const int4*>(sorted_token_ids) +
            (new_block_id * (moe_block_size / 4) + tid),
        tid < moe_block_size / 4);
    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();

    if (tid >= threads - 32) {
      const int l = tid - (threads - 32);
      const int local_count = (sh_block_sorted_ids[l] < prob_m_top_k) ? 1 : 0;
      const int valid_cnt = __reduce_add_sync(0xffffffffu, local_count);
      if (l == 0) {
        reinterpret_cast<int32_t*>(sh_pipe)[0] = valid_cnt;
      }
    }

    if (tid < moe_block_size) {
      const int32_t id = sh_block_sorted_ids[tid];
      sh_rd_block_sorted_ids[tid] = (top_k == 16) ? (id >> 4) : ((top_k == 1) ? id : (id / top_k));
    }
    __syncthreads();
    block_num_valid_tokens = reinterpret_cast<int32_t*>(sh_pipe)[0];
    __syncthreads();
  };

  auto fetch_to_registers = [&](int k, int pipe) {
    const uint32_t a_stage_off = static_cast<uint32_t>(pipe) * a_stage_bytes;
#pragma unroll
    for (int i = 0; i < warp_m_blocks; ++i) {
      ldsm4_smem(frag_a[k & 1][i], a_rd_smem[k & 3] + a_stage_off +
                                       static_cast<uint32_t>(i * 2048));
    }
    const int4* sh_b_stage = sh_b + b_sh_stage * pipe;
    frag_b_quant[k & 1] =
        *reinterpret_cast<const I4*>(&sh_b_stage[b_sh_stride * (k & 3) + tid]);
    const int4* sh_s_stage = sh_s + s_sh_stage * pipe;
    frag_s_quant[k & 1] =
        reinterpret_cast<const int2*>(sh_s_stage)[s_sh_rd + (k & 3) * (2 * s_sh_stride)];
  };

  auto matmul_step = [&](int k) {
    const int k2 = k & 1;
    __nv_bfloat162 s_pair[2];

    RawE4m3Folded2p119::decode(static_cast<unsigned>(frag_s_quant[k2].x), s_pair);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      FragB frag_b0;
      FragB frag_b1;
      dequant_fp4_raw_pair(static_cast<unsigned>(frag_b_quant[k2][j]), frag_b0, frag_b1);
      scale_frag_bf16(frag_b0, s_pair[j], 0);
      scale_frag_bf16(frag_b1, s_pair[j], 1);
#pragma unroll
      for (int i = 0; i < warp_m_blocks; ++i) {
        mma<kBF16, false>(frag_a[k2][i], frag_b0, frag_c[i][j][0]);
        mma<kBF16, false>(frag_a[k2][i], frag_b1, frag_c[i][j][1]);
      }
    }

    RawE4m3Folded2p119::decode(static_cast<unsigned>(frag_s_quant[k2].y), s_pair);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      FragB frag_b0;
      FragB frag_b1;
      dequant_fp4_raw_pair(static_cast<unsigned>(frag_b_quant[k2][j + 2]), frag_b0, frag_b1);
      scale_frag_bf16(frag_b0, s_pair[j], 0);
      scale_frag_bf16(frag_b1, s_pair[j], 1);
#pragma unroll
      for (int i = 0; i < warp_m_blocks; ++i) {
        mma<kBF16, false>(frag_a[k2][i], frag_b0, frag_c[i][j + 2][0]);
        mma<kBF16, false>(frag_a[k2][i], frag_b1, frag_c[i][j + 2][1]);
      }
    }
  };

  // Wave-strided zero-lock DP loop for simultaneous L2 A, W_gate, and W_up reuse.
  for (int dp_mn_tile = bid; dp_mn_tile < global_mn_tiles; dp_mn_tile += gdim) {
    const int par_id = dp_mn_tile / n_tiles;
    const int slice_col = dp_mn_tile % n_tiles;

    if (par_id != block_id) {
      block_id = par_id;
      expert_id = expert_ids[block_id];
      load_moe_block(block_id);
    }

    const int a_gl_stride = prob_k >> 3;
    const int a_gl_col_base = tid & 7;
    const int4* a_cur_ptr[a_sh_wr_iters];
    bool a_row_valid[a_sh_wr_iters];
#pragma unroll
    for (int i = 0; i < a_sh_wr_iters; ++i) {
      const int row = 16 * i + a_wr_row0;
      const bool valid = (row < block_num_valid_tokens);
      a_row_valid[i] = valid;
      const int64_t tok_row = valid ? static_cast<int64_t>(sh_rd_block_sorted_ids[row]) : 0;
      a_cur_ptr[i] = A + tok_row * a_gl_stride + a_gl_col_base;
    }

    const int64_t b_expert_stride = (static_cast<int64_t>(prob_n) * prob_k) >> 5;
    const int64_t s_expert_stride = (static_cast<int64_t>(prob_n) * (prob_k >> 4)) >> 4;
    const int4* b_base = is_up_warp ? B_up : B_gate;
    const int4* b_cur_ptr =
        b_base + static_cast<int64_t>(expert_id) * b_expert_stride +
        static_cast<int64_t>(64) * slice_col + pair_tid;

    const int s_grp = tid >> 4;
    const int s_col = tid & 15;
    const int4* s_base = (s_col < 8) ? scales_gate : scales_up;
    const int4* s_cur_ptr =
        s_base + static_cast<int64_t>(expert_id) * s_expert_stride +
        static_cast<int64_t>(s_gl_stride) * s_grp +
        static_cast<int64_t>(8) * slice_col + (s_col & 7);

    auto fetch_to_shared = [&](int pipe, bool pred) {
      if (pred) {
        const uint32_t a_dst = a_wr_smem0 + static_cast<uint32_t>(pipe) * a_stage_bytes;
#pragma unroll
        for (int i = 0; i < a_sh_wr_iters; ++i) {
          cp_async4_pred_smem(a_dst + static_cast<uint32_t>(i * 2048), a_cur_ptr[i],
                              a_row_valid[i]);
          a_cur_ptr[i] += 8;
        }

        const uint32_t b_dst = b_wr_smem0 + static_cast<uint32_t>(pipe) * b_stage_bytes;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          cp_async4_smem(b_dst + static_cast<uint32_t>(i * (threads * 16)),
                         b_cur_ptr + static_cast<int64_t>(b_gl_stride) * i);
        }
        b_cur_ptr += b_gl_rd_delta_o;

        if (s_sh_wr_pred) {
          cp_async4_smem(s_wr_smem0 + static_cast<uint32_t>(pipe) * s_stage_bytes, s_cur_ptr);
        }
        s_cur_ptr += s_gl_rd_delta_o;
      }
      cp_async_fence();
    };

    // Prologue: prime stages 0 and 1, zero accumulators while stage 0 arrives.
    fetch_to_shared(0, 0 < k_tiles);
    fetch_to_shared(1, 1 < k_tiles);
#pragma unroll
    for (int idx = 0; idx < warp_m_blocks * 4 * 2 * 4; ++idx) {
      reinterpret_cast<float*>(frag_c)[idx] = 0.0f;
    }
    cp_async_wait<1>();
    __syncthreads();
    fetch_to_registers(0, 0);

    // 3-stage fully overlapped K-tile pipeline (A read once, gate + up computed concurrently).
    int rem = k_tiles;
    while (rem > 0) {
#pragma unroll
      for (int pipe = 0; pipe < stages; ++pipe) {
        const int next_pipe = (pipe + 1) % stages;
        const int fetch_pipe = (pipe + 2) % stages;
#pragma unroll
        for (int k = 0; k < k_sub_iters; ++k) {
          if (k < k_sub_iters - 2) {
            fetch_to_registers(k + 1, pipe);
            matmul_step(k);
          } else if (k == k_sub_iters - 2) {
            fetch_to_registers(k + 1, pipe);
            fetch_to_shared(fetch_pipe, rem >= stages);
            matmul_step(k);
            cp_async_wait<1>();
            __syncthreads();
          } else {
            fetch_to_registers(0, next_pipe);
            matmul_step(k);
          }
        }
        if (--rem == 0) {
          break;
        }
      }
    }

    cp_async_wait<0>();
    __syncthreads();

    // Epilogue: restore exact 2^7 (128.0f) factor, exchange m_blk=1 (gate) and m_blk=0 (up)
    // across warp pairs via dead sh_b, compute bit-exact Hy4 SwiGLU on all 128 threads,
    // reshuffle through bank-conflict-free sh_red, and coalesce 16B stores to C.
    const float gs_gate = global_scale_gate[2 * expert_id] * 128.0f;
    const float gs_up = global_scale_up[2 * expert_id] * 128.0f;

    if (!is_up_warp) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 packed[4];
        packed[0] = __floats2bfloat162_rn(frag_c[1][j][0][0] * gs_gate, frag_c[1][j][0][1] * gs_gate);
        packed[1] = __floats2bfloat162_rn(frag_c[1][j][0][2] * gs_gate, frag_c[1][j][0][3] * gs_gate);
        packed[2] = __floats2bfloat162_rn(frag_c[1][j][1][0] * gs_gate, frag_c[1][j][1][1] * gs_gate);
        packed[3] = __floats2bfloat162_rn(frag_c[1][j][1][2] * gs_gate, frag_c[1][j][1][3] * gs_gate);
        sh_exch_gate[j * 64 + pair_tid] = *reinterpret_cast<const int4*>(packed);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 packed[4];
        packed[0] = __floats2bfloat162_rn(frag_c[0][j][0][0] * gs_up, frag_c[0][j][0][1] * gs_up);
        packed[1] = __floats2bfloat162_rn(frag_c[0][j][0][2] * gs_up, frag_c[0][j][0][3] * gs_up);
        packed[2] = __floats2bfloat162_rn(frag_c[0][j][1][0] * gs_up, frag_c[0][j][1][1] * gs_up);
        packed[3] = __floats2bfloat162_rn(frag_c[0][j][1][2] * gs_up, frag_c[0][j][1][3] * gs_up);
        sh_exch_up[j * 64 + pair_tid] = *reinterpret_cast<const int4*>(packed);
      }
    }
    __syncthreads();

    constexpr int c_sh_stride = 17;  // 16 int4s + 1 padding = 68 bf16x2s/row
    __nv_bfloat162* sh_red_bf2 = reinterpret_cast<__nv_bfloat162*>(sh_red);
    const int m_row_base = is_up_warp ? 16 : 0;
    const int c_sh_wr =
        (4 * c_sh_stride) * (m_row_base + (lane_id >> 2)) + (lane_id & 3) + 32 * pair_warp;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __nv_bfloat162 g2[4];
      __nv_bfloat162 u2[4];
      if (!is_up_warp) {
        g2[0] = __floats2bfloat162_rn(frag_c[0][j][0][0] * gs_gate, frag_c[0][j][0][1] * gs_gate);
        g2[1] = __floats2bfloat162_rn(frag_c[0][j][0][2] * gs_gate, frag_c[0][j][0][3] * gs_gate);
        g2[2] = __floats2bfloat162_rn(frag_c[0][j][1][0] * gs_gate, frag_c[0][j][1][1] * gs_gate);
        g2[3] = __floats2bfloat162_rn(frag_c[0][j][1][2] * gs_gate, frag_c[0][j][1][3] * gs_gate);
        *reinterpret_cast<int4*>(u2) = sh_exch_up[j * 64 + pair_tid];
      } else {
        *reinterpret_cast<int4*>(g2) = sh_exch_gate[j * 64 + pair_tid];
        u2[0] = __floats2bfloat162_rn(frag_c[1][j][0][0] * gs_up, frag_c[1][j][0][1] * gs_up);
        u2[1] = __floats2bfloat162_rn(frag_c[1][j][0][2] * gs_up, frag_c[1][j][0][3] * gs_up);
        u2[2] = __floats2bfloat162_rn(frag_c[1][j][1][0] * gs_up, frag_c[1][j][1][1] * gs_up);
        u2[3] = __floats2bfloat162_rn(frag_c[1][j][1][2] * gs_up, frag_c[1][j][1][3] * gs_up);
      }
      const int wr = c_sh_wr + 8 * j;
      sh_red_bf2[wr + (4 * c_sh_stride) * 0 + 0] = swiglu_bf16x2(g2[0], u2[0], capped);
      sh_red_bf2[wr + (4 * c_sh_stride) * 8 + 0] = swiglu_bf16x2(g2[1], u2[1], capped);
      sh_red_bf2[wr + (4 * c_sh_stride) * 0 + 4] = swiglu_bf16x2(g2[2], u2[2], capped);
      sh_red_bf2[wr + (4 * c_sh_stride) * 8 + 4] = swiglu_bf16x2(g2[3], u2[3], capped);
    }
    __syncthreads();

    const int c_gl_stride = prob_n >> 3;
    constexpr int cols_per_row = 16;   // 128 BF16s = 16 int4s
    constexpr int rows_per_iter = 8;   // 128 threads / 16 cols
    constexpr int c_sh_rd_delta = c_sh_stride * rows_per_iter;
    const int base_row = tid >> 4;
    const int col = cols_per_row * slice_col + (tid & 15);
    int c_sh_rd = c_sh_stride * base_row + (tid & 15);

#pragma unroll
    for (int i = 0; i < moe_block_size / rows_per_iter; ++i) {
      const int row = base_row + i * rows_per_iter;
      if (row < block_num_valid_tokens) {
        const int64_t sorted_row = sh_block_sorted_ids[row];
        C[sorted_row * c_gl_stride + col] = sh_red[c_sh_rd];
      }
      c_sh_rd += c_sh_rd_delta;
    }
    __syncthreads();
  }
}

}  // namespace

// Fused m32 N=256 NVFP4 Gate + Up + Capped SwiGLU (128 threads, 43,264 B <= 48 KiB smem -> 3 CTAs/SM).
extern "C" __global__ void __maxnreg__(160) hy4_marlin_m32_n256_gate_up_swiglu_s3(
    const int4* __restrict__ A,
    const int4* __restrict__ B_gate,
    const int4* __restrict__ scales_gate,
    const float* __restrict__ global_scale_gate,
    const int4* __restrict__ B_up,
    const int4* __restrict__ scales_up,
    const float* __restrict__ global_scale_up,
    int4* __restrict__ C,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_past_padded,
    int32_t top_k,
    int32_t prob_m,
    int32_t prob_n,
    int32_t prob_k,
    int32_t capped) {
  marlin_nvfp4_gate_up_swiglu_impl<128, 2>(
      A, B_gate, scales_gate, global_scale_gate, B_up, scales_up, global_scale_up, C,
      sorted_token_ids, expert_ids, num_tokens_past_padded, top_k, prob_m, prob_n, prob_k, capped);
}

// Fused m64 N=256 NVFP4 Gate + Up + Capped SwiGLU (256 threads, 68,096 B smem -> 2 CTAs/SM).
extern "C" __global__ void __maxnreg__(168) hy4_marlin_m64_n256_gate_up_swiglu_s3(
    const int4* __restrict__ A,
    const int4* __restrict__ B_gate,
    const int4* __restrict__ scales_gate,
    const float* __restrict__ global_scale_gate,
    const int4* __restrict__ B_up,
    const int4* __restrict__ scales_up,
    const float* __restrict__ global_scale_up,
    int4* __restrict__ C,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_past_padded,
    int32_t top_k,
    int32_t prob_m,
    int32_t prob_n,
    int32_t prob_k,
    int32_t capped) {
  marlin_nvfp4_gate_up_swiglu_impl<256, 4>(
      A, B_gate, scales_gate, global_scale_gate, B_up, scales_up, global_scale_up, C,
      sorted_token_ids, expert_ids, num_tokens_past_padded, top_k, prob_m, prob_n, prob_k, capped);
}

// Wave N13-D: High-occupancy 3-stage zero-lock DP fused Gate + Up + Capped SwiGLU
// (128 threads / 4 warps, 128 output cols = 128 gate + 128 up = 256 weight cols, 40,192 B smem).
// At <=128 regs/thread, fits 4 CTAs/SM (16 warps/SM, 296 resident CTAs on 74 SMs) with 0 spills.
extern "C" __global__ void __maxnreg__(128) hy4_marlin_m32_n256_gate_up_swiglu_dp_s3(
    const int4* __restrict__ A,
    const int4* __restrict__ B_gate,
    const int4* __restrict__ scales_gate,
    const float* __restrict__ global_scale_gate,
    const int4* __restrict__ B_up,
    const int4* __restrict__ scales_up,
    const float* __restrict__ global_scale_up,
    int4* __restrict__ C,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_past_padded,
    int32_t top_k,
    int32_t prob_m,
    int32_t prob_n,
    int32_t prob_k,
    int32_t capped) {
  marlin_dp_gate_up_swiglu_m32_impl(
      A, B_gate, scales_gate, global_scale_gate, B_up, scales_up, global_scale_up, C,
      sorted_token_ids, expert_ids, num_tokens_past_padded, top_k, prob_m, prob_n, prob_k, capped);
}
