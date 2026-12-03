// SPDX-License-Identifier: Apache-2.0
// High-occupancy SM80 zero-lock data-parallel (DP) 3-stage NVFP4 Marlin prefill kernels.
//
// Targets the #1 Hy4 prefill bottleneck (hy4_marlin_m32_n256_s3) with:
//   1. Persistent zero-lock DP partition over [0, parallel * n_tiles):
//      zero global locks, zero C_tmp traffic, zero ATOM/RED/MEMBAR instructions,
//      and A-hot contiguous inner slice_col walk per expert block.
//   2. Scale-bias folded RawE4m3::decode_2p119 (* 2^120 * 2^119) paired with
//      flop-free FP4 dequant (skip_flop=true, exact 2^-126 weight representation)
//      and exact 2^7 (128.0f) global_scale restoration in epilogue:
//      eliminates 16 HFMA2.BF16_V2 per k-subtile (-33% HFMA2) and halves the
//      dequant->HMMA serial dependency chain while staying bit-exact across all
//      4096 (FP4 x E4M3FN) combinations.
//   3. Precomputed per-block A row pointers/predicates and 128B-aligned SMEM
//      LDSM/LDGSTS base addresses: eliminates runtime transform_a recomputation,
//      per-K-tile LDS of sorted_ids, and 64-bit IMAD.WIDE/LEA.HI inside the K-loop.
//   4. Compact 3-stage cp.async.cg pipeline fitting <= 128 regs/thread (m32)
//      and <= 96 regs/thread (m16) for 4 CTAs/SM (16 warps/SM, 296 CTAs on 74 SMs)
//      with zero register spills and <= 40 KiB shared memory.
#pragma once

#include <cuda_bf16.h>
#include <cstdint>

#ifndef MARLIN_NAMESPACE_NAME
#define MARLIN_NAMESPACE_NAME hy4_marlin_fast_wna16
#endif

namespace hy4_marlin_dp_prefill {

// Bit-exact raw OCP FP8 E4M3FN -> BF16x2 scaled by 2^119 (0x7B00).
// Multiplied against flop-free FP4 raw BF16 (val_fp4 * 2^-126), produces
// exact (val_fp4 * val_e4m3) * 2^-7 with zero overflow/underflow for all
// 4096 (FP4 x E4M3FN) pairs including subnormals, +/-0.0, max finite, and NaN.
struct RawE4m3Folded2p119 {
  __device__ static __forceinline__ __nv_bfloat162 decode_hi_bytes(unsigned v) {
    const unsigned mag = (v & 0x7F007F00u) >> 4;
    const unsigned nan_bit = (mag + 0x00100010u) & 0x08000800u;
    const unsigned body = mag + nan_bit * 15u;
    const unsigned raw = (v & 0x80008000u) | body;
    constexpr unsigned kBias2p120 = 0x7B807B80u;  // bfloat162(2^120, 2^120)
    constexpr unsigned kScale2p119 = 0x7B007B00u; // bfloat162(2^119, 2^119)
    __nv_bfloat162 norm = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw),
                                  *reinterpret_cast<const __nv_bfloat162*>(&kBias2p120));
    return __hmul2(norm, *reinterpret_cast<const __nv_bfloat162*>(&kScale2p119));
  }

  __device__ static __forceinline__ void decode(unsigned q, __nv_bfloat162* out) {
    out[1] = decode_hi_bytes(q);
    out[0] = decode_hi_bytes(q << 8);
  }
};

__device__ __forceinline__ void cp_async4_smem(uint32_t smem_addr, const void* glob_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async4_pred_smem(uint32_t smem_addr,
                                                    const void* glob_ptr,
                                                    bool pred) {
  asm volatile(
      "{\n"
      "   .reg .pred p;\n"
      "   setp.ne.b32 p, %0, 0;\n"
      "   @p cp.async.cg.shared.global [%1], [%2], 16;\n"
      "}\n" ::"r"(static_cast<int>(pred)),
      "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void ldsm4_smem(
    MARLIN_NAMESPACE_NAME::MarlinScalarType<vllm::kBFloat16.id()>::FragA& frag_a,
    uint32_t smem_addr) {
  uint32_t* a = reinterpret_cast<uint32_t*>(&frag_a);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
      : "r"(smem_addr));
}

__device__ __forceinline__ void scale_frag_bf16(
    MARLIN_NAMESPACE_NAME::MarlinScalarType<vllm::kBFloat16.id()>::FragB& frag_b,
    __nv_bfloat162 s_pair,
    int lane_idx) {
  const __nv_bfloat16 s_val = (lane_idx == 0) ? __low2bfloat16(s_pair) : __high2bfloat16(s_pair);
  const __nv_bfloat162 s2 = __bfloat162bfloat162(s_val);
  frag_b[0] = __hmul2(frag_b[0], s2);
  frag_b[1] = __hmul2(frag_b[1], s2);
}

// Flop-free NVFP4 E2M1 -> BF16x2 raw (val_fp4 * 2^-126) with independent shifts.
__device__ __forceinline__ void dequant_fp4_raw_pair(
    unsigned q,
    MARLIN_NAMESPACE_NAME::MarlinScalarType<vllm::kBFloat16.id()>::FragB& frag_b0,
    MARLIN_NAMESPACE_NAME::MarlinScalarType<vllm::kBFloat16.id()>::FragB& frag_b1) {
  constexpr unsigned kSignMask = 0x80008000u;
  constexpr unsigned kMagMask = 0x01C001C0u;
  // b1[1] from nibbles [3, 7], b1[0] from nibbles [2, 6]
  const unsigned b1_hi = (q & kSignMask) | ((q >> 6) & kMagMask);
  const unsigned b1_lo = ((q << 4) & kSignMask) | ((q >> 2) & kMagMask);
  // b0[1] from nibbles [1, 5], b0[0] from nibbles [0, 4]
  const unsigned b0_hi = ((q << 8) & kSignMask) | ((q << 2) & kMagMask);
  const unsigned b0_lo = ((q << 12) & kSignMask) | ((q << 6) & kMagMask);
  frag_b1[1] = *reinterpret_cast<const __nv_bfloat162*>(&b1_hi);
  frag_b1[0] = *reinterpret_cast<const __nv_bfloat162*>(&b1_lo);
  frag_b0[1] = *reinterpret_cast<const __nv_bfloat162*>(&b0_hi);
  frag_b0[0] = *reinterpret_cast<const __nv_bfloat162*>(&b0_lo);
}

template <int thread_m_blocks, int thread_n_blocks, int stages>
constexpr int smem_bytes() {
  constexpr int moe_block_size = 16 * thread_m_blocks;
  constexpr int meta_int4s = moe_block_size / 2;
  constexpr int b_sh_stage = (thread_n_blocks * 8) * 4;
  constexpr int s_sh_stage = 4 * thread_n_blocks;
  constexpr int a_sh_stage = 8 * moe_block_size;
  constexpr int sh_pipe_int4s = stages * (b_sh_stage + s_sh_stage + a_sh_stage);
  constexpr int sh_red_int4s = (2 * thread_n_blocks + 1) * moe_block_size;
  static_assert(sh_pipe_int4s >= sh_red_int4s, "sh_red must fit inside dead sh_pipe");
  return (meta_int4s + sh_pipe_int4s) * 16;
}

static_assert(smem_bytes<2, 16, 3>() == 40192, "m32_n256_dp_s3 smem must be 40,192 B");
static_assert(smem_bytes<2, 8, 3>() == 26368, "m32_n128_dp_s3 smem must be 26,368 B");
static_assert(smem_bytes<1, 16, 3>() == 33920, "m16_n256_dp_s3 smem must be 33,920 B");
static_assert(smem_bytes<4, 16, 3>() == 52736, "m64_n256_dp_s3 smem must be 52,736 B");

template <int thread_m_blocks, int thread_n_blocks, int stages = 3>
__device__ __forceinline__ void marlin_dp_prefill_impl(
    const int4* __restrict__ A,
    const int4* __restrict__ B,
    int4* __restrict__ C,
    const int4* __restrict__ scales_ptr,
    const float* __restrict__ global_scale_ptr,
    const int32_t* __restrict__ sorted_token_ids_ptr,
    const int32_t* __restrict__ expert_ids_ptr,
    const int32_t* __restrict__ num_tokens_past_padded_ptr,
    int top_k,
    int prob_m,
    int prob_n,
    int prob_k) {
  using namespace MARLIN_NAMESPACE_NAME;

  static_assert(stages == 3, "only 3-stage pipeline supported");
  static_assert(thread_m_blocks == 1 || thread_m_blocks == 2 || thread_m_blocks == 4,
                "only m16, m32, and m64 supported");
  static_assert(thread_n_blocks == 8 || thread_n_blocks == 16, "only n128 and n256 supported");
  static_assert(!(thread_m_blocks == 4 && thread_n_blocks != 16),
                "m64 DP only supports n256 (2 warp-groups x 4 N-warps)");

  constexpr vllm::ScalarTypeId kBF16 = vllm::kBFloat16.id();
  constexpr bool is_m64 = (thread_m_blocks == 4);
  constexpr int threads = is_m64 ? 256 : 128;
  constexpr int warp_group_threads = 128;
  constexpr int warp_m_blocks = is_m64 ? 2 : thread_m_blocks;
  constexpr int thread_k_blocks = 4;
  constexpr int moe_block_size = 16 * thread_m_blocks;
  constexpr int tb_n_warps = thread_n_blocks / 4;  // 4 (n256) or 2 (n128)
  constexpr int tb_k_warps = (warp_group_threads / 32) / tb_n_warps;  // 1 (n256) or 2 (n128)
  constexpr int k_sub_iters = thread_k_blocks / tb_k_warps;           // 4 (n256) or 2 (n128)

  if ((prob_k & 63) || (prob_n & (16 * thread_n_blocks - 1))) __trap();

  using FragA = typename MarlinScalarType<kBF16>::FragA;
  using FragB = typename MarlinScalarType<kBF16>::FragB;
  using FragC = typename MarlinScalarType<kBF16>::FragC;

  const int total_padded = num_tokens_past_padded_ptr[0];
  const int parallel = total_padded / moe_block_size;
  const int k_tiles = prob_k / (16 * thread_k_blocks);
  const int n_tiles = prob_n / (16 * thread_n_blocks);
  const int global_mn_tiles = parallel * n_tiles;
  if (global_mn_tiles <= 0 || k_tiles <= 0) {
    return;
  }

  // Wave-strided zero-lock DP partition over [0, global_mn_tiles):
  //   dp_mn_tile = bid + iter * gridDim.x, par_id = dp_mn_tile / n_tiles, slice_col = dp_mn_tile % n_tiles.
  // Each wave simultaneously runs consecutive `par_id` blocks across all `n_tiles` columns:
  //   1. CTAs [p*n_tiles .. p*n_tiles + n_tiles - 1] share A[par_id] concurrently in L2 (6x/12x reuse),
  //   2. CTAs (p*n_tiles + c) and ((p+1)*n_tiles + c) share W[expert, c] concurrently in L2 when
  //      multi-block experts span consecutive `par_id` blocks (~2 MB per-k-tile working set << 40 MB L2).
  const int bid = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  if (bid >= global_mn_tiles) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int mma_thread = is_m64 ? (tid & 127) : tid;
  const int mma_warp = mma_thread >> 5;
  const int mma_row = is_m64 ? ((tid >> 7) * 32) : 0;
  const int lane_id = tid & 31;

  // Shared memory layout:
  //   [meta: sh_block_sorted_ids, sh_rd_block_sorted_ids] | [sh_pipe: sh_b, sh_s, sh_a (aliased by sh_red)]
  extern __shared__ int4 sh[];
  int4* sh_block_sorted_ids_int4 = sh;
  int4* sh_rd_block_sorted_ids_int4 = sh_block_sorted_ids_int4 + (moe_block_size / 4);
  int4* sh_pipe = sh_rd_block_sorted_ids_int4 + (moe_block_size / 4);
  int32_t* sh_block_sorted_ids = reinterpret_cast<int32_t*>(sh_block_sorted_ids_int4);
  int32_t* sh_rd_block_sorted_ids = reinterpret_cast<int32_t*>(sh_rd_block_sorted_ids_int4);

  constexpr int a_sh_stride = 8;                              // 64 BF16s = 8 int4s
  constexpr int a_sh_stage = a_sh_stride * moe_block_size;    // 128 (m16), 256 (m32), or 512 (m64) int4s
  constexpr int a_sh_wr_iters = a_sh_stage / threads;         // 1 (m16) or 2 (m32, m64)
  constexpr int a_wr_rows_per_iter = threads / a_sh_stride;   // 16 (128t) or 32 (256t)
  constexpr uint32_t a_stage_bytes = static_cast<uint32_t>(a_sh_stage * 16);

  constexpr int b_sh_stride = thread_n_blocks * 8;            // 128 (n256) or 64 (n128) int4s
  constexpr int b_sh_stage = b_sh_stride * thread_k_blocks;   // 512 (n256) or 256 (n128) int4s
  constexpr int b_sh_load_iters = b_sh_stage / threads;       // 4 (m16/m32 n256), 2 (m32 n128, m64 n256)
  constexpr uint32_t b_stage_bytes = static_cast<uint32_t>(b_sh_stage * 16);

  constexpr int s_sh_stride = thread_n_blocks;                // 16 (n256) or 8 (n128) int4s
  constexpr int s_tb_groups = 4;
  constexpr int s_sh_stage = s_tb_groups * s_sh_stride;       // 64 (n256) or 32 (n128) int4s
  constexpr uint32_t s_stage_bytes = static_cast<uint32_t>(s_sh_stage * 16);

  int4* sh_b = sh_pipe;
  int4* sh_red = sh_pipe;
  int4* sh_s = sh_b + stages * b_sh_stage;
  int4* sh_a = sh_s + stages * s_sh_stage;

  // Precompute shared-memory byte addresses ONCE before the tile loop.
  const uint32_t sh_a_base = static_cast<uint32_t>(__cvta_generic_to_shared(sh_a));
  const uint32_t sh_b_base = static_cast<uint32_t>(__cvta_generic_to_shared(sh_b));
  const uint32_t sh_s_base = static_cast<uint32_t>(__cvta_generic_to_shared(sh_s));

  // Bank-conflict-free XOR-swizzled A write & read byte addresses in stage 0.
  // Because row_next = row_0 + a_wr_rows_per_iter has identical (row % 8), each iter is a constant byte delta.
  const int a_wr_row0 = tid >> 3;
  const int a_wr_col0 = (tid & 7) ^ (a_wr_row0 & 7);
  const uint32_t a_wr_smem0 = sh_a_base + static_cast<uint32_t>((a_wr_row0 * 8 + a_wr_col0) << 4);

  const int warp_k = mma_warp / tb_n_warps;
  const int warp_n = mma_warp % tb_n_warps;
  const int a_rd_row0 = mma_row + (lane_id & 15);
  const int a_rd_col0 = ((2 * warp_k * k_sub_iters) | (lane_id >> 4)) ^ (a_rd_row0 & 7);
  const uint32_t a_rd_off0 = static_cast<uint32_t>((a_rd_row0 * 8 + a_rd_col0) << 4);
  uint32_t a_rd_smem[k_sub_iters];
#pragma unroll
  for (int k = 0; k < k_sub_iters; ++k) {
    a_rd_smem[k] = sh_a_base + (a_rd_off0 ^ static_cast<uint32_t>(k << 5));
  }

  const uint32_t b_wr_smem0 = sh_b_base + static_cast<uint32_t>(tid << 4);
  const int b_sh_rd = mma_thread + (mma_thread / b_sh_stride) * (b_sh_stride * (k_sub_iters - 1));
  const uint32_t s_wr_smem0 = sh_s_base + static_cast<uint32_t>(tid << 4);
  const bool s_sh_wr_pred = (tid < s_sh_stage);
  const int s_sh_rd = 8 * warp_n + (lane_id >> 2) + (k_sub_iters * warp_k) * (2 * s_sh_stride);

  // Global strides used inside the K-loop (keep outer-loop setup values out of K-loop live set).
  const int b_gl_stride = prob_n >> 1;
  const int b_gl_rd_delta_o = b_gl_stride * thread_k_blocks;
  const int s_gl_stride = prob_n >> 4;
  const int s_gl_rd_delta_o = s_gl_stride * s_tb_groups;

  // Compact register buffers (int2 for raw E4M3 scales saves 4 live regs vs FragS[2][4]).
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
        reinterpret_cast<const int4*>(sorted_token_ids_ptr) +
            (new_block_id * (moe_block_size / 4) + tid),
        tid < moe_block_size / 4);
    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();

    if (tid >= threads - 32) {
      constexpr int size_per_thread = div_ceil(moe_block_size, 32);
      const int l = tid - (threads - 32);
      int local_count = 0;
#pragma unroll
      for (int i = 0; i < size_per_thread; ++i) {
        const int j = l * size_per_thread + i;
        if (j < moe_block_size && sh_block_sorted_ids[j] < prob_m_top_k) {
          local_count++;
        }
      }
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
      ldsm4_smem(frag_a[k & 1][i], a_rd_smem[k % k_sub_iters] + a_stage_off +
                                       static_cast<uint32_t>(i * 2048));
    }
    const int4* sh_b_stage = sh_b + b_sh_stage * pipe;
    frag_b_quant[k & 1] =
        *reinterpret_cast<const I4*>(&sh_b_stage[b_sh_stride * (k % k_sub_iters) + b_sh_rd]);
    const int4* sh_s_stage = sh_s + s_sh_stage * pipe;
    frag_s_quant[k & 1] =
        reinterpret_cast<const int2*>(sh_s_stage)[s_sh_rd + (k % k_sub_iters) * (2 * s_sh_stride)];
  };

  auto matmul_step = [&](int k) {
    const int k2 = k & 1;
    __nv_bfloat162 s_pair[2];

    // Half 0 (j = 0, 1): decode s_quant_0 just-in-time -> minimizes live scale registers.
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

    // Half 1 (j = 2, 3): decode s_quant_1 just-in-time (overlaps behind j=0,1 HMMAs).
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

  // Wave-strided DP loop over [0, global_mn_tiles) for simultaneous L2 A and W reuse.
  for (int dp_mn_tile = bid; dp_mn_tile < global_mn_tiles; dp_mn_tile += gdim) {
    const int par_id = dp_mn_tile / n_tiles;
    const int slice_col = dp_mn_tile % n_tiles;

    if (par_id != block_id) {
      block_id = par_id;
      expert_id = expert_ids_ptr[block_id];
      load_moe_block(block_id);
    }

    // Compute per-tile A, B, S global pointers once per tile (keeps outer strides out of K-loop).
    const int a_gl_stride = prob_k >> 3;
    const int a_gl_col_base = tid & 7;
    const int4* a_cur_ptr[a_sh_wr_iters];
    bool a_row_valid[a_sh_wr_iters];
#pragma unroll
    for (int i = 0; i < a_sh_wr_iters; ++i) {
      const int row = a_wr_rows_per_iter * i + a_wr_row0;
      const bool valid = (row < block_num_valid_tokens);
      a_row_valid[i] = valid;
      const int64_t tok_row = valid ? static_cast<int64_t>(sh_rd_block_sorted_ids[row]) : 0;
      a_cur_ptr[i] = A + tok_row * a_gl_stride + a_gl_col_base;
    }
    const int64_t b_expert_stride = (static_cast<int64_t>(prob_n) * prob_k) >> 5;
    const int64_t s_expert_stride = (static_cast<int64_t>(prob_n) * (prob_k >> 4)) >> 4;
    const int b_gl_rd_thread = (threads <= b_sh_stride)
                                   ? tid
                                   : (b_gl_stride * (tid / b_sh_stride) + (tid % b_sh_stride));
    const int s_gl_rd_thread = s_gl_stride * (tid / s_sh_stride) + (tid % s_sh_stride);
    const int4* b_cur_ptr =
        B + static_cast<int64_t>(expert_id) * b_expert_stride +
        static_cast<int64_t>(b_sh_stride) * slice_col + b_gl_rd_thread;
    const int4* s_cur_ptr =
        scales_ptr + static_cast<int64_t>(expert_id) * s_expert_stride +
        static_cast<int64_t>(s_sh_stride) * slice_col + s_gl_rd_thread;

    auto fetch_to_shared = [&](int pipe, bool pred) {
      if (pred) {
        const uint32_t a_dst = a_wr_smem0 + static_cast<uint32_t>(pipe) * a_stage_bytes;
#pragma unroll
        for (int i = 0; i < a_sh_wr_iters; ++i) {
          cp_async4_pred_smem(a_dst + static_cast<uint32_t>(i * (a_wr_rows_per_iter * 128)),
                              a_cur_ptr[i], a_row_valid[i]);
          a_cur_ptr[i] += 8;
        }

        const uint32_t b_dst = b_wr_smem0 + static_cast<uint32_t>(pipe) * b_stage_bytes;
        constexpr int b_row_step = (threads <= b_sh_stride) ? 1 : (threads / b_sh_stride);
#pragma unroll
        for (int i = 0; i < b_sh_load_iters; ++i) {
          cp_async4_smem(b_dst + static_cast<uint32_t>(i * (threads * 16)),
                         b_cur_ptr + static_cast<int64_t>(b_gl_stride) * (i * b_row_step));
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

    // 3-stage fully overlapped K-tile pipeline.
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
            // Last SMEM read of `pipe`, then launch `fetch_pipe` async load and overlap
            // `matmul_step(k)` with both `next_pipe` completion and `fetch_pipe` issue.
            fetch_to_registers(k + 1, pipe);
            fetch_to_shared(fetch_pipe, rem >= stages);
            matmul_step(k);
            cp_async_wait<1>();
            __syncthreads();
          } else {
            // `next_pipe` is now ready: preload its k=0 while executing final `matmul_step`.
            fetch_to_registers(0, next_pipe);
            matmul_step(k);
          }
        }
        if (--rem == 0) {
          break;
        }
      }
    }

    // Drain any empty/trailing cp.async commit groups and synchronize before sh_red aliases sh_pipe.
    cp_async_wait<0>();
    __syncthreads();

    // Intra-CTA K-reduction when tb_k_warps == 2 (m32_n128_dp_s3): 1 step in sh_red (aliased sh_pipe).
    if constexpr (tb_k_warps == 2) {
      constexpr int red_delta = b_sh_stride;  // 64 int4s
      const int red_rd = tid % b_sh_stride;
#pragma unroll
      for (int m_blk = 0; m_blk < warp_m_blocks; ++m_blk) {
        if (tid >= b_sh_stride) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            sh_red[red_delta * j + red_rd] =
                reinterpret_cast<const int4*>(&frag_c)[8 * m_blk + j];
          }
        }
        __syncthreads();
        if (tid < b_sh_stride) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float* c_rd = reinterpret_cast<const float*>(&sh_red[red_delta * j + red_rd]);
#pragma unroll
            for (int f = 0; f < 4; ++f) {
              reinterpret_cast<FragC*>(frag_c)[8 * m_blk + j][f] += c_rd[f];
            }
          }
        }
        __syncthreads();
      }
    }

    // Epilogue: restore exact 2^7 (128.0f) factor via global_scale, convert to BF16,
    // reshuffle through bank-conflict-free sh_red, and coalesce 16B global stores to C.
    const float2 gs_raw = reinterpret_cast<const float2*>(global_scale_ptr)[expert_id];
    const float gs_lo = gs_raw.x * 128.0f;
    const float gs_hi = gs_raw.y * 128.0f;
    const int half_n = prob_n >> 1;
    const int warp_col = slice_col * (16 * thread_n_blocks) + 64 * warp_n;

    constexpr int c_sh_stride = 2 * thread_n_blocks + 1;
    __nv_bfloat162* sh_red_bf2 = reinterpret_cast<__nv_bfloat162*>(sh_red);
    if (warp_k == 0) {
      int c_sh_wr = (4 * c_sh_stride) * (mma_row + (lane_id >> 2)) + (lane_id & 3) + 32 * warp_n;
#pragma unroll
      for (int i = 0; i < warp_m_blocks; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float gs = ((warp_col + 16 * j) < half_n) ? gs_lo : gs_hi;
          const int wr = c_sh_wr + 8 * j;
          sh_red_bf2[wr + (4 * c_sh_stride) * 0 + 0] =
              __floats2bfloat162_rn(frag_c[i][j][0][0] * gs, frag_c[i][j][0][1] * gs);
          sh_red_bf2[wr + (4 * c_sh_stride) * 8 + 0] =
              __floats2bfloat162_rn(frag_c[i][j][0][2] * gs, frag_c[i][j][0][3] * gs);
          sh_red_bf2[wr + (4 * c_sh_stride) * 0 + 4] =
              __floats2bfloat162_rn(frag_c[i][j][1][0] * gs, frag_c[i][j][1][1] * gs);
          sh_red_bf2[wr + (4 * c_sh_stride) * 8 + 4] =
              __floats2bfloat162_rn(frag_c[i][j][1][2] * gs, frag_c[i][j][1][3] * gs);
        }
        c_sh_wr += 16 * (4 * c_sh_stride);
      }
    }
    __syncthreads();

    const int c_gl_stride = prob_n >> 3;
    constexpr int cols_per_row = 2 * thread_n_blocks;       // 32 (n256) or 16 (n128) int4s
    constexpr int rows_per_iter = threads / cols_per_row;   // 4 (128t/n256) or 8 (128t/n128, 256t/n256)
    constexpr int c_sh_rd_delta = c_sh_stride * rows_per_iter;
    const int base_row = tid / cols_per_row;
    const int col = cols_per_row * slice_col + (tid % cols_per_row);
    int c_sh_rd = c_sh_stride * base_row + (tid % cols_per_row);

#pragma unroll
    for (int i = 0; i < moe_block_size / rows_per_iter; ++i) {
      const int row = base_row + i * rows_per_iter;
      if (row < block_num_valid_tokens) {
        const int64_t sorted_row = sh_block_sorted_ids[row];
        C[sorted_row * c_gl_stride + col] = sh_red[c_sh_rd];
      }
      c_sh_rd += c_sh_rd_delta;
    }
    // Ensure all warps finish reading sh_red before next tile writes sh_pipe.
    __syncthreads();
  }
}

template <int thread_m_blocks, int thread_n_blocks, int stages>
constexpr int smem_bytes_v2() {
  constexpr int moe_block_size = 16 * thread_m_blocks;
  // +8 int4s (128 B) dedicated slot for warp valid-token counts while preserving 128B alignment of sh_pipe.
  constexpr int meta_int4s = moe_block_size / 2 + 8;
  constexpr int b_sh_stage = (thread_n_blocks * 8) * 4;
  constexpr int s_sh_stage = 4 * thread_n_blocks;
  constexpr int a_sh_stage = 8 * moe_block_size;
  constexpr int sh_pipe_int4s = stages * (b_sh_stage + s_sh_stage + a_sh_stage);
  constexpr int sh_red_int4s = (2 * thread_n_blocks + 1) * moe_block_size;
  static_assert(sh_pipe_int4s >= sh_red_int4s, "sh_red must fit inside dead sh_pipe");
  return (meta_int4s + sh_pipe_int4s) * 16;
}

static_assert(smem_bytes_v2<4, 16, 3>() == 52864, "m64_n256_dp_s3_v2 smem must be 52,864 B");
static_assert(smem_bytes_v2<4, 16, 4>() == 70272, "m64_n256_dp_s4 smem must be 70,272 B");

// Wave N15-C: Enhanced zero-lock DP m64 N=256 prefill kernel (3-stage or 4-stage):
//   1. Quad-shuffle RawE4m3Folded2p119 scale decode: each lane in a 4-lane quad decodes
//      only 1 of the 4 BF16x2 scale pairs via 32-bit LDS and broadcasts via __shfl_sync(width=4),
//      cutting 84 instructions/K-tile (-76 INT32/IMAD, -24 HFMA2 -> below 512 TC issue floor)
//      and saving 2 live registers while remaining 100% bit-exact across all 4096 FP4xE4M3 pairs.
//   2. Early k==0 branchless cp.async issue: eliminates the per-stage `rem >= stages` branch
//      and extends HBM latency hiding from 4 k-substeps (1.0 K-tile) to 7 k-substeps (s3_v2)
//      and 11 k-substeps (2.75 K-tiles in s4) at the same 2 CTAs/SM (148 resident CTAs) occupancy.
//   3. Single-barrier load_moe_block via coalesced __ldg + __popc(__ballot_sync) and
//      division-free wave-strided tile stepping.
template <int thread_m_blocks, int thread_n_blocks, int stages>
__device__ __forceinline__ void marlin_dp_prefill_v2_impl(
    const int4* __restrict__ A,
    const int4* __restrict__ B,
    int4* __restrict__ C,
    const int4* __restrict__ scales_ptr,
    const float* __restrict__ global_scale_ptr,
    const int32_t* __restrict__ sorted_token_ids_ptr,
    const int32_t* __restrict__ expert_ids_ptr,
    const int32_t* __restrict__ num_tokens_past_padded_ptr,
    int top_k,
    int prob_m,
    int prob_n,
    int prob_k) {
  using namespace MARLIN_NAMESPACE_NAME;

  static_assert(stages == 3 || stages == 4, "only 3-stage and 4-stage pipelines supported");
  static_assert(thread_m_blocks == 4 && thread_n_blocks == 16,
                "v2 DP prefill targets m64 N=256 (2 warp-groups x 4 N-warps)");

  constexpr vllm::ScalarTypeId kBF16 = vllm::kBFloat16.id();
  constexpr int threads = 256;
  constexpr int warp_m_blocks = 2;
  constexpr int thread_k_blocks = 4;
  constexpr int moe_block_size = 64;
  constexpr int k_sub_iters = 4;

  if ((prob_k & 63) || (prob_n & (16 * thread_n_blocks - 1))) __trap();

  using FragA = typename MarlinScalarType<kBF16>::FragA;
  using FragB = typename MarlinScalarType<kBF16>::FragB;
  using FragC = typename MarlinScalarType<kBF16>::FragC;

  const int total_padded = num_tokens_past_padded_ptr[0];
  const int parallel = total_padded / moe_block_size;
  const int k_tiles = prob_k / (16 * thread_k_blocks);
  const int n_tiles = prob_n / (16 * thread_n_blocks);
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
  const int mma_thread = tid & 127;
  const int mma_warp = mma_thread >> 5;
  const int mma_row = (tid >> 7) * 32;
  const int lane_id = tid & 31;

  // Shared memory layout (128B-aligned sh_pipe so sh_a_base is 128B-aligned for XOR LDSM):
  //   [meta: sh_block_sorted_ids (256B), sh_rd_block_sorted_ids (256B), sh_valid_cnt (128B padded)]
  //   | [sh_pipe: sh_b, sh_s, sh_a (aliased by sh_red)]
  extern __shared__ int4 sh[];
  int4* sh_block_sorted_ids_int4 = sh;
  int4* sh_rd_block_sorted_ids_int4 = sh_block_sorted_ids_int4 + (moe_block_size / 4);
  int4* sh_valid_cnt_int4 = sh_rd_block_sorted_ids_int4 + (moe_block_size / 4);
  int4* sh_pipe = sh_valid_cnt_int4 + 8;
  int32_t* sh_block_sorted_ids = reinterpret_cast<int32_t*>(sh_block_sorted_ids_int4);
  int32_t* sh_rd_block_sorted_ids = reinterpret_cast<int32_t*>(sh_rd_block_sorted_ids_int4);
  int32_t* sh_valid_cnt = reinterpret_cast<int32_t*>(sh_valid_cnt_int4);

  constexpr int a_sh_stride = 8;                              // 64 BF16s = 8 int4s
  constexpr int a_sh_stage = a_sh_stride * moe_block_size;    // 512 int4s
  constexpr int a_sh_wr_iters = a_sh_stage / threads;         // 2
  constexpr int a_wr_rows_per_iter = threads / a_sh_stride;   // 32
  constexpr uint32_t a_stage_bytes = static_cast<uint32_t>(a_sh_stage * 16);

  constexpr int b_sh_stride = thread_n_blocks * 8;            // 128 int4s
  constexpr int b_sh_stage = b_sh_stride * thread_k_blocks;   // 512 int4s
  constexpr int b_sh_load_iters = b_sh_stage / threads;       // 2
  constexpr uint32_t b_stage_bytes = static_cast<uint32_t>(b_sh_stage * 16);

  constexpr int s_sh_stride = thread_n_blocks;                // 16 int4s
  constexpr int s_tb_groups = 4;
  constexpr int s_sh_stage = s_tb_groups * s_sh_stride;       // 64 int4s
  constexpr uint32_t s_stage_bytes = static_cast<uint32_t>(s_sh_stage * 16);

  int4* sh_b = sh_pipe;
  int4* sh_red = sh_pipe;
  int4* sh_s = sh_b + stages * b_sh_stage;
  int4* sh_a = sh_s + stages * s_sh_stage;

  const uint32_t sh_base = static_cast<uint32_t>(__cvta_generic_to_shared(sh));
  constexpr uint32_t kShBOff = static_cast<uint32_t>((moe_block_size / 2 + 8) * 16);
  constexpr uint32_t kShSOff = kShBOff + static_cast<uint32_t>(stages * b_sh_stage * 16);
  constexpr uint32_t kShAOff = kShSOff + static_cast<uint32_t>(stages * s_sh_stage * 16);

  const int warp_n = mma_warp;  // tb_n_warps == 4, tb_k_warps == 1
  const int a_rd_row0 = mma_row + (lane_id & 15);
  const int a_rd_col0 = (lane_id >> 4) ^ (a_rd_row0 & 7);
  const uint32_t a_rd_off0 = static_cast<uint32_t>((a_rd_row0 * 8 + a_rd_col0) << 4);

  const int b_sh_rd = mma_thread;

  // Quad-shuffle scale indexing: 4 lanes {4g+0..4g+3} share the same 8B scale entry;
  // each lane loads 1 uint32 (32-bit LDS, broadcast-free 0 bank conflicts) and decodes 1 pair.
  const int s_sh_rd_u32 = (16 * warp_n + ((lane_id >> 2) << 1)) | ((lane_id >> 1) & 1);

  FragA frag_a[2][warp_m_blocks];
  I4 frag_b_quant[2];
  FragC frag_c[warp_m_blocks][4][2];
  uint32_t frag_s_quant[2];

  int block_id = -1;
  int32_t expert_id = 0;
  int32_t block_num_valid_tokens = 0;

  auto load_moe_block = [&](int new_block_id) {
    const int prob_m_top_k = prob_m * top_k;
    if (tid < moe_block_size) {
      const int32_t id = __ldg(sorted_token_ids_ptr + new_block_id * moe_block_size + tid);
      sh_block_sorted_ids[tid] = id;
      sh_rd_block_sorted_ids[tid] = (top_k == 16) ? (id >> 4) : ((top_k == 1) ? id : (id / top_k));
      const unsigned mask = __ballot_sync(0xffffffffu, id < prob_m_top_k);
      if (lane_id == 0) {
        sh_valid_cnt[tid >> 5] = __popc(mask);
      }
    }
    __syncthreads();
    block_num_valid_tokens = sh_valid_cnt[0] + sh_valid_cnt[1];
  };

  auto fetch_to_registers = [&](int k, int pipe) {
    const uint32_t a_stage_off = static_cast<uint32_t>(pipe) * a_stage_bytes;
    const uint32_t a_k_base =
        (sh_base + kShAOff) + (a_rd_off0 ^ static_cast<uint32_t>((k % k_sub_iters) << 5)) + a_stage_off;
#pragma unroll
    for (int i = 0; i < warp_m_blocks; ++i) {
      ldsm4_smem(frag_a[k & 1][i], a_k_base + static_cast<uint32_t>(i * 2048));
    }
    const int4* sh_b_stage = sh_b + b_sh_stage * pipe;
    frag_b_quant[k & 1] =
        *reinterpret_cast<const I4*>(&sh_b_stage[b_sh_stride * (k % k_sub_iters) + b_sh_rd]);
    const uint32_t* sh_s_u32 = reinterpret_cast<const uint32_t*>(sh_s + s_sh_stage * pipe);
    frag_s_quant[k & 1] = sh_s_u32[s_sh_rd_u32 + (k % k_sub_iters) * (4 * s_sh_stride)];
  };

  auto matmul_step = [&](int k) {
    const int k2 = k & 1;
    const uint32_t s_raw = (lane_id & 1) ? frag_s_quant[k2] : (frag_s_quant[k2] << 8);
    const __nv_bfloat162 my_s_bf2 = RawE4m3Folded2p119::decode_hi_bytes(s_raw);
    const uint32_t my_s_u32 = *reinterpret_cast<const uint32_t*>(&my_s_bf2);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t s_u32 = __shfl_sync(0xffffffffu, my_s_u32, j, 4);
      const __nv_bfloat162 s_pair = *reinterpret_cast<const __nv_bfloat162*>(&s_u32);
      FragB frag_b0;
      FragB frag_b1;
      dequant_fp4_raw_pair(static_cast<unsigned>(frag_b_quant[k2][j]), frag_b0, frag_b1);
      scale_frag_bf16(frag_b0, s_pair, 0);
      scale_frag_bf16(frag_b1, s_pair, 1);
#pragma unroll
      for (int i = 0; i < warp_m_blocks; ++i) {
        mma<kBF16, false>(frag_a[k2][i], frag_b0, frag_c[i][j][0]);
        mma<kBF16, false>(frag_a[k2][i], frag_b1, frag_c[i][j][1]);
      }
    }
  };

  // Wave-strided DP loop over [0, global_mn_tiles) (keeps outer loop live set minimal: 1 reg).
  for (int dp_mn_tile = bid; dp_mn_tile < global_mn_tiles; dp_mn_tile += gdim) {
    const int par_id = dp_mn_tile / n_tiles;
    const int slice_col = dp_mn_tile - par_id * n_tiles;
    if (par_id != block_id) {
      block_id = par_id;
      expert_id = expert_ids_ptr[block_id];
      load_moe_block(block_id);
    }

    const int b_gl_stride = prob_n >> 1;
    const int b_gl_rd_delta_o = b_gl_stride * thread_k_blocks;
    const int s_gl_stride = prob_n >> 4;
    const int s_gl_rd_delta_o = s_gl_stride * s_tb_groups;
    const int a_gl_stride = prob_k >> 3;
    const int a_gl_col_base = tid & 7;
    const int a_wr_row0 = tid >> 3;
    const int a_wr_col0 = (tid & 7) ^ (a_wr_row0 & 7);
    const uint32_t a_wr_smem0 = (sh_base + kShAOff) + static_cast<uint32_t>((a_wr_row0 * 8 + a_wr_col0) << 4);
    const uint32_t tid_x16 = sh_base + static_cast<uint32_t>(tid << 4);
    const bool s_sh_wr_pred = (tid < s_sh_stage);
    const int4* a_cur_ptr[a_sh_wr_iters];
    bool a_row_valid[a_sh_wr_iters];
#pragma unroll
    for (int i = 0; i < a_sh_wr_iters; ++i) {
      const int row = a_wr_rows_per_iter * i + a_wr_row0;
      const bool valid = (row < block_num_valid_tokens);
      a_row_valid[i] = valid;
      const int64_t tok_row = valid ? static_cast<int64_t>(sh_rd_block_sorted_ids[row]) : 0;
      a_cur_ptr[i] = A + tok_row * a_gl_stride + a_gl_col_base;
    }
    const int64_t b_expert_stride = (static_cast<int64_t>(prob_n) * prob_k) >> 5;
    const int64_t s_expert_stride = (static_cast<int64_t>(prob_n) * (prob_k >> 4)) >> 4;
    const int64_t b_tile_off =
        static_cast<int64_t>(expert_id) * b_expert_stride +
        static_cast<int64_t>(b_sh_stride * slice_col + b_gl_stride * (tid >> 7) + (tid & 127));
    const int64_t s_tile_off =
        static_cast<int64_t>(expert_id) * s_expert_stride +
        static_cast<int64_t>(s_sh_stride * slice_col + s_gl_stride * (tid >> 4) + (tid & 15));
    const int4* b_cur_ptr = B + b_tile_off;
    const int4* s_cur_ptr = scales_ptr + s_tile_off;

    auto fetch_to_shared = [&](int pipe, bool pred) {
      const uint32_t a_dst = a_wr_smem0 + static_cast<uint32_t>(pipe) * a_stage_bytes;
#pragma unroll
      for (int i = 0; i < a_sh_wr_iters; ++i) {
        cp_async4_pred_smem(a_dst + static_cast<uint32_t>(i * (a_wr_rows_per_iter * 128)),
                            a_cur_ptr[i], pred && a_row_valid[i]);
        a_cur_ptr[i] += 8;
      }

      const uint32_t b_dst = tid_x16 + (kShBOff + static_cast<uint32_t>(pipe) * b_stage_bytes);
      constexpr int b_row_step = threads / b_sh_stride;  // 2
#pragma unroll
      for (int i = 0; i < b_sh_load_iters; ++i) {
        cp_async4_pred_smem(b_dst + static_cast<uint32_t>(i * (threads * 16)),
                            b_cur_ptr + static_cast<int64_t>(b_gl_stride) * (i * b_row_step),
                            pred);
      }
      b_cur_ptr += b_gl_rd_delta_o;

      cp_async4_pred_smem(tid_x16 + (kShSOff + static_cast<uint32_t>(pipe) * s_stage_bytes),
                          s_cur_ptr, pred && s_sh_wr_pred);
      s_cur_ptr += s_gl_rd_delta_o;
      cp_async_fence();
    };

    // Prologue: prime stages 0..(stages-2), zero accumulators while stage 0 arrives.
#pragma unroll
    for (int s = 0; s < stages - 1; ++s) {
      fetch_to_shared(s, s < k_tiles);
    }
#pragma unroll
    for (int idx = 0; idx < warp_m_blocks * 4 * 2 * 4; ++idx) {
      reinterpret_cast<float*>(frag_c)[idx] = 0.0f;
    }
    cp_async_wait<stages - 2>();
    __syncthreads();
    fetch_to_registers(0, 0);

    // 3-stage or 4-stage K-tile pipeline with early k==0 branchless cp.async issue.
    int rem = k_tiles;
    while (rem > 0) {
#pragma unroll
      for (int pipe = 0; pipe < stages; ++pipe) {
        const int next_pipe = (pipe + 1) % stages;
        const int fetch_pipe = (pipe + stages - 1) % stages;
        fetch_to_shared(fetch_pipe, rem >= stages);
#pragma unroll
        for (int k = 0; k < k_sub_iters; ++k) {
          if (k < k_sub_iters - 2) {
            fetch_to_registers(k + 1, pipe);
            matmul_step(k);
          } else if (k == k_sub_iters - 2) {
            fetch_to_registers(k + 1, pipe);
            matmul_step(k);
            cp_async_wait<stages - 2>();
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

    const float2 gs_raw = reinterpret_cast<const float2*>(global_scale_ptr)[expert_id];
    const float gs_lo = gs_raw.x * 128.0f;
    const float gs_hi = gs_raw.y * 128.0f;
    const int half_n = prob_n >> 1;
    const int warp_col = slice_col * (16 * thread_n_blocks) + 64 * warp_n;

    constexpr int c_sh_stride = 2 * thread_n_blocks + 1;
    __nv_bfloat162* sh_red_bf2 = reinterpret_cast<__nv_bfloat162*>(sh_red);
    {
      int c_sh_wr = (4 * c_sh_stride) * (mma_row + (lane_id >> 2)) + (lane_id & 3) + 32 * warp_n;
#pragma unroll
      for (int i = 0; i < warp_m_blocks; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float gs = ((warp_col + 16 * j) < half_n) ? gs_lo : gs_hi;
          const int wr = c_sh_wr + 8 * j;
          sh_red_bf2[wr + (4 * c_sh_stride) * 0 + 0] =
              __floats2bfloat162_rn(frag_c[i][j][0][0] * gs, frag_c[i][j][0][1] * gs);
          sh_red_bf2[wr + (4 * c_sh_stride) * 8 + 0] =
              __floats2bfloat162_rn(frag_c[i][j][0][2] * gs, frag_c[i][j][0][3] * gs);
          sh_red_bf2[wr + (4 * c_sh_stride) * 0 + 4] =
              __floats2bfloat162_rn(frag_c[i][j][1][0] * gs, frag_c[i][j][1][1] * gs);
          sh_red_bf2[wr + (4 * c_sh_stride) * 8 + 4] =
              __floats2bfloat162_rn(frag_c[i][j][1][2] * gs, frag_c[i][j][1][3] * gs);
        }
        c_sh_wr += 16 * (4 * c_sh_stride);
      }
    }
    __syncthreads();

    const int c_gl_stride = prob_n >> 3;
    constexpr int cols_per_row = 2 * thread_n_blocks;       // 32 int4s
    constexpr int rows_per_iter = threads / cols_per_row;   // 8
    constexpr int c_sh_rd_delta = c_sh_stride * rows_per_iter;
    const int base_row = tid / cols_per_row;
    const int col = cols_per_row * slice_col + (tid % cols_per_row);
    int c_sh_rd = c_sh_stride * base_row + (tid % cols_per_row);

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

}  // namespace hy4_marlin_dp_prefill
