/*
 * Modified by Neural Magic
 * Copyright (C) Marlin.2024 Elias Frantar
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * Adapted from https://github.com/IST-DASLab/marlin
 */

#ifndef MARLIN_NAMESPACE_NAME
  #define MARLIN_NAMESPACE_NAME marlin_moe_fast_wna16
#endif

// Ported from vLLM a5a30471ff2bb7f0824f2da10e358af98d304472,
// csrc/libtorch_stable/moe/marlin_moe_wna16/marlin_template.h.
// Torch dispatch was removed; the compute body is called by extern-C SM80 entries.
#ifndef MARLIN_MOE_M64
#include "marlin_template_common.h"
#endif

namespace MARLIN_NAMESPACE_NAME {

// Keep the legacy preprocessed expressions intact for byte-identical SASS.
#undef MARLIN_MOE_DEVICE
#ifdef MARLIN_MOE_M64
#define MARLIN_MOE_DEVICE MarlinDeviceM64
#define MARLIN_MMA_THREADS warp_group_threads
#define MARLIN_MMA_THREAD mma_thread
#define MARLIN_MMA_ROW(row) (mma_row + (row))
#define MARLIN_MMA_M_BLOCKS warp_m_blocks
#define MARLIN_MMA_ACTIVE_THREADS threads
#define MARLIN_MMA_WRITER true
#define MARLIN_B_LOAD_ITERS b_sh_load_iters
#else
#define MARLIN_MOE_DEVICE MarlinDevice
#define MARLIN_MMA_THREADS threads
#define MARLIN_MMA_THREAD threadIdx.x
#define MARLIN_MMA_ROW(row) row
#define MARLIN_MMA_M_BLOCKS thread_m_blocks
#define MARLIN_MMA_ACTIVE_THREADS 32 * tb_n_warps
#define MARLIN_MMA_WRITER threadIdx.x / 32 < tb_n_warps
#define MARLIN_B_LOAD_ITERS b_sh_wr_iters
#endif

template <const int threads,          // number of threads in a threadblock
          const int thread_m_blocks,  // number of 16x16 blocks in the m
                                      // dimension (batchsize) of the
                                      // threadblock
          const int thread_n_blocks,  // same for n dimension (output)
          const int thread_k_blocks,  // same for k dimension (reduction)
          const bool m_block_size_8,  // whether m_block_size == 8
                                      // only works when thread_m_blocks == 1
          const int stages,  // number of stages for the async global->shared
                             // fetch pipeline
          const bool fuse_swiglu = false,
          const bool zero_lock_dp = false
          >
__device__ inline void MARLIN_MOE_DEVICE(
    const int4* __restrict__ A,  // fp16 input matrix of shape mxk
    const int4* __restrict__ B,  // 4bit quantized weight matrix of shape kxn
    int4* __restrict__ C,        // fp16 output buffer of shape mxn
    int4* __restrict__ C_tmp,    // fp32 tmp output buffer (for reduce)
    const int4* __restrict__ b_bias_ptr,
    // [gate_cap, up_cap] for fused w13, or null
    const float* __restrict__ a_scales_ptr,
    // fp16 quantization scales. shape (k/groupsize, n)
    const int4* __restrict__ scales_ptr,
    // fp16 global scale (for nvfp4// only)
    const float* __restrict__ global_scale_ptr,
    const int32_t* __restrict__ sorted_token_ids_ptr,        // moe sorted_ids
    const int32_t* __restrict__ expert_ids_ptr,              // moe expert ids
    const int32_t* __restrict__ num_tokens_past_padded_ptr,  // moe num tokens
    const float* __restrict__ topk_weights_ptr,              // moe top weights
    int top_k,              // num of experts per token
    bool mul_topk_weights,  // mul topk weights or not
    int prob_m,             // batch dimension m
    int prob_n,             // output dimension n
    int prob_k,             // reduction dimension k
    int* locks,             // extra global storage for barrier synchronization
    bool has_bias,
    bool use_atomic_add,  // whether to use atomic add to reduce
    bool use_fp32_reduce  // whether to use fp32 global reduce
) {
  // Each threadblock processes one "stripe" of the B matrix with (roughly) the
  // same size, which might involve multiple column "slices" (of width 16 *
  // `thread_n_blocks`). Stripes are defined as shown in the 3x3 matrix 5 SM
  // example:
  //   0 1 3
  //   0 2 3
  //   1 2 4
  // While this kind of partitioning makes things somewhat more complicated, it
  // ensures good utilization of all SMs for many kinds of shape and GPU
  // configurations, while requiring as few slow global cross-threadblock
  // reductions as possible.

  int num_tokens_past_padded = num_tokens_past_padded_ptr[0];
  constexpr int moe_block_size = m_block_size_8 ? 8 : (16 * thread_m_blocks);

  extern __shared__ int4 sh[];
  const bool has_caps = fuse_swiglu && (a_scales_ptr != nullptr);
  const float gate_cap = has_caps ? a_scales_ptr[0] : 0.0f;
  const float up_cap = has_caps ? a_scales_ptr[1] : 0.0f;
  if constexpr (fuse_swiglu) {
    static_assert(thread_n_blocks % 2 == 0);
    if ((prob_n & 15) || mul_topk_weights || use_atomic_add ||
        (has_caps && (!(gate_cap > 0.0f) || !(up_cap > 0.0f)))) __trap();
  }
  // Global scales are loaded from constant-memory `global_scale_ptr` at point
  // of use (`read_moe_block_data` for w2, `write_result` for w13) so neither
  // scale occupies a live register across the K-loop (keeps m64 at 0 spills).

  constexpr int pack_factor = 8;  // 4-bit weights in an int32
  static_assert(thread_m_blocks == 1 || !m_block_size_8);
  // One FE4M3 scale per 16 rows, 16 scales per int4.
  const int scales_expert_stride = prob_n * prob_k / 16 / 16;
  const int b_bias_expert_stride = prob_n / 8;

  // parallel: num valid moe blocks
  int parallel = num_tokens_past_padded / moe_block_size;

  int k_tiles = prob_k / 16 / thread_k_blocks;
  int n_tiles = prob_n / 16 / thread_n_blocks;

  int global_mn_tiles = parallel * n_tiles;
  int part2_mn_tiles = global_mn_tiles;
  int part1_mn_iters = 0;
  bool in_part2 = false;
  int dp_mn_tile = 0;
  int dp_mn_end = 0;
  int iters = 0;

  if constexpr (zero_lock_dp) {
    // Persistent zero-lock DP: partition [0, global_mn_tiles) into balanced
    // contiguous per-CTA slices so each CTA walks full K in registers with
    // zero locks / C_tmp traffic and reuses A rows across consecutive N-tiles.
    const int dp_base = global_mn_tiles / static_cast<int>(gridDim.x);
    const int dp_rem = global_mn_tiles % static_cast<int>(gridDim.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int dp_count = dp_base + (bid < dp_rem ? 1 : 0);
    dp_mn_tile = bid * dp_base + (bid < dp_rem ? bid : dp_rem);
    dp_mn_end = dp_mn_tile + dp_count;
  } else {
    // we use DP + two-tile SK here
    // part1: DP
    // part2: two-tile SK
    // see https://github.com/vllm-project/vllm/pull/24722 for more details
    if (global_mn_tiles > gridDim.x) {
      part2_mn_tiles = global_mn_tiles % gridDim.x;
      if (part2_mn_tiles * 3 <= gridDim.x) part2_mn_tiles += gridDim.x;
      part1_mn_iters = (global_mn_tiles - part2_mn_tiles) / gridDim.x;
    }

    iters = div_ceil(k_tiles * part2_mn_tiles, gridDim.x);
  }

  int slice_row = 0;
  // Unit P11: assign each CTA a contiguous slice of part1_mn_iters tiles
  // [blockIdx.x * part1_mn_iters, (blockIdx.x + 1) * part1_mn_iters) so it
  // walks slice_col contiguously within the same par_id (reusing A rows in
  // L1/L2 and skipping redundant read_moe_block_data() calls).
  int slice_col_par = blockIdx.x * part1_mn_iters;
  int slice_col = 0;
  int slice_iters =
      k_tiles;  // number of threadblock tiles in the current slice
  // total number of active threadblocks in the current slice
  int slice_count = 1;
  // index of threadblock in current slice; numbered bottom to top
  int slice_idx = 0;

  int par_id = 0;
  int block_id = -1;
  int64_t expert_id = 0;  // use int64 to avoid computation result overflow
  int old_expert_id = 0;
  int64_t B_expert_off = 0;

  int4* sh_block_sorted_ids_int4 = sh;
  int4* sh_rd_block_sorted_ids_int4 =
      sh_block_sorted_ids_int4 + moe_block_size / 4;
  int4* sh_block_topk_weights_int4 =
      sh_rd_block_sorted_ids_int4 + moe_block_size / 4;
  // sh_block_topk_weights_int4 only need (moe_block_size / 4);
  // but we pad to align to 256 bytes
  int4* sh_new = sh_block_topk_weights_int4 + moe_block_size / 2;
  int32_t* sh_block_sorted_ids =
      reinterpret_cast<int*>(sh_block_sorted_ids_int4);
  int32_t* sh_rd_block_sorted_ids =
      reinterpret_cast<int*>(sh_rd_block_sorted_ids_int4);
  nv_bfloat162* sh_block_topk_weights =
      reinterpret_cast<nv_bfloat162*>(sh_block_topk_weights_int4);

  int32_t block_num_valid_tokens = 0;
  int32_t locks_off = 0;

  // We can easily implement parallel problem execution by just remapping
  // indices and advancing global pointers
  if constexpr (!zero_lock_dp) {
    if (part2_mn_tiles >= gridDim.x) {
      // when part2_mn_tiles >= sms
      // then there are at most $sms$ conflict tile blocks
      locks_off = blockIdx.x;
    } else {
      locks_off = (iters * blockIdx.x) / k_tiles - 1;
    }
  }

  int prob_m_top_k = prob_m * top_k;
  auto sync_tb = [&]() {
    if constexpr (threads == 32) {
      __syncwarp();
    } else {
      __syncthreads();
    }
  };
  // read moe block data given block_id
  // block_sorted_ids / block_num_valid_tokens / block_topk_weights
  auto read_moe_block_data = [&](int block_id) {
    block_num_valid_tokens = moe_block_size;

    cp_async4_pred(sh_block_sorted_ids_int4 + threadIdx.x,
                   reinterpret_cast<const int4*>(sorted_token_ids_ptr) +
                       (block_id * moe_block_size / 4 + threadIdx.x),
                   threadIdx.x < moe_block_size / 4);

    cp_async_fence();
    cp_async_wait<0>();

    sync_tb();

    if (threadIdx.x >= threads - 32) {
      constexpr int size_per_thread = div_ceil(moe_block_size, 32);
      int lane_id = threadIdx.x - (threads - 32);

      int local_count = 0;
  #pragma unroll
      for (int i = 0; i < size_per_thread; i++) {
        int j = lane_id * size_per_thread + i;
        if (j < moe_block_size) {
          int idx = sh_block_sorted_ids[j];
          if (idx < prob_m_top_k) local_count++;
        }
      }

      block_num_valid_tokens = __reduce_add_sync(0xffffffff, local_count);

      if (lane_id == 0)
        reinterpret_cast<int*>(sh_new)[0] = block_num_valid_tokens;
    }

    if (threadIdx.x < moe_block_size) {
      int idx = sh_block_sorted_ids[threadIdx.x];
      sh_rd_block_sorted_ids[threadIdx.x] = idx / top_k;

      if (mul_topk_weights) {
        idx = idx < prob_m_top_k ? idx : 0;
        float topk_weight_tmp = topk_weights_ptr[idx];
        topk_weight_tmp *= global_scale_ptr[2 * expert_id];
        nv_bfloat162 topk_weight_val =
            Bf16::num2num2(Bf16::float2num(topk_weight_tmp));
        sh_block_topk_weights[threadIdx.x] = topk_weight_val;
      }
    }

    sync_tb();

    block_num_valid_tokens = reinterpret_cast<int*>(sh_new)[0];
    sync_tb();
  };

  // when move to next moe block, find the next block_id and expert_id
  // and then read moe block data (skipped when staying on the same par_id).
  auto update_next_moe_block_data = [&]() {
    if (par_id >= parallel) return;
    if (par_id == block_id) return;

    old_expert_id = expert_id;
    block_id = par_id;
    expert_id = expert_ids_ptr[block_id];

    B_expert_off = expert_id * prob_n * prob_k / (pack_factor * 4);
    scales_ptr += (expert_id - old_expert_id) * scales_expert_stride;
    if (has_bias) {
      b_bias_ptr += (expert_id - old_expert_id) * b_bias_expert_stride;
    }

    read_moe_block_data(block_id);
  };

  // Compute all information about the current slice which is required for
  // synchronization.
  bool first_init = true;
  auto init_part2_slice = [&]() {
    slice_iters =
        iters * (blockIdx.x + 1) - (k_tiles * slice_col_par + slice_row);
    if (slice_iters < 0 || slice_col_par >= part2_mn_tiles) slice_iters = 0;
    if (slice_iters == 0) return;
    if (slice_row + slice_iters > k_tiles) slice_iters = k_tiles - slice_row;
    find_slice_sharers(iters, k_tiles, slice_col_par, slice_count, slice_idx);
    if constexpr (fuse_swiglu) {
      if (slice_count > 1 && !use_fp32_reduce) __trap();
    }
    if (part2_mn_tiles >= gridDim.x) {
      if (slice_count > 1 && slice_idx == slice_count - 1) {
        locks_off++;
      }
    } else {
      locks_off++;
    }

    if (first_init && use_atomic_add && slice_count > 1 && slice_idx == 0) {
      zero_slice<threads, thread_n_blocks>(
          C, prob_n, slice_col, sh_block_sorted_ids, block_num_valid_tokens,
          &locks[locks_off], slice_count);
    }

    if (slice_col == n_tiles) {
      slice_col = 0;
      par_id++;
      update_next_moe_block_data();
    }
  };

  auto init_part1_slice = [&]() {
    if (part1_mn_iters) {
      part1_mn_iters--;
      par_id = slice_col_par / n_tiles;
      slice_col = slice_col_par % n_tiles;
      slice_iters = k_tiles;
      update_next_moe_block_data();
    }
  };

  auto init_slice = [&]() {
    if constexpr (zero_lock_dp) {
      if (dp_mn_tile < dp_mn_end) {
        par_id = dp_mn_tile / n_tiles;
        slice_col = dp_mn_tile % n_tiles;
        slice_row = 0;
        slice_iters = k_tiles;
        dp_mn_tile++;
        update_next_moe_block_data();
      } else {
        slice_iters = 0;
      }
    } else {
      if (!in_part2 && !part1_mn_iters) {
        in_part2 = true;
        slice_col_par = (iters * blockIdx.x) / k_tiles;
        slice_row = (iters * blockIdx.x) % k_tiles;
        slice_col = (slice_col_par + global_mn_tiles - part2_mn_tiles) % n_tiles;
        par_id = (slice_col_par + global_mn_tiles - part2_mn_tiles) / n_tiles;
        update_next_moe_block_data();
      }
      if (!in_part2) {
        init_part1_slice();
      } else {
        init_part2_slice();
        first_init = false;
      }
    }
  };

  init_slice();

  // A sizes/strides

  // stride of the A matrix in global memory
  int a_gl_stride = prob_k / 8;
  // stride of an A matrix tile in shared memory
  constexpr int a_sh_stride = 16 * thread_k_blocks / 8;
  // delta between subsequent A tiles in global memory
  constexpr int a_gl_rd_delta_o = 16 * thread_k_blocks / 8;
  // between subsequent accesses within a tile
  int a_gl_rd_delta_i = a_gl_stride * (threads / a_gl_rd_delta_o);
  // between shared memory writes
  constexpr int a_sh_wr_delta = a_sh_stride * (threads / a_gl_rd_delta_o);
  // within a shared memory tile
  constexpr int a_sh_rd_delta_i = a_sh_stride * 16;
  // overall size of a tile
  constexpr int a_sh_stage =
      a_sh_stride * ((zero_lock_dp && m_block_size_8) ? moe_block_size
                                                      : (16 * thread_m_blocks));
  // number of shared write iterations for a tile
  constexpr int a_sh_wr_iters = div_ceil(a_sh_stage, a_sh_wr_delta);

  // B sizes/strides
  int b_gl_stride = 16 * prob_n / (pack_factor * 4);
  constexpr int b_sh_stride = ((thread_n_blocks * 16) * 16 / pack_factor) / 4;

  int b_gl_rd_delta_o = b_gl_stride * thread_k_blocks;
  constexpr int b_sh_wr_delta = threads;
  constexpr int b_sh_stage = b_sh_stride * thread_k_blocks;
#ifdef MARLIN_MOE_M64
  constexpr int b_sh_load_iters = b_sh_stage / b_sh_wr_delta;
  constexpr int b_sh_wr_iters = 2 * b_sh_load_iters;
#else
  constexpr int b_sh_wr_iters = b_sh_stage / b_sh_wr_delta;
#endif

  // Scale sizes/strides
  int s_gl_stride = prob_n / 16;
  constexpr int s_sh_stride = thread_n_blocks;
  constexpr int s_sh_stage = thread_k_blocks * s_sh_stride;

  constexpr int tb_n_warps = thread_n_blocks / 4;
#ifdef MARLIN_MOE_M64
  // Two groups of warps share each staged B tile and own distinct halves of m64.
  constexpr int warp_m_blocks = thread_m_blocks / 2;
  constexpr int warp_group_threads = threads / 2;
  static_assert(thread_m_blocks == 4 && warp_group_threads == 32 * tb_n_warps);
  const int mma_thread = threadIdx.x % warp_group_threads;
  const int mma_row = threadIdx.x / warp_group_threads * (16 * warp_m_blocks);
#endif

  // Global A read index of current thread.
  int a_gl_rd_row = threadIdx.x / a_gl_rd_delta_o;
  int a_gl_rd_col = a_gl_rd_delta_o * slice_row + threadIdx.x % a_gl_rd_delta_o;
  // Shared write index of current thread.
  int a_sh_wr = a_sh_stride * (threadIdx.x / a_gl_rd_delta_o) +
                (threadIdx.x % a_gl_rd_delta_o);
  // Shared read index.
  int a_sh_rd =
      a_sh_stride * ((threadIdx.x % 32) % (16 / (m_block_size_8 ? 2 : 1))) +
      (threadIdx.x % 32) / (16 / (m_block_size_8 ? 2 : 1));
#ifdef MARLIN_MOE_M64
  a_sh_rd += mma_row * a_sh_stride;
#else
  a_sh_rd += 2 * ((threadIdx.x / 32) / tb_n_warps) * b_sh_wr_iters;
#endif

  int b_gl_rd;
  if (threads <= b_sh_stride) {
    b_gl_rd = threadIdx.x;
  } else {
    b_gl_rd =
        b_gl_stride * (threadIdx.x / b_sh_stride) + (threadIdx.x % b_sh_stride);
  }

  b_gl_rd += B_expert_off + b_sh_stride * slice_col;
  b_gl_rd += b_gl_rd_delta_o * slice_row;
  auto b_sh_rd = MARLIN_MMA_THREAD;
  b_sh_rd += b_sh_rd / b_sh_stride * (b_sh_stride * (b_sh_wr_iters - 1));

  int s_gl_rd =
      s_gl_stride * (thread_k_blocks * slice_row + threadIdx.x / s_sh_stride) +
      s_sh_stride * slice_col + threadIdx.x % s_sh_stride;
  auto s_sh_wr = threadIdx.x;
  bool s_sh_wr_pred = threadIdx.x < s_sh_stage;

  int s_sh_rd =
      8 * ((threadIdx.x / 32) % tb_n_warps) + (threadIdx.x % 32) / 4;

  int bias_sh_rd;
  if constexpr (m_block_size_8) {
    bias_sh_rd = 8 * ((threadIdx.x / 32) % tb_n_warps) + (threadIdx.x % 32) / 8;
  } else {
    bias_sh_rd = 8 * ((threadIdx.x / 32) % tb_n_warps) +
                 (threadIdx.x % 32) % 4;
  }

  int bias_sh_wr = threadIdx.x;
  int bias_gl_rd = (thread_n_blocks * 16 / 8) * slice_col + threadIdx.x;

  // Since the computation of this remapping is non-trivial and, due to our main
  // loop unrolls, all shared memory accesses are static, we simply precompute
  // both transformed reads and writes.
  int a_sh_wr_trans[a_sh_wr_iters];
  #pragma unroll
  for (int i = 0; i < a_sh_wr_iters; i++)
    a_sh_wr_trans[i] = transform_a<a_sh_stride>(a_sh_wr_delta * i + a_sh_wr);
  int a_sh_rd_trans[b_sh_wr_iters][MARLIN_MMA_M_BLOCKS];
  #pragma unroll
  for (int i = 0; i < b_sh_wr_iters; i++) {
  #pragma unroll
    for (int j = 0; j < MARLIN_MMA_M_BLOCKS; j++)
      a_sh_rd_trans[i][j] =
          transform_a<a_sh_stride>(2 * i + a_sh_rd_delta_i * j + a_sh_rd);
  }

  // Since B-accesses have non-constant stride they have to be computed at
  // runtime; we break dependencies between subsequent accesses with a tile by
  // maintining multiple pointers (we have enough registers), a tiny
  // optimization.

  // Shared memory storage for global fetch pipelines.
  constexpr int sh_red_size = (2 * thread_n_blocks + 1) * 16 * thread_m_blocks;
  constexpr int sh_b_size = stages * b_sh_stage;
  int4* sh_b = sh_new;
  int4* sh_red = sh_new;

  constexpr int sh_size_b_red_min =
      (sh_red_size < sh_b_size ? sh_red_size : sh_b_size);
  constexpr int sh_size_b_red_max =
      (sh_red_size > sh_b_size ? sh_red_size : sh_b_size);
  constexpr int sh_bias_size = (thread_n_blocks * 16 / 8);
  constexpr int sh_b_red_bias_size =
      sh_size_b_red_max > (sh_size_b_red_min + sh_bias_size)
          ? sh_size_b_red_max
          : (sh_size_b_red_min + sh_bias_size);

  int4* sh_bias = sh_new + sh_size_b_red_min;
  constexpr int sh_s_size = stages * s_sh_stage;
  int4* sh_s = sh_new + sh_b_red_bias_size;
  int4* sh_a = sh_s + sh_s_size;

  // Register storage for double buffer of shared memory reads.
  FragA frag_a[2][MARLIN_MMA_M_BLOCKS];
  I4 frag_b_quant[2];
  FragC frag_c[MARLIN_MMA_M_BLOCKS][4][2];
  FragS frag_s[2][4];
  FragS frag_bias[2][4];

  // Asynchronously fetch the next A, B and s tile from global to the next
  // shared memory pipeline location.
  auto fetch_to_shared = [&](int pipe, int a_off, bool pred = true) {
    if (pred) {
      int4* sh_a_stage = sh_a + moe_block_size * a_sh_stride * pipe;
  #pragma unroll
      for (int i = 0; i < a_sh_wr_iters; i++) {
        int row = a_gl_rd_delta_i / a_gl_stride * i + a_gl_rd_row;
        int64_t sorted_row = 0;
        if (!m_block_size_8 || row < 8)
          sorted_row = sh_rd_block_sorted_ids[row];
        int64_t true_idx =
            sorted_row * a_gl_stride + a_gl_rd_col + a_gl_rd_delta_o * a_off;
        cp_async4_pred(&sh_a_stage[a_sh_wr_trans[i]], &A[true_idx],
                       row < block_num_valid_tokens);
      }

      int4* sh_b_stage = sh_b + b_sh_stage * pipe;
  #pragma unroll
      for (int i = 0; i < MARLIN_B_LOAD_ITERS; i++) {
        constexpr int count = div_ceil(b_sh_stride, threads);
        int b_gl_idx =
            b_gl_rd + (i % count) * threads +
            b_gl_stride * (i / count) * div_ceil(threads, b_sh_stride);

        cp_async4(&sh_b_stage[threads * i + threadIdx.x], &B[b_gl_idx]);
      }

      b_gl_rd += b_gl_rd_delta_o;

      int4* sh_s_stage = sh_s + s_sh_stage * pipe;
      if (s_sh_wr_pred) {
        cp_async4(&sh_s_stage[s_sh_wr], &scales_ptr[s_gl_rd]);
      }
      s_gl_rd += s_gl_stride * thread_k_blocks;
    }
    // Insert a fence even when we are winding down the pipeline to ensure that
    // waiting is also correct at this point.
    cp_async_fence();
  };

  // Wait until the next thread tile has been loaded to shared memory.
  auto wait_for_stage = [&]() {
    // We only have `stages - 2` active fetches since we are double buffering
    // and can only issue the next fetch when it is guaranteed that the previous
    // shared memory load is fully complete (as it may otherwise be
    // overwritten).
    cp_async_wait<stages - 2>();
    sync_tb();
  };

  // Load the next sub-tile from the current location in the shared memory pipe
  // into the current register buffer.
  auto fetch_to_registers = [&](int k, int pipe) {
    int4* sh_a_stage = sh_a + moe_block_size * a_sh_stride * pipe;
  #pragma unroll
    for (int i = 0; i < MARLIN_MMA_M_BLOCKS; i++)
      ldsm<m_block_size_8 ? 2 : 4>(
          frag_a[k % 2][i], &sh_a_stage[a_sh_rd_trans[k % b_sh_wr_iters][i]]);
    int4* sh_b_stage = sh_b + b_sh_stage * pipe;

    // One pass: as a plain statement nvcc schedules this load differently.
  #pragma unroll
    for (int i = 0; i < 1; i++) {
      frag_b_quant[k % 2] = *reinterpret_cast<I4*>(
          &sh_b_stage[b_sh_stride * (k % b_sh_wr_iters) + b_sh_rd]);
    }
  };

  auto fetch_scales_to_registers = [&](int k, int full_pipe) {
    int pipe = full_pipe % stages;
    auto warp_id = MARLIN_MMA_THREAD / 32;
    int warp_row = warp_id / tb_n_warps;

    int k_blocks = b_sh_wr_iters * warp_row + k % b_sh_wr_iters;

    int4* sh_s_stage = sh_s + s_sh_stage * pipe;

    reinterpret_cast<int2*>(&frag_s[k % 2])[0] = reinterpret_cast<int2*>(
        sh_s_stage)[s_sh_rd + k_blocks * (2 * s_sh_stride)];
  };

  // Since multiple threadblocks may process parts of the same column slice, we
  // finally have to globally reduce over the results. As the striped
  // partitioning minimizes the number of such reductions and our outputs are
  // usually rather small, we perform this reduction serially in L2 cache.
  auto global_reduce_fp16 = [&](bool first = false, bool last = false) {
    // We are very careful here to reduce directly in the output buffer to
    // maximize L2 cache utilization in this step. To do this, we write out
    // results in FP16 (but still reduce with FP32 compute).
    constexpr int active_threads = MARLIN_MMA_ACTIVE_THREADS;
    bool is_th_active = threadIdx.x < active_threads;
    if (!is_th_active) {
      return;
    }

    int c_gl_stride = prob_n / 8;
    int c_gl_wr_delta_o = 8 * c_gl_stride;
#ifdef MARLIN_MOE_M64
    int c_gl_wr_delta_i = 4 * tb_n_warps;
#else
    int c_gl_wr_delta_i = 4 * (active_threads / 32);
#endif
    int c_gl_wr;
    if constexpr (m_block_size_8) {
      c_gl_wr = c_gl_stride * ((threadIdx.x % 4) * 2) + 4 * (threadIdx.x / 32) +
                (threadIdx.x % 32) / 8;
      c_gl_wr += (2 * thread_n_blocks) * slice_col;
    } else {
      c_gl_wr = c_gl_stride * (MARLIN_MMA_ROW((threadIdx.x % 32) / 4)) +
                4 * (MARLIN_MMA_THREAD / 32) + threadIdx.x % 4;
      c_gl_wr += (2 * thread_n_blocks) * slice_col;
    }
    constexpr int c_sh_wr_delta = active_threads;
    int c_sh_wr = threadIdx.x;

    if (!first) {

  #pragma unroll
      for (int i = 0; i < (m_block_size_8 ? 2 : MARLIN_MMA_M_BLOCKS * 4); i++) {
        int c_idx;
        if constexpr (m_block_size_8)
          c_idx = c_gl_wr + i * c_gl_stride +
                  (threadIdx.x % 8) / 4 * c_gl_wr_delta_i;
        else
          c_idx =
              c_gl_wr + c_gl_wr_delta_o * (i / 2) + c_gl_wr_delta_i * (i % 2);
        if (c_idx / c_gl_stride < block_num_valid_tokens) {
          int64_t sorted_row = sh_block_sorted_ids[c_idx / c_gl_stride];
          int64_t true_idx = sorted_row * c_gl_stride + c_idx % c_gl_stride;
          sh_red[c_sh_wr + c_sh_wr_delta * i] = C[true_idx];
        }
      }
    }

  #pragma unroll
    for (int i = 0; i < (m_block_size_8 ? 2 : MARLIN_MMA_M_BLOCKS * 4); i++) {
      if (!first) {
        int4 tmp = sh_red[c_sh_wr + i * c_sh_wr_delta];
        nv_bfloat16* c_red_f16 = reinterpret_cast<nv_bfloat16*>(&tmp);
  #pragma unroll
        for (int j = 0; j < 2 * 4; j++) {
          int delta = 0;
          if constexpr (m_block_size_8) {
            delta = j % 2 == 1 ? -2 : 0;
          }
          reinterpret_cast<float*>(
              &frag_c)[4 * 2 * 4 * (i / 4) + 4 * j + (i % 4) +
                       delta] += Bf16::num2float(c_red_f16[j]);
        }
      }
      if (!last) {
        nv_bfloat16 c_f16[8];
  #pragma unroll
        for (int j = 0; j < 2 * 4; j++) {
          int delta = 0;
          if constexpr (m_block_size_8) {
            delta = j % 2 == 1 ? -2 : 0;
          }
          c_f16[j] = Bf16::float2num(reinterpret_cast<float*>(
              &frag_c)[4 * 2 * 4 * (i / 4) + 4 * j + (i % 4) +
                       delta]);
        }

        int c_idx;
        if constexpr (m_block_size_8)
          c_idx = c_gl_wr + i * c_gl_stride +
                  (threadIdx.x % 8) / 4 * c_gl_wr_delta_i;
        else
          c_idx =
              c_gl_wr + c_gl_wr_delta_o * (i / 2) + c_gl_wr_delta_i * (i % 2);
        if (c_idx / c_gl_stride < block_num_valid_tokens) {
          int64_t sorted_row = sh_block_sorted_ids[c_idx / c_gl_stride];
          int64_t true_idx = sorted_row * c_gl_stride + c_idx % c_gl_stride;
          C[true_idx] = *reinterpret_cast<int4*>(c_f16);
        }
      }
    }
  };

  // Globally reduce over threadblocks that compute the same column block.
  // We use a tmp C buffer to reduce in full fp32 precision.
  auto global_reduce_fp32 = [&](bool first = false, bool last = false) {
    constexpr int tb_m = thread_m_blocks * 16;
    constexpr int tb_n = thread_n_blocks * 16;

    constexpr int c_size = tb_m * tb_n * sizeof(float) / 16;

    constexpr int active_threads = MARLIN_MMA_ACTIVE_THREADS;
    bool is_th_active = threadIdx.x < active_threads;

    constexpr int num_floats = MARLIN_MMA_M_BLOCKS * 4 * 2 * 4;
    constexpr int th_size = num_floats * sizeof(float) / 16;

    int c_cur_offset = locks_off * c_size;

    if (!is_th_active) {
      return;
    }

    if (!first) {
      float* frag_c_ptr = reinterpret_cast<float*>(&frag_c);
  #pragma unroll
      for (int k = 0; k < th_size; k++) {
        if constexpr (m_block_size_8) {
          if (k % 2) continue;
        } else {
          if (MARLIN_MMA_ROW(k / 8 * 16 + (threadIdx.x % 32) / 4) >= block_num_valid_tokens)
            continue;
        }

        sh_red[threadIdx.x] =
            C_tmp[c_cur_offset + active_threads * k + threadIdx.x];

        float* sh_c_ptr = reinterpret_cast<float*>(&sh_red[threadIdx.x]);
  #pragma unroll
        for (int f = 0; f < 4; f++) {
          frag_c_ptr[k * 4 + f] += sh_c_ptr[f];
        }
      }
    }

    if (!last) {
      int4* frag_c_ptr = reinterpret_cast<int4*>(&frag_c);
  #pragma unroll
      for (int k = 0; k < th_size; k++) {
        if constexpr (m_block_size_8) {
          if (k % 2) continue;
        } else {
          if (MARLIN_MMA_ROW(k / 8 * 16 + (threadIdx.x % 32) / 4) >= block_num_valid_tokens)
            continue;
        }

        C_tmp[c_cur_offset + active_threads * k + threadIdx.x] = frag_c_ptr[k];
      }
    }
  };

  // Write out the reduce final result in the correct layout. We only actually
  // reshuffle matrix fragments in this step, the reduction above is performed
  // in fragment layout.
  auto write_result = [&](bool last) {
    int c_gl_stride = prob_n / 8;
    constexpr int c_sh_stride = 2 * thread_n_blocks + 1;
    int c_gl_wr_delta = c_gl_stride * (threads / (2 * thread_n_blocks));
    constexpr int c_sh_rd_delta =
        c_sh_stride * (threads / (2 * thread_n_blocks));

    int c_gl_wr = c_gl_stride * (threadIdx.x / (2 * thread_n_blocks)) +
                  (threadIdx.x % (2 * thread_n_blocks));
    c_gl_wr += (2 * thread_n_blocks) * slice_col;
    int c_sh_wr;
    if constexpr (m_block_size_8) {
      c_sh_wr = (8 * c_sh_stride) * ((threadIdx.x % 32) % 4 * 2) +
                (threadIdx.x % 32) / 4;
      c_sh_wr += 64 * (threadIdx.x / 32);
    } else {
      c_sh_wr =
          (4 * c_sh_stride) * (MARLIN_MMA_ROW((threadIdx.x % 32) / 4)) + (threadIdx.x % 32) % 4;
      c_sh_wr += 32 * (MARLIN_MMA_THREAD / 32);
    }

    int c_sh_rd = c_sh_stride * (threadIdx.x / (2 * thread_n_blocks)) +
                  (threadIdx.x % (2 * thread_n_blocks));

    const int half_n = prob_n / 2;
    const int warp_col =
        slice_col * (16 * thread_n_blocks) + 64 * (MARLIN_MMA_THREAD / 32);
    float global_scale_gate_f32 = 1.0f;
    float global_scale_up_f32 = 1.0f;
    if (!mul_topk_weights) {
      const float2 gs =
          reinterpret_cast<const float2*>(global_scale_ptr)[expert_id];
      global_scale_gate_f32 = gs.x;
      global_scale_up_f32 = gs.y;
    }

    // We first reorder in shared memory to guarantee the most efficient final
    // global write patterns
    auto write = [&](int idx, float c0, float c1, int group, int pair,
                     int out_col) {
      if (!mul_topk_weights) {
        if constexpr (fuse_swiglu) {
          if constexpr (m_block_size_8) {
            const float gs = ((threadIdx.x >> 2) & 1)
                                 ? global_scale_up_f32
                                 : global_scale_gate_f32;
            c0 *= gs;
            c1 *= gs;
          } else {
            c0 *= global_scale_gate_f32;
            c1 *= global_scale_up_f32;
          }
        } else {
          const float gs = (out_col < half_n) ? global_scale_gate_f32
                                              : global_scale_up_f32;
          c0 *= gs;
          c1 *= gs;
        }
      }

      nv_bfloat162 res =
          Bf16::nums2num2(Bf16::float2num(c0), Bf16::float2num(c1));

      if (has_bias && last) {
        nv_bfloat162 tmp_bias;
        if constexpr (m_block_size_8) {
          // Each lane needs only one BF16 half of this bias pair. Index it in
          // shared memory so the lane-dependent address never takes a stack slot.
          static_assert(sh_red_size <= sh_b_size);
          const auto* bias = reinterpret_cast<const nv_bfloat16*>(
              &sh_bias[bias_sh_rd + 4 * group]);
          tmp_bias = Bf16::num2num2(bias[2 * pair + ((threadIdx.x >> 2) & 1)]);
        } else {
          tmp_bias = frag_bias[group][pair][0];
        }
        res = __hadd2(res, tmp_bias);
      }

      if constexpr (m_block_size_8) {
        ((nv_bfloat16*)sh_red)[idx] = res.x;
        ((nv_bfloat16*)sh_red)[idx + 8 * c_sh_stride] = res.y;
      } else {
        ((nv_bfloat162*)sh_red)[idx] = res;
      }
    };

    if (MARLIN_MMA_WRITER) {
  #pragma unroll
      for (int i = 0; i < MARLIN_MMA_M_BLOCKS; i++) {
  #pragma unroll
        for (int j = 0; j < 4; j++) {
          const int out_col = warp_col + 16 * j;
          if constexpr (m_block_size_8) {
            int wr = c_sh_wr + 16 * j;
            write(wr, frag_c[i][j][0][0], frag_c[i][j][0][1],
                  j / 2, 2 * (j % 2) + 0, out_col);
            write(wr + 8, frag_c[i][j][0][2], frag_c[i][j][0][3],
                  j / 2, 2 * (j % 2) + 1, out_col);
          } else {
            int wr = c_sh_wr + 8 * j;
            write(wr + (4 * c_sh_stride) * 0 + 0, frag_c[i][j][0][0],
                  frag_c[i][j][0][1],
                  j / 2, 2 * (j % 2) + 0, out_col);
            write(wr + (4 * c_sh_stride) * 8 + 0, frag_c[i][j][0][2],
                  frag_c[i][j][0][3],
                  j / 2, 2 * (j % 2) + 0, out_col);
            write(wr + (4 * c_sh_stride) * 0 + 4, frag_c[i][j][1][0],
                  frag_c[i][j][1][1],
                  j / 2, 2 * (j % 2) + 1, out_col);
            write(wr + (4 * c_sh_stride) * 8 + 4, frag_c[i][j][1][2],
                  frag_c[i][j][1][3],
                  j / 2, 2 * (j % 2) + 1, out_col);
          }
        }
        c_sh_wr += 16 * (4 * c_sh_stride);
      }
    }
    sync_tb();

    if constexpr (fuse_swiglu) {
      constexpr int vectors = moe_block_size * thread_n_blocks;
      for (int v = threadIdx.x; v < vectors; v += threads) {
        const int row = v / thread_n_blocks;
        const int out_vec = v % thread_n_blocks;
        if (row < block_num_valid_tokens) {
          const int src = row * c_sh_stride + 2 * out_vec;
          int4 result;
          #pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int4 inputs = sh_red[src + i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 gu = __bfloat1622float2(
                  reinterpret_cast<const nv_bfloat162*>(&inputs)[j]);
              const float act = has_caps
                  ? sm80_moe::softcapped_swiglu_scalar(gu.x, gu.y, gate_cap, up_cap)
                  : (gu.x / (1.0f + expf(-gu.x))) * gu.y;
              reinterpret_cast<nv_bfloat16*>(&result)[4 * i + j] =
                  __float2bfloat16_rn(act);
            }
          }
          const int64_t sorted_row = sh_block_sorted_ids[row];
          C[sorted_row * (prob_n / 16) + slice_col * thread_n_blocks + out_vec] = result;
        }
      }
    } else {
    #pragma unroll
      for (int i = 0;
           i < div_ceil(moe_block_size, threads / (2 * thread_n_blocks));
           i++) {
        int row = m_block_size_8
            ? (threads * i + threadIdx.x) / (2 * thread_n_blocks)
            : c_gl_wr / c_gl_stride;
        if (row < block_num_valid_tokens) {
          int64_t sorted_row = sh_block_sorted_ids[row];
          int col = m_block_size_8
              ? 2 * thread_n_blocks * slice_col + threadIdx.x % (2 * thread_n_blocks)
              : c_gl_wr % c_gl_stride;
          int64_t true_idx = sorted_row * c_gl_stride + col;
          nv_bfloat162 topk_weight_score;
          if (mul_topk_weights) topk_weight_score = sh_block_topk_weights[row];
          if ((!zero_lock_dp && use_atomic_add && slice_count > 1) ||
              mul_topk_weights) {
            nv_bfloat162* C_half2 = reinterpret_cast<nv_bfloat162*>(&C[true_idx]);
            nv_bfloat162* sh_red_half2 =
                reinterpret_cast<nv_bfloat162*>(&sh_red[c_sh_rd]);
            if (mul_topk_weights) {
    #pragma unroll
              for (int a = 0; a < 4; a++) {
                sh_red_half2[a] = __hmul2(sh_red_half2[a], topk_weight_score);
              }
            }

            if constexpr (!zero_lock_dp) {
              if (use_atomic_add && slice_count > 1) {
    #pragma unroll
                for (int a = 0; a < 4; a++) {
                  atomicAdd(&C_half2[a], sh_red_half2[a]);
                }
              } else {
                C[true_idx] = *reinterpret_cast<int4*>(sh_red_half2);
              }
            } else {
              C[true_idx] = *reinterpret_cast<int4*>(sh_red_half2);
            }
          } else {
            C[true_idx] = sh_red[c_sh_rd];
          }
          c_gl_wr += c_gl_wr_delta;
          c_sh_rd += c_sh_rd_delta;
        }
      }
    }
    sync_tb();
  };

  // Start global fetch and register load pipelines.
  auto start_pipes = [&]() {

  #pragma unroll
    for (int i = 0; i < stages - 1; i++) {
      fetch_to_shared(i, i, i < slice_iters);
    }

    zero_accums(frag_c);
    wait_for_stage();
    fetch_to_registers(0, 0);
    fetch_scales_to_registers(0, 0);
    a_gl_rd_col += a_gl_rd_delta_o * (stages - 1);
  };
  if (slice_iters) {
    start_pipes();
  }

  // Main loop.
  while (slice_iters) {
    // We unroll over both the global fetch and the register load pipeline to
    // ensure all shared memory accesses are static. Note that both pipelines
    // have even length meaning that the next iteration will always start at
    // index 0.

  #pragma unroll
    for (int pipe = 0; pipe < stages;) {
  #pragma unroll
      for (int k = 0; k < b_sh_wr_iters; k++) {
        fetch_to_registers(k + 1, pipe % stages);
        fetch_scales_to_registers(k + 1, pipe);
        if (k == b_sh_wr_iters - 2) {
          fetch_to_shared((pipe + stages - 1) % stages, pipe,
                          slice_iters >= stages);
          pipe++;
          wait_for_stage();
        }

        matmul_nvfp4<m_block_size_8>(k % 2, frag_a, frag_b_quant, frag_s,
                                     frag_c);
      }
      slice_iters--;
      if (slice_iters == 0) {
        break;
      }
    }

    a_gl_rd_col += a_gl_rd_delta_o * stages;

    // Process results and, if necessary, proceed to the next column slice.
    // While this pattern may not be the most readable, other ways of writing
    // the loop seemed to noticeably worse performance after compilation.
    if (slice_iters == 0) {
      cp_async_wait<0>();
      bool last = zero_lock_dp ? true : (slice_idx == slice_count - 1);
      if constexpr (MARLIN_MMA_THREADS / b_sh_stride >= 2) {
        thread_block_reduce<MARLIN_MMA_THREADS, b_sh_stride, m_block_size_8>(
            sh_red, frag_c);
      } else {
        // Single-K-warp configs (e.g. k64_n256_t128, k64_n64_t32) skip the
        // shared-memory reduction, but still need a barrier before write_result
        // reuses sh_red (which aliases sh_b).
        sync_tb();
      }

      if (has_bias && last) {
        __syncthreads();
        cp_async4_pred(&sh_bias[bias_sh_wr], &b_bias_ptr[bias_gl_rd],
                       threadIdx.x < 16 * thread_n_blocks / 8);
        cp_async_fence();
      }

      if constexpr (!zero_lock_dp) {
        if (slice_count > 1 && !use_atomic_add) {
          // only globally reduce if there is more than one block in a slice
          barrier_acquire(&locks[locks_off], slice_idx);
          if (fuse_swiglu || use_fp32_reduce) {
            global_reduce_fp32(slice_idx == 0, last);
          } else {
            global_reduce_fp16(slice_idx == 0, last);
          }
          barrier_release(&locks[locks_off], last);
        }
      }

      if (has_bias && last) {
        cp_async_wait<0>();
        __syncthreads();
        if constexpr (!m_block_size_8) {
          reinterpret_cast<int4*>(&frag_bias)[0] = sh_bias[bias_sh_rd];
          reinterpret_cast<int4*>(&frag_bias)[1] = sh_bias[bias_sh_rd + 4];
          __syncthreads();
        }
      }

      if constexpr (zero_lock_dp) {
        write_result(true);
      } else {
        if (use_atomic_add && slice_count > 1 && slice_idx != 0)
          wait_negative_and_add(&locks[locks_off]);
        if (last || use_atomic_add)
          // only the last block in a slice actually writes the result
          write_result(last);
      }
      slice_row = 0;
      if constexpr (!zero_lock_dp) {
        if (!in_part2) {
          slice_col_par++;
        } else {
          slice_col_par++;
          slice_col++;
        }
      }
      init_slice();

      if (slice_iters) {
        a_gl_rd_col =
            a_gl_rd_delta_o * slice_row + threadIdx.x % a_gl_rd_delta_o;
        b_gl_rd = B_expert_off + b_gl_stride * (threadIdx.x / b_sh_stride) +
                  (threadIdx.x % b_sh_stride);
        b_gl_rd += b_sh_stride * slice_col + b_gl_rd_delta_o * slice_row;

        bias_gl_rd = (thread_n_blocks * 16 / 8) * slice_col + threadIdx.x;
        s_gl_rd = s_gl_stride * (thread_k_blocks * slice_row +
                                 threadIdx.x / s_sh_stride) +
                  s_sh_stride * slice_col + threadIdx.x % s_sh_stride;
        start_pipes();
      }
    }
  }
}

#undef MARLIN_MMA_THREADS
#undef MARLIN_MMA_THREAD
#undef MARLIN_MMA_ROW
#undef MARLIN_MMA_M_BLOCKS
#undef MARLIN_MMA_ACTIVE_THREADS
#undef MARLIN_MMA_WRITER
#undef MARLIN_B_LOAD_ITERS

}  // namespace MARLIN_NAMESPACE_NAME
