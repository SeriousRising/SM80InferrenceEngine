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

// SM80 MXFP8 weight repack, UE8M0 scale permutation, and E=128/K=8 deterministic
// MoE token alignment kernels for Inkling-2-Mini (Unit I4).
//
// Layout compatibility:
// - marlin_repack_mxfp8 matches vLLM gptq_marlin_repack (num_bits=8, is_a_8bit=false)
//   reading row-major [E, size_n, size_k] F8_E4M3 weights directly as uint32_t
//   [E, size_n, size_k / 4] with zero intermediate transpose. Dynamic smem = 8,192 B.
// - marlin_mxfp8_process_scales matches vLLM marlin_permute_scales(group_size=32) +
//   mxfp8_marlin_process_scales ([0, 2, 1, 3] interleave) on raw uint8_t UE8M0 scales.
// - marlin_moe_align{8,16,32}_e128_k8 align up to 1024 tokens across 128 experts
//   in one 256-thread CTA with an exclusive prefix per expert across passes.
#include "marlin.cuh"
#include "../marlin_moe_fast/kernel.h"
#include <cstdint>

extern "C" __global__ void marlin_repack_mxfp8(
    const uint32_t* __restrict__ input, uint32_t* __restrict__ output,
    int size_k, int size_n, int input_expert_stride,
    int output_expert_stride) {
  constexpr int pack_factor = 4;  // 4 FP8 bytes per uint32_t
  constexpr int target_tile_n_size = 64;
  constexpr int target_tile_k_size = 16;
  constexpr int repack_stages = 8;
  constexpr int tile_ints = target_tile_k_size / pack_factor;  // 4
  constexpr int stage_n_threads = target_tile_n_size / 4;      // 16
  constexpr int stage_k_threads = tile_ints;                   // 4
  constexpr int stage_size = stage_k_threads * stage_n_threads;  // 64 int4s = 1024 B

  input += static_cast<int64_t>(blockIdx.y) * static_cast<int64_t>(input_expert_stride);
  output += static_cast<int64_t>(blockIdx.y) * static_cast<int64_t>(output_expert_stride);
  const int k_tiles = size_k / target_tile_k_size;
  const int n_tiles = size_n / target_tile_n_size;
  const int block_k_tiles = marlin::div_ceil(k_tiles, gridDim.x);
  const int start_k_tile = blockIdx.x * block_k_tiles;
  if (start_k_tile >= k_tiles) return;
  const int finish_k_tile = min(start_k_tile + block_k_tiles, k_tiles);

  auto wait_for_stage = [&]() {
    marlin::cp_async_wait<repack_stages - 2>();
    __syncthreads();
  };

  extern __shared__ int4 sh[];
  int4* sh_pipe_ptr = sh;

  auto fetch_to_shared = [&](int pipe, int k_tile_id, int n_tile_id) {
    if (n_tile_id >= n_tiles) {
      marlin::cp_async_fence();
      return;
    }
    const int first_n = n_tile_id * target_tile_n_size;
    int4* sh_ptr = sh_pipe_ptr + stage_size * pipe;
    if (threadIdx.x < stage_size) {
      const int k_id = threadIdx.x / stage_n_threads;
      const int n_id = threadIdx.x % stage_n_threads;
      const int first_k = k_tile_id * target_tile_k_size;
      const int first_k_packed = first_k / pack_factor;
      uint32_t* target = reinterpret_cast<uint32_t*>(
          &sh_ptr[k_id * stage_n_threads + n_id]);
      const int64_t row_words = static_cast<int64_t>(size_k / pack_factor);
#pragma unroll
      for (int lane = 0; lane < 4; ++lane) {
        const int n = first_n + n_id * 4 + lane;
        const uint32_t* source =
            input + static_cast<int64_t>(n) * row_words + first_k_packed + k_id;
        marlin::cp_async1_ca_pred(target + lane, source);
      }
    }
    marlin::cp_async_fence();
  };

  auto repack_tile = [&](int pipe, int k_tile_id, int n_tile_id) {
    if (n_tile_id >= n_tiles) return;
    const int warp_id = threadIdx.x / 32;
    const int th_id = threadIdx.x % 32;
    if (warp_id >= 4) return;

    const int tc_col = th_id / 4;
    const int tc_row = (th_id % 4) * 2;
    constexpr int tc_offsets[4] = {0, 1, 8, 9};
    const int cur_n = warp_id * 16 + tc_col;
    constexpr int sh_stride = target_tile_n_size;
    int4* sh_stage_ptr = sh_pipe_ptr + stage_size * pipe;
    const uint32_t* sh_stage_int_ptr =
        reinterpret_cast<const uint32_t*>(sh_stage_ptr);
    uint32_t vals[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int cur_elem = tc_row + tc_offsets[i];
      const int cur_int = cur_elem / pack_factor;
      const int cur_pos = cur_elem % pack_factor;
      const uint32_t* words = sh_stage_int_ptr + cur_n + sh_stride * cur_int;
      vals[i] = (words[0] >> (cur_pos * 8)) & 0xffu;
      vals[4 + i] = (words[8] >> (cur_pos * 8)) & 0xffu;
    }

    constexpr int tile_size =
        target_tile_k_size * target_tile_n_size / pack_factor;  // 256 uint32_t
    const int64_t out_offset =
        static_cast<int64_t>(k_tile_id * n_tiles + n_tile_id) * tile_size;
    // Matches dequant<nv_bfloat162, kFE4M3fn>:
    //   Out2 (frag_b[0]) = (byte0, byte2) = (vals[0], vals[1])
    //   Out1 (frag_b[1]) = (byte1, byte3) = (vals[2], vals[3])
    constexpr int pack_idx[4] = {0, 2, 1, 3};
    uint32_t res1 = 0;
    uint32_t res2 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int ii = pack_idx[i];
      res1 |= vals[ii] << (i * 8);
      res2 |= vals[4 + ii] << (i * 8);
    }
    output[out_offset + th_id * 8 + warp_id * 2 + 0] = res1;
    output[out_offset + th_id * 8 + warp_id * 2 + 1] = res2;
  };

  for (int k_tile_id = start_k_tile; k_tile_id < finish_k_tile; ++k_tile_id) {
    int n_tile_id = 0;
#pragma unroll
    for (int pipe = 0; pipe < repack_stages - 1; ++pipe) {
      fetch_to_shared(pipe, k_tile_id, n_tile_id + pipe);
    }
    wait_for_stage();

    while (n_tile_id < n_tiles) {
#pragma unroll
      for (int pipe = 0; pipe < repack_stages; ++pipe) {
        fetch_to_shared((pipe + repack_stages - 1) % repack_stages, k_tile_id,
                        n_tile_id + pipe + repack_stages - 1);
        repack_tile(pipe, k_tile_id, n_tile_id + pipe);
        wait_for_stage();
      }
      n_tile_id += repack_stages;
    }
  }
}

// Permutes row-major [E, size_n, groups] UE8M0 scales into Marlin's SM80
// [E, groups, size_n] scale layout for dequant_fp8_scales<nv_bfloat162, kFE8M0fnu>:
// transpose (N, G) -> (G, N), 8x8 transpose within each 64-value block, and
// [0, 2, 1, 3] interleave within each 4-byte group. No exponent bias shift is
// needed because MarlinDevice runs dequant_skip_flop=false for (kFE4M3fn, kFE8M0fnu).
// Grid: (cdiv(groups * size_n, 256), E, 1), Block: (256, 1, 1), 0 smem.
extern "C" __global__ void marlin_mxfp8_process_scales(
    const uint8_t* __restrict__ input, uint8_t* __restrict__ output,
    int groups, int size_n) {
  const int64_t expert_stride =
      static_cast<int64_t>(groups) * static_cast<int64_t>(size_n);
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
      static_cast<int64_t>(threadIdx.x);
  const int64_t expert = static_cast<int64_t>(blockIdx.y);
  if (index >= expert_stride) return;

  // Transpose the 8x8 block after swapping the two low column bits
  // ([0, 2, 1, 3]). Only the six in-block bits participate.
  const int local = static_cast<int>(index & 63);
  const int col = (local & 4) | ((local & 1) << 1) | ((local & 2) >> 1);
  const int64_t src_flat = (index & ~int64_t{63}) + (local >> 3) + 8 * col;
  const int64_t src_g = src_flat / size_n;
  const int64_t src_n = src_flat % size_n;
  output[expert * expert_stride + index] =
      input[expert * expert_stride + src_n * static_cast<int64_t>(groups) +
            src_g];
}

extern "C" __global__ void marlin_moe_align8_e128_k8(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  sm80_moe::marlin_moe_align_e128_k8_impl<8, 1024>(topk_ids, sorted_token_ids, expert_ids,
      total_tokens_post_pad, tokens, max_num_tokens_padded, max_num_m_blocks);
}

extern "C" __global__ void marlin_moe_align16_e128_k8(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  sm80_moe::marlin_moe_align_e128_k8_impl<16, 1024>(topk_ids, sorted_token_ids, expert_ids,
      total_tokens_post_pad, tokens, max_num_tokens_padded, max_num_m_blocks);
}

extern "C" __global__ void marlin_moe_align32_e128_k8(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  sm80_moe::marlin_moe_align_e128_k8_impl<32, 1024>(topk_ids, sorted_token_ids, expert_ids,
      total_tokens_post_pad, tokens, max_num_tokens_padded, max_num_m_blocks);
}

#ifdef __CUDACC__
// Keep the legacy capacity ABI. Callers provision the full padded output.
extern "C" __global__ void __launch_bounds__(1024)
marlin_moe_align8_fast_e128_k8(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  if (tokens < 0 || tokens > 1024 || blockDim.x != 1024) __trap();
  sm80_moe::marlin_moe_align_fast_e128_k8_impl<8, 8>(
      topk_ids, sorted_token_ids, expert_ids, total_tokens_post_pad, tokens);
}

extern "C" __global__ void __launch_bounds__(1024)
marlin_moe_align16_fast_e128_k8(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  if (tokens < 0 || tokens > 1024 || blockDim.x != 1024) __trap();
  sm80_moe::marlin_moe_align_fast_e128_k8_impl<16, 8>(
      topk_ids, sorted_token_ids, expert_ids, total_tokens_post_pad, tokens);
}

extern "C" __global__ void __launch_bounds__(1024)
marlin_moe_align32_fast_e128_k8(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  if (tokens < 0 || tokens > 1024 || blockDim.x != 1024) __trap();
  sm80_moe::marlin_moe_align_fast_e128_k8_impl<32, 8>(
      topk_ids, sorted_token_ids, expert_ids, total_tokens_post_pad, tokens);
}

extern "C" __global__ void __launch_bounds__(1024)
marlin_moe_align64_fast_e128_k8(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  if (tokens < 0 || tokens > 1024 || blockDim.x != 1024 ||
      max_num_tokens_padded < 0 || max_num_m_blocks < 0) __trap();
  sm80_moe::marlin_moe_align_fast_e128_k8_impl<64, 8, true>(
      topk_ids, sorted_token_ids, expert_ids, total_tokens_post_pad, tokens,
      max_num_tokens_padded, max_num_m_blocks);
}
#endif
