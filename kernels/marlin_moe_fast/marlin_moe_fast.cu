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

// Unit P11: SM80 BF16/NVFP4 Marlin MoE fast kernel set.
// Shares the exact repacked weights, scales, global scales, locks, and C_tmp
// buffers produced by kernels/marlin_moe/repack.cu, adding:
//  1. Contiguous expert-grouped part1 tile scheduling per CTA (reuses A rows in
//     L1/L2 across N-tiles of the same MoE block).
//  2. Guarded update_next_moe_block_data (skips read_moe_block_data + 3 block
//     barriers when par_id == block_id).
//  3. Expanded SM80 3-stage and 4-stage tile instantiations (including N=256
//     and single-K-warp t128 without shared-memory thread_block_reduce).
#define MARLIN_NAMESPACE_NAME marlin_moe_fast_wna16
#include "kernel.h"
#include "marlin_template.h"

MARLIN_NVFP4_FAST_ENTRY(marlin_nvfp4_fast_m8_k64_n128_t128_s3, 128, 8, 4, 3)
MARLIN_NVFP4_FAST_ENTRY(marlin_nvfp4_fast_m8_k128_n128_t256_s3, 256, 8, 8, 3)
MARLIN_NVFP4_FAST_ENTRY(marlin_nvfp4_fast_m8_k128_n64_t128_s3, 128, 4, 8, 3)
MARLIN_NVFP4_FAST_ENTRY(marlin_nvfp4_fast_m8_k64_n256_t256_s3, 256, 16, 4, 3)
MARLIN_NVFP4_FAST_ENTRY(marlin_nvfp4_fast_m8_k64_n256_t128_s3, 128, 16, 4, 3)
MARLIN_NVFP4_FAST_ENTRY(marlin_nvfp4_fast_m8_k64_n128_t128_s4, 128, 8, 4, 4)
MARLIN_NVFP4_FAST_ENTRY(marlin_nvfp4_fast_m8_k128_n128_t256_s4, 256, 8, 8, 4)
MARLIN_NVFP4_FAST_M16_ENTRY(marlin_nvfp4_fast_m16_k64_n256_t128_s3, 128, 16, 4, 3)
MARLIN_NVFP4_FAST_M16_ENTRY(marlin_nvfp4_fast_m16_k64_n128_t128_s3, 128, 8, 4, 3)
MARLIN_NVFP4_TILE_M(marlin_nvfp4_fast_m32_k64_n128_t128_s3, 128, 2, 8, 4, false, 3, false)
MARLIN_NVFP4_TILE_M(marlin_nvfp4_fast_m32_k64_n256_t128_s3, 128, 2, 16, 4, false, 3, false)

MARLIN_NVFP4_TILE(marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu, 128, 16, 4, true, 3, true)
MARLIN_NVFP4_TILE(marlin_nvfp4_fast_m8_k64_n128_t128_s3_swiglu, 128, 8, 4, true, 3, true)
MARLIN_NVFP4_TILE(marlin_nvfp4_fast_m16_k64_n128_t128_s3_swiglu, 128, 8, 4, false, 3, true)
MARLIN_NVFP4_TILE(marlin_nvfp4_fast_m16_k64_n256_t128_s3_swiglu, 128, 16, 4, false, 3, true)
MARLIN_NVFP4_TILE_M(marlin_nvfp4_fast_m32_k64_n128_t128_s3_swiglu, 128, 2, 8, 4, false, 3, true)
MARLIN_NVFP4_TILE_M(marlin_nvfp4_fast_m32_k64_n256_t128_s3_swiglu, 128, 2, 16, 4, false, 3, true)

// Wave D1 (Q41): Persistent zero-lock data-parallel m8 Tensor-Core tiles
// (zero Stream-K spin-locks, zero C_tmp global traffic, zero thread_block_reduce).
MARLIN_NVFP4_DP_TILE(marlin_nvfp4_fast_m8_k64_n128_t64_s3, 64, 8, 4, true, 3, false)
MARLIN_NVFP4_DP_TILE(marlin_nvfp4_fast_m8_k64_n128_t64_s3_swiglu, 64, 8, 4, true, 3, true)
MARLIN_NVFP4_DP_TILE(marlin_nvfp4_fast_m8_k64_n64_t32_s3, 32, 4, 4, true, 3, false)
MARLIN_NVFP4_DP_TILE(marlin_nvfp4_fast_m8_k64_n64_t32_s3_swiglu, 32, 4, 4, true, 3, true)
// Wave v16 (Neon A9): 2-K-warp zero-lock DP m8 tile for W13 (K=128 -> 2x fewer K-tiles, 4 CTAs/SM).
MARLIN_NVFP4_DP_TILE(marlin_nvfp4_fast_m8_k128_n128_t128_s3_dp_swiglu, 128, 8, 8, true, 3, true)

#define MARLIN_MOE_M64
#include "marlin_template.h"
#undef MARLIN_MOE_M64

MARLIN_NVFP4_TILE_M(marlin_nvfp4_fast_m64_k64_n128_t128_s3, 128, 4, 8, 4, false, 3, false)
MARLIN_NVFP4_TILE_M(marlin_nvfp4_fast_m64_k64_n256_t256_s3, 256, 4, 16, 4, false, 3, false)
MARLIN_NVFP4_TILE_M(marlin_nvfp4_fast_m64_k64_n128_t128_s3_swiglu, 128, 4, 8, 4, false, 3, true)
MARLIN_NVFP4_TILE_M(marlin_nvfp4_fast_m64_k64_n256_t256_s3_swiglu, 256, 4, 16, 4, false, 3, true)

// Wave Q13: Load-time half-interleaved NVFP4 W13 weight and scale repack for
// fused uncapped SiLU-and-mul (`--qwen-moe-fused-swiglu`). Maps logical output
// column `n` in `[0, size_n)` to source column `src_n` in `[gate_0..half-1 | up_0..half-1]`
// so adjacent output columns form `(gate_j, up_j)` pairs consumed by `fuse_swiglu`.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace {

__device__ inline float sm80_fast_fp8_to_bf16_float(uint8_t byte) {
  __nv_fp8_e4m3 value;
  value.__x = byte;
  return __bfloat162float(__float2bfloat16(static_cast<float>(value)));
}

__device__ inline float sm80_fast_nvfp4_scale_factor(
    const uint32_t* __restrict__ max_scaled) {
  const float max_value = __uint_as_float(*max_scaled);
  if (max_value > 0.0f && max_value < 448.0f * 128.0f)
    return exp2f(floorf(log2f(448.0f * 128.0f / max_value)));
  return 1.0f;
}

}  // namespace

extern "C" __global__ void marlin_repack_nvfp4_interleaved(
    const uint32_t* __restrict__ input, uint32_t* __restrict__ output,
    int size_k, int size_n, int input_expert_stride,
    int output_expert_stride) {
  if (size_n & 1) return;
  constexpr int pack_factor = 8;
  constexpr int target_tile_n_size = 64;
  constexpr int target_tile_k_size = 16;
  constexpr int repack_stages = 8;
  constexpr int tile_ints = 2;
  constexpr int stage_n_threads = 16;
  constexpr int stage_k_threads = tile_ints;
  constexpr int stage_size = stage_k_threads * stage_n_threads;

  input += static_cast<int64_t>(blockIdx.y) * input_expert_stride;
  output += static_cast<int64_t>(blockIdx.y) * output_expert_stride;
  const int k_tiles = size_k / target_tile_k_size;
  const int n_tiles = size_n / target_tile_n_size;
  const int block_k_tiles = marlin_moe_fast_wna16::div_ceil(k_tiles, gridDim.x);
  const int start_k_tile = blockIdx.x * block_k_tiles;
  if (start_k_tile >= k_tiles) return;
  const int finish_k_tile = min(start_k_tile + block_k_tiles, k_tiles);

  auto wait_for_stage = [&]() {
    marlin_moe_fast_wna16::cp_async_wait<repack_stages - 2>();
    __syncthreads();
  };

  extern __shared__ int4 sh[];
  int4* sh_pipe_ptr = sh;

  auto fetch_to_shared = [&](int pipe, int k_tile_id, int n_tile_id) {
    if (n_tile_id >= n_tiles) {
      marlin_moe_fast_wna16::cp_async_fence();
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
#pragma unroll
      for (int lane = 0; lane < 4; ++lane) {
        const int n = first_n + n_id * 4 + lane;
        const int src_n = (n & 1) ? ((size_n >> 1) + (n >> 1)) : (n >> 1);
        const uint32_t* source =
            input + static_cast<int64_t>(src_n) * (size_k / pack_factor) +
            first_k_packed + k_id;
        marlin_moe_fast_wna16::cp_async1_ca_pred(target + lane, source);
      }
    }
    marlin_moe_fast_wna16::cp_async_fence();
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
    uint32_t b1_vals[tile_ints];
    uint32_t b2_vals[tile_ints];

#pragma unroll
    for (int i = 0; i < tile_ints; ++i) {
      b1_vals[i] = sh_stage_int_ptr[cur_n + sh_stride * i];
      b2_vals[i] = sh_stage_int_ptr[cur_n + 8 + sh_stride * i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int cur_elem = tc_row + tc_offsets[i];
      const int cur_int = cur_elem / pack_factor;
      const int cur_pos = cur_elem % pack_factor;
      const uint32_t b1_word = cur_int ? b1_vals[1] : b1_vals[0];
      const uint32_t b2_word = cur_int ? b2_vals[1] : b2_vals[0];
      vals[i] = (b1_word >> (cur_pos * 4)) & 0xf;
      vals[4 + i] = (b2_word >> (cur_pos * 4)) & 0xf;
    }

    constexpr int tile_size =
        target_tile_k_size * target_tile_n_size / pack_factor;
    const int out_offset = (k_tile_id * n_tiles + n_tile_id) * tile_size;
    constexpr int pack_idx[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    uint32_t result = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) result |= vals[pack_idx[i]] << (i * 4);
    output[out_offset + th_id * 4 + warp_id] = result;
  };

  for (int k_tile_id = start_k_tile; k_tile_id < finish_k_tile; ++k_tile_id) {
    int n_tile_id = 0;
#pragma unroll
    for (int pipe = 0; pipe < repack_stages - 1; ++pipe)
      fetch_to_shared(pipe, k_tile_id, n_tile_id + pipe);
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

extern "C" __global__ void marlin_nvfp4_process_scales_interleaved(
    const uint8_t* __restrict__ input, uint8_t* __restrict__ output,
    const uint32_t* __restrict__ max_scaled, int groups, int size_n) {
  if (size_n & 1) return;
  const int expert_stride = groups * size_n;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int expert = blockIdx.y;
  if (index >= expert_stride) return;

  // Same 8x8 transpose + [0,2,1,3] interleave as marlin_nvfp4_process_scales,
  // with half-interleaved source column lookup matching marlin_repack_nvfp4_interleaved.
  const int lane4 = index & 3;
  const int permuted_index = (index & ~3) | ((lane4 & 1) << 1) | ((lane4 & 2) >> 1);
  const int group = permuted_index / size_n;
  const int within = permuted_index % size_n;
  const int local = within % 64;
  const int scale_perm = (local / 8) + 8 * (local % 8);
  const int source_group = within / 64;
  const int source_within = source_group * 64 + scale_perm;
  const int source_n = source_within % size_n;
  const int source_flat = group * size_n + source_within;
  const int source_group_row = source_flat / size_n;
  const int src_n =
      (source_n & 1) ? ((size_n >> 1) + (source_n >> 1)) : (source_n >> 1);
  const uint8_t byte =
      input[static_cast<int64_t>(expert) * expert_stride +
            static_cast<int64_t>(src_n) * groups + source_group_row];

  float value = sm80_fast_fp8_to_bf16_float(byte);
  const float scale_factor = sm80_fast_nvfp4_scale_factor(max_scaled);
  if (scale_factor > 1.0f) value *= scale_factor;
  half processed = __float2half_rn(value);
  processed = __hmul(processed, __float2half_rn(128.0f));
  if (__half2float(processed) < 2.0f) processed = __float2half_rn(0.0f);
  output[static_cast<int64_t>(expert) * expert_stride + index] =
      static_cast<uint8_t>((__half_as_ushort(processed) >> 7) & 0xff);
}
