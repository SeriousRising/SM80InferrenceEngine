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

// Load-time weight repack of the dense, stock MoE and fast MoE kernels, and the
// NVFP4 scale conversion of the two MoE ones. Ported from vLLM
// a5a30471ff2bb7f0824f2da10e358af98d304472,
// csrc/libtorch_stable/quantization/marlin/gptq_marlin_repack.cu and
// vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py.
#pragma once

#include "marlin_moe_common.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace MARLIN_NAMESPACE_NAME {

// Repack weights into Marlin's 16x64 tiles. `fetch(target, first_k_packed,
// k_id, first_n, n_id)` starts the copy of packed word `first_k_packed + k_id`
// of the four columns at `first_n + n_id * 4` to shared memory. `Index` is
// unsigned in the dense kernels and int in the MoE ones: the machine code of
// the two differs.
template <int num_bits, typename Index, typename Fetch>
__device__ inline void marlin_repack_tiles(uint32_t* __restrict__ out_ptr,
                                           int size_k, int size_n,
                                           Fetch fetch) {
  constexpr int pack_factor = 32 / num_bits;

  int k_tiles = size_k / tile_k_size;
  int n_tiles = size_n / tile_n_size;
  int block_k_tiles = div_ceil(k_tiles, gridDim.x);

  Index start_k_tile = blockIdx.x * block_k_tiles;
  if (start_k_tile >= k_tiles) {
    return;
  }

  int finish_k_tile = min(start_k_tile + block_k_tiles, k_tiles);

  // Wait until the next thread tile has been loaded to shared memory.
  auto wait_for_stage = [&]() {
    // We only have `stages - 2` active fetches since we are double buffering
    // and can only issue the next fetch when it is guaranteed that the previous
    // shared memory load is fully complete (as it may otherwise be
    // overwritten).
    cp_async_wait<repack_stages - 2>();
    __syncthreads();
  };

  extern __shared__ int4 sh[];

  int4* sh_pipe_ptr = sh;

  constexpr int tile_ints = tile_k_size / pack_factor;

  constexpr int stage_n_threads = tile_n_size / 4;
  constexpr int stage_k_threads = tile_ints;
  constexpr int stage_size = stage_k_threads * stage_n_threads;

  auto fetch_to_shared = [&](int pipe, int k_tile_id, int n_tile_id) {
    if (n_tile_id >= n_tiles) {
      cp_async_fence();
      return;
    }

    int first_n = n_tile_id * tile_n_size;

    int4* sh_ptr = sh_pipe_ptr + stage_size * pipe;

    if (threadIdx.x < stage_size) {
      Index k_id = threadIdx.x / stage_n_threads;
      Index n_id = threadIdx.x % stage_n_threads;

      int first_k = k_tile_id * tile_k_size;
      int first_k_packed = first_k / pack_factor;

      fetch(&sh_ptr[k_id * stage_n_threads + n_id], first_k_packed, k_id,
            first_n, n_id);
    }

    cp_async_fence();
  };

  auto repack_tile = [&](int pipe, int k_tile_id, int n_tile_id) {
    if (n_tile_id >= n_tiles) {
      return;
    }

    Index warp_id = threadIdx.x / 32;
    Index th_id = threadIdx.x % 32;

    if (warp_id >= 4) {
      return;
    }

    int tc_col = th_id / 4;
    int tc_row = (th_id % 4) * 2;

    constexpr int tc_offsets[4] = {0, 1, 8, 9};

    int cur_n = warp_id * 16 + tc_col;

    constexpr int sh_stride = tile_n_size;
    constexpr uint32_t mask = (1 << num_bits) - 1;

    int4* sh_stage_ptr = sh_pipe_ptr + stage_size * pipe;
    uint32_t* sh_stage_int_ptr = reinterpret_cast<uint32_t*>(sh_stage_ptr);

    uint32_t vals[8];

    uint32_t b1_vals[tile_ints];
    uint32_t b2_vals[tile_ints];

#pragma unroll
    for (int i = 0; i < tile_ints; i++) {
      b1_vals[i] = sh_stage_int_ptr[cur_n + sh_stride * i];
      b2_vals[i] = sh_stage_int_ptr[cur_n + 8 + sh_stride * i];
    }

#pragma unroll
    for (int i = 0; i < 4; i++) {
      int cur_elem = tc_row + tc_offsets[i];
      int cur_int = cur_elem / pack_factor;
      int cur_pos = cur_elem % pack_factor;

      vals[i] = (b1_vals[cur_int] >> (cur_pos * num_bits)) & mask;
      vals[4 + i] = (b2_vals[cur_int] >> (cur_pos * num_bits)) & mask;
    }

    constexpr int tile_size = tile_k_size * tile_n_size / pack_factor;
    int out_offset = (k_tile_id * n_tiles + n_tile_id) * tile_size;

    // Result of:
    // https://github.com/NVIDIA/FasterTransformer/blob/main/src/fastertransformer/cutlass_extensions/include/cutlass_extensions/interleaved_numeric_conversion.h
    if constexpr (num_bits == 4) {
      int pack_idx[8] = {0, 2, 4, 6, 1, 3, 5, 7};

      uint32_t res = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        res |= vals[pack_idx[i]] << (i * 4);
      }

      out_ptr[out_offset + th_id * 4 + warp_id] = res;

    } else {
      constexpr int pack_idx[4] = {0, 2, 1, 3};

      uint32_t res1 = 0;
      uint32_t res2 = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int ii = pack_idx[i];
        res1 |= vals[ii] << (i * 8);
        res2 |= vals[4 + ii] << (i * 8);
      }

      out_ptr[out_offset + th_id * 8 + (warp_id * 2) + 0] = res1;
      out_ptr[out_offset + th_id * 8 + (warp_id * 2) + 1] = res2;
    }
  };

  for (int k_tile_id = start_k_tile; k_tile_id < finish_k_tile; k_tile_id++) {
    int n_tile_id = 0;

#pragma unroll
    for (int pipe = 0; pipe < repack_stages - 1; pipe++) {
      fetch_to_shared(pipe, k_tile_id, n_tile_id + pipe);
    }
    wait_for_stage();

    while (n_tile_id < n_tiles) {
#pragma unroll
      for (int pipe = 0; pipe < repack_stages; pipe++) {
        fetch_to_shared((pipe + repack_stages - 1) % repack_stages, k_tile_id,
                        n_tile_id + pipe + repack_stages - 1);
        repack_tile(pipe, k_tile_id, n_tile_id + pipe);
        wait_for_stage();
      }
      n_tile_id += repack_stages;
    }
  }
}

__device__ inline float sm80_fp8_to_bf16_float(uint8_t byte) {
  __nv_fp8_e4m3 value;
  value.__x = byte;
  return __bfloat162float(__float2bfloat16(static_cast<float>(value)));
}

__device__ inline float sm80_nvfp4_scale_factor(
    const uint32_t* __restrict__ max_scaled) {
  const float max_value = __uint_as_float(*max_scaled);
  if (max_value > 0.0f && max_value < 448.0f * 128.0f)
    return exp2f(floorf(log2f(448.0f * 128.0f / max_value)));
  return 1.0f;
}

// nvfp4_marlin_process_scales for one FP8 scale.
__device__ inline uint8_t sm80_nvfp4_process_scale(
    uint8_t byte, const uint32_t* __restrict__ max_scaled) {
  float value = sm80_fp8_to_bf16_float(byte);
  const float scale_factor = sm80_nvfp4_scale_factor(max_scaled);
  if (scale_factor > 1.0f) value *= scale_factor;
  half processed = __float2half_rn(value);
  processed = __hmul(processed, __float2half_rn(128.0f));
  if (__half2float(processed) < 2.0f) processed = __float2half_rn(0.0f);
  return static_cast<uint8_t>((__half_as_ushort(processed) >> 7) & 0xff);
}

}  // namespace MARLIN_NAMESPACE_NAME
