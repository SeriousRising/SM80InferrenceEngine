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

// Ported from vLLM a5a30471ff2bb7f0824f2da10e358af98d304472:
// csrc/libtorch_stable/quantization/marlin/gptq_marlin_repack.cu,
// csrc/libtorch_stable/moe/moe_align_sum_kernels.cu, and
// vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py.
// The repack gathers four original row-major weight words instead of reading
// a temporary int32 transpose. Scale processing follows the Python exactly,
// including BF16/FP16 rounding and the shared scale-factor compensation.
#include "marlin.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

extern "C" __global__ void marlin_repack_nvfp4(
    const uint32_t* __restrict__ input, uint32_t* __restrict__ output,
    int size_k, int size_n, int input_expert_stride,
    int output_expert_stride) {
  constexpr int pack_factor = 8;
  constexpr int target_tile_n_size = 64;
  constexpr int target_tile_k_size = 16;
  constexpr int repack_stages = 8;
  constexpr int tile_ints = 2;
  constexpr int stage_n_threads = 16;
  constexpr int stage_k_threads = tile_ints;
  constexpr int stage_size = stage_k_threads * stage_n_threads;

  input += blockIdx.y * input_expert_stride;
  output += blockIdx.y * output_expert_stride;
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
#pragma unroll
      for (int lane = 0; lane < 4; ++lane) {
        const int n = first_n + n_id * 4 + lane;
        const uint32_t* source =
            input + n * (size_k / pack_factor) + first_k_packed + k_id;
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
      vals[i] = (b1_vals[cur_int] >> (cur_pos * 4)) & 0xf;
      vals[4 + i] = (b2_vals[cur_int] >> (cur_pos * 4)) & 0xf;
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

extern "C" __global__ void marlin_zero_i32(int32_t* values, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) values[index] = 0;
}

__device__ inline float sm80_fp8_to_bf16_float(uint8_t byte) {
  __nv_fp8_e4m3 value;
  value.__x = byte;
  return __bfloat162float(__float2bfloat16(static_cast<float>(value)));
}

extern "C" __global__ void marlin_nvfp4_scale_reduce(
    const uint8_t* __restrict__ scales, uint32_t* __restrict__ max_scaled,
    int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const float scaled = sm80_fp8_to_bf16_float(scales[index]) * 128.0f;
  if (scaled > 0.0f)
    atomicMax(max_scaled, __float_as_uint(scaled));
}

__device__ inline float sm80_nvfp4_scale_factor(
    const uint32_t* __restrict__ max_scaled) {
  const float max_value = __uint_as_float(*max_scaled);
  if (max_value > 0.0f && max_value < 448.0f * 128.0f)
    return exp2f(floorf(log2f(448.0f * 128.0f / max_value)));
  return 1.0f;
}

extern "C" __global__ void marlin_nvfp4_process_scales(
    const uint8_t* __restrict__ input, uint8_t* __restrict__ output,
    const uint32_t* __restrict__ max_scaled, int groups, int size_n) {
  const int expert_stride = groups * size_n;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int expert = blockIdx.y;
  if (index >= expert_stride) return;

  // nvfp4_marlin_process_scales reorders each four-element group [0,2,1,3]
  // after marlin_permute_scales' 8x8 transpose within each 64-value group.
  constexpr int interleave[4] = {0, 2, 1, 3};
  const int permuted_index = (index & ~3) + interleave[index & 3];
  const int group = permuted_index / size_n;
  const int within = permuted_index % size_n;
  const int local = within % 64;
  const int scale_perm = (local / 8) + 8 * (local % 8);
  const int source_group = within / 64;
  const int source_within = source_group * 64 + scale_perm;
  const int source_n = source_within % size_n;
  const int source_flat = group * size_n + source_within;
  const int source_group_row = source_flat / size_n;
  const uint8_t byte = input[expert * expert_stride +
                             source_n * groups + source_group_row];

  float value = sm80_fp8_to_bf16_float(byte);
  const float scale_factor = sm80_nvfp4_scale_factor(max_scaled);
  if (scale_factor > 1.0f) value *= scale_factor;
  half processed = __float2half_rn(value);
  processed = __hmul(processed, __float2half_rn(128.0f));
  if (__half2float(processed) < 2.0f) processed = __float2half_rn(0.0f);
  output[expert * expert_stride + index] =
      static_cast<uint8_t>((__half_as_ushort(processed) >> 7) & 0xff);
}

extern "C" __global__ void marlin_nvfp4_process_global_scales(
    const float* __restrict__ input, float* __restrict__ output,
    const uint32_t* __restrict__ max_scaled, int experts, int input_stride) {
  const int expert = blockIdx.x * blockDim.x + threadIdx.x;
  if (expert >= experts) return;
  const float scale_factor = sm80_nvfp4_scale_factor(max_scaled);
  output[expert] = input[expert * input_stride] * exp2f(119.0f) / scale_factor;
}

extern "C" __global__ void marlin_moe_align8(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  constexpr int experts = 512;
  constexpr int topk = 10;
  constexpr int block_size = 8;
  __shared__ int counts[experts];
  __shared__ int offsets[experts + 1];
  __shared__ int cursors[experts];
  const int pairs = tokens * topk;
  for (int expert = threadIdx.x; expert < experts; expert += blockDim.x)
    counts[expert] = 0;
  __syncthreads();
  for (int pair = threadIdx.x; pair < pairs; pair += blockDim.x) {
    const int expert = topk_ids[pair];
    if (expert >= 0 && expert < experts) atomicAdd(&counts[expert], 1);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    offsets[0] = 0;
    for (int expert = 0; expert < experts; ++expert) {
      offsets[expert + 1] = offsets[expert] +
          ((counts[expert] + block_size - 1) / block_size) * block_size;
      cursors[expert] = offsets[expert];
    }
    for (int index = 0; index < max_num_tokens_padded; ++index)
      sorted_token_ids[index] = pairs;
    for (int index = 0; index < max_num_m_blocks; ++index) expert_ids[index] = -1;
    for (int expert = 0; expert < experts; ++expert) {
      for (int index = offsets[expert]; index < offsets[expert + 1];
           index += block_size)
        expert_ids[index / block_size] = expert;
    }
    for (int pair = 0; pair < pairs; ++pair) {
      const int expert = topk_ids[pair];
      if (expert >= 0 && expert < experts)
        sorted_token_ids[cursors[expert]++] = pair;
    }
    *total_tokens_post_pad = offsets[experts];
  }
}
