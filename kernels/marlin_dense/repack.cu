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
// csrc/libtorch_stable/quantization/marlin/gptq_marlin_repack.cu and
// vllm/model_executor/layers/quantization/utils/marlin_utils.py
// (`get_scale_perms`, `marlin_permute_scales` with group_size -1).
//
// The executor's W8A16 weights are signed int8, row-major [N, K], with
// one FP32 scale per output row (symmetric, values in [-127, 127]).
// The load-time conversion to Marlin's layout is two steps, matching
// upstream's GPTQ pipeline byte for byte:
//   1. `marlin_dense_pack_u8` transposes and packs to uint32
//      [K / 4, N_padded], four consecutive K elements per word (lowest
//      byte = lowest K), each byte biased by +128 (uint8b128). Columns
//      at or beyond N are filled with the zero weight (byte 128).
//   2. `marlin_dense_repack_u8` is upstream's gptq_marlin_repack kernel
//      for num_bits 8, is_a_8bit false, unchanged.
// Scales are converted FP32 -> BF16 and permuted by
// `marlin_dense_permute_scales`; padded columns get scale 0.
#include "marlin.cuh"
#include <cuda_bf16.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float bf16_pair_max(uint32_t bits) {
  return fmaxf(fabsf(__uint_as_float(bits << 16)),
               fabsf(__uint_as_float(bits & 0xffff0000u)));
}

__device__ __forceinline__ int8_t quantize_bf16_value(float value, float scale) {
  const float rounded = rintf(__fdiv_rn(value, scale));
  return isnan(rounded)
      ? 0
      : static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rounded)));
}

__device__ __forceinline__ uint32_t quantize_bf16_pair(uint32_t bits, float scale) {
  const uint8_t lo = quantize_bf16_value(__uint_as_float(bits << 16), scale);
  const uint8_t hi =
      quantize_bf16_value(__uint_as_float(bits & 0xffff0000u), scale);
  return lo | (static_cast<uint32_t>(hi) << 8);
}

}  // namespace

extern "C" __global__ __launch_bounds__(128) void marlin_dense_quantize_bf16_rows(
    const uint16_t* __restrict__ input, int8_t* __restrict__ output_q,
    float* __restrict__ output_scales, int size_n, int size_k) {
  if (size_n <= 0 || size_k <= 0) return;
  const unsigned n = blockIdx.x;
  if (n >= static_cast<unsigned>(size_n)) return;
  const size_t row_offset = static_cast<size_t>(n) * size_k;
  const uint16_t* row = input + row_offset;
  int8_t* row_q = output_q + row_offset;
  const bool vector_load = size_k % 8 == 0 &&
                           reinterpret_cast<uintptr_t>(row) % 16 == 0;
  const uint4* row_vectors = reinterpret_cast<const uint4*>(row);
  const unsigned width = size_k;
  const unsigned tid = threadIdx.x;
  float maximum = 0.0f;

  if (vector_load) {
    for (unsigned k = tid; k < width / 8; k += 128) {
      const uint4 bits = row_vectors[k];
      maximum = fmaxf(maximum, bf16_pair_max(bits.x));
      maximum = fmaxf(maximum, bf16_pair_max(bits.y));
      maximum = fmaxf(maximum, bf16_pair_max(bits.z));
      maximum = fmaxf(maximum, bf16_pair_max(bits.w));
    }
  } else {
    for (unsigned k = tid; k < width; k += 128) {
      maximum = fmaxf(maximum, fabsf(__uint_as_float(uint32_t{row[k]} << 16)));
    }
  }

  __shared__ float warp_max[4];
  for (int delta = 16; delta > 0; delta /= 2) {
    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, delta));
  }
  if (tid % 32 == 0) warp_max[tid / 32] = maximum;
  __syncthreads();

  maximum = fmaxf(fmaxf(warp_max[0], warp_max[1]),
                  fmaxf(warp_max[2], warp_max[3]));
  const float scale = __fdiv_rn(fmaxf(maximum, 1e-8f), 127.0f);
  if (tid == 0) output_scales[n] = scale;

  if (vector_load) {
    const bool vector_store = reinterpret_cast<uintptr_t>(row_q) % 8 == 0;
    for (unsigned k = tid; k < width / 8; k += 128) {
      const uint4 bits = row_vectors[k];
      const uint2 quantized = make_uint2(
          quantize_bf16_pair(bits.x, scale) | (quantize_bf16_pair(bits.y, scale) << 16),
          quantize_bf16_pair(bits.z, scale) | (quantize_bf16_pair(bits.w, scale) << 16));
      if (vector_store) {
        reinterpret_cast<uint2*>(row_q)[k] = quantized;
      } else {
        uint8_t* bytes = reinterpret_cast<uint8_t*>(row_q) + k * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          bytes[i] = quantized.x >> (8 * i);
          bytes[i + 4] = quantized.y >> (8 * i);
        }
      }
    }
  } else {
    for (unsigned k = tid; k < width; k += 128) {
      row_q[k] = quantize_bf16_value(__uint_as_float(uint32_t{row[k]} << 16), scale);
    }
  }
}

extern "C" __global__ void marlin_dense_pack_u8(
    const int8_t* __restrict__ input, uint32_t* __restrict__ output,
    int size_n, int size_k, int size_n_padded) {
  const int words_k = size_k / 4;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= words_k * size_n_padded) return;
  const int n = index % size_n_padded;
  const int word_k = index / size_n_padded;
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    uint32_t byte = 128;
    if (n < size_n) {
      byte = static_cast<uint32_t>(
          static_cast<int>(input[n * size_k + word_k * 4 + i]) + 128);
    }
    packed |= byte << (i * 8);
  }
  output[index] = packed;
}

extern "C" __global__ void marlin_dense_permute_scales(
    const float* __restrict__ input, uint16_t* __restrict__ output,
    int size_n, int size_n_padded) {
  // upstream get_scale_perms()[1]
  constexpr int scale_perm_single[32] = {
      0, 1, 8, 9, 16, 17, 24, 25, 2,  3,  10, 11, 18, 19, 26, 27,
      4, 5, 12, 13, 20, 21, 28, 29, 6,  7,  14, 15, 22, 23, 30, 31};
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= size_n_padded) return;
  const int source = (index / 32) * 32 + scale_perm_single[index % 32];
  const float value = source < size_n ? input[source] : 0.0f;
  output[index] = __bfloat16_as_ushort(__float2bfloat16(value));
}

extern "C" __global__ void marlin_zero_i32(int32_t* values, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) values[index] = 0;
}

namespace marlin {

template <int const num_threads, int const num_bits, bool is_a_8bit>
__device__ inline void gptq_marlin_repack_kernel(
    uint32_t const* __restrict__ b_q_weight_ptr, uint32_t* __restrict__ out_ptr,
    int size_k, int size_n) {
  constexpr int pack_factor = 32 / num_bits;

  constexpr int target_tile_n_size = tile_n_size / (is_a_8bit ? 2 : 1);
  constexpr int target_tile_k_size = tile_k_size * (is_a_8bit ? 2 : 1);
  int k_tiles = size_k / target_tile_k_size;
  int n_tiles = size_n / target_tile_n_size;
  int block_k_tiles = div_ceil(k_tiles, gridDim.x);

  auto start_k_tile = blockIdx.x * block_k_tiles;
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

  constexpr int tile_ints = target_tile_k_size / pack_factor;

  constexpr int stage_n_threads = target_tile_n_size / 4;
  constexpr int stage_k_threads = tile_ints;
  constexpr int stage_size = stage_k_threads * stage_n_threads;

  auto fetch_to_shared = [&](int pipe, int k_tile_id, int n_tile_id) {
    if (n_tile_id >= n_tiles) {
      cp_async_fence();
      return;
    }

    int first_n = n_tile_id * target_tile_n_size;

    int4* sh_ptr = sh_pipe_ptr + stage_size * pipe;

    if (threadIdx.x < stage_size) {
      auto k_id = threadIdx.x / stage_n_threads;
      auto n_id = threadIdx.x % stage_n_threads;

      int first_k = k_tile_id * target_tile_k_size;
      int first_k_packed = first_k / pack_factor;

      cp_async4(&sh_ptr[k_id * stage_n_threads + n_id],
                reinterpret_cast<int4 const*>(
                    &(b_q_weight_ptr[(first_k_packed + k_id) * size_n +
                                     first_n + (n_id * 4)])));
    }

    cp_async_fence();
  };

  auto repack_tile = [&](int pipe, int k_tile_id, int n_tile_id) {
    if (n_tile_id >= n_tiles) {
      return;
    }

    auto warp_id = threadIdx.x / 32;
    auto th_id = threadIdx.x % 32;

    if (warp_id >= 4) {
      return;
    }

    int tc_col = th_id / 4;
    int tc_row = (th_id % 4) * (is_a_8bit ? 4 : 2);

    constexpr int tc_offsets[4] = {0, 1, 8, 9};

    int cur_n = (warp_id / (is_a_8bit ? 2 : 1)) * 16 + tc_col;

    constexpr int sh_stride = target_tile_n_size;
    constexpr uint32_t mask = (1 << num_bits) - 1;

    int4* sh_stage_ptr = sh_pipe_ptr + stage_size * pipe;
    uint32_t* sh_stage_int_ptr = reinterpret_cast<uint32_t*>(sh_stage_ptr);

    uint32_t vals[8];

    uint32_t b1_vals[tile_ints];
    uint32_t b2_vals[tile_ints];

#pragma unroll
    for (int i = 0; i < tile_ints; i++) {
      if constexpr (is_a_8bit) {
        b1_vals[i] =
            sh_stage_int_ptr[cur_n + sh_stride * i + (warp_id % 2) * 8];
      } else {
        b1_vals[i] = sh_stage_int_ptr[cur_n + sh_stride * i];
        b2_vals[i] = sh_stage_int_ptr[cur_n + 8 + sh_stride * i];
      }
    }

#pragma unroll
    for (int i = 0; i < 4; i++) {
      int cur_elem = tc_row + (is_a_8bit ? i : tc_offsets[i]);
      int cur_int = cur_elem / pack_factor;
      int cur_pos = cur_elem % pack_factor;

      vals[i] = (b1_vals[cur_int] >> (cur_pos * num_bits)) & mask;
      if constexpr (is_a_8bit)
        vals[4 + i] =
            (b1_vals[cur_int + tile_ints / 2] >> (cur_pos * num_bits)) & mask;
      else
        vals[4 + i] = (b2_vals[cur_int] >> (cur_pos * num_bits)) & mask;
    }

    constexpr int tile_size =
        target_tile_k_size * target_tile_n_size / pack_factor;
    int out_offset = (k_tile_id * n_tiles + n_tile_id) * tile_size;

    // Result of:
    // https://github.com/NVIDIA/FasterTransformer/blob/main/src/fastertransformer/cutlass_extensions/include/cutlass_extensions/interleaved_numeric_conversion.h
    if constexpr (!is_a_8bit && num_bits == 4) {
      int pack_idx[8] = {0, 2, 4, 6, 1, 3, 5, 7};

      uint32_t res = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        res |= vals[pack_idx[i]] << (i * 4);
      }

      out_ptr[out_offset + th_id * 4 + warp_id] = res;

    } else if constexpr (is_a_8bit && num_bits == 4) {
      int pack_idx[8] = {0, 4, 1, 5, 2, 6, 3, 7};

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
        const int ii = is_a_8bit ? i : pack_idx[i];
        res1 |= vals[ii] << (i * 8);
        res2 |= vals[4 + ii] << (i * 8);
      }

      out_ptr[out_offset + th_id * 8 + (warp_id * 2) + 0] = res1;
      out_ptr[out_offset + th_id * 8 + (warp_id * 2) + 1] = res2;
    }
  };

  auto start_pipes = [&](int k_tile_id, int n_tile_id) {
#pragma unroll
    for (int pipe = 0; pipe < repack_stages - 1; pipe++) {
      fetch_to_shared(pipe, k_tile_id, n_tile_id + pipe);
    }

    wait_for_stage();
  };
#pragma unroll
  for (int k_tile_id = start_k_tile; k_tile_id < finish_k_tile; k_tile_id++) {
    int n_tile_id = 0;

    start_pipes(k_tile_id, n_tile_id);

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
}  // namespace marlin

// Upstream launches this with one block per SM and repack_threads
// threads; the executor mirrors that. size_n is the padded N.
extern "C" __global__ void marlin_dense_repack_u8(
    const uint32_t* __restrict__ input, uint32_t* __restrict__ output,
    int size_k, int size_n) {
  marlin::gptq_marlin_repack_kernel<marlin::repack_threads, 8, false>(
      input, output, size_k, size_n);
}
