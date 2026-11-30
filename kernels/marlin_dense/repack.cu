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

__device__ __forceinline__ void dequant_u8b128_word_bf16x2(
    uint32_t q, float scale_f32, uint32_t& lo_bf16x2, uint32_t& hi_bf16x2) {
  // Byte layout from repack.cu (pack_idx = {0, 2, 1, 3}, tc_offsets = {0, 1, 8, 9}):
  //   byte 0 -> k = tc_row + 0, byte 2 -> k = tc_row + 1  (lo pair)
  //   byte 1 -> k = tc_row + 8, byte 3 -> k = tc_row + 9  (hi pair)
  // int8 in [-127, 127] * BF16 scale is exact in FP32 (8+8=16 <= 24 mantissa bits),
  // so __floats2bfloat162_rn matches BF16 round-to-nearest-even to 0 ULP.
  const float f0 =
      static_cast<float>(static_cast<int>(q & 0xffu) - 128) * scale_f32;
  const float f1 =
      static_cast<float>(static_cast<int>((q >> 16) & 0xffu) - 128) * scale_f32;
  const float f2 =
      static_cast<float>(static_cast<int>((q >> 8) & 0xffu) - 128) * scale_f32;
  const float f3 =
      static_cast<float>(static_cast<int>((q >> 24) & 0xffu) - 128) * scale_f32;
  const nv_bfloat162 p0 = __floats2bfloat162_rn(f0, f1);
  const nv_bfloat162 p1 = __floats2bfloat162_rn(f2, f3);
  lo_bf16x2 = *reinterpret_cast<const uint32_t*>(&p0);
  hi_bf16x2 = *reinterpret_cast<const uint32_t*>(&p1);
}

}  // namespace

#ifndef MARLIN_BUILD_W4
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

#endif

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

#ifndef MARLIN_BUILD_W4
// Upstream launches this with one block per SM and repack_threads
// threads; the executor mirrors that. size_n is the padded N.
extern "C" __global__ void marlin_dense_repack_u8(
    const uint32_t* __restrict__ input, uint32_t* __restrict__ output,
    int size_k, int size_n) {
  marlin::gptq_marlin_repack_kernel<marlin::repack_threads, 8, false>(
      input, output, size_k, size_n);
}

// Wave P1a: Vectorized SM80 Marlin W8A16 -> row-major [size_n, size_k] BF16
// dequantizer for prefill cuBLASLt dispatch.
//
// Grid: (size_n_padded / 64, div_ceil(size_k, 64), 1), Block: (128, 1, 1).
// Each CTA processes one 64-column N-tile x up to four 16-row K-tiles (64 K).
// Each of the 4 warps loads one 16x64 Marlin tile via two coalesced 512-byte
// warp loads (uint4), transposes the 4x4 column/K-word group in-warp via
// 4 butterfly __shfl_xor_sync instructions, dequantizes uint8b128 * BF16 scale
// to 0-ULP BF16, stages into bank-conflict-free XOR-swizzled 8 KiB smem, and
// all 128 threads write coalesced 128-byte rows to [size_n, size_k].
extern "C" __global__ __launch_bounds__(128, 4) void marlin_dense_dequant_bf16_cuda(
    const uint32_t* __restrict__ b_q_weight,
    const uint16_t* __restrict__ scales,
    uint16_t* __restrict__ output,
    int size_n,
    int size_k,
    int size_n_padded) {
  if (size_n <= 0 || size_k <= 0 || size_n_padded < size_n ||
      (size_k % 16) != 0 || (size_n_padded % 64) != 0) {
    return;
  }
  const int n_tiles = size_n_padded / 64;
  const int k_tiles = size_k / 16;
  const int n_tile = static_cast<int>(blockIdx.x);
  const int k_chunk = static_cast<int>(blockIdx.y);
  const int k_tile_base = k_chunk * 4;
  if (n_tile >= n_tiles || k_tile_base >= k_tiles) {
    return;
  }
  const int valid_k_tiles =
      (k_tiles - k_tile_base) < 4 ? (k_tiles - k_tile_base) : 4;
  const int n_base = n_tile * 64;

  __shared__ uint4 sh_out[64][8];
  __shared__ float sh_scales[64];

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 64) {
    // Exact involution inverse of scale_perm_single within each 32-col block.
    const int perm_local =
        (tid & 32) | ((tid & 6) << 2) | ((tid & 24) >> 2) | (tid & 1);
    sh_scales[tid] = __uint_as_float(
        static_cast<uint32_t>(scales[n_base + perm_local]) << 16);
  }
  __syncthreads();

  const int warp_id = tid / 32;
  const int lane = tid % 32;
  if (warp_id < valid_k_tiles) {
    const int kt = k_tile_base + warp_id;
    const uint4* b_i4 = reinterpret_cast<const uint4*>(b_q_weight);
    const size_t tile_i4_base =
        (static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) +
         static_cast<size_t>(n_tile)) *
        64;
    const int r = (lane >> 1) & 3;
    const int b0 = r & 1;
    const int b1 = (r >> 1) & 1;
    const int sg = lane & 1;
    const int lane_tc_base = lane >> 3;

#pragma unroll
    for (int half_pass = 0; half_pass < 2; ++half_pass) {
      const uint4 v = b_i4[tile_i4_base + half_pass * 32 + lane];
      // Pass 1 (XOR 2): transpose bit 0 of (c, r).
      const uint32_t s0 = b0 ? v.x : v.y;
      const uint32_t s1 = b0 ? v.z : v.w;
      const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2);
      const uint32_t r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
      const uint32_t p0 = b0 ? r0 : v.x;
      const uint32_t p1 = b0 ? v.y : r0;
      const uint32_t p2 = b0 ? r1 : v.z;
      const uint32_t p3 = b0 ? v.w : r1;

      // Pass 2 (XOR 4): transpose bit 1 of (c, r).
      const uint32_t u0 = b1 ? p0 : p2;
      const uint32_t u1 = b1 ? p1 : p3;
      const uint32_t q0 = __shfl_xor_sync(0xffffffffu, u0, 4);
      const uint32_t q1 = __shfl_xor_sync(0xffffffffu, u1, 4);
      const uint32_t k0 = b1 ? q0 : p0;
      const uint32_t k1 = b1 ? q1 : p1;
      const uint32_t k2 = b1 ? p2 : q0;
      const uint32_t k3 = b1 ? p3 : q1;

      const int tc_col = lane_tc_base + half_pass * 4;
      const int n_local = sg * 32 + r * 8 + tc_col;
      const float s_f32 = sh_scales[n_local];

      uint32_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
      dequant_u8b128_word_bf16x2(k0, s_f32, lo0, hi0);
      dequant_u8b128_word_bf16x2(k1, s_f32, lo1, hi1);
      dequant_u8b128_word_bf16x2(k2, s_f32, lo2, hi2);
      dequant_u8b128_word_bf16x2(k3, s_f32, lo3, hi3);

      const int swz = (n_local >> 3) & 7;
      sh_out[n_local][(warp_id * 2 + 0) ^ swz] = make_uint4(lo0, lo1, lo2, lo3);
      sh_out[n_local][(warp_id * 2 + 1) ^ swz] = make_uint4(hi0, hi1, hi2, hi3);
    }
  }
  __syncthreads();

  const int valid_k_i4 = valid_k_tiles * 2;
  const int row_base_in_tile = tid / 8;
  const int col_i4 = tid % 8;
  if (col_i4 < valid_k_i4) {
    const size_t k_i4_stride = static_cast<size_t>(size_k / 8);
    const size_t k_i4_col =
        static_cast<size_t>(k_chunk) * 8 + static_cast<size_t>(col_i4);
    uint4* out_i4 = reinterpret_cast<uint4*>(output);
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int n_local = step * 16 + row_base_in_tile;
      const int n = n_base + n_local;
      if (n < size_n) {
        out_i4[static_cast<size_t>(n) * k_i4_stride + k_i4_col] =
            sh_out[n_local][col_i4 ^ ((n_local >> 3) & 7)];
      }
    }
  }
}

// Wave V4A: Vectorized SM80 Marlin W8A16 -> row-major [size_n, size_k] signed
// int8 + [size_n] FP32 scale unpacker for opt-in W8A8 INT8 Tensor Core prefill.
//
// W8A8 scale convention:
//   - Unpacked weights recover the bit-exact original signed int8 values in
//     [-127, 127] (u8b128 ^ 0x80) and the Marlin per-row BF16 scales widened
//     to FP32 (`f32(bf16_scale)`), matching `marlin_dense` W8A16's exact scale
//     representation.
//   - Only logical rows `0 <= n < size_n` are written (padded rows
//     `size_n .. size_n_padded` are never written), handling non-128-multiple
//     logical N (e.g. 336-row HC padded to 384) safely.
//
// Grid: (size_n_padded / 64, div_ceil(size_k, 128), 1), Block: (128, 1, 1).
// Each CTA processes one 64-row N-tile x up to eight 16-col K-tiles (128 K).
// Each of the 4 warps processes up to 2 K-tiles via coalesced 512-byte loads,
// 4 butterfly __shfl_xor_sync instructions, XOR 0x80808080 (u8b128 -> s8), and
// 4 __byte_perm instructions, staging into bank-conflict-free 8 KiB smem and
// writing coalesced 128-byte rows to [size_n, size_k]. `blockIdx.y == 0` also
// writes the inverse-permuted FP32 scales once per logical row.
extern "C" __global__ __launch_bounds__(128, 4) void marlin_dense_unpack_s8_cuda(
    const uint32_t* __restrict__ b_q_weight,
    const uint16_t* __restrict__ scales,
    int8_t* __restrict__ output_q,
    float* __restrict__ output_scales,
    int size_n,
    int size_k,
    int size_n_padded) {
  if (size_n <= 0 || size_k <= 0 || size_n_padded < size_n ||
      (size_k % 16) != 0 || (size_n_padded % 64) != 0) {
    return;
  }
  const int n_tiles = size_n_padded / 64;
  const int k_tiles = size_k / 16;
  const int n_tile = static_cast<int>(blockIdx.x);
  const int k_chunk = static_cast<int>(blockIdx.y);
  const int k_tile_base = k_chunk * 8;
  if (n_tile >= n_tiles || k_tile_base >= k_tiles) {
    return;
  }
  const int valid_k_tiles =
      (k_tiles - k_tile_base) < 8 ? (k_tiles - k_tile_base) : 8;
  const int n_base = n_tile * 64;
  const int tid = static_cast<int>(threadIdx.x);

  if (k_chunk == 0 && tid < 64) {
    const int n = n_base + tid;
    if (n < size_n) {
      // Exact involution inverse of scale_perm_single within each 32-col block.
      const int perm_local =
          (tid & 32) | ((tid & 6) << 2) | ((tid & 24) >> 2) | (tid & 1);
      output_scales[n] = __uint_as_float(
          static_cast<uint32_t>(scales[n_base + perm_local]) << 16);
    }
  }

  __shared__ uint4 sh_out[64][8];

  const int warp_id = tid / 32;
  const int lane = tid % 32;
  const int r = (lane >> 1) & 3;
  const int b0 = r & 1;
  const int b1 = (r >> 1) & 1;
  const int sg = lane & 1;
  const int lane_tc_base = lane >> 3;
  const uint4* b_i4 = reinterpret_cast<const uint4*>(b_q_weight);

#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const int k_local = warp_id * 2 + sub;
    if (k_local < valid_k_tiles) {
      const int kt = k_tile_base + k_local;
      const size_t tile_i4_base =
          (static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) +
           static_cast<size_t>(n_tile)) *
          64;
#pragma unroll
      for (int half_pass = 0; half_pass < 2; ++half_pass) {
        const uint4 v = b_i4[tile_i4_base + half_pass * 32 + lane];
        // Pass 1 (XOR 2): transpose bit 0 of (c, r).
        const uint32_t s0 = b0 ? v.x : v.y;
        const uint32_t s1 = b0 ? v.z : v.w;
        const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2);
        const uint32_t r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
        const uint32_t p0 = b0 ? r0 : v.x;
        const uint32_t p1 = b0 ? v.y : r0;
        const uint32_t p2 = b0 ? r1 : v.z;
        const uint32_t p3 = b0 ? v.w : r1;

        // Pass 2 (XOR 4): transpose bit 1 of (c, r).
        const uint32_t u0 = b1 ? p0 : p2;
        const uint32_t u1 = b1 ? p1 : p3;
        const uint32_t q0 = __shfl_xor_sync(0xffffffffu, u0, 4);
        const uint32_t q1 = __shfl_xor_sync(0xffffffffu, u1, 4);
        // Convert u8b128 -> two's-complement int8 via exact bit-flip (b - 128 == b ^ 0x80).
        const uint32_t k0 = (b1 ? q0 : p0) ^ 0x80808080u;
        const uint32_t k1 = (b1 ? q1 : p1) ^ 0x80808080u;
        const uint32_t k2 = (b1 ? p2 : q0) ^ 0x80808080u;
        const uint32_t k3 = (b1 ? p3 : q1) ^ 0x80808080u;

        // Restore byte order from pack_idx = {0, 2, 1, 3}, tc_offsets = {0, 1, 8, 9}:
        //   w0 = k[0..3], w1 = k[4..7], w2 = k[8..11], w3 = k[12..15].
        const uint32_t w0 = __byte_perm(k0, k1, 0x6420u);
        const uint32_t w1 = __byte_perm(k2, k3, 0x6420u);
        const uint32_t w2 = __byte_perm(k0, k1, 0x7531u);
        const uint32_t w3 = __byte_perm(k2, k3, 0x7531u);

        const int tc_col = lane_tc_base + half_pass * 4;
        const int n_local = sg * 32 + r * 8 + tc_col;
        const int swz = (n_local >> 3) & 7;
        sh_out[n_local][k_local ^ swz] = make_uint4(w0, w1, w2, w3);
      }
    }
  }
  __syncthreads();

  const int row_base_in_tile = tid / 8;
  const int col_i4 = tid % 8;
  if (col_i4 < valid_k_tiles) {
    const size_t k_i4_stride = static_cast<size_t>(size_k / 16);
    const size_t k_i4_col =
        static_cast<size_t>(k_chunk) * 8 + static_cast<size_t>(col_i4);
    uint4* out_i4 = reinterpret_cast<uint4*>(output_q);
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int n_local = step * 16 + row_base_in_tile;
      const int n = n_base + n_local;
      if (n < size_n) {
        out_i4[static_cast<size_t>(n) * k_i4_stride + k_i4_col] =
            sh_out[n_local][col_i4 ^ ((n_local >> 3) & 7)];
      }
    }
  }
}

// Wave V4A: Vectorized coalesced SM80 INT32 accumulator -> BF16 epilogue for
// opt-in W8A8 INT8 Tensor Core prefill:
//   Y[m, n] = BF16_RN((float(acc[m, n]) * sx[m]) * sw[n]).
//
// Grid: (div_ceil(size_n, 1024), size_m, 1), Block: (256, 1, 1), 0 B smem,
// 0 B stack / 0 B local spills.
extern "C" __global__ __launch_bounds__(256, 4) void marlin_dense_rescale_s32_to_bf16_cuda(
    const int32_t* __restrict__ acc,
    const float* __restrict__ sx,
    const float* __restrict__ sw,
    uint16_t* __restrict__ output,
    int size_m,
    int size_n) {
  if (size_m <= 0 || size_n <= 0) {
    return;
  }
  const int m = static_cast<int>(blockIdx.y);
  if (m >= size_m) {
    return;
  }
  const int n_base = (static_cast<int>(blockIdx.x) * 256 +
                      static_cast<int>(threadIdx.x)) *
                     4;
  if (n_base >= size_n) {
    return;
  }
  const float scale_x = sx[m];
  const size_t row_base = static_cast<size_t>(m) * static_cast<size_t>(size_n);
  const int32_t* acc_ptr = acc + row_base + n_base;
  const float* sw_ptr = sw + n_base;
  uint16_t* out_ptr = output + row_base + n_base;

  if (n_base + 4 <= size_n &&
      (reinterpret_cast<uintptr_t>(acc_ptr) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(sw_ptr) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out_ptr) & 7u) == 0) {
    const int4 a4 = *reinterpret_cast<const int4*>(acc_ptr);
    const float4 sw4 = *reinterpret_cast<const float4*>(sw_ptr);
    const float f0 = __fmul_rn(__fmul_rn(static_cast<float>(a4.x), scale_x), sw4.x);
    const float f1 = __fmul_rn(__fmul_rn(static_cast<float>(a4.y), scale_x), sw4.y);
    const float f2 = __fmul_rn(__fmul_rn(static_cast<float>(a4.z), scale_x), sw4.z);
    const float f3 = __fmul_rn(__fmul_rn(static_cast<float>(a4.w), scale_x), sw4.w);
    const nv_bfloat162 p0 = __floats2bfloat162_rn(f0, f1);
    const nv_bfloat162 p1 = __floats2bfloat162_rn(f2, f3);
    uint2 out2;
    out2.x = *reinterpret_cast<const uint32_t*>(&p0);
    out2.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(out_ptr) = out2;
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (n_base + i < size_n) {
        const float v =
            __fmul_rn(__fmul_rn(static_cast<float>(acc_ptr[i]), scale_x), sw_ptr[i]);
        out_ptr[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
      }
    }
  }
}

#else
namespace {
__device__ __forceinline__ int grouped_scale_col(int n) {
  return (n & ~63) + (n % 64) / 8 + 8 * (n % 8);
}

// One warp owns a row/group and each adjacent pair of lanes packs one word.
template <bool gather>
__device__ __forceinline__ void quantize_pack_u4_g128(
    const uint16_t* x, uint32_t* q_packed, uint16_t* scales_bf16,
    const int32_t* ids, int rows, int cols) {
  const int n = blockIdx.x * 4 + threadIdx.x / 32;
  const int group = blockIdx.y;
  const int padded = ((rows + 127) / 128) * 128;
  if (n >= padded || group >= cols / 128) return;
  const int lane = threadIdx.x % 32;
  uint2 bits = make_uint2(0, 0);
  if (n < rows) {
    const int src = gather ? ids[n] : n;
    bits = reinterpret_cast<const uint2*>(x + size_t(src) * cols + group * 128)[lane];
  }
  float maximum = fmaxf(bf16_pair_max(bits.x), bf16_pair_max(bits.y));
#pragma unroll
  for (int offset = 16; offset; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
  const nv_bfloat16 scale = __float2bfloat16_rn(__fdiv_rn(fmaxf(maximum, 1e-8f), 7.f));
  if (lane == 0)
    scales_bf16[size_t(group) * padded + grouped_scale_col(n)] =
        n < rows ? __bfloat16_as_ushort(scale) : 0;
  uint32_t half_word = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t pair = i < 2 ? bits.x : bits.y;
    const float value = __uint_as_float(i % 2 ? pair & 0xffff0000u : pair << 16);
    const float q = rintf(__fdiv_rn(value, __bfloat162float(scale)));
    const int nibble = 8 + (isnan(q) ? 0 : int(fminf(7.f, fmaxf(-7.f, q))));
    half_word |= uint32_t(nibble) << (4 * i);
  }
  const uint32_t hi = __shfl_xor_sync(0xffffffff, half_word, 1);
  if (lane % 2 == 0)
    q_packed[size_t(group * 16 + lane / 2) * padded + n] = half_word | (hi << 16);
}
}  // namespace

extern "C" __global__ __launch_bounds__(128) void marlin_dense_quantize_pack_bf16_u4_g128(
    const uint16_t* x, uint32_t* q_packed, uint16_t* scales_bf16, int rows, int cols) {
  quantize_pack_u4_g128<false>(x, q_packed, scales_bf16, nullptr, rows, cols);
}

// Pruning reads just the selected BF16 rows, without an intermediate gathered head.
extern "C" __global__ __launch_bounds__(128) void marlin_dense_quantize_pack_gather_bf16_u4_g128(
    const uint16_t* x, uint32_t* q_packed, uint16_t* scales_bf16,
    const int32_t* ids, int rows, int cols) {
  quantize_pack_u4_g128<true>(x, q_packed, scales_bf16, ids, rows, cols);
}

extern "C" __global__ void marlin_dense_repack_u4(
    const uint32_t* input, uint32_t* output, int size_k, int size_n) {
  marlin::gptq_marlin_repack_kernel<marlin::repack_threads, 4, false>(
      input, output, size_k, size_n);
}

// In each 16x64 tile a word holds K offsets {0,8,1,9} for two N columns.
// Scatter paired BF16 values into contiguous K positions in the destination.
extern "C" __global__ __launch_bounds__(128) void marlin_dense_dequant_u4_g128_bf16_cuda(
    const uint32_t* b_q_weight, const uint16_t* scales, uint16_t* output,
    int size_n, int size_k, int size_n_padded) {
  if (size_n <= 0 || size_k <= 0 || size_k % 128 || size_n_padded < size_n ||
      size_n_padded % 64 || blockIdx.x * 64 >= size_n || blockIdx.y * 64 >= size_k) return;
  const int tid = threadIdx.x;
  const int n0 = blockIdx.x * 64 + (tid % 4) * 16 + tid / 16;
  const int k0 = blockIdx.y * 64 + ((tid / 4) % 4) * 2;
#pragma unroll
  for (int col = 0; col < 2; ++col) {
    const int n = n0 + 8 * col;
    if (n >= size_n) continue;
    const float scale = __uint_as_float(uint32_t(scales[size_t(k0 / 128) * size_n_padded +
                                                        grouped_scale_col(n)]) << 16);
#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
      const int k = k0 + tile * 16;
      uint32_t q = b_q_weight[(size_t(k / 16) * (size_n_padded / 64) + blockIdx.x) * 128 + tid];
      q >>= col * 8;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float lo = int((q >> (4 * half)) & 15) - 8;
        const float hi = int((q >> (16 + 4 * half)) & 15) - 8;
        *reinterpret_cast<nv_bfloat162*>(output + size_t(n) * size_k + k + half * 8) =
            __floats2bfloat162_rn(lo * scale, hi * scale);
      }
    }
  }
}
#endif
