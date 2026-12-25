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
#include "../marlin_common/marlin_moe_align8.h"
#include "../marlin_common/marlin_repack_common.h"
#include <cstdint>

#ifndef MARLIN_ALIGN_EXPERTS
#define MARLIN_ALIGN_EXPERTS 512
#endif
#ifndef MARLIN_ALIGN_TOPK
#define MARLIN_ALIGN_TOPK 10
#endif

extern "C" __global__ void marlin_repack_nvfp4(
    const uint32_t* __restrict__ input, uint32_t* __restrict__ output,
    int size_k, int size_n, int input_expert_stride,
    int output_expert_stride) {
  input += blockIdx.y * input_expert_stride;
  output += blockIdx.y * output_expert_stride;
  marlin::marlin_repack_tiles<4, int>(
      output, size_k, size_n,
      [&](int4* target, int first_k_packed, int k_id, int first_n, int n_id) {
#pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
          const int n = first_n + n_id * 4 + lane;
          marlin::cp_async1_ca_pred(
              reinterpret_cast<uint32_t*>(target) + lane,
              input + n * (size_k / 8) + first_k_packed + k_id);
        }
      });
}

extern "C" __global__ void marlin_zero_i32(int32_t* values, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) values[index] = 0;
}

extern "C" __global__ void marlin_nvfp4_scale_reduce(
    const uint8_t* __restrict__ scales, uint32_t* __restrict__ max_scaled,
    int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const float scaled =
      marlin::sm80_fp8_to_bf16_float(scales[index]) * 128.0f;
  if (scaled > 0.0f)
    atomicMax(max_scaled, __float_as_uint(scaled));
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

  output[expert * expert_stride + index] =
      marlin::sm80_nvfp4_process_scale(byte, max_scaled);
}

extern "C" __global__ void marlin_nvfp4_process_global_scales(
    const float* __restrict__ input, float* __restrict__ output,
    const uint32_t* __restrict__ max_scaled, int experts, int input_stride) {
  const int expert = blockIdx.x * blockDim.x + threadIdx.x;
  if (expert >= experts) return;
  const float scale_factor = marlin::sm80_nvfp4_scale_factor(max_scaled);
  const float gate =
      input[expert * input_stride] * exp2f(119.0f) / scale_factor;
  const float up =
      input[expert * input_stride + (input_stride > 1 ? 1 : 0)] *
      exp2f(119.0f) / scale_factor;
  output[2 * expert + 0] = gate;
  output[2 * expert + 1] = up;
}

// One CTA. Output contract (Unit RR parallel version): for every element
// the Marlin GEMMs read -- sorted_token_ids[0, total), expert_ids[0,
// total / 8) and *total_tokens_post_pad, with total = offsets[experts] --
// the values are bit-identical to the original serial kernel: experts in
// ascending order, pairs stable within each expert, per-expert block
// padding filled with the sentinel `pairs`. Elements at or past `total`
// (sorted) and `total / 8` (expert) are no longer written: the GEMM bounds
// every block by num_tokens_past_padded (marlin_template.h: `parallel =
// num_tokens_past_padded / moe_block_size`), so the old full-buffer fill
// was pure serial work on thread 0. The caller still guarantees
// total <= max_num_tokens_padded and total / 8 <= max_num_m_blocks.
extern "C" __global__ void marlin_moe_align8(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  constexpr int experts = MARLIN_ALIGN_EXPERTS;
  constexpr int topk = MARLIN_ALIGN_TOPK;
  constexpr int block_size = 8;
  __shared__ int scan[experts];
  __shared__ int scratch[experts];
  __shared__ int offsets[experts + 1];
  const int pairs = tokens * topk;
  const int tid = threadIdx.x;
  const int nthreads = blockDim.x;
  (void)max_num_tokens_padded;
  (void)max_num_m_blocks;

  for (int expert = tid; expert < experts; expert += nthreads) scan[expert] = 0;
  __syncthreads();
  for (int pair = tid; pair < pairs; pair += nthreads) {
    const int expert = topk_ids[pair];
    if (expert >= 0 && expert < experts) atomicAdd(&scan[expert], 1);
  }
  __syncthreads();

  // Block-wide inclusive prefix sum of the per-expert block-padded counts
  // (Hillis-Steele, double-buffered through `scratch`).
  for (int expert = tid; expert < experts; expert += nthreads)
    scan[expert] =
        ((scan[expert] + block_size - 1) / block_size) * block_size;
  __syncthreads();
  for (int stride = 1; stride < experts; stride <<= 1) {
    for (int expert = tid; expert < experts; expert += nthreads)
      scratch[expert] =
          scan[expert] + (expert >= stride ? scan[expert - stride] : 0);
    __syncthreads();
    for (int expert = tid; expert < experts; expert += nthreads)
      scan[expert] = scratch[expert];
    __syncthreads();
  }
  for (int expert = tid; expert < experts; expert += nthreads)
    offsets[expert] = expert == 0 ? 0 : scan[expert - 1];
  if (tid == 0) {
    offsets[experts] = scan[experts - 1];
    *total_tokens_post_pad = scan[experts - 1];
  }
  __syncthreads();
  const int total = offsets[experts];

  for (int index = tid; index < total; index += nthreads)
    sorted_token_ids[index] = pairs;
  for (int expert = tid; expert < experts; expert += nthreads) {
    for (int index = offsets[expert]; index < offsets[expert + 1];
         index += block_size)
      expert_ids[index / block_size] = expert;
  }
  // The scatter overwrites sentinel slots, so every fill above must be
  // visible to the whole block before any scatter store lands.
  __syncthreads();

  // Stable cooperative scatter: a pair's slot is its expert's offset plus
  // the number of earlier pairs routed to the same expert. That is the
  // serial kernel's cursor order, without atomics (whose order would be
  // nondeterministic). pairs <= 800 in the executor, so the O(pairs^2 /
  // nthreads) rank count is a few thousand cached loads per thread.
  for (int pair = tid; pair < pairs; pair += nthreads) {
    const int expert = topk_ids[pair];
    if (expert < 0 || expert >= experts) continue;
    int rank = 0;
    for (int earlier = 0; earlier < pair; ++earlier)
      rank += topk_ids[earlier] == expert ? 1 : 0;
    sorted_token_ids[offsets[expert] + rank] = pair;
  }
}

// Packed per-warp histograms bound stable ranking to at most 24 earlier
// warps, instead of scanning up to 799 earlier pairs on each thread.
extern "C" __global__ void marlin_moe_align8_warp(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  constexpr int experts = MARLIN_ALIGN_EXPERTS;
  constexpr int topk = MARLIN_ALIGN_TOPK;
  static_assert(experts == 512 || experts == 256,
                "MARLIN_ALIGN_EXPERTS must be 512 or 256");
  constexpr int max_warps = (80 * topk + 31) / 32;  // 25 (k=10) or 20 (k=8)
  __shared__ uint32_t counts[max_warps][experts / 2];
  __shared__ int offsets[experts + 1];
  __shared__ int warp_sums[8];
  const int pairs = tokens * topk;
  if (pairs > max_warps * 32 || blockDim.x != 256) __trap();
  const int warps = (pairs + 31) / 32;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  (void)max_num_tokens_padded;
  (void)max_num_m_blocks;

  if (tid < experts / 2) {
    for (int w = 0; w < warps; ++w) counts[w][tid] = 0;
  }
  __syncthreads();
  for (int base = 0; base < pairs; base += 256) {
    const int pair = base + tid;
    const int expert = pair < pairs ? topk_ids[pair] : -1;
    const unsigned peers = __match_any_sync(0xffffffff, expert);
    if (expert >= 0 && expert < experts && lane == __ffs(peers) - 1) {
      // Each half-word holds <= 32. Atomic additions cannot carry into
      // the adjacent expert's half-word, even when both share a word.
      atomicAdd(&counts[pair / 32][expert / 2],
                static_cast<unsigned>(__popc(peers)) << ((expert % 2) * 16));
    }
  }
  __syncthreads();
  int padded0 = 0;
  int local = 0;
  if constexpr (experts == 512) {
    int padded[2] = {0, 0};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      int count = 0;
      for (int w = 0; w < warps; ++w)
        count += (counts[w][tid] >> (half * 16)) & 0xffff;
      padded[half] = (count + 7) / 8 * 8;
    }
    padded0 = padded[0];
    local = padded[0] + padded[1];
  } else {
    int count = 0;
    const int col = tid / 2;
    const int shift = (tid & 1) * 16;
    for (int w = 0; w < warps; ++w)
      count += (counts[w][col] >> shift) & 0xffff;
    local = (count + 7) / 8 * 8;
  }
  marlin_moe_align8_offsets<experts>(local, padded0, pairs, offsets, warp_sums,
                                     sorted_token_ids, expert_ids,
                                     total_tokens_post_pad);
  for (int base = 0; base < pairs; base += 256) {
    const int pair = base + tid;
    const int expert = pair < pairs ? topk_ids[pair] : -1;
    const unsigned peers = __match_any_sync(0xffffffff, expert);
    if (expert >= 0 && expert < experts) {
      int rank = __popc(peers & ((1u << lane) - 1));
      for (int w = 0; w < pair / 32; ++w)
        rank += (counts[w][expert / 2] >> ((expert % 2) * 16)) & 0xffff;
      sorted_token_ids[offsets[expert] + rank] = pair;
    }
  }
}

extern "C" __global__ void marlin_moe_align8_chunk256(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  marlin_moe_align8_chunk256_body<MARLIN_ALIGN_EXPERTS, MARLIN_ALIGN_TOPK>(
      topk_ids, sorted_token_ids, expert_ids, total_tokens_post_pad, tokens);
}
