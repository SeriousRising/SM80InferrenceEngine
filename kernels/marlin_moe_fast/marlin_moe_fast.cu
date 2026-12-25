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
#include "marlin_repack_common.h"

extern "C" __global__ void marlin_repack_nvfp4_interleaved(
    const uint32_t* __restrict__ input, uint32_t* __restrict__ output,
    int size_k, int size_n, int input_expert_stride,
    int output_expert_stride) {
  if (size_n & 1) return;
  input += static_cast<int64_t>(blockIdx.y) * input_expert_stride;
  output += static_cast<int64_t>(blockIdx.y) * output_expert_stride;
  marlin_moe_fast_wna16::marlin_repack_tiles<4, int>(
      output, size_k, size_n,
      [&](int4* target, int first_k_packed, int k_id, int first_n, int n_id) {
#pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
          const int n = first_n + n_id * 4 + lane;
          const int src_n = (n & 1) ? ((size_n >> 1) + (n >> 1)) : (n >> 1);
          marlin_moe_fast_wna16::cp_async1_ca_pred(
              reinterpret_cast<uint32_t*>(target) + lane,
              input + static_cast<int64_t>(src_n) * (size_k / 8) +
                  first_k_packed + k_id);
        }
      });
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

  output[static_cast<int64_t>(expert) * expert_stride + index] =
      marlin_moe_fast_wna16::sm80_nvfp4_process_scale(byte, max_scaled);
}
