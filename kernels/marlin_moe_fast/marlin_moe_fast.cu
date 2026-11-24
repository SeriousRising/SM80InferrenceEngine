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

#define MARLIN_MOE_M64
#include "marlin_template.h"
#undef MARLIN_MOE_M64

MARLIN_NVFP4_TILE_M(marlin_nvfp4_fast_m64_k64_n128_t128_s3, 128, 4, 8, 4, false, 3, false)
MARLIN_NVFP4_TILE_M(marlin_nvfp4_fast_m64_k64_n256_t256_s3, 256, 4, 16, 4, false, 3, false)
MARLIN_NVFP4_TILE_M(marlin_nvfp4_fast_m64_k64_n128_t128_s3_swiglu, 128, 4, 8, 4, false, 3, true)
MARLIN_NVFP4_TILE_M(marlin_nvfp4_fast_m64_k64_n256_t256_s3_swiglu, 256, 4, 16, 4, false, 3, true)
