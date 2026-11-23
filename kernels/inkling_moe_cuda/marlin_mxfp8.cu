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

// SM80 BF16 x MXFP8 (F8_E4M3 weights + UE8M0 group-32 scales) instantiations
// of vLLM's Marlin MoE kernel (pinned at a5a30471ff2bb7f0824f2da10e358af98d304472)
// for Inkling-2-Mini MXFP8 MoE layers (layers 20..23):
//   w13: N = 2304 (18 * 128 = 36 * 64), K = 2304 (18 * 128 = 36 * 64)
//   w2:  N = 2304 (18 * 128 = 36 * 64), K = 1152 ( 9 * 128 = 18 * 64)
//
// Template parameters:
//   a_type_id      = vllm::kBFloat16.id()
//   b_type_id      = vllm::kFE4M3fn.id()    (8-bit FP8 E4M3FN, pack_factor = 4)
//   c_type_id      = vllm::kBFloat16.id()
//   s_type_id      = vllm::kFE8M0fnu.id()   (8-bit UE8M0, is_8bit_scale = true)
//   thread_m_blocks = 1 (2 for m32, 4 for m64), group_blocks = 2 (GS=32),
//   is_zp_float = false.
//
// Note: marlin_template.h sets dequant_skip_flop = false for (kFE4M3fn, kFE8M0fnu),
// so dequant<nv_bfloat162, kFE4M3fn, false> applies the 2^120 FP8->BF16 exponent
// bias in registers and UE8M0 scales require pure byte permutation with no bias shift.
#include "kernel.h"
#include "marlin_template.h"

#define MARLIN_MXFP8_ENTRY_M(symbol, threads, m_blocks, n_blocks, k_blocks, m8, \
                            stages, fuse)                                      \
  MARLIN_GEMM_ENTRY_M(symbol, m_blocks, m8, fuse, 255, 184)                      \
  (MARLIN_KERNEL_PARAMS) {                                                     \
    marlin_moe_fast_wna16::MARLIN_MOE_DEVICE<                                   \
        vllm::kBFloat16.id(), vllm::kFE4M3fn.id(), vllm::kBFloat16.id(),       \
        vllm::kFE8M0fnu.id(), threads, m_blocks, n_blocks, k_blocks, m8,       \
        stages, 2, false, fuse>(MARLIN_KERNEL_ARGS);                           \
  }

#define MARLIN_MXFP8_ENTRY(symbol, threads, n_blocks, k_blocks, m8, stages, fuse) \
  MARLIN_MXFP8_ENTRY_M(symbol, threads, 1, n_blocks, k_blocks, m8, stages, fuse)

MARLIN_MXFP8_ENTRY(marlin_mxfp8_m8_k128_n128_t256, 256, 8, 8, true, 4, false)
MARLIN_MXFP8_ENTRY(marlin_mxfp8_m8_k64_n128_t128, 128, 8, 4, true, 4, false)
MARLIN_MXFP8_ENTRY(marlin_mxfp8_m8_k128_n64_t128, 128, 4, 8, true, 4, false)
MARLIN_MXFP8_ENTRY(marlin_mxfp8_m8_k64_n256_t128_s3, 128, 16, 4, true, 3, false)
MARLIN_MXFP8_ENTRY(marlin_mxfp8_m8_k64_n128_t128_s3, 128, 8, 4, true, 3, false)
MARLIN_MXFP8_ENTRY(marlin_mxfp8_m16_k64_n256_t128_s3, 128, 16, 4, false, 3, false)
MARLIN_MXFP8_ENTRY(marlin_mxfp8_m16_k64_n128_t128_s3, 128, 8, 4, false, 3, false)
MARLIN_MXFP8_ENTRY_M(marlin_mxfp8_m32_k64_n128_t128_s3, 128, 2, 8, 4, false, 3, false)
MARLIN_MXFP8_ENTRY_M(marlin_mxfp8_m32_k64_n256_t128_s3, 128, 2, 16, 4, false, 3, false)

MARLIN_MXFP8_ENTRY(marlin_mxfp8_m8_k64_n128_t128_swiglu, 128, 8, 4, true, 4, true)
MARLIN_MXFP8_ENTRY(marlin_mxfp8_m8_k64_n256_t128_s3_swiglu, 128, 16, 4, true, 3, true)
MARLIN_MXFP8_ENTRY(marlin_mxfp8_m8_k64_n128_t128_s3_swiglu, 128, 8, 4, true, 3, true)
MARLIN_MXFP8_ENTRY(marlin_mxfp8_m16_k64_n256_t128_s3_swiglu, 128, 16, 4, false, 3, true)
MARLIN_MXFP8_ENTRY(marlin_mxfp8_m16_k64_n128_t128_s3_swiglu, 128, 8, 4, false, 3, true)
MARLIN_MXFP8_ENTRY_M(marlin_mxfp8_m32_k64_n128_t128_s3_swiglu, 128, 2, 8, 4, false, 3, true)
MARLIN_MXFP8_ENTRY_M(marlin_mxfp8_m32_k64_n256_t128_s3_swiglu, 128, 2, 16, 4, false, 3, true)

#define MARLIN_MOE_M64
#include "marlin_template.h"
#undef MARLIN_MOE_M64

MARLIN_MXFP8_ENTRY_M(marlin_mxfp8_m64_k64_n128_t128_s3, 128, 4, 8, 4, false, 3, false)
MARLIN_MXFP8_ENTRY_M(marlin_mxfp8_m64_k64_n256_t256_s3, 256, 4, 16, 4, false, 3, false)
MARLIN_MXFP8_ENTRY_M(marlin_mxfp8_m64_k64_n128_t128_s3_swiglu, 128, 4, 8, 4, false, 3, true)
MARLIN_MXFP8_ENTRY_M(marlin_mxfp8_m64_k64_n256_t256_s3_swiglu, 256, 4, 16, 4, false, 3, true)
