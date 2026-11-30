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

// SM80 BF16/U8B128 instantiations of vLLM's dense Marlin kernel, pinned
// at a5a30471ff2bb7f0824f2da10e358af98d304472. Upstream's small-batch
// thread configurations in the M<=16 tiles: the m8 variants
// (m_block_size_8) cover prob_m <= 8, the m16 variants prob_m in 9..16.
// Its large-batch configurations in the m32/m48/m64 tiles (Unit SSS)
// cover 17..64 rows, or multiples of 64 through the kernel's `parallel`
// slots. Weights are symmetric per-output-channel int8 mapped to uint8b128 by the repack (value + 128); scales are BF16 and
// permuted with upstream's scale_perm_single (group_size -1).
#include "kernel.h"
#include "marlin_template.h"
#include "marlin_n32_template.h"
#include "marlin_m64_template.h"
#include "marlin_n64_sk4_template.h"

// Keep optional code in separate modules even under eager CUDA module loading.
#if !defined(MARLIN_BUILD_M64) && !defined(MARLIN_BUILD_W4)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m8_k128_n128_t256, 256, 1, 8, 8, true)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m8_k64_n128_t128, 128, 1, 8, 4, true)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m8_k128_n64_t128, 128, 1, 4, 8, true)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m16_k128_n128_t256, 256, 1, 8, 8, false)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m16_k64_n128_t128, 128, 1, 8, 4, false)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m16_k128_n64_t128, 128, 1, 4, 8, false)
// Unit SSS: thread_m_blocks 2..4 (32/48/64-row tiles) with upstream's
// large_batch_thread_configs, the set generate_kernels.py emits there.
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m32_k64_n256_t256, 256, 2, 16, 4, false)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m32_k64_n128_t128, 128, 2, 8, 4, false)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m32_k128_n64_t128, 128, 2, 4, 8, false)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m48_k64_n256_t256, 256, 3, 16, 4, false)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m48_k64_n128_t128, 128, 3, 8, 4, false)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m48_k128_n64_t128, 128, 3, 4, 8, false)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m64_k64_n256_t256, 256, 4, 16, 4, false)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m64_k64_n128_t128, 128, 4, 8, 4, false)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m64_k128_n64_t128, 128, 4, 4, 8, false)
// Wave Q18: 3-stage SM80 m8 high-occupancy decode tiles (multi-CTA/SM).
MARLIN_DENSE_U8_S3_ENTRY(marlin_dense_u8_m8_k64_n128_t128_s3, 128, 1, 8, 4, true, 4)
MARLIN_DENSE_U8_S3_ENTRY(marlin_dense_u8_m8_k64_n64_t128_s3, 128, 1, 4, 4, true, 4)
MARLIN_DENSE_U8_S3_ENTRY(marlin_dense_u8_m8_k64_n256_t128_s3, 128, 1, 16, 4, true, 2)
MARLIN_DENSE_U8_S3_ENTRY(marlin_dense_u8_m8_k128_n64_t128_s3, 128, 1, 4, 8, true, 4)
// Wave D5: 3-stage SM80 zero-lock N=32 narrow-N decode/absorb tiles (80 tiles for N=2560).
MARLIN_DENSE_U8_N32_S3_ENTRY(marlin_dense_u8_m8_k128_n32_t128_s3, 128, 1, true, 4)
MARLIN_DENSE_U8_N32_S3_ENTRY(marlin_dense_u8_m16_k128_n32_t128_s3, 128, 1, false, 4)
MARLIN_DENSE_U8_N32_S3_ENTRY(marlin_dense_u8_m32_k128_n32_t128_s3, 128, 2, false, 2)
// Wave D8: 3-stage SM80 coalesced N=64 parallel self-cleaning Split-K=4 m8 decode tile (160 CTAs for N=2560).
MARLIN_DENSE_U8_N64_SK4_S3_ENTRY(marlin_dense_u8_m8_k128_n64_t128_s3_sk4, 128, 1, true, 4, 4)
// Wave P1b: 3-stage SM80 M=9..48 multi-CTA batch-decode tiles (zero-lock k64_n128 + Split-K=4 k128_n64).
MARLIN_DENSE_U8_S3_ENTRY(marlin_dense_u8_m16_k64_n128_t128_s3, 128, 1, 8, 4, false, 2)
MARLIN_DENSE_U8_S3_ENTRY(marlin_dense_u8_m32_k64_n128_t128_s3, 128, 2, 8, 4, false, 2)
MARLIN_DENSE_U8_S3_ENTRY(marlin_dense_u8_m48_k64_n128_t128_s3, 128, 3, 8, 4, false, 2)
MARLIN_DENSE_U8_N64_SK4_S3_ENTRY(marlin_dense_u8_m16_k128_n64_t128_s3_sk4, 128, 1, false, 4, 2)
MARLIN_DENSE_U8_N64_SK4_S3_ENTRY(marlin_dense_u8_m32_k128_n64_t128_s3_sk4, 128, 2, false, 4, 2)
MARLIN_DENSE_U8_N64_SK4_S3_ENTRY(marlin_dense_u8_m48_k128_n64_t128_s3_sk4, 128, 3, false, 4, 2)
#elif defined(MARLIN_BUILD_M64)
extern "C" __global__ __launch_bounds__(128, 3) void marlin_dense_u8_m64_k64_n128_t128_s3(
    MARLIN_DENSE_KERNEL_PARAMS) {
  marlin::MarlinDeviceU8M64<false>(A, B, C, C_tmp, b_bias_ptr, scales_ptr,
                                    prob_m, prob_n, prob_k, lda, locks, has_bias != 0);
}
MARLIN_DENSE_U8_N64_SK4_S3_ENTRY(marlin_dense_u8_m64_k128_n64_t128_s3_sk4, 128, 4, false, 4, 2)

#else
MARLIN_DENSE_U4_G128_ENTRY(marlin_dense_u4_g128_m8_k64_n128_t128_s3, 128, 1, 8, 4, true, 3, 4)
MARLIN_DENSE_U4_G128_ENTRY(marlin_dense_u4_g128_m8_k128_n64_t128_s3, 128, 1, 4, 8, true, 3, 4)
MARLIN_DENSE_U4_G128_ENTRY(marlin_dense_u4_g128_m8_k128_n128_t256, 256, 1, 8, 8, true, 4, 3)
MARLIN_DENSE_U4_G128_ENTRY(marlin_dense_u4_g128_m16_k64_n128_t128_s3, 128, 1, 8, 4, false, 3, 4)
MARLIN_DENSE_U4_G128_ENTRY(marlin_dense_u4_g128_m32_k64_n128_t128_s3, 128, 2, 8, 4, false, 3, 3)
MARLIN_DENSE_U4_G128_ENTRY(marlin_dense_u4_g128_m64_k64_n256_t256, 256, 4, 16, 4, false, 4, 1)
#endif
