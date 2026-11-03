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
// at a5a30471ff2bb7f0824f2da10e358af98d304472. Only upstream's
// small-batch thread configurations and the M<=16 tiles are emitted:
// the m8 variants (m_block_size_8) cover prob_m <= 8, the m16 variants
// cover prob_m in 9..16. Weights are symmetric per-output-channel int8
// mapped to uint8b128 by the repack (value + 128); scales are BF16 and
// permuted with upstream's scale_perm_single (group_size -1).
#include "kernel.h"
#include "marlin_template.h"

MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m8_k128_n128_t256, 256, 8, 8, true)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m8_k64_n128_t128, 128, 8, 4, true)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m8_k128_n64_t128, 128, 4, 8, true)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m16_k128_n128_t256, 256, 8, 8, false)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m16_k64_n128_t128, 128, 8, 4, false)
MARLIN_DENSE_U8_ENTRY(marlin_dense_u8_m16_k128_n64_t128, 128, 4, 8, false)
