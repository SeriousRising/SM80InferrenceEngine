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

// SM80 BF16/NVFP4 instantiations of vLLM's Marlin MoE kernel, pinned at
// a5a30471ff2bb7f0824f2da10e358af98d304472. Only the M=8 decode tile,
// its three small-batch thread configurations, and the opt-in large-M
// four-warp K128 configuration are emitted; this tile covers M=1..80.
#include "kernel.h"
#include "marlin_template.h"

MARLIN_NVFP4_ENTRY(marlin_nvfp4_m8_k128_n128_t256, 256, 8, 8)
MARLIN_NVFP4_ENTRY(marlin_nvfp4_m8_k64_n128_t128, 128, 8, 4)
MARLIN_NVFP4_ENTRY(marlin_nvfp4_m8_k128_n64_t128, 128, 4, 8)
MARLIN_NVFP4_ENTRY(marlin_nvfp4_m8_k128_n128_t128, 128, 8, 8)
