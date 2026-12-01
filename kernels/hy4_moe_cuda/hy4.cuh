// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "../marlin_moe/kernel.h"
#include "shape.hpp"

namespace hy4 {
using bf = __nv_bfloat16;
}

extern "C" {
__global__ void marlin_repack_nvfp4(const uint32_t*, uint32_t*, int, int, int, int);
__global__ void hy4_marlin(MARLIN_KERNEL_PARAMS);
__global__ void hy4_repack_scales(const uint8_t* raw, uint8_t* packed, int n, int groups);
__global__ void hy4_router_top16(const float* logits, const float* bias, int* ids, float* weights);
// One 256-thread CTA. Dynamic shared bytes = ceil(rows * 16 / 32) * 512.
// sorted and blocks need at most rows * 16 + min(rows * 16, 512) * 7 entries and 1/8 of that.
__global__ void hy4_align8(const int* ids, int* sorted, int* blocks, int* total, int rows);
__global__ void hy4_swiglu(const hy4::bf* gate, const hy4::bf* up, hy4::bf* out, int count, int capped);
__global__ void hy4_reduce(const hy4::bf* down, const float* weights, hy4::bf* out, int rows);
__global__ void hy4_input_projections(const hy4::bf* x, const hy4::bf* pre,
    const hy4::bf* shared_gate, const hy4::bf* shared_up, const hy4::bf* router,
    hy4::bf* latent_x, hy4::bf* gate, hy4::bf* up, float* logits, int rows);
__global__ void hy4_output_projections(const hy4::bf* routed, const hy4::bf* shared,
    const hy4::bf* post, const hy4::bf* shared_down, hy4::bf* joined, int rows);
__global__ void hy4_output_norm(const hy4::bf* joined, const hy4::bf* gain, hy4::bf* out);
}
