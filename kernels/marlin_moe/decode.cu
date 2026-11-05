// SPDX-License-Identifier: Apache-2.0
// The packed FP4 fragment mapping follows Marlin's Apache-2.0 repack/dequant
// at vLLM a5a30471. The decode schedule and epilogues are local to this project.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "decode_layout.h"

namespace sm80_decode {
__device__ inline void copy16(void* target, const void* source, bool valid = true, bool streaming = true) {
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(target));
  if (streaming) {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
                 :: "r"(address), "l"(source), "r"(valid ? 16 : 0), "l"(policy));
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 :: "r"(address), "l"(source), "r"(valid ? 16 : 0));
  }
}

__device__ inline uint32_t scaled_pair(uint32_t q, unsigned scale_bits) {
  const uint32_t raw = (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
  const uint32_t s = scale_bits == 0 ? 0 : (scale_bits >> 3) + 0x3800u;
  const uint32_t packed_scale = s | (s << 16);
  const uint32_t correction = 0x7b007b00u;  // Two exact BF16 2^119 factors.
  // Normalize before MMA to preserve the legacy operands and FP32 sum range.
  const __nv_bfloat162 normal = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&raw),
                                       *reinterpret_cast<const __nv_bfloat162*>(&correction));
  const __nv_bfloat162 product = __hmul2(normal,
                                        *reinterpret_cast<const __nv_bfloat162*>(&packed_scale));
  return *reinterpret_cast<const uint32_t*>(&product);
}

__device__ inline void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool gate_up>
__device__ void run(const __nv_bfloat16* input, const uint32_t* weight,
                    const uint8_t* scales, const float* global_scale,
                    const int* sorted, const int* experts, const int* padded,
                    const float* routing, __nv_bfloat16* output, int tokens) {
  constexpr int size_k = gate_up ? 2560 : 640;
  constexpr int size_n = gate_up ? 1280 : 2560;
  constexpr int projections = gate_up ? 2 : 1;
  constexpr int weight_stage_words = projections * 4 * 128;
  if (tokens < 1 || tokens > max_m || blockDim.x != threads) __trap();
  const int group = blockIdx.y;
  if (group * 8 >= *padded) return;
  const int expert = experts[group];
  if (expert < 0 || expert >= 512) __trap();
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int n64 = blockIdx.x;
  constexpr int activation_stride = tile_k + 8;
  __shared__ __align__(16) __nv_bfloat16 activations[2][max_m * activation_stride];
  __shared__ __align__(16) uint32_t weights[2][weight_stage_words];
  __shared__ __align__(16) uint8_t block_scales[2][projections * 4 * 64];
  __shared__ int pairs[8];
  if (tid < 8) pairs[tid] = sorted[group * 8 + tid];
  __syncthreads();
  if (pairs[5] < tokens * topk) __trap();
  const uint32_t* expert_weight = weight + static_cast<int64_t>(expert) * size_n * size_k / 8;
  const uint8_t* expert_scales = scales + static_cast<int64_t>(expert) * size_n * size_k / 16;

  auto fetch = [&](int tile, int stage) {
    if (tile < size_k / tile_k) {
#pragma unroll
      for (int p = 0; p < projections; ++p) {
        // Four contiguous 16-K/64-N Marlin tiles, 512 bytes each.
        const int index = tid * 4;
        const int k16 = index / 128;
        const int offset = index % 128;
        const int n = n64 + p * 10;
        copy16(&weights[stage][p * 512 + index],
               expert_weight + word_index(tile * 4 + k16, n, 0, 0, size_n) + offset);
        if (tid < 16) {
          const int sk = tid / 4;
          const int sn = tid % 4 * 16;
          copy16(&block_scales[stage][p * 256 + sk * 64 + sn],
                 expert_scales + (tile * 4 + sk) * size_n + n * 64 + sn);
        }
      }
      if (tid < max_m * tile_k / 8) {
        const int row = tid / (tile_k / 8);
        const int k = tid % (tile_k / 8) * 8;
        const int pair = pairs[row];
        const bool valid = pair < tokens * topk;
        const int src_row = valid ? (gate_up ? pair / topk : pair) : 0;
        copy16(&activations[stage][row * activation_stride + k],
               input + src_row * size_k + tile * tile_k + k, valid, false);
      }
    }
    asm volatile("cp.async.commit_group;");
  };
  float c[projections][4] = {};
  fetch(0, 0);
  for (int tile = 0; tile < size_k / tile_k; ++tile) {
    const int stage = tile % 2;
    fetch(tile + 1, 1 - stage);
    if (tile + 1 < size_k / tile_k) {
      asm volatile("cp.async.wait_group 1;");
    } else {
      asm volatile("cp.async.wait_group 0;");
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int row = lane / 4;
      const int k = kk * 16 + lane % 4 * 2;
      uint32_t a[4] = {};
      if (row < max_m) {
        a[0] = *reinterpret_cast<const uint32_t*>(&activations[stage][row * activation_stride + k]);
        a[2] = *reinterpret_cast<const uint32_t*>(&activations[stage][row * activation_stride + k + 8]);
      }
#pragma unroll
      for (int p = 0; p < projections; ++p) {
        // Swizzle output ownership so each warp reads 32 distinct banks.
        const int wi = warp * 32 + lane / 16 * 16 + lane % 4 * 4 + lane / 4 % 4;
        const uint32_t q = weights[stage][p * 512 + kk * 128 + wi];
        uint32_t b[4];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int n = lane / 4 % 4 * 16 + warp * 2 + lane / 16 + half * 8;
          const int si = scale_index(0, n, 64);
          const unsigned s = static_cast<unsigned>(block_scales[stage][p * 256 + kk * 64 + si]) << 7;
          const uint32_t shifted = half == 0 ? q << 8 : q;
          b[half] = scaled_pair(shifted << 4, s);
          b[half + 2] = scaled_pair(shifted, s);
        }
        // Transpose the product so the hardware computes 16 outputs x 8
        // token slots, matching Marlin's M=8 padding rather than M=16.
        mma(c[p], b, a[0], a[2]);
      }
    }
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;");
  const float global = global_scale[expert] * 0x1p-119f;
#pragma unroll
  for (int part = 0; part < 2; ++part) {
#pragma unroll
    for (int col = 0; col < 2; ++col) {
      const int row = lane % 4 * 2 + col;
      if (row >= max_m || pairs[row] >= tokens * topk) continue;
      const int pair = pairs[row];
      const int reg = part * 2 + col;
      float result;
      if constexpr (gate_up) {
        const float gate = __bfloat162float(__float2bfloat16_rn(c[0][reg] * global));
        const float up = __bfloat162float(__float2bfloat16_rn(c[1][reg] * global));
        result = (gate / (1.f + expf(-gate))) * up;
      } else {
        const float factor = __bfloat162float(__float2bfloat16_rn(routing[pair] * global));
        result = c[0][reg] * factor;
      }
      const int n = n64 * 64 + lane / 4 % 4 * 16 + warp * 2 + lane / 16 + part * 8;
      output[pair * (gate_up ? 640 : 2560) + n] = __float2bfloat16_rn(result);
    }
  }
}
}  // namespace sm80_decode

#define DECODE_ARGS const __nv_bfloat16* input, const uint32_t* weight, \
    const uint8_t* scales, const float* global_scale, const int* sorted, \
    const int* experts, const int* padded, const float* routing, __nv_bfloat16* output, int tokens
#define DECODE_PASS input, weight, scales, global_scale, sorted, experts, padded, routing, output, tokens
extern "C" __global__ __launch_bounds__(128) void marlin_decode_w13(DECODE_ARGS) {
  sm80_decode::run<true>(DECODE_PASS);
}
extern "C" __global__ __launch_bounds__(128, 16) void marlin_decode_w2(DECODE_ARGS) {
  sm80_decode::run<false>(DECODE_PASS);
}
