// SPDX-License-Identifier: Apache-2.0
#include "../hy4_moe_cuda/hy4.cuh"
#include "ordered.cuh"
#include <cuda_fp8.h>

using namespace hy4;
using namespace hy4::ordered_expert;

namespace {
struct Sm80 {
  using Bf = bf;

  __device__ static __forceinline__ float scale(uint8_t code) {
    __nv_fp8_e4m3 v;
    v.__x = code;
    return static_cast<float>(v);
  }

  __device__ static __forceinline__ float accumulate(float acc, const bf* x, float even, float odd) {
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x));
    const float2 w = __bfloat1622float2(__floats2bfloat162_rn(even, odd));
    return __fmaf_rn(a.x, w.x, __fmaf_rn(a.y, w.y, acc));
  }
};
}

extern "C" __global__ void hy4_ordered_expert_n64_v1(
    const bf* x, const uint32_t* w, const uint8_t* s, const float* g, const int* ids,
    const int* counts, bf* out, int top) {
  static_assert(latent == 1536 && threads == 2 * n_tile);
  __shared__ float first[n_tile];
  const int pair = blockIdx.y, e = ids[pair], n0 = blockIdx.x * n_tile;
  const int tid = threadIdx.x;
  x += (pair / top) * latent;
  out += pair * latent + n0;
  w += size_t(e) * latent * latent / 8;
  s += size_t(e) * latent * latent / 16;
  const float global = g[2 * e];

  if (counts[e] == 1) {
    const int lane = tid % 16;
    for (int n = tid / 16; n < n_tile; n += threads / 16) {
      const Projection<Sm80> matrix{w, s, global, Column(n0 + n)};
      float acc = matrix.singleton_lane(x, lane);
      acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, 8, 16));
      acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, 4, 16));
      acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, 1, 16));
      acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, 2, 16));
      if (lane == 0) out[n] = __float2bfloat16_rn(acc);
    }
  } else {
    const int n = batched_column(tid % n_tile), part = tid / n_tile;
    const Projection<Sm80> matrix{w, s, global, Column(n0 + n)};
    const float acc = matrix.segment(x, part);
    if (part == 0) first[tid] = acc;
    __syncthreads();
    if (part == 1) out[n] = __float2bfloat16_rn(__fadd_rn(first[tid - n_tile], acc));
  }
}
