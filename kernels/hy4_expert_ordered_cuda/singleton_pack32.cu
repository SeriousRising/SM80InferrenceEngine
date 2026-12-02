// SPDX-License-Identifier: Apache-2.0
#include "../hy4_moe_cuda/hy4.cuh"
#include "singleton_pack32.cuh"

using namespace hy4;
using namespace hy4::ordered_expert;

namespace {
struct Sm80 {
  using Bf = bf;

  __device__ static __forceinline__ uint32_t load_scales(const uint8_t* s) {
    return *reinterpret_cast<const uint32_t*>(s);
  }

  __device__ static __forceinline__ float finite_ue4m3(unsigned code) {
    // Fixture packing admits only 0..126. The normal exponent bias differs by 120.
    return code < 8 ? float(code) * 0x1p-9f : __uint_as_float((code + 960) << 20);
  }

  __device__ static __forceinline__ float accumulate(float acc, const bf* x, float even, float odd) {
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x));
    const float2 w = __bfloat1622float2(__floats2bfloat162_rn(even, odd));
    return __fmaf_rn(a.x, w.x, __fmaf_rn(a.y, w.y, acc));
  }
};

__device__ __forceinline__ bf finish(float first, float second) {
  // These masks are W9's logical XORs 8, 4, 1, 2 in the packed lane order.
  first = __fadd_rn(first, __shfl_xor_sync(0xffffffff, first, 16));
  second = __fadd_rn(second, __shfl_xor_sync(0xffffffff, second, 16));
  float acc = __fadd_rn(first, second);
  acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, 4));
  acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, 8));
  return __float2bfloat16_rn(acc);
}
}  // namespace

extern "C" __global__ void hy4_singleton_expert_pack32_v1(
    const bf* x, const uint32_t* w, const uint8_t* s, const float* g, const int* ids,
    const int* counts, bf* out, int top) {
  static_assert(latent == 1536 && threads == 4 * 32);
  const int pair = blockIdx.y, e = ids[pair], lane = threadIdx.x % 32;
  if (counts[e] != 1) return;
  const Pack32Lane layout(blockIdx.x, threadIdx.x / 32, lane);
  const bf* row = top == 1 ? x + pair * latent : x;
  const auto sum = pack32_dot<Sm80>(row, w + size_t(e) * latent * latent / 8,
                                   s + size_t(e) * latent * latent / 16, g[2 * e], layout);
  const bf lo = finish(sum.lo0, sum.lo8);
  const bf hi = finish(sum.hi0, sum.hi8);
  if (lane < 4) {
    out[pair * latent + layout.n] = lo;
    out[pair * latent + layout.n + 8] = hi;
  }
}
