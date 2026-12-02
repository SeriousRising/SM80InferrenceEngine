// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ordered.cuh"

#ifdef __CUDACC__
#define HY4_PACK32_INLINE __device__ __forceinline__
#else
#define HY4_PACK32_INLINE inline
#endif

namespace hy4::ordered_expert {
constexpr int pack32_tile = 32;

struct Pack32Lane {
  int n, k, word, scale, scale_shift;

  HY4_PACK32_INLINE Pack32Lane(int tile, int warp, int lane)
      : n((tile / 2) * 64 + (tile % 2) * 4 + warp + (lane % 4) * 16),
        k((lane & 16) + (lane & 12) / 2),
        word((tile / 2) * 128 + (n & 7) * 16 + (lane & 15)),
        scale((n & ~63) + (n & 7) * 8 + (lane & 2) * 2),
        scale_shift((lane & 1) * 8) {}
};

struct Pack32Sums {
  float lo0 = 0.f, lo8 = 0.f, hi0 = 0.f, hi8 = 0.f;
};

template<class Math>
HY4_PACK32_INLINE Pack32Sums pack32_dot(const typename Math::Bf* x, const uint32_t* w,
                                      const uint8_t* s, float global, Pack32Lane lane) {
  using Dot = Projection<Math>;
  Pack32Sums sum;
  for (int k = lane.k; k < latent; k += 32) {
    const int group = k / 16;
    const uint32_t codes = w[group * (latent / 64) * 128 + lane.word];
    const uint32_t scales = Math::load_scales(s + group * latent + lane.scale) >> lane.scale_shift;
    const float lo = Math::finite_ue4m3(scales & 255) * global;
    const float hi = Math::finite_ue4m3((scales >> 16) & 255) * global;
    // A Marlin word holds two column outputs and the K pairs eight apart.
    sum.lo0 = Dot::pair(sum.lo0, x + k,     codes,       lo);
    sum.lo8 = Dot::pair(sum.lo8, x + k + 8, codes >> 4,  lo);
    sum.hi0 = Dot::pair(sum.hi0, x + k,     codes >> 8,  hi);
    sum.hi8 = Dot::pair(sum.hi8, x + k + 8, codes >> 12, hi);
  }
  return sum;
}
}  // namespace hy4::ordered_expert

#undef HY4_PACK32_INLINE
