// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../hy4_moe_cuda/shape.hpp"
#include <stdint.h>

#ifdef __CUDACC__
#define HY4_EXPERT_INLINE __device__ __forceinline__
#else
#define HY4_EXPERT_INLINE inline
#endif

namespace hy4::ordered_expert {
constexpr int n_tile = 64;
constexpr int threads = 128;
constexpr int k_split = 1024;

struct Column {
  int word, scale, shift;

  HY4_EXPERT_INLINE explicit Column(int n)
      : word(n / 64 * 128 + (n & 7) * 16 + (n & 63) / 16),
        scale(scale_index(n)), shift(n & 8) {}

  HY4_EXPERT_INLINE static int scale_index(int n) {
    const int transposed = (n & ~63) + (n & 7) * 8 + (n & 63) / 8;
    return (transposed & ~3) + ((transposed & 1) << 1) + ((transposed & 2) >> 1);
  }
};

HY4_EXPERT_INLINE int batched_column(int lane) {
  // Eight neighboring lanes consume the four consecutive N-group words
  // for the same K pair. The adjacent lanes that need the same word broadcast.
  return (lane & 7) * 8 + lane / 8;
}

HY4_EXPERT_INLINE float e2m1(unsigned code) {
  const float magnitude = float((0xc8643210u >> (4 * (code & 7))) & 15) * 0.5f;
  return (code & 8) ? -magnitude : magnitude;
}

template<class Math>
struct Projection {
  const uint32_t* words;
  const uint8_t* scales;
  float global;
  Column col;

  HY4_EXPERT_INLINE float gain(int k) const {
    return Math::scale(scales[(k / 16) * latent + col.scale]) * global;
  }

  HY4_EXPERT_INLINE const uint32_t* group(int k) const {
    return words + (k / 16) * (latent / 64) * 128 + col.word;
  }

  HY4_EXPERT_INLINE static float pair(float acc, const typename Math::Bf* x, unsigned codes, float gain) {
    return Math::accumulate(acc, x, e2m1(codes) * gain, e2m1(codes >> 16) * gain);
  }

  HY4_EXPERT_INLINE float singleton_lane(const typename Math::Bf* x, int lane) const {
    const int k0 = 2 * lane;
    const int offset = ((k0 & 7) / 2) * 4;
    const int shift = col.shift + ((k0 & 8) / 8) * 4;
    float acc = 0.f;
    for (int k = k0; k < latent; k += 32)
      acc = pair(acc, x + k, group(k)[offset] >> shift, gain(k));
    return acc;
  }

  HY4_EXPERT_INLINE float segment(const typename Math::Bf* x, int segment) const {
    const int first = segment * k_split;
    const int end = segment ? latent : k_split;
    float acc = 0.f;
    for (int k = first; k < end; k += 16) {
      const float scale = gain(k);
      const uint32_t* w = group(k);
      const unsigned w0 = w[0] >> col.shift, w1 = w[4] >> col.shift;
      const unsigned w2 = w[8] >> col.shift, w3 = w[12] >> col.shift;
      // Each packed word also owns the pair eight K columns later.
      acc = pair(acc, x + k,      w0, scale);
      acc = pair(acc, x + k + 2,  w1, scale);
      acc = pair(acc, x + k + 4,  w2, scale);
      acc = pair(acc, x + k + 6,  w3, scale);
      acc = pair(acc, x + k + 8,  w0 >> 4, scale);
      acc = pair(acc, x + k + 10, w1 >> 4, scale);
      acc = pair(acc, x + k + 12, w2 >> 4, scale);
      acc = pair(acc, x + k + 14, w3 >> 4, scale);
    }
    return acc;
  }
};
}  // namespace hy4::ordered_expert

#undef HY4_EXPERT_INLINE
