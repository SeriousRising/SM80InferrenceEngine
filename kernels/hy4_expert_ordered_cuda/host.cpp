// SPDX-License-Identifier: Apache-2.0
#include "ordered.cuh"
#include "singleton_pack32.cuh"
#include <cmath>
#include <cstring>

using namespace hy4;
using namespace hy4::ordered_expert;

namespace {
uint32_t bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

float from_bf(uint16_t u) {
  const uint32_t high = uint32_t(u) << 16;
  float x;
  std::memcpy(&x, &high, sizeof(x));
  return x;
}

uint16_t to_bf(float x) {
  const uint32_t u = bits(x);
  return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}

struct Host {
  using Bf = uint16_t;

  static float scale(uint8_t code) {
    const int exp = (code & 0x78) >> 3, mantissa = code & 7;
    const float magnitude = std::ldexp(float((exp ? 8 : 0) + mantissa), (exp ? exp : 1) - 10);
    return (code & 128) ? -magnitude : magnitude;
  }

  static float accumulate(float acc, const Bf* x, float even, float odd) {
    return std::fma(from_bf(x[0]), from_bf(to_bf(even)),
                    std::fma(from_bf(x[1]), from_bf(to_bf(odd)), acc));
  }
};

struct Pack32Host : Host {
  static uint32_t load_scales(const uint8_t* s) {
    uint32_t word;
    std::memcpy(&word, s, sizeof(word));
    return word;
  }

  static float finite_ue4m3(unsigned code) {
    if (code < 8) return float(code) * 0x1p-9f;
    const uint32_t word = (code + 960) << 20;
    float value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
  }
};
}

extern "C" void ordered_expert_host(
    const uint16_t* x, const uint32_t* w, const uint8_t* s, const float* g, const int* ids,
    const int* counts, uint16_t* out, int top, int pairs) {
  #pragma omp parallel for schedule(dynamic, 1)
  for (int pair = 0; pair < pairs; ++pair) {
    const int e = ids[pair];
    const auto* row = x + (pair / top) * latent;
    for (int col = 0; col < latent; col += n_tile) {
      for (int lane = 0; lane < n_tile; ++lane) {
        const bool single = counts[e] == 1;
        const int n = col + (single ? lane : batched_column(lane));
        const Projection<Host> matrix{w + size_t(e) * latent * latent / 8,
                                     s + size_t(e) * latent * latent / 16, g[2 * e], Column(n)};
        float acc;
        if (single) {
          float sums[16];
          for (int i = 0; i < 16; ++i) sums[i] = matrix.singleton_lane(row, i);
          for (int i = 0; i < 8; ++i) sums[i] += sums[i + 8];
          for (int i = 0; i < 4; ++i) sums[i] += sums[i + 4];
          acc = (sums[0] + sums[1]) + (sums[2] + sums[3]);
        } else {
          acc = matrix.segment(row, 0) + matrix.segment(row, 1);
        }
        out[pair * latent + n] = to_bf(acc);
      }
    }
  }
}

extern "C" void singleton_pack32_host(
    const uint16_t* x, const uint32_t* w, const uint8_t* s, const float* g, const int* ids,
    const int* counts, uint16_t* out, int top, int pairs) {
  #pragma omp parallel for schedule(dynamic, 1)
  for (int pair = 0; pair < pairs; ++pair) {
    const int e = ids[pair];
    if (counts[e] != 1) continue;
    const auto* row = top == 1 ? x + pair * latent : x;
    for (int tile = 0; tile < latent / pack32_tile; ++tile) {
      for (int warp = 0; warp < threads / 32; ++warp) {
        Pack32Sums partial[32];
        for (int lane = 0; lane < 32; ++lane)
          partial[lane] = pack32_dot<Pack32Host>(row, w + size_t(e) * latent * latent / 8,
                                                 s + size_t(e) * latent * latent / 16,
                                                 g[2 * e], Pack32Lane(tile, warp, lane));
        for (int lane = 0; lane < 4; ++lane) {
          const Pack32Lane layout(tile, warp, lane);
          auto finish = [&](float Pack32Sums::*first, float Pack32Sums::*second) {
            float p[4];
            for (int k = 0; k < 4; ++k) {
              const int i = lane + 4 * k;
              p[k] = (partial[i].*first + partial[i + 16].*first)
                   + (partial[i].*second + partial[i + 16].*second);
            }
            return to_bf((p[0] + p[1]) + (p[2] + p[3]));
          };
          out[pair * latent + layout.n] = finish(&Pack32Sums::lo0, &Pack32Sums::lo8);
          out[pair * latent + layout.n + 8] = finish(&Pack32Sums::hi0, &Pack32Sums::hi8);
        }
      }
    }
  }
}
