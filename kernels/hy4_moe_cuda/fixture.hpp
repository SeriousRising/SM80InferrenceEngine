// The dense expert payload has eight independently generated output-row patterns.
// This keeps a full-width CPU oracle practical at 96 x 16 routes.
#pragma once
#include "shape.hpp"
#include <cstdint>
#ifdef __CUDACC__
#define HY4_FIXTURE_HD __host__ __device__
#else
#define HY4_FIXTURE_HD
#endif

namespace fixture {
constexpr int classes = 8;

HY4_FIXTURE_HD inline unsigned mix(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  return x ^ (x >> 16);
}

HY4_FIXTURE_HD inline int row_class(int n) {
  return (n ^ (n >> 3) ^ (n >> 6) ^ (n >> 9)) % classes;
}

HY4_FIXTURE_HD inline unsigned signature(int projection, int expert, int c) {
  return mix((projection * hy4::experts + expert) * classes + c);
}
HY4_FIXTURE_HD inline int code(unsigned sig, int k) {
  return mix(sig + unsigned(k)) >> 28;
}
HY4_FIXTURE_HD inline int scale(unsigned sig, int group) {
  return 0x20 + (mix((sig ^ 0x5ce2U) + unsigned(group)) >> 27);
}
HY4_FIXTURE_HD inline float global(int projection, int expert) {
  const float base = projection == 0 ? .125f : projection == 1 ? .03125f : .015625f;
  return (expert & 1) ? base : base * .5f;
}
inline float hidden_value(int row, int col) {
  return (int(mix(0x79a011U + row * hy4::hidden + col) >> 24) - 128) / 32.f;
}
inline float bias(int e) { return ((e * 73 % 512) - 256) / 8192.f; }

// Each BF16 dense projection has one nonzero dyadic weight per output row.
inline int input_col(int proj, int n) {
  if (proj == 3) return n;
  const int strides[] = {5, 7, 11};
  return (n * strides[proj] + 17 * proj + 11) % hy4::hidden;
}
inline float input_coeff(int proj, int n) {
  if (proj == 3) return 1.f;
  const float c[] = {1.f, 4.f, 8.f};
  return (n & 4) ? -c[proj] : c[proj];
}
inline int output_col(int proj, int n) {
  return (n * (proj ? 7 : 5) + 13 * proj + 3) % hy4::latent;
}
inline float output_coeff(int proj, int n) {
  float w = proj ? .125f : .5f;
  return (n & 2) ? -w : w;
}
inline float norm_gain(int i) { return (i & 1) ? .875f : 1.125f; }
}
#undef HY4_FIXTURE_HD
