// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef __CUDACC__
#define DECODE_HD __host__ __device__
#else
#define DECODE_HD
#endif

namespace sm80_decode {
constexpr int max_m = 5;
constexpr int topk = 10;
constexpr int tile_n = 64;
constexpr int tile_k = 64;
constexpr int threads = 128;

DECODE_HD constexpr int scale_index(int k16, int n, int size_n) {
  const int local = n % 64;
  const int transposed = (local % 8) * 8 + local / 8;
  const int interleaved = (transposed & ~3) +
                          (transposed % 4 == 1 ? 2 : transposed % 4 == 2 ? 1 : transposed % 4);
  return k16 * size_n + n / 64 * 64 + interleaved;
}

DECODE_HD constexpr int word_index(int k16, int n64, int lane, int warp, int size_n) {
  return (k16 * (size_n / 64) + n64) * 128 + lane * 4 + warp;
}

DECODE_HD constexpr int nibble_index(int k, int n) {
  return (k % 2) * 4 + (n % 16 / 8) * 2 + (k % 16 / 8);
}
}  // namespace sm80_decode
#undef DECODE_HD
