// SPDX-License-Identifier: Apache-2.0
// Pinned ATen/MKL FP32 routing for a [M,3072] input and [512,3072] trained gate.
// The exponential polynomial and license are in runtime/src/executor/hy4/aten_exp.rs.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace hy4_fidelity_router {
#ifdef __CUDACC__
#define HY4_ROUTER_INLINE __device__ __forceinline__
HY4_ROUTER_INLINE float bits(uint32_t v) { return __uint_as_float(v); }
HY4_ROUTER_INLINE float add(float a, float b) { return __fadd_rn(a, b); }
HY4_ROUTER_INLINE float mul(float a, float b) { return __fmul_rn(a, b); }
HY4_ROUTER_INLINE float fma(float a, float b, float c) { return __fmaf_rn(a, b, c); }
HY4_ROUTER_INLINE float div(float a, float b) { return __fdiv_rn(a, b); }
#else
#define HY4_ROUTER_INLINE inline
HY4_ROUTER_INLINE float bits(uint32_t v) { float f; std::memcpy(&f, &v, sizeof(v)); return f; }
HY4_ROUTER_INLINE float add(float a, float b) { return a + b; }
HY4_ROUTER_INLINE float mul(float a, float b) { return a * b; }
HY4_ROUTER_INLINE float fma(float a, float b, float c) { return std::fma(a, b, c); }
HY4_ROUTER_INLINE float div(float a, float b) { return a / b; }
#endif
constexpr int width = 3072, experts = 512, top = 16, panel = 192;
// ABI modes: singleton, small matrix (M=2,3), and 192-column MKL panels (M>=4).
constexpr int panels = 0, singleton = 1, small = 2;

template<class Term>
HY4_ROUTER_INLINE float partial(Term term, int mode, int lane) {
  float sum = 0.f;
  if (mode == panels) {
    for (int k = lane * panel; k < (lane + 1) * panel; ++k) sum = add(sum, term(k));
  } else if (lane < 4) {
    const int first = mode == singleton ? 4 : 0;
    if (mode == singleton && lane == 0)
      for (int k = 0; k < 4; ++k) sum = add(sum, term(k));
    for (int k = first + lane; k < width; k += 4) sum = add(sum, term(k));
  }
  return sum;
}

HY4_ROUTER_INLINE float sigmoid(float x) {
  const float z = -x;
  if (z < -104.f) return 1.f;
  if (z > 100.f) return 0.f;
  const float q = nearbyintf(mul(z, bits(0x3fb8aa3b)));
  const float r = fma(q, bits(0xb5bfbe8e), fma(q, bits(0xbf317200), z));
  float p = bits(0x39502bda);
  p = fma(p, r, bits(0x3ab696c9));
  p = fma(p, r, bits(0x3c0888a6));
  p = fma(p, r, bits(0x3d2aaa7a));
  p = fma(p, r, bits(0x3e2aaaab));
  p = fma(p, r, bits(0x3f000000));
  const float frac = add(1.f, fma(mul(r, r), p, r));
  const int exponent = static_cast<int>(q), half = exponent >> 1;
  const float ex = mul(mul(frac, bits(uint32_t(127 + half) << 23)),
                       bits(uint32_t(127 + exponent - half) << 23));
  return div(1.f, add(1.f, ex));
}

HY4_ROUTER_INLINE void swap_ids(int& a, int& b) { const int t = a; a = b; b = t; }

// Decreasing-score heap selection is the depth-limit branch of the capture backend's
// introselect. Preserve movement of equal keys as well as the chosen membership.
HY4_ROUTER_INLINE void adjust_heap(int* ids, const float* score, int size, int hole, int value) {
  const int start = hole;
  while (2 * hole + 1 < size) {
    int child = 2 * hole + 1;
    if (child + 1 < size && !(score[ids[child + 1]] > score[ids[child]])) ++child;
    ids[hole] = ids[child];
    hole = child;
  }
  while (hole > start && score[ids[(hole - 1) / 2]] > score[value]) {
    ids[hole] = ids[(hole - 1) / 2];
    hole = (hole - 1) / 2;
  }
  ids[hole] = value;
}

HY4_ROUTER_INLINE void select(int* ids, const float* score) {
  int lo = 0, hi = experts, depth = 18;  // 2 * floor(log2(512))
  while (hi - lo > 3) {
    if (depth-- == 0) {
      const int size = top - lo;
      for (int i = size / 2 - 1; i >= 0; --i)
        adjust_heap(ids + lo, score, size, i, ids[lo + i]);
      for (int i = top; i < hi; ++i) {
        if (score[ids[i]] > score[ids[lo]]) {
          const int value = ids[i];
          ids[i] = ids[lo];
          adjust_heap(ids + lo, score, size, 0, value);
        }
      }
      swap_ids(ids[lo], ids[top - 1]);
      return;
    }
    const int a = lo + 1, b = lo + (hi - lo) / 2, c = hi - 1;
    const float x = score[ids[a]], y = score[ids[b]], z = score[ids[c]];
    const int median = x > y ? (y > z ? b : (x > z ? c : a)) : (x > z ? a : (y > z ? c : b));
    swap_ids(ids[lo], ids[median]);
    const float pivot = score[ids[lo]];
    int left = lo + 1, right = hi;
    while (true) {
      while (score[ids[left]] > pivot) ++left;
      do { --right; } while (score[ids[right]] < pivot);
      if (left >= right) break;
      swap_ids(ids[left++], ids[right]);
    }
    if (left < top) lo = left;
    else hi = left;
  }
  for (int i = lo + 1; i < hi; ++i)
    for (int j = i; j > lo && score[ids[j]] > score[ids[j - 1]]; --j)
      swap_ids(ids[j], ids[j - 1]);
}

HY4_ROUTER_INLINE void finish(int* ids, const float* biased, const float* probs, int* out, float* weights) {
  select(ids, biased);
  float sum = 0.f;
  for (int i = 0; i < 8; ++i) sum = add(sum, add(probs[ids[i]], probs[ids[i + 8]]));
  const float denominator = add(sum, 1e-20f);
  // The eager expert loop accumulates BF16 results in ascending expert-ID order.
  for (int i = 0; i < top; ++i) {
    const int id = ids[i];
    int j = i;
    for (; j > 0 && out[j - 1] > id; --j) { out[j] = out[j - 1]; weights[j] = weights[j - 1]; }
    out[j] = id;
    weights[j] = mul(div(probs[id], denominator), 3.998f);
  }
}
#undef HY4_ROUTER_INLINE
}  // namespace hy4_fidelity_router
