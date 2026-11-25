// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

using Bf16 = __nv_bfloat16;
constexpr int TILE_N = 8;

__device__ __forceinline__ uint32_t word(uint4 v, int i) {
  return (i & 2) ? ((i & 1) ? v.w : v.z) : ((i & 1) ? v.y : v.x);
}

__device__ __forceinline__ uint4 transpose_words(uint4 values, int t) {
  // XOR with d exchanges lane s's word s^d with lane s^d.
  const uint4 diagonal = {
      word(values, t),
      __shfl_xor_sync(0xffffffffu, word(values, t ^ 1), 1),
      __shfl_xor_sync(0xffffffffu, word(values, t ^ 2), 2),
      __shfl_xor_sync(0xffffffffu, word(values, t ^ 3), 3),
  };
  return {word(diagonal, t), word(diagonal, t ^ 1),
          word(diagonal, t ^ 2), word(diagonal, t ^ 3)};
}

template<bool ReadOnly>
__device__ __forceinline__ uint4 load_vector(const uint4* row, int chunk) {
  if (row == nullptr) return {};
  if constexpr (ReadOnly) return __ldg(row + chunk);
  return row[chunk];
}

__device__ __forceinline__ void mma(
    float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#ifdef INKLING_HOST_MMA
  INKLING_HOST_MMA(acc, a0, a1, a2, a3, b0, b1);
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

template<bool M_GT_8, bool K16 = false>
__device__ __forceinline__ void accumulate(
    float (&acc)[4], const uint4* x0, const uint4* x1, uint4 w, int chunk, int t) {
  const uint4 b = transpose_words(w, t);
  const uint4 a0 = transpose_words(load_vector<true>(x0, chunk), t);
  uint4 a1 = {};
  if constexpr (M_GT_8) {
    a1 = transpose_words(load_vector<true>(x1, chunk), t);
  }
  // A registers alternate rows g and g+8 for each group of eight K elements.
  mma(acc, a0.x, a1.x, a0.y, a1.y, b.x, b.y);
  if constexpr (!K16) {
    mma(acc, a0.z, a1.z, a0.w, a1.w, b.z, b.w);
  }
}

__device__ __forceinline__ void store(Bf16* out, float value) {
  *out = __float2bfloat16_rn(value);
}

__device__ __forceinline__ void store(float* out, float value) {
  *out = value;
}

template<bool M_GT_8, typename Out>
__device__ __forceinline__ void run_mma(
    const Bf16* x, const Bf16* w, Out* out, int M, int N, int K, int n0, int lane) {
  const int g = lane >> 2;
  const int t = lane & 3;
  const int chunks = K / 8;
  const auto* x0 = g < M ? reinterpret_cast<const uint4*>(x + int64_t(g) * K) : nullptr;
  const uint4* x1 = nullptr;
  if constexpr (M_GT_8) {
    if (g + 8 < M) x1 = reinterpret_cast<const uint4*>(x + int64_t(g + 8) * K);
  }
  const auto* wr = n0 + g < N ? reinterpret_cast<const uint4*>(w + int64_t(n0 + g) * K) : nullptr;

  float acc[4] = {};
  int k = 0;
  for (; k + 8 <= chunks; k += 8) {
    const uint4 w0 = load_vector<false>(wr, k + t);
    const uint4 w1 = load_vector<false>(wr, k + t + 4);
    accumulate<M_GT_8>(acc, x0, x1, w0, k + t, t);
    accumulate<M_GT_8>(acc, x0, x1, w1, k + t + 4, t);
  }
  if (k + 4 <= chunks) {
    accumulate<M_GT_8>(acc, x0, x1, load_vector<false>(wr, k + t), k + t, t);
    k += 4;
  }
  if (k < chunks) {
    const bool load = t < 2;
    const uint4 w0 = load_vector<false>(load ? wr : nullptr, k + t);
    accumulate<M_GT_8, true>(acc, load ? x0 : nullptr, load ? x1 : nullptr, w0, k + t, t);
  }

  const int n = n0 + 2 * t;
  if (g < M && n < N) {
    Out* y = out + int64_t(g) * N + n;
    store(y, acc[0]);
    if (n + 1 < N) store(y + 1, acc[1]);
  }
  if constexpr (M_GT_8) {
    if (g + 8 < M && n < N) {
      Out* y = out + int64_t(g + 8) * N + n;
      store(y, acc[2]);
      if (n + 1 < N) store(y + 1, acc[3]);
    }
  }
}

template<typename Out>
__device__ __forceinline__ void run_gemm(
    const Bf16* x, const Bf16* w, Out* out, int M, int N, int K) {
  const int64_t tile = int64_t(blockIdx.x) * TILE_N;
  if (M < 1 || M > 16 || N < 1 || K < 1 || tile >= N) return;
  const int n0 = static_cast<int>(tile);
  const int lane = threadIdx.x;
  if ((K & 15) == 0 &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15) == 0) {
    if (M > 8) run_mma<true>(x, w, out, M, N, K, n0, lane);
    else run_mma<false>(x, w, out, M, N, K, n0, lane);
    return;
  }

  const int n = n0 + (lane & 7);
  if (n >= N) return;
  const Bf16* wr = w + int64_t(n) * K;
  for (int m = lane >> 3; m < M; m += 4) {
    const Bf16* xr = x + int64_t(m) * K;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
      sum = __fmaf_rn(__bfloat162float(xr[k]), __bfloat162float(wr[k]), sum);
    }
    store(out + int64_t(m) * N + n, sum);
  }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(32, 32) bf16_gemm_tc_reg_bf16_cuda(
    const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
    int32_t M, int32_t N, int32_t K) {
  run_gemm(x, w, out, M, N, K);
}

extern "C" __global__ void __launch_bounds__(32, 32) bf16_gemm_tc_reg_f32_cuda(
    const __nv_bfloat16* x, const __nv_bfloat16* w, float* out,
    int32_t M, int32_t N, int32_t K) {
  run_gemm(x, w, out, M, N, K);
}
