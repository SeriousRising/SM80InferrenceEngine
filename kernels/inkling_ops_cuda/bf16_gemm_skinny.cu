// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int THREADS = 128;
constexpr int WARP = 32;
constexpr int MAX_M = 8;
constexpr int VECTOR = 8;

__device__ __forceinline__ bool valid_shape(int32_t m, int32_t n, int32_t k) {
  return m > 0 && m <= MAX_M && n > 0 && k > 0;
}

__device__ __forceinline__ bool vector_aligned(
    const __nv_bfloat16* x, const __nv_bfloat16* w, uint32_t k) {
  return (k & (VECTOR - 1)) == 0 &&
         ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15) == 0;
}

__device__ __forceinline__ float accumulate_pair(float acc, uint32_t x, uint32_t w) {
  acc = __fmaf_rn(__uint_as_float(x << 16), __uint_as_float(w << 16), acc);
  return __fmaf_rn(__uint_as_float(x & 0xffff0000u), __uint_as_float(w & 0xffff0000u), acc);
}

__device__ __forceinline__ float dot_vector(float sum, uint4 x, uint4 w) {
  sum = accumulate_pair(sum, x.x, w.x);
  sum = accumulate_pair(sum, x.y, w.y);
  sum = accumulate_pair(sum, x.z, w.z);
  return accumulate_pair(sum, x.w, w.w);
}

template<int Second, int M>
__device__ __forceinline__ void accumulate_vectors(
    float (&acc)[M], const uint4* x, const uint4* w, uint32_t chunk, uint32_t chunks) {
  const uint4 w0 = w[chunk];
  uint4 w1;
  if constexpr (Second != 0) {
    w1 = w[chunk + Second];
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const uint4* row = x + static_cast<int64_t>(m) * chunks + chunk;
    acc[m] = dot_vector(acc[m], __ldg(row), w0);
    if constexpr (Second != 0) {
      acc[m] = dot_vector(acc[m], __ldg(row + Second), w1);
    }
  }
}

template<int Width>
__device__ __forceinline__ float reduce(float value, uint32_t mask) {
#pragma unroll
  for (int delta = Width / 2; delta > 0; delta /= 2) {
    value += __shfl_xor_sync(mask, value, delta);
  }
  return value;
}

__device__ __forceinline__ void store(__nv_bfloat16* out, float value) {
  *out = __float2bfloat16_rn(value);
}

__device__ __forceinline__ void store(float* out, float value) {
  *out = value;
}

template<int M, int Width, int Step, typename Out>
__device__ __forceinline__ void run_skinny(
    const __nv_bfloat16* x, const __nv_bfloat16* w, Out* out,
    int32_t n, int32_t N, uint32_t K, float* shared) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & (Width - 1);
  const uint32_t first = tid & (Step - 1);
  float acc[M] = {};
  w += static_cast<int64_t>(n) * K;

  if (vector_aligned(x, w, K)) {
    const uint32_t chunks = K / VECTOR;
    const auto* xv = reinterpret_cast<const uint4*>(x);
    const auto* wv = reinterpret_cast<const uint4*>(w);
    if constexpr (Width == VECTOR) {
      if (K == 64) {
        accumulate_vectors<0>(acc, xv, wv, first, VECTOR);
      } else {
        for (uint32_t chunk = first; chunk < chunks; chunk += Step) {
          accumulate_vectors<0>(acc, xv, wv, chunk, chunks);
        }
      }
    } else {
      uint32_t chunk = first;
      for (; chunk + Step < chunks; chunk += 2 * Step) {
        accumulate_vectors<Step>(acc, xv, wv, chunk, chunks);
      }
      if (chunk < chunks) {
        accumulate_vectors<0>(acc, xv, wv, chunk, chunks);
      }
    }
  } else {
    for (uint32_t k = first; k < K; k += Step) {
      const float weight = __bfloat162float(w[k]);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float input = __bfloat162float(x[static_cast<int64_t>(m) * K + k]);
        acc[m] = __fmaf_rn(input, weight, acc[m]);
      }
    }
  }

  // Partial CTAs may have inactive 8-lane groups within an otherwise active warp.
  const uint32_t mask = Width == WARP ? 0xffffffffu : 0xffu << (tid & (WARP - Width));
  if constexpr (Step == THREADS) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float value = reduce<Width>(acc[m], mask);
      if (lane == 0) {
        shared[(tid / WARP) * MAX_M + m] = value;
      }
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float sum = (shared[m] + shared[MAX_M + m]) +
                          (shared[2 * MAX_M + m] + shared[3 * MAX_M + m]);
        store(out + static_cast<int64_t>(m) * N + n, sum);
      }
    }
  } else {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float value = reduce<Width>(acc[m], mask);
      if (lane == 0) {
        store(out + static_cast<int64_t>(m) * N + n, value);
      }
    }
  }
}

template<int Width, int Step, typename Out>
__device__ __forceinline__ void dispatch_skinny(
    const __nv_bfloat16* x, const __nv_bfloat16* w, Out* out,
    int32_t M, int32_t n, int32_t N, uint32_t K, float* shared = nullptr) {
#define SKINNY_CASE(rows) \
  case rows: return run_skinny<rows, Width, Step>(x, w, out, n, N, K, shared)
  switch (M) {
    SKINNY_CASE(1);
    SKINNY_CASE(2);
    SKINNY_CASE(3);
    SKINNY_CASE(4);
    SKINNY_CASE(5);
    SKINNY_CASE(6);
    SKINNY_CASE(7);
    SKINNY_CASE(8);
  }
#undef SKINNY_CASE
}

template<typename Out>
__device__ __forceinline__ void run_warp_rows(
    const __nv_bfloat16* x, const __nv_bfloat16* w, Out* out,
    int32_t M, int32_t N, int32_t K) {
  const int64_t n = static_cast<int64_t>(blockIdx.x) * (THREADS / WARP) + threadIdx.x / WARP;
  if (valid_shape(M, N, K) && n < N) {
    dispatch_skinny<WARP, WARP>(x, w, out, M, static_cast<int32_t>(n), N, K);
  }
}

} // namespace

extern "C" __global__ void __launch_bounds__(128)
bf16_gemm_skinny_bf16_cuda(
    const __nv_bfloat16* x_ptr, const __nv_bfloat16* w_ptr, __nv_bfloat16* out_ptr,
    int32_t M, int32_t N, int32_t K) {
  run_warp_rows(x_ptr, w_ptr, out_ptr, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128)
bf16_gemm_skinny_f32_cuda(
    const __nv_bfloat16* x_ptr, const __nv_bfloat16* w_ptr, float* out_ptr,
    int32_t M, int32_t N, int32_t K) {
  run_warp_rows(x_ptr, w_ptr, out_ptr, M, N, K);
}

extern "C" __global__ void __launch_bounds__(128)
bf16_gemm_skinny_batched_smalln_bf16_cuda(
    const __nv_bfloat16* x_ptr, const __nv_bfloat16* w_ptr, __nv_bfloat16* out_ptr,
    int32_t M, int32_t N, int32_t K, int32_t batch_count,
    int64_t x_stride, int64_t w_stride, int64_t out_stride) {
  const int64_t batch = blockIdx.y;
  const int64_t n = blockIdx.x;
  if (!valid_shape(M, N, K) || batch >= batch_count || n >= N) {
    return;
  }

  __shared__ float shared[THREADS / WARP * MAX_M];
  dispatch_skinny<WARP, THREADS>(
      x_ptr + batch * x_stride, w_ptr + batch * w_stride, out_ptr + batch * out_stride,
      M, static_cast<int32_t>(n), N, K, shared);
}

extern "C" __global__ void __launch_bounds__(128)
bf16_gemm_skinny_batched_k64_f32_cuda(
    const __nv_bfloat16* x_ptr, const __nv_bfloat16* w_ptr, float* out_ptr,
    int32_t M, int32_t N, int32_t K, int32_t batch_count,
    int64_t x_stride, int64_t w_stride, int64_t out_stride) {
  const int64_t batch = blockIdx.y;
  const int64_t n = static_cast<int64_t>(blockIdx.x) * (THREADS / VECTOR) + threadIdx.x / VECTOR;
  if (!valid_shape(M, N, K) || batch >= batch_count || n >= N) {
    return;
  }

  dispatch_skinny<VECTOR, VECTOR>(
      x_ptr + batch * x_stride, w_ptr + batch * w_stride, out_ptr + batch * out_stride,
      M, static_cast<int32_t>(n), N, K);
}
