// SPDX-License-Identifier: Apache-2.0
#include "hy4.cuh"
#include "fidelity_router.cuh"
#include <cuda_fp8.h>

using namespace hy4;
namespace {
constexpr int tile = 32, threads = 128, k_block = 1024;

__device__ __forceinline__ float2 bf_pair(const bf* a, int k) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a + k));
}

struct Dense {
  const bf* w;
  int stride;
  __device__ __forceinline__ float2 pair(int n, int k) const {
    return bf_pair(w + n * stride, k);
  }
};

struct Expert {
  const uint32_t* w;
  const uint8_t* s;
  float global;

  __device__ static __forceinline__ float e2m1(unsigned q) {
    // Nibbles of this word are twice the eight unsigned E2M1 magnitudes.
    float a = float((0xc8643210u >> (4 * (q & 7))) & 15) * 0.5f;
    return (q & 8) ? -a : a;
  }
  __device__ __forceinline__ float2 pair(int n, int k) const {
    // Invert the existing 16x64 Marlin repack. Adjacent k values live four
    // nibbles apart in the same 32-bit word.
    const int word = ((k / 16) * (latent / 64) + n / 64) * 128
                   + (n & 7) * 16 + ((k & 7) / 2) * 4 + ((n & 63) / 16);
    const int shift = 4 * (((n & 8) / 4) + ((k & 8) / 8));
    const unsigned codes = w[word] >> shift;
    const int t = (n & ~63) + (n & 7) * 8 + ((n & 63) / 8);
    const int col = (t & ~3) + ((t & 1) * 2) + ((t & 2) / 2);
    __nv_fp8_e4m3 scale;
    scale.__x = s[(k / 16) * latent + col];
    const float gain = static_cast<float>(scale) * global;
    return __bfloat1622float2(__floats2bfloat162_rn(e2m1(codes) * gain,
                                                    e2m1(codes >> 16) * gain));
  }
};

__device__ __forceinline__ float add_pair(float acc, float2 x, float2 w) {
  // VDPBF16PS applies the odd product before the even product with RN at each add.
  return __fmaf_rn(x.x, w.x, __fmaf_rn(x.y, w.y, acc));
}

// Pinned eager CPU BF16 linear uses a pair-lane dot for one input row and
// sequential pair products in 1024-column partial sums for batched input.
// The arithmetic follows the logical matrix dimensions, including expert hit counts.
template<int K, class W>
__device__ __forceinline__ void dot(const bf* x, W weights, int n0, bool single,
                                    float* scratch, float* out) {
  const int tid = threadIdx.x;
  if (single) {
    const int lane = tid % 16;
    for (int c = tid / 16; c < tile; c += threads / 16) {
      float acc = 0.f;
      #pragma unroll 1
      for (int k = 2 * lane; k < K; k += 32)
        acc = add_pair(acc, bf_pair(x, k), weights.pair(n0 + c, k));
      acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, 8, 16));
      acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, 4, 16));
      acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, 1, 16));
      acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffff, acc, 2, 16));
      if (lane == 0) out[c] = acc;
    }
  } else {
    constexpr int segments = (K + k_block - 1) / k_block;
    static_assert(segments <= threads / tile);
    int segment = tid / tile, c = tid % tile;
    if (segment < segments) {
      int begin = segment * k_block, end = min(K, begin + k_block);
      float acc = 0.f;
      #pragma unroll 1
      for (int k = begin; k < end; k += 2)
        acc = add_pair(acc, bf_pair(x, k), weights.pair(n0 + c, k));
      scratch[tid] = acc;
    }
    __syncthreads();
    if (tid < tile) {
      float total = scratch[tid];
      #pragma unroll
      for (int i = 1; i < segments; ++i) total = __fadd_rn(total, scratch[i * tile + tid]);
      out[tid] = total;
    }
  }
  __syncthreads();
}

// A half warp owns one expert. Its lanes either evaluate dot4 or one 192-term
// MKL panel apiece. Include the full logical M when a ticket spans microchunks.
__device__ __forceinline__ void router_tile(const bf* x, const bf* w, float* out, int col, int mode) {
  namespace route = hy4_fidelity_router;
  const int tid = threadIdx.x, lane = tid % 16;
  for (int c = tid / 16; c < tile; c += threads / 16) {
    const bf* row = w + (col + c) * hidden;
    auto product = [&](int k) { return route::mul(float(x[k]), float(row[k])); };
    const float part = route::partial(product, mode, lane);
    float total = 0.f;
    if (mode == route::panels) {
      #pragma unroll
      for (int j = 0; j < hidden / route::panel; ++j)
        total = route::add(total, __shfl_sync(0xffffffff, part, j, 16));
    } else {
      const float pair = route::add(part, __shfl_xor_sync(0xffffffff, part, 2, 16));
      total = route::add(pair, __shfl_xor_sync(0xffffffff, pair, 1, 16));
    }
    if (lane == 0) out[col + c] = total;
  }
}
}

extern "C" __global__ void hy4_fidelity_input(
    const bf* x, const bf* pre, const bf* sh_gate, const bf* sh_up, const bf* router,
    bf* pre_out, bf* gate_out, bf* up_out, float* logits, int logical_rows, int router_only) {
  __shared__ float scratch[3 * tile], result[tile];
  const int row = blockIdx.y, column = blockIdx.x * tile + (router_only ? 3 * latent : 0);
  x += row * hidden;
  if (column >= 3 * latent) {
    namespace route = hy4_fidelity_router;
    const int mode = logical_rows == 1 ? route::singleton : logical_rows <= 3 ? route::small : route::panels;
    router_tile(x, router, logits + row * experts, column - 3 * latent, mode);
    return;
  }
  int p = column / latent, col = column % latent;
  const bf* w = p == 0 ? pre : p == 1 ? sh_gate : sh_up;
  bf* out = p == 0 ? pre_out : p == 1 ? gate_out : up_out;
  dot<hidden>(x, Dense{w, hidden}, col, logical_rows == 1, scratch, result);
  if (threadIdx.x < tile)
    out[row * latent + col + threadIdx.x] = __float2bfloat16_rn(result[threadIdx.x]);
}

extern "C" __global__ void hy4_fidelity_route(
    const float* logits, const float* bias, int* ids, float* weights) {
  namespace route = hy4_fidelity_router;
  __shared__ float probs[experts], biased[experts];
  __shared__ int order[experts];
  const int row = blockIdx.x;
  for (int e = threadIdx.x; e < experts; e += blockDim.x) {
    const float prob = route::sigmoid(logits[row * experts + e]);
    probs[e] = prob;
    biased[e] = route::add(prob, bias[e]);
    order[e] = e;
  }
  __syncthreads();
  if (threadIdx.x == 0)
    route::finish(order, biased, probs, ids + row * route::top, weights + row * route::top);
}

extern "C" __global__ void hy4_fidelity_counts(
    const int* ids, int* counts, int pairs, int append) {
  __shared__ int hits[experts];
  for (int e = threadIdx.x; e < experts; e += blockDim.x) hits[e] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < pairs; i += blockDim.x) atomicAdd(&hits[ids[i]], 1);
  __syncthreads();
  for (int e = threadIdx.x; e < experts; e += blockDim.x)
    counts[e] = min(2, hits[e] + (append ? counts[e] : 0));
}

extern "C" __global__ void hy4_fidelity_expert(
    const bf* x, const uint32_t* w, const uint8_t* s, const float* g, const int* ids,
    const int* counts, bf* out, int top) {
  __shared__ float scratch[2 * tile], result[tile];
  const int pair = blockIdx.y, e = ids[pair], col = blockIdx.x * tile;
  Expert weights{w + size_t(e) * latent * latent / 8, s + size_t(e) * latent * latent / 16, g[2 * e]};
  dot<latent>(x + (pair / top) * latent, weights, col, counts[e] == 1, scratch, result);
  if (threadIdx.x < tile)
    out[pair * latent + col + threadIdx.x] = __float2bfloat16_rn(result[threadIdx.x]);
}

extern "C" __global__ void hy4_fidelity_output(
    const bf* routed, const bf* shared, const bf* post, const bf* down, bf* joined, int single) {
  __shared__ float scratch[2 * tile], a[tile], b[tile];
  const int row = blockIdx.y, col = blockIdx.x * tile;
  dot<latent>(routed + row * latent, Dense{post, latent}, col, single != 0, scratch, a);
  dot<latent>(shared + row * latent, Dense{down, latent}, col, single != 0, scratch, b);
  if (threadIdx.x < tile) {
    const int i = threadIdx.x;
    joined[row * hidden + col + i] = __hadd(__float2bfloat16_rn(a[i]), __float2bfloat16_rn(b[i]));
  }
}
