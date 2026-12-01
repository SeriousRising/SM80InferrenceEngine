// SPDX-License-Identifier: Apache-2.0
#include "hy4.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <mma.h>

using namespace hy4;

extern "C" __global__ void hy4_router_top16(
    const float* logits, const float* bias, int* ids, float* weights) {
  using Sort = cub::BlockRadixSort<float, 128, 4, int>;
  __shared__ Sort::TempStorage sort;
  __shared__ float scores[experts];
  __shared__ int selected[top_k];
  float keys[4];
  int indices[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    int e = 4 * threadIdx.x + j;
    float s = 1.f / (1.f + expf(-logits[blockIdx.x * experts + e]));
    scores[e] = s;
    keys[j] = s + bias[e];
    indices[j] = e;
  }
  // Stable blocked input order selects the lower expert id at an exact tie.
  Sort(sort).SortDescending(keys, indices);
  if (threadIdx.x < 4)
    for (int j = 0; j < 4; ++j) selected[4 * threadIdx.x + j] = indices[j];
  __syncthreads();
  if (threadIdx.x < top_k) {
    const int e = selected[threadIdx.x];
    int slot = 0;
    #pragma unroll
    for (int i = 0; i < top_k; ++i) slot += selected[i] < e;
    const float s = scores[e];
    float sum = s;
    #pragma unroll
    for (int step = 8; step; step /= 2) sum += __shfl_xor_sync(0xffff, sum, step, 16);
    const int pos = blockIdx.x * top_k + slot;
    ids[pos] = e;
    weights[pos] = (s / (sum + 1.e-20f)) * route_scale;
  }
}

extern "C" __global__ void hy4_align8(
    const int* ids, int* sorted, int* blocks, int* total, int rows) {
  using Scan = cub::BlockScan<int, 256>;
  __shared__ Scan::TempStorage scan;
  __shared__ int offsets[experts];
  extern __shared__ unsigned char hits[];
  if (rows < 1 || rows > 96 || blockDim.x != 256) __trap();
  const int tid = threadIdx.x, lane = tid % 32;
  const int pairs = rows * top_k, warps = (pairs + 31) / 32;
  for (int i = tid; i < warps * experts; i += 256) hits[i] = 0;
  __syncthreads();
  for (int base = 0; base < pairs; base += 256) {
    int p = base + tid, e = p < pairs ? ids[p] : -1;
    unsigned peers = __match_any_sync(0xffffffff, e);
    if (p < pairs && lane == __ffs(peers) - 1) hits[(p / 32) * experts + e] = __popc(peers);
  }
  __syncthreads();
  const int first = 2 * tid;
  int count[2] = {};
  for (int w = 0; w < warps; ++w)
    for (int j = 0; j < 2; ++j) count[j] += hits[w * experts + first + j];
  int padded0 = (count[0] + 7) & ~7, padded1 = (count[1] + 7) & ~7;
  int start;
  Scan(scan).ExclusiveSum(padded0 + padded1, start);
  offsets[first] = start;
  offsets[first + 1] = start + padded0;
  if (tid == 255) *total = start + padded0 + padded1;
  for (int j = 0; j < 2; ++j) {
    int off = offsets[first + j], padded = j ? padded1 : padded0;
    for (int i = 0; i < padded; i += 8) blocks[(off + i) / 8] = first + j;
    for (int i = count[j]; i < padded; ++i) sorted[off + i] = pairs;
  }
  __syncthreads();
  for (int base = 0; base < pairs; base += 256) {
    const int p = base + tid, e = p < pairs ? ids[p] : -1;
    unsigned peers = __match_any_sync(0xffffffff, e);
    if (p < pairs) {
      int pos = offsets[e] + __popc(peers & ((1u << lane) - 1));
      for (int w = 0; w < p / 32; ++w) pos += hits[w * experts + e];
      sorted[pos] = p;
    }
  }
}

extern "C" __global__ void hy4_swiglu(const bf* gate, const bf* up, bf* out, int count, int capped) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float g = float(gate[i]), u = float(up[i]);
  if (capped) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  // Eager BF16 SiLU rounds before the multiply.
  out[i] = __hmul(__float2bfloat16_rn(g / (1.f + expf(-g))), __float2bfloat16_rn(u));
}

extern "C" __global__ void hy4_reduce(const bf* down, const float* weights, bf* out, int rows) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * latent) return;
  int first = (i / latent) * top_k;
  bf sum = __float2bfloat16_rn(0.f);
  // The router emits ascending id order, the order of upstream expert index_add_.
  for (int j = 0; j < top_k; ++j) {
    float product = float(down[(first + j) * latent + i % latent]) * weights[first + j];
    sum = __hadd(sum, __float2bfloat16_rn(product));
  }
  out[i] = sum;
}

namespace {
namespace wmma = nvcuda::wmma;
using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;

// One warp owns an output tile. Only the last row tile needs a predicated A load.
__device__ __forceinline__ void dot_tile(
    const bf* x, const bf* w, int k, int row, int col, int rows, bf* tail, float* tile) {
  wmma::fragment<wmma::matrix_a, 16, 16, 16, bf, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, bf, wmma::col_major> b;
  Acc c;
  wmma::fill_fragment(c, 0.f);
  for (int i = 0; i < k; i += 16) {
    if (row + 16 <= rows) {
      wmma::load_matrix_sync(a, x + row * k + i, k);
    } else {
      int r = row + threadIdx.x / 2, offset = i + 8 * (threadIdx.x % 2);
      reinterpret_cast<int4*>(tail)[threadIdx.x] = r < rows
          ? *reinterpret_cast<const int4*>(x + r * k + offset) : make_int4(0, 0, 0, 0);
      __syncwarp();
      wmma::load_matrix_sync(a, tail, 16);
      __syncwarp();
    }
    wmma::load_matrix_sync(b, w + col * k + i, k);
    wmma::mma_sync(c, a, b, c);
  }
  wmma::store_matrix_sync(tile, c, 16, wmma::mem_row_major);
  __syncwarp();
}
}

extern "C" __global__ void hy4_input_projections(
    const bf* x, const bf* pre, const bf* shared_gate, const bf* shared_up, const bf* router,
    bf* latent_x, bf* gate, bf* up, float* logits, int rows) {
  __shared__ __align__(32) bf tail[256];
  __shared__ __align__(32) float tile[256];
  const int column = blockIdx.x * 16, proj = column / latent;
  const int col = column % latent, row = blockIdx.y * 16;
  const bf* w = proj == 0 ? pre : proj == 1 ? shared_gate : proj == 2 ? shared_up : router;
  dot_tile(x, w, hidden, row, col, rows, tail, tile);
  bf* out = proj == 0 ? latent_x : proj == 1 ? gate : up;
  for (int i = threadIdx.x; i < 256; i += 32) {
    int r = row + i / 16, c = col + i % 16;
    if (r < rows) {
      if (proj == 3) logits[r * experts + c] = tile[i];
      else out[r * latent + c] = __float2bfloat16_rn(tile[i]);
    }
  }
}

extern "C" __global__ void hy4_output_projections(
    const bf* routed, const bf* shared, const bf* post, const bf* shared_down, bf* joined, int rows) {
  __shared__ __align__(32) bf tail[256];
  __shared__ __align__(32) float r_tile[256], s_tile[256];
  int row = blockIdx.y * 16, col = blockIdx.x * 16;
  dot_tile(routed, post, latent, row, col, rows, tail, r_tile);
  dot_tile(shared, shared_down, latent, row, col, rows, tail, s_tile);
  for (int i = threadIdx.x; i < 256; i += 32)
    if (row + i / 16 < rows)
      joined[(row + i / 16) * hidden + col + i % 16] =
          __hadd(__float2bfloat16_rn(r_tile[i]), __float2bfloat16_rn(s_tile[i]));
}

extern "C" __global__ void hy4_output_norm(const bf* joined, const bf* gain, bf* out) {
  __shared__ float sums[8];
  int tid = threadIdx.x, base = blockIdx.x * hidden;
  float sum = 0.f;
  for (int i = tid; i < hidden; i += 256) {
    float x = float(joined[base + i]);
    sum += x * x;
  }
  for (int step = 16; step; step /= 2) sum += __shfl_down_sync(0xffffffff, sum, step);
  if (tid % 32 == 0) sums[tid / 32] = sum;
  __syncthreads();
  if (tid < 32) {
    float all = tid < 8 ? sums[tid] : 0.f;
    for (int step = 16; step; step /= 2) all += __shfl_down_sync(0xffffffff, all, step);
    if (tid == 0) sums[0] = rsqrtf(all / hidden + rms_eps);
  }
  __syncthreads();
  for (int i = tid; i < hidden; i += 256)
    out[base + i] = __hmul(__float2bfloat16_rn(float(joined[base + i]) * sums[0]), gain[i]);
}
