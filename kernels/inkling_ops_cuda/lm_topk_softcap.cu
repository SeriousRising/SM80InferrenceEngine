// SPDX-License-Identifier: Apache-2.0
// SM80 Split-V Softcapped Top-64 + Argmax CUDA kernels for Inkling-2-Mini & DSpark (Unit I6).
// Modeled on kernels/topk_cuda/lm_topk_splitv.cu:
// - Supports V_stride (201024) vs V_active (200058), skipping padding columns cleanly.
// - Applies softcap `cap * tanhf(x / cap)` in Stage 1 (when cap > 0.0f) so saturation ties
//   break deterministically by lowest vocabulary index.
// - Exact IEEE-754 order keys for both FP32 (target) and BF16 (DSpark), canonicalizing -0.0
//   to +0.0 and reporting the lowest-index NaN on any NaN row.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int TOPK = 64;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int MAX_ELEMS_PER_THREAD = 16;

// Maps any non-NaN IEEE-754 float32 strictly monotonically into [0x007FFFFF, 0xFF800000].
// Returns 0u (disjoint from all non-NaN keys) iff input is NaN. Canonicalizes -0.0f to +0.0f.
__device__ __forceinline__ uint32_t f32_to_order_key(float val, bool& is_nan) {
  uint32_t bits = __float_as_uint(val);
  is_nan = (bits & 0x7FFFFFFFu) > 0x7F800000u;
  if (is_nan) {
    return 0u;
  }
  if (bits == 0x80000000u) {
    bits = 0u;
  }
  return (bits >= 0x80000000u) ? (~bits) : (bits | 0x80000000u);
}

__device__ __forceinline__ float order_key_u32_to_f32(uint32_t key) {
  const uint32_t bits = (key >= 0x80000000u) ? (key & 0x7FFFFFFFu) : (~key);
  return __uint_as_float(bits);
}

__device__ __forceinline__ uint64_t pack_candidate_u32(uint32_t key, int32_t id) {
  if (key == 0u) {
    return 0ull;
  }
  return (static_cast<uint64_t>(key) << 32) |
         static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(id));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits_rn(float v) {
  const uint32_t bits = __float_as_uint(v);
  const uint32_t abs_bits = bits & 0x7FFFFFFFu;
  if (abs_bits > 0x7F800000u) {
    return 0x7FC0u;
  }
  if (abs_bits == 0x7F800000u) {
    return static_cast<uint16_t>(bits >> 16);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  const uint32_t rounded = bits + 0x7FFFu + lsb;
  return static_cast<uint16_t>(rounded >> 16);
}

__device__ __forceinline__ uint16_t bf16_to_order_key_p1(uint16_t bits, bool& is_nan) {
  is_nan = (bits & 0x7FFFu) > 0x7F80u;
  if (is_nan) {
    return 0u;
  }
  if (bits == 0x8000u) {
    bits = 0u;
  }
  const uint16_t ordered = (bits >= 0x8000u) ? static_cast<uint16_t>(0xFFFFu - bits)
                                             : static_cast<uint16_t>(bits + 0x8000u);
  return static_cast<uint16_t>(ordered + 1u);
}

__device__ __forceinline__ float order_key_p1_to_f32(uint16_t key_p1) {
  const uint16_t value = static_cast<uint16_t>(key_p1 - 1u);
  const uint16_t bits = (value >= 0x8000u) ? static_cast<uint16_t>(value - 0x8000u)
                                           : static_cast<uint16_t>(0xFFFFu - value);
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint64_t pack_candidate_u16(uint16_t key_p1, int32_t id) {
  if (key_p1 == 0u) {
    return 0ull;
  }
  return (static_cast<uint64_t>(key_p1) << 32) |
         static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(id));
}

__device__ __forceinline__ uint64_t block_max_u64(uint64_t val, uint64_t* smem_warp) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    if (other > val) {
      val = other;
    }
  }
  if (lane_id == 0) {
    smem_warp[warp_id] = val;
  }
  __syncthreads();

  if (warp_id == 0) {
    uint64_t wv = (lane_id < WARPS) ? smem_warp[lane_id] : 0ull;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, wv, offset);
      if (other > wv) {
        wv = other;
      }
    }
    if (lane_id == 0) {
      smem_warp[WARPS] = wv;
    }
  }
  __syncthreads();
  return smem_warp[WARPS];
}

__device__ __forceinline__ int32_t block_min_i32(int32_t val, int32_t* smem_warp) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const int32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    if (other < val) {
      val = other;
    }
  }
  if (lane_id == 0) {
    smem_warp[warp_id] = val;
  }
  __syncthreads();

  if (warp_id == 0) {
    int32_t wv = (lane_id < WARPS) ? smem_warp[lane_id] : 0x7FFFFFFF;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      const int32_t other = __shfl_xor_sync(0xFFFFFFFFu, wv, offset);
      if (other < wv) {
        wv = other;
      }
    }
    if (lane_id == 0) {
      smem_warp[WARPS] = wv;
    }
  }
  __syncthreads();
  return smem_warp[WARPS];
}

} // namespace

// ---------------------------------------------------------------------------
// FP32 Target Softcapped Split-V Top-64 + Argmax
// ---------------------------------------------------------------------------

// Stage 1: Split-V top-64 over 0..V_active of FP32 logits (strided by V_stride).
// Grid: (splits, M, 1), Block: (256, 1, 1), Static smem: 108 B.
// Requires ceil(V_active / splits) <= 256 * 16 = 4096 (splits=64 covers V_active <= 262144).
extern "C" __global__ void __launch_bounds__(THREADS) lm_topk_softcap_f32_split_cuda(
    const float* __restrict__ logits_ptr,
    uint64_t* __restrict__ part_keys_ptr,
    int32_t* __restrict__ part_nan_ptr,
    int32_t V_stride,
    int32_t V_active,
    float cap) {
  if (V_active <= 0 || V_stride < V_active) {
    return;
  }
  const int split = static_cast<int>(blockIdx.x);
  const int splits = static_cast<int>(gridDim.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  const int chunk_size = (V_active + splits - 1) / splits;
  const int chunk_start = split * chunk_size;
  const int chunk_end =
      (chunk_start + chunk_size < V_active) ? (chunk_start + chunk_size) : V_active;

  const float* row_ptr = logits_ptr + static_cast<size_t>(row) * static_cast<size_t>(V_stride);

  uint32_t keys[MAX_ELEMS_PER_THREAD];
  int32_t local_nan = V_active;
  uint64_t local_best = 0ull;

#pragma unroll
  for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
    const int idx = chunk_start + i * THREADS + tid;
    if (idx < chunk_end) {
      float x = row_ptr[idx];
      if (cap > 0.0f) {
        x = cap * tanhf(x / cap);
      }
      bool is_nan = false;
      const uint32_t k = f32_to_order_key(x, is_nan);
      keys[i] = k;
      if (is_nan && idx < local_nan) {
        local_nan = idx;
      }
      const uint64_t cand = pack_candidate_u32(k, idx);
      if (cand > local_best) {
        local_best = cand;
      }
    } else {
      keys[i] = 0u;
    }
  }

  __shared__ uint64_t smem_u64[WARPS + 1];
  __shared__ int32_t smem_i32[WARPS + 1];

  uint64_t* out_part = part_keys_ptr + static_cast<size_t>(row * splits + split) * TOPK;

  for (int pick = 0; pick < TOPK; ++pick) {
    const uint64_t best = block_max_u64(local_best, smem_u64);
    if (tid == 0) {
      out_part[pick] = best;
    }
    if (best == 0ull) {
      continue;
    }
    if (local_best == best) {
      const int32_t win_id = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best));
      const int slot = (win_id - chunk_start) / THREADS;
      uint64_t next_best = 0ull;
#pragma unroll
      for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
        if (i == slot) {
          keys[i] = 0u;
        }
        const uint32_t k = keys[i];
        if (k != 0u) {
          const uint64_t cand = pack_candidate_u32(k, chunk_start + i * THREADS + tid);
          if (cand > next_best) {
            next_best = cand;
          }
        }
      }
      local_best = next_best;
    }
  }

  const int32_t min_nan = block_min_i32(local_nan, smem_i32);
  if (tid == 0) {
    part_nan_ptr[row * splits + split] = min_nan;
  }
}

// Stage 2: Merge splits * 64 FP32 candidates into final top-64 + argmax (with optional vocab map).
// Grid: (M, 1, 1), Block: (256, 1, 1), Static smem: 108 B.
extern "C" __global__ void __launch_bounds__(THREADS) lm_topk_softcap_f32_merge_cuda(
    const uint64_t* __restrict__ part_keys_ptr,
    const int32_t* __restrict__ part_nan_ptr,
    float* __restrict__ out_logits_ptr,
    int32_t* __restrict__ out_ids_ptr,
    int32_t* __restrict__ out_argmax_ptr,
    const int32_t* __restrict__ map_ptr,
    int32_t splits,
    int32_t V_active,
    int32_t mapped) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int total_cands = splits * TOPK;

  const uint64_t* row_cands =
      part_keys_ptr + static_cast<size_t>(row) * static_cast<size_t>(total_cands);

  uint64_t cands[MAX_ELEMS_PER_THREAD];
  uint64_t local_best = 0ull;

#pragma unroll
  for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
    const int idx = i * THREADS + tid;
    const uint64_t c = (idx < total_cands) ? row_cands[idx] : 0ull;
    cands[i] = c;
    if (c > local_best) {
      local_best = c;
    }
  }

  __shared__ uint64_t smem_u64[WARPS + 1];
  __shared__ int32_t smem_i32[WARPS + 1];

  const int32_t local_nan = (tid < splits) ? part_nan_ptr[row * splits + tid] : V_active;
  const int32_t row_nan = block_min_i32(local_nan, smem_i32);

  float* row_logits = out_logits_ptr + static_cast<size_t>(row) * TOPK;
  int32_t* row_ids = out_ids_ptr + static_cast<size_t>(row) * TOPK;

  int32_t pick0_id = 0;
  for (int pick = 0; pick < TOPK; ++pick) {
    const uint64_t best = block_max_u64(local_best, smem_u64);
    if (tid == 0) {
      if (best != 0ull) {
        const uint32_t key = static_cast<uint32_t>(best >> 32);
        const int32_t id = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best));
        row_logits[pick] = order_key_u32_to_f32(key);
        row_ids[pick] = id;
        if (pick == 0) {
          pick0_id = id;
        }
      } else {
        row_logits[pick] = __uint_as_float(0xFF800000u);
        row_ids[pick] = 0;
      }
    }
    if (best == 0ull) {
      continue;
    }
    if (local_best == best) {
      uint64_t next_best = 0ull;
#pragma unroll
      for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
        if (cands[i] == best) {
          cands[i] = 0ull;
        } else if (cands[i] > next_best) {
          next_best = cands[i];
        }
      }
      local_best = next_best;
    }
  }

  if (tid == 0) {
    int32_t argmax_id = pick0_id;
    if (row_nan < V_active) {
      row_logits[0] = __uint_as_float(0x7FC00000u);
      row_ids[0] = row_nan;
      argmax_id = row_nan;
    }
    out_argmax_ptr[row] = (mapped != 0) ? map_ptr[argmax_id] : argmax_id;
  }
}

// ---------------------------------------------------------------------------
// BF16 DSpark Softcapped Split-V Top-64 + Argmax
// ---------------------------------------------------------------------------

// Stage 1: Split-V top-64 over 0..V_active of BF16 logits (strided by V_stride).
// When cap > 0.0f, applies bf16_round(cap * tanhf(x / cap)) before ordering.
// Grid: (splits, M, 1), Block: (256, 1, 1), Static smem: 108 B.
extern "C" __global__ void __launch_bounds__(THREADS) lm_topk_softcap_bf16_split_cuda(
    const uint16_t* __restrict__ logits_ptr,
    uint64_t* __restrict__ part_keys_ptr,
    int32_t* __restrict__ part_nan_ptr,
    int32_t V_stride,
    int32_t V_active,
    float cap) {
  if (V_active <= 0 || V_stride < V_active) {
    return;
  }
  const int split = static_cast<int>(blockIdx.x);
  const int splits = static_cast<int>(gridDim.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  const int chunk_size = (V_active + splits - 1) / splits;
  const int chunk_start = split * chunk_size;
  const int chunk_end =
      (chunk_start + chunk_size < V_active) ? (chunk_start + chunk_size) : V_active;

  const uint16_t* row_ptr = logits_ptr + static_cast<size_t>(row) * static_cast<size_t>(V_stride);

  uint16_t keys[MAX_ELEMS_PER_THREAD];
  int32_t local_nan = V_active;
  uint64_t local_best = 0ull;

#pragma unroll
  for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
    const int idx = chunk_start + i * THREADS + tid;
    if (idx < chunk_end) {
      uint16_t bits = row_ptr[idx];
      if (cap > 0.0f && (bits & 0x7FFFu) <= 0x7F80u) {
        const float xf = __uint_as_float(static_cast<uint32_t>(bits) << 16);
        bits = f32_to_bf16_bits_rn(cap * tanhf(xf / cap));
      }
      bool is_nan = false;
      const uint16_t k = bf16_to_order_key_p1(bits, is_nan);
      keys[i] = k;
      if (is_nan && idx < local_nan) {
        local_nan = idx;
      }
      const uint64_t cand = pack_candidate_u16(k, idx);
      if (cand > local_best) {
        local_best = cand;
      }
    } else {
      keys[i] = 0u;
    }
  }

  __shared__ uint64_t smem_u64[WARPS + 1];
  __shared__ int32_t smem_i32[WARPS + 1];

  uint64_t* out_part = part_keys_ptr + static_cast<size_t>(row * splits + split) * TOPK;

  for (int pick = 0; pick < TOPK; ++pick) {
    const uint64_t best = block_max_u64(local_best, smem_u64);
    if (tid == 0) {
      out_part[pick] = best;
    }
    if (best == 0ull) {
      continue;
    }
    if (local_best == best) {
      const int32_t win_id = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best));
      const int slot = (win_id - chunk_start) / THREADS;
      uint64_t next_best = 0ull;
#pragma unroll
      for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
        if (i == slot) {
          keys[i] = 0u;
        }
        const uint16_t k = keys[i];
        if (k != 0u) {
          const uint64_t cand = pack_candidate_u16(k, chunk_start + i * THREADS + tid);
          if (cand > next_best) {
            next_best = cand;
          }
        }
      }
      local_best = next_best;
    }
  }

  const int32_t min_nan = block_min_i32(local_nan, smem_i32);
  if (tid == 0) {
    part_nan_ptr[row * splits + split] = min_nan;
  }
}

// Stage 2: Merge splits * 64 BF16 candidates into final top-64 + argmax (with optional vocab map).
// Grid: (M, 1, 1), Block: (256, 1, 1), Static smem: 108 B.
extern "C" __global__ void __launch_bounds__(THREADS) lm_topk_softcap_bf16_merge_cuda(
    const uint64_t* __restrict__ part_keys_ptr,
    const int32_t* __restrict__ part_nan_ptr,
    float* __restrict__ out_logits_ptr,
    int32_t* __restrict__ out_ids_ptr,
    int32_t* __restrict__ out_argmax_ptr,
    const int32_t* __restrict__ map_ptr,
    int32_t splits,
    int32_t V_active,
    int32_t mapped) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int total_cands = splits * TOPK;

  const uint64_t* row_cands =
      part_keys_ptr + static_cast<size_t>(row) * static_cast<size_t>(total_cands);

  uint64_t cands[MAX_ELEMS_PER_THREAD];
  uint64_t local_best = 0ull;

#pragma unroll
  for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
    const int idx = i * THREADS + tid;
    const uint64_t c = (idx < total_cands) ? row_cands[idx] : 0ull;
    cands[i] = c;
    if (c > local_best) {
      local_best = c;
    }
  }

  __shared__ uint64_t smem_u64[WARPS + 1];
  __shared__ int32_t smem_i32[WARPS + 1];

  const int32_t local_nan = (tid < splits) ? part_nan_ptr[row * splits + tid] : V_active;
  const int32_t row_nan = block_min_i32(local_nan, smem_i32);

  float* row_logits = out_logits_ptr + static_cast<size_t>(row) * TOPK;
  int32_t* row_ids = out_ids_ptr + static_cast<size_t>(row) * TOPK;

  int32_t pick0_id = 0;
  for (int pick = 0; pick < TOPK; ++pick) {
    const uint64_t best = block_max_u64(local_best, smem_u64);
    if (tid == 0) {
      if (best != 0ull) {
        const uint16_t key_p1 = static_cast<uint16_t>(best >> 32);
        const int32_t id = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best));
        row_logits[pick] = order_key_p1_to_f32(key_p1);
        row_ids[pick] = id;
        if (pick == 0) {
          pick0_id = id;
        }
      } else {
        row_logits[pick] = __uint_as_float(0xFF800000u);
        row_ids[pick] = 0;
      }
    }
    if (best == 0ull) {
      continue;
    }
    if (local_best == best) {
      uint64_t next_best = 0ull;
#pragma unroll
      for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
        if (cands[i] == best) {
          cands[i] = 0ull;
        } else if (cands[i] > next_best) {
          next_best = cands[i];
        }
      }
      local_best = next_best;
    }
  }

  if (tid == 0) {
    int32_t argmax_id = pick0_id;
    if (row_nan < V_active) {
      row_logits[0] = __uint_as_float(0x7FC00000u);
      row_ids[0] = row_nan;
      argmax_id = row_nan;
    }
    out_argmax_ptr[row] = (mapped != 0) ? map_ptr[argmax_id] : argmax_id;
  }
}

namespace {

// A split needs only its highest ordered candidate and its earliest NaN.
struct ArgmaxPartial {
  uint64_t best;
  int32_t nan;

  __device__ __forceinline__ void combine(uint64_t candidate, int32_t first_nan) {
    if (candidate > best) best = candidate;
    if (first_nan < nan) nan = first_nan;
  }

  template <int Width>
  __device__ __forceinline__ void reduce_warp() {
#pragma unroll
    for (int offset = Width / 2; offset; offset >>= 1) {
      const uint64_t other = __shfl_xor_sync(0xffffffffu, best, offset);
      const int32_t other_nan = __shfl_xor_sync(0xffffffffu, nan, offset);
      combine(other, other_nan);
    }
  }
};

template <typename T>
__device__ __forceinline__ void argmax_split(
    const T* base, const uint16_t* bias, uint64_t* part_keys, int32_t* part_nan,
    int32_t stride, int32_t active, float cap) {
  if (active <= 0 || stride < active) {
    if (threadIdx.x == 0) {
      const size_t out = size_t(blockIdx.y) * gridDim.x + blockIdx.x;
      part_keys[out] = 0ull;
      part_nan[out] = active > 0 ? active : 0;
    }
    return;
  }
  const unsigned splits = gridDim.x;
  const unsigned split = blockIdx.x;
  const unsigned chunk = 1u + (active - 1u) / splits;
  const unsigned start = split * chunk;
  const unsigned end = start + chunk < unsigned(active) ? start + chunk : unsigned(active);
  const size_t row_offset = size_t(blockIdx.y) * stride;
  ArgmaxPartial p{0, active};
  if (start < unsigned(active)) {
    for (unsigned idx = start + threadIdx.x; idx < end; idx += THREADS) {
      bool is_nan;
      uint64_t candidate;
      if constexpr (sizeof(T) == sizeof(float)) {
        float x = base[row_offset + idx];
        if (cap > 0.0f) x = cap * tanhf(x / cap);
        candidate = pack_candidate_u32(f32_to_order_key(x, is_nan), idx);
      } else {
        const float x = __uint_as_float(uint32_t(base[row_offset + idx]) << 16);
        const float b = __uint_as_float(uint32_t(bias[row_offset + idx]) << 16);
        uint16_t bits = f32_to_bf16_bits_rn(x + b);
        if (cap > 0.0f && (bits & 0x7fffu) <= 0x7f80u) {
          const float sum = __uint_as_float(uint32_t(bits) << 16);
          bits = f32_to_bf16_bits_rn(cap * tanhf(sum / cap));
        }
        candidate = pack_candidate_u16(bf16_to_order_key_p1(bits, is_nan), idx);
      }
      p.combine(candidate, is_nan ? int32_t(idx) : active);
    }
  }

  const unsigned warp = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  __shared__ uint64_t keys[WARPS];
  __shared__ int32_t nans[WARPS];
  p.reduce_warp<32>();
  if (lane == 0) {
    keys[warp] = p.best;
    nans[warp] = p.nan;
  }
  __syncthreads();
  if (warp == 0) {
    p = {lane < WARPS ? keys[lane] : 0ull, lane < WARPS ? nans[lane] : active};
    p.reduce_warp<WARPS>();
    if (lane == 0) {
      const size_t out = size_t(blockIdx.y) * splits + split;
      part_keys[out] = p.best;
      part_nan[out] = p.nan;
    }
  }
}

__device__ __forceinline__ void argmax_merge(
    const uint64_t* part_keys, const int32_t* part_nan, int32_t* out, const int32_t* map,
    int32_t splits, int32_t active, int32_t mapped) {
  if (splits <= 0 || active <= 0) {
    if (threadIdx.x == 0) out[blockIdx.x] = 0;
    return;
  }
  if (threadIdx.x >= 32) return;
  const size_t offset = size_t(blockIdx.x) * splits;
  ArgmaxPartial p{0, active};
  for (unsigned s = threadIdx.x; s < unsigned(splits); s += 32) {
    p.combine(part_keys[offset + s], part_nan[offset + s]);
  }
  p.reduce_warp<32>();
  if (threadIdx.x == 0) {
    const int32_t raw_pick = p.best ? int32_t(0xffffffffu - uint32_t(p.best)) : 0;
    const int32_t pick = (raw_pick >= 0 && raw_pick < active) ? raw_pick : 0;
    const int32_t id = (p.nan >= 0 && p.nan < active) ? p.nan : pick;
    out[blockIdx.x] = mapped ? map[id] : id;
  }
}

} // namespace

extern "C" __global__ void __launch_bounds__(THREADS) lm_argmax_softcap_f32_split_cuda(
    const float* logits_ptr, uint64_t* part_keys_ptr, int32_t* part_nan_ptr,
    int32_t V_stride, int32_t V_active, float cap) {
  argmax_split(logits_ptr, nullptr, part_keys_ptr, part_nan_ptr, V_stride, V_active, cap);
}

extern "C" __global__ void __launch_bounds__(THREADS) lm_argmax_softcap_f32_merge_cuda(
    const uint64_t* part_keys_ptr, const int32_t* part_nan_ptr, int32_t* out_argmax_ptr,
    const int32_t* map_ptr, int32_t splits, int32_t V_active, int32_t mapped) {
  argmax_merge(part_keys_ptr, part_nan_ptr, out_argmax_ptr, map_ptr, splits, V_active, mapped);
}

extern "C" __global__ void __launch_bounds__(THREADS) dspark_add_bias_softcap_argmax_bf16_split_cuda(
    const uint16_t* base_ptr, const uint16_t* bias_ptr, uint64_t* part_keys_ptr,
    int32_t* part_nan_ptr, int32_t V_stride, int32_t V_active, float cap) {
  argmax_split(base_ptr, bias_ptr, part_keys_ptr, part_nan_ptr, V_stride, V_active, cap);
}

extern "C" __global__ void __launch_bounds__(THREADS) lm_argmax_softcap_bf16_merge_cuda(
    const uint64_t* part_keys_ptr, const int32_t* part_nan_ptr, int32_t* out_argmax_ptr,
    const int32_t* map_ptr, int32_t splits, int32_t V_active, int32_t mapped) {
  argmax_merge(part_keys_ptr, part_nan_ptr, out_argmax_ptr, map_ptr, splits, V_active, mapped);
}
