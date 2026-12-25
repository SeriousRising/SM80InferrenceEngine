#include <cuda_runtime.h>
#include <stdint.h>

#include "../common_cuda/bf16_math.cuh"

namespace {

constexpr int TOPK = 64;
constexpr int TOPK_FAST = 20;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int MAX_ELEMS_PER_THREAD = 16;
constexpr int MAX_SPLITS = 64;

__device__ __forceinline__ uint16_t bf16_to_order_key_p1(uint16_t bits, bool& is_nan) {
  is_nan = (bits & 0x7FFFu) > 0x7F80u;
  if (is_nan) {
    return 0;
  }
  if (bits == 0x8000u) {
    bits = 0;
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

__device__ __forceinline__ uint64_t pack_candidate(uint32_t key, int32_t id) {
  if (key == 0u) {
    return 0ull;
  }
  return (static_cast<uint64_t>(key) << 32) |
         static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(id));
}

// Block-wide best value, returned to every thread. `better(a, b)` tells whether a beats b.
template <typename T, typename Better>
__device__ __forceinline__ T block_best(T val, T worst, T* smem_warp, Better better) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    T other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    if (better(other, val)) {
      val = other;
    }
  }
  if (lane_id == 0) {
    smem_warp[warp_id] = val;
  }
  __syncthreads();

  if (warp_id == 0) {
    T wv = (lane_id < WARPS) ? smem_warp[lane_id] : worst;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      T other = __shfl_xor_sync(0xFFFFFFFFu, wv, offset);
      if (better(other, wv)) {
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

__device__ __forceinline__ uint64_t block_max_u64(uint64_t val, uint64_t* smem_warp) {
  return block_best<uint64_t>(val, 0ull, smem_warp, [](uint64_t a, uint64_t b) { return a > b; });
}

__device__ __forceinline__ int32_t block_min_i32(int32_t val, int32_t* smem_warp) {
  return block_best<int32_t>(val, 0x7FFFFFFF, smem_warp, [](int32_t a, int32_t b) { return a < b; });
}

// Writes the split's K best candidates, one block-wide maximum at a time. This thread's keys[i]
// belongs to token id_of(i), and slot_of(id) is the inverse.
template <int K, typename Key, typename IdOf, typename SlotOf>
__device__ __forceinline__ void pick_best_keys(
    Key (&keys)[MAX_ELEMS_PER_THREAD],
    uint64_t local_best,
    uint64_t* out_part,
    int tid,
    IdOf id_of,
    SlotOf slot_of) {
  __shared__ uint64_t smem_u64[WARPS + 1];

  for (int pick = 0; pick < K; ++pick) {
    const uint64_t best = block_max_u64(local_best, smem_u64);
    if (tid == 0) {
      out_part[pick] = best;
    }
    if (best == 0ull) {
      continue;
    }
    if (local_best == best) {
      const int32_t win_id = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best));
      const int slot = slot_of(win_id);
      uint64_t next_best = 0ull;
#pragma unroll
      for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
        if (i == slot) {
          keys[i] = 0;
        }
        const Key k = keys[i];
        if (k != 0) {
          const uint64_t cand = pack_candidate(k, id_of(i));
          if (cand > next_best) {
            next_best = cand;
          }
        }
      }
      local_best = next_best;
    }
  }
}

template <int K>
__device__ __forceinline__ void lm_topk_split_impl(
    const uint16_t* __restrict__ logits_ptr,
    uint64_t* __restrict__ part_keys_ptr,
    int32_t* __restrict__ part_nan_ptr,
    int32_t V) {
  const int split = static_cast<int>(blockIdx.x);
  const int splits = static_cast<int>(gridDim.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  const int chunk_size = (V + splits - 1) / splits;
  const int chunk_start = split * chunk_size;
  const int chunk_end = (chunk_start + chunk_size < V) ? (chunk_start + chunk_size) : V;

  const uint16_t* row_ptr = logits_ptr + static_cast<size_t>(row) * static_cast<size_t>(V);

  uint16_t keys[MAX_ELEMS_PER_THREAD];
  int32_t local_nan = V;
  uint64_t local_best = 0ull;

#pragma unroll
  for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
    const int idx = chunk_start + i * THREADS + tid;
    if (idx < chunk_end) {
      bool is_nan = false;
      const uint16_t k = bf16_to_order_key_p1(row_ptr[idx], is_nan);
      keys[i] = k;
      if (is_nan && idx < local_nan) {
        local_nan = idx;
      }
      const uint64_t cand = pack_candidate(k, idx);
      if (cand > local_best) {
        local_best = cand;
      }
    } else {
      keys[i] = 0;
    }
  }

  __shared__ int32_t smem_i32[WARPS + 1];

  uint64_t* out_part = part_keys_ptr + static_cast<size_t>(row * splits + split) * K;

  pick_best_keys<K>(
      keys, local_best, out_part, tid,
      [&](int i) { return chunk_start + i * THREADS + tid; },
      [&](int32_t id) { return (id - chunk_start) / THREADS; });

  const int32_t min_nan = block_min_i32(local_nan, smem_i32);
  if (tid == 0) {
    part_nan_ptr[row * splits + split] = min_nan;
  }
}

// Loads this thread's share of `total` packed candidates and returns the best of them.
template <int N>
__device__ __forceinline__ uint64_t load_candidates(
    const uint64_t* src,
    int total,
    int tid,
    uint64_t (&cands)[N]) {
  uint64_t local_best = 0ull;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const int idx = i * THREADS + tid;
    const uint64_t c = (idx < total) ? src[idx] : 0ull;
    cands[i] = c;
    if (c > local_best) {
      local_best = c;
    }
  }
  return local_best;
}

// Removes `best` from this thread's candidates and returns the best one left.
template <int N>
__device__ __forceinline__ uint64_t drop_candidate(uint64_t best, uint64_t (&cands)[N]) {
  uint64_t next_best = 0ull;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    if (cands[i] == best) {
      cands[i] = 0ull;
    } else if (cands[i] > next_best) {
      next_best = cands[i];
    }
  }
  return next_best;
}

template <int K, int OUT_STRIDE>
__device__ __forceinline__ void lm_topk_merge_impl(
    const uint64_t* __restrict__ part_keys_ptr,
    const int32_t* __restrict__ part_nan_ptr,
    float* __restrict__ out_logits_ptr,
    int32_t* __restrict__ out_ids_ptr,
    int32_t* __restrict__ out_argmax_ptr,
    const int32_t* __restrict__ map_ptr,
    int32_t splits,
    int32_t V,
    int32_t mapped) {
  constexpr int MERGE_ELEMS = (MAX_SPLITS * K + THREADS - 1) / THREADS;
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int total_cands = splits * K;

  const uint64_t* row_cands = part_keys_ptr + static_cast<size_t>(row) * static_cast<size_t>(total_cands);

  uint64_t cands[MERGE_ELEMS];
  uint64_t local_best = load_candidates(row_cands, total_cands, tid, cands);

  __shared__ uint64_t smem_u64[WARPS + 1];
  __shared__ int32_t smem_i32[WARPS + 1];

  const int32_t local_nan = (tid < splits) ? part_nan_ptr[row * splits + tid] : V;
  const int32_t row_nan = block_min_i32(local_nan, smem_i32);

  float* row_logits = out_logits_ptr + static_cast<size_t>(row) * OUT_STRIDE;
  int32_t* row_ids = out_ids_ptr + static_cast<size_t>(row) * OUT_STRIDE;

  int32_t pick0_id = 0;
  for (int pick = 0; pick < K; ++pick) {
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
      local_best = drop_candidate(best, cands);
    }
  }

  if constexpr (K < OUT_STRIDE) {
    if (tid >= K && tid < OUT_STRIDE) {
      row_logits[tid] = __uint_as_float(0xFF800000u);
      row_ids[tid] = 0;
    }
  }

  if (tid == 0) {
    int32_t argmax_id = pick0_id;
    if (row_nan < V) {
      row_logits[0] = __uint_as_float(0x7FC00000u);
      row_ids[0] = row_nan;
      argmax_id = row_nan;
    }
    out_argmax_ptr[row] = (mapped != 0) ? map_ptr[argmax_id] : argmax_id;
  }
}

} // namespace

// Stage 1: Split-V top-64 per chunk.
// Grid: (splits, M, 1), Block: (256, 1, 1).
// Requires ceil(V / splits) <= 256 * 16 = 4096 (e.g. splits=64 covers V <= 262144).
extern "C" __global__ void __launch_bounds__(THREADS) lm_topk_split_cuda(
    const uint16_t* __restrict__ logits_ptr,
    uint64_t* __restrict__ part_keys_ptr,
    int32_t* __restrict__ part_nan_ptr,
    int32_t V) {
  lm_topk_split_impl<TOPK>(logits_ptr, part_keys_ptr, part_nan_ptr, V);
}

// Stage 1b (Wave D2 / Q42): Split-V top-20 fast path for top_k <= 20 (3.2x less
// partial traffic and 40 vs 128 CTA barriers per split).
// Grid: (splits, M, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(THREADS) lm_topk20_split_cuda(
    const uint16_t* __restrict__ logits_ptr,
    uint64_t* __restrict__ part_keys_ptr,
    int32_t* __restrict__ part_nan_ptr,
    int32_t V) {
  lm_topk_split_impl<TOPK_FAST>(logits_ptr, part_keys_ptr, part_nan_ptr, V);
}

// Stage 2: Merge splits * 64 candidates into final top-64 + argmax (with optional vocab map).
// Grid: (M, 1, 1), Block: (256, 1, 1).
// Requires splits <= 64 (so splits * 64 <= 4096 = 256 * 16).
extern "C" __global__ void __launch_bounds__(THREADS) lm_topk_merge_cuda(
    const uint64_t* __restrict__ part_keys_ptr,
    const int32_t* __restrict__ part_nan_ptr,
    float* __restrict__ out_logits_ptr,
    int32_t* __restrict__ out_ids_ptr,
    int32_t* __restrict__ out_argmax_ptr,
    const int32_t* __restrict__ map_ptr,
    int32_t splits,
    int32_t V,
    int32_t mapped) {
  lm_topk_merge_impl<TOPK, TOPK>(
      part_keys_ptr, part_nan_ptr, out_logits_ptr, out_ids_ptr, out_argmax_ptr, map_ptr, splits, V, mapped);
}

// Stage 2b (Wave D2 / Q42): Merge splits * 20 candidates into top-20 + argmax inside
// the existing stride-64 output buffer (slots 20..64 filled with (-inf, 0), 0 B VRAM delta).
// Grid: (M, 1, 1), Block: (256, 1, 1).
// Requires splits <= 64 (so splits * 20 <= 1280 = 256 * 5).
extern "C" __global__ void __launch_bounds__(THREADS) lm_topk20_merge_cuda(
    const uint64_t* __restrict__ part_keys_ptr,
    const int32_t* __restrict__ part_nan_ptr,
    float* __restrict__ out_logits_ptr,
    int32_t* __restrict__ out_ids_ptr,
    int32_t* __restrict__ out_argmax_ptr,
    const int32_t* __restrict__ map_ptr,
    int32_t splits,
    int32_t V,
    int32_t mapped) {
  lm_topk_merge_impl<TOPK_FAST, TOPK>(
      part_keys_ptr, part_nan_ptr, out_logits_ptr, out_ids_ptr, out_argmax_ptr, map_ptr, splits, V, mapped);
}

namespace {

__device__ __forceinline__ void update_argmax_pair(
    uint32_t word,
    int32_t base_idx,
    uint64_t& local_best,
    int32_t& local_nan) {
  const uint16_t b0 = static_cast<uint16_t>(word & 0xFFFFu);
  const uint16_t b1 = static_cast<uint16_t>(word >> 16);
  bool nan0 = false;
  const uint16_t k0 = bf16_to_order_key_p1(b0, nan0);
  if (nan0 && base_idx < local_nan) {
    local_nan = base_idx;
  }
  const uint64_t c0 = pack_candidate(k0, base_idx);
  if (c0 > local_best) {
    local_best = c0;
  }
  bool nan1 = false;
  const uint16_t k1 = bf16_to_order_key_p1(b1, nan1);
  const int32_t idx1 = base_idx + 1;
  if (nan1 && idx1 < local_nan) {
    local_nan = idx1;
  }
  const uint64_t c1 = pack_candidate(k1, idx1);
  if (c1 > local_best) {
    local_best = c1;
  }
}

} // namespace

// Stage 1c (Wave D10b / Q50): Multi-CTA Split-V vectorized CUDA argmax.
// Grid: (splits, M, 1), Block: (256, 1, 1), 0 B dynamic smem, 0 B stack/spills.
// Reuses existing `part_keys` (1 u64 per split) and `part_nan` (1 i32 per split) -> 0 B VRAM.
// 100% bit-exact with Triton `lm_argmax` (lowest-ID tie-break, -0.0 == +0.0, first NaN wins).
extern "C" __global__ void __launch_bounds__(THREADS) lm_argmax_split_cuda(
    const uint16_t* __restrict__ logits_ptr,
    uint64_t* __restrict__ part_keys_ptr,
    int32_t* __restrict__ part_nan_ptr,
    int32_t V) {
  const int split = static_cast<int>(blockIdx.x);
  const int splits = static_cast<int>(gridDim.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  const int total_vecs = (V + 7) >> 3;
  const int vecs_per_split = (total_vecs + splits - 1) / splits;
  const int chunk_start = split * (vecs_per_split << 3);
  const int chunk_end =
      (chunk_start + (vecs_per_split << 3) < V) ? (chunk_start + (vecs_per_split << 3)) : V;

  const uint16_t* row_ptr = logits_ptr + static_cast<size_t>(row) * static_cast<size_t>(V);

  uint64_t local_best = 0ull;
  int32_t local_nan = V;

  const auto scan_scalar = [&](int start) {
    for (int idx = start + tid; idx < chunk_end; idx += THREADS) {
      bool is_nan = false;
      const uint16_t k = bf16_to_order_key_p1(row_ptr[idx], is_nan);
      if (is_nan && idx < local_nan) {
        local_nan = idx;
      }
      const uint64_t cand = pack_candidate(k, idx);
      if (cand > local_best) {
        local_best = cand;
      }
    }
  };

  if (chunk_start < chunk_end) {
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(row_ptr + chunk_start) & 15u) == 0u);
    if (aligned16) {
      const int full_vecs = (chunk_end - chunk_start) >> 3;
      const uint4* vec_ptr = reinterpret_cast<const uint4*>(row_ptr + chunk_start);
      for (int v = tid; v < full_vecs; v += THREADS) {
        const uint4 raw = vec_ptr[v];
        const int32_t base_idx = chunk_start + (v << 3);
        update_argmax_pair(raw.x, base_idx + 0, local_best, local_nan);
        update_argmax_pair(raw.y, base_idx + 2, local_best, local_nan);
        update_argmax_pair(raw.z, base_idx + 4, local_best, local_nan);
        update_argmax_pair(raw.w, base_idx + 6, local_best, local_nan);
      }
      const int tail_start = chunk_start + (full_vecs << 3);
      scan_scalar(tail_start);
    } else {
      scan_scalar(chunk_start);
    }
  }

  __shared__ uint64_t smem_u64[WARPS + 1];
  __shared__ int32_t smem_i32[WARPS + 1];

  const uint64_t best = block_max_u64(local_best, smem_u64);
  const int32_t min_nan = block_min_i32(local_nan, smem_i32);
  if (tid == 0) {
    const size_t out_idx =
        static_cast<size_t>(row) * static_cast<size_t>(splits) + static_cast<size_t>(split);
    part_keys_ptr[out_idx] = best;
    part_nan_ptr[out_idx] = min_nan;
  }
}

// Stage 2c (Wave D10b / Q50): Merge Split-V argmax partials into final token ID (with optional map).
// Grid: (M, 1, 1), Block: (256, 1, 1), 0 B dynamic smem, 0 B stack/spills.
extern "C" __global__ void __launch_bounds__(THREADS) lm_argmax_merge_cuda(
    const uint64_t* __restrict__ part_keys_ptr,
    const int32_t* __restrict__ part_nan_ptr,
    int32_t* __restrict__ out_argmax_ptr,
    const int32_t* __restrict__ map_ptr,
    int32_t splits,
    int32_t V,
    int32_t mapped) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(splits);

  uint64_t local_best = 0ull;
  int32_t local_nan = V;
  for (int s = tid; s < splits; s += THREADS) {
    const uint64_t c = part_keys_ptr[row_off + static_cast<size_t>(s)];
    if (c > local_best) {
      local_best = c;
    }
    const int32_t n = part_nan_ptr[row_off + static_cast<size_t>(s)];
    if (n < local_nan) {
      local_nan = n;
    }
  }

  __shared__ uint64_t smem_u64[WARPS + 1];
  __shared__ int32_t smem_i32[WARPS + 1];

  const uint64_t best = block_max_u64(local_best, smem_u64);
  const int32_t row_nan = block_min_i32(local_nan, smem_i32);
  if (tid == 0) {
    int32_t argmax_id = 0;
    if (row_nan < V) {
      argmax_id = row_nan;
    } else if (best != 0ull) {
      argmax_id = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best));
    }
    out_argmax_ptr[row] = (mapped != 0) ? map_ptr[argmax_id] : argmax_id;
  }
}

namespace {

// Exact FP32 total-order key in [0x007FFFFF .. 0xFF800000] (0 reserved for empty/NaN):
// - NaN -> 0 (tracked separately in local_nan)
// - -0.0f (0x80000000) -> +0.0f (0x00000000) -> 0x80000000
// - Negative finite / -inf -> 0xFFFFFFFF - bits (e.g. -inf -> 0x007FFFFF)
// - Positive finite / +inf -> bits + 0x80000000 (e.g. +inf -> 0xFF800000)
// Lossless bijection for all non-NaN FP32 values (modulo -0.0 -> +0.0).
__device__ __forceinline__ uint32_t f32_to_order_key(float val, bool& is_nan) {
  uint32_t bits = __float_as_uint(val);
  is_nan = (bits & 0x7FFFFFFFu) > 0x7F800000u;
  if (is_nan) {
    return 0u;
  }
  if (bits == 0x80000000u) {
    bits = 0u;
  }
  return (bits >= 0x80000000u) ? (0xFFFFFFFFu - bits) : (bits + 0x80000000u);
}

__device__ __forceinline__ float order_key_f32_to_f32(uint32_t key) {
  const uint32_t bits =
      (key >= 0x80000000u) ? (key - 0x80000000u) : (0xFFFFFFFFu - key);
  return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t penalized_bf16_order_key(
    uint16_t raw_bf16,
    bool present,
    float penalty,
    bool& is_nan) {
  is_nan = (raw_bf16 & 0x7FFFu) > 0x7F80u;
  if (is_nan) {
    return 0u;
  }
  float val = bf16_bits_to_f32(raw_bf16);
  if (present) {
    val = __fsub_rn(val, penalty);
  }
  bool pen_nan = false;
  const uint32_t k = f32_to_order_key(val, pen_nan);
  is_nan = pen_nan;
  return k;
}

// Compute 8-bit presence mask for 8 contiguous tokens [base .. base + 7],
// where base is 8-aligned (guaranteed inside a single 32-bit presence_mask word).
__device__ __forceinline__ uint32_t compute_pen_bits8(
    const uint32_t* __restrict__ mask_ptr,
    int32_t base,
    bool check_step_tokens,
    const int32_t (&step_tokens)[8]) {
  uint32_t bits =
      (mask_ptr != nullptr) ? ((mask_ptr[base >> 5] >> (base & 31)) & 0xFFu) : 0u;
  if (check_step_tokens) {
    auto mark = [&](const int32_t& token) {
      if (static_cast<uint32_t>(token - base) < 8u) {
        bits |= (1u << (token - base));
      }
    };
    mark(step_tokens[0]);
    mark(step_tokens[1]);
    mark(step_tokens[2]);
    mark(step_tokens[3]);
    mark(step_tokens[4]);
    mark(step_tokens[5]);
    mark(step_tokens[6]);
    mark(step_tokens[7]);
  }
  return bits;
}

__device__ __forceinline__ void eval_penalized_pair_into_keys(
    uint32_t word,
    int32_t base_idx,
    uint32_t pen_bits_pair,
    float penalty,
    uint32_t& key0,
    uint32_t& key1,
    uint64_t& local_best,
    int32_t& local_nan) {
  bool nan0 = false;
  const uint32_t k0 = penalized_bf16_order_key(
      static_cast<uint16_t>(word & 0xFFFFu), (pen_bits_pair & 1u) != 0u, penalty, nan0);
  key0 = k0;
  if (nan0 && base_idx < local_nan) {
    local_nan = base_idx;
  }
  const uint64_t c0 = pack_candidate(k0, base_idx);
  if (c0 > local_best) {
    local_best = c0;
  }

  bool nan1 = false;
  const int32_t idx1 = base_idx + 1;
  const uint32_t k1 = penalized_bf16_order_key(
      static_cast<uint16_t>(word >> 16), (pen_bits_pair & 2u) != 0u, penalty, nan1);
  key1 = k1;
  if (nan1 && idx1 < local_nan) {
    local_nan = idx1;
  }
  const uint64_t c1 = pack_candidate(k1, idx1);
  if (c1 > local_best) {
    local_best = c1;
  }
}

__device__ __forceinline__ void lm_topk20_penalized_split_vec8_impl(
    const uint16_t* __restrict__ logits_ptr,
    uint64_t* __restrict__ part_keys_ptr,
    int32_t* __restrict__ part_nan_ptr,
    const uint32_t* __restrict__ presence_mask_ptr,
    float penalty,
    bool check_step_tokens,
    const int32_t (&step_tokens)[8],
    int32_t V) {
  const int split = static_cast<int>(blockIdx.x);
  const int splits = static_cast<int>(gridDim.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  // 32-aligned split chunks so every uint4 (8 BF16) lies inside a single
  // 32-bit presence_mask word and 32 threads read 512 contiguous bytes.
  const int total_words = (V + 31) >> 5;
  const int words_per_split = (total_words + splits - 1) / splits;
  const int chunk_start = split * (words_per_split << 5);
  const int chunk_end =
      (chunk_start + (words_per_split << 5) < V) ? (chunk_start + (words_per_split << 5)) : V;

  const uint16_t* row_ptr = logits_ptr + static_cast<size_t>(row) * static_cast<size_t>(V);
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(row_ptr + chunk_start) & 15u) == 0u);

  uint32_t keys[MAX_ELEMS_PER_THREAD];
  int32_t local_nan = V;
  uint64_t local_best = 0ull;

#pragma unroll
  for (int v = 0; v < 2; ++v) {
    const int base = chunk_start + (v * THREADS + tid) * 8;
    if (base + 8 <= chunk_end && aligned16) {
      const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + base);
      const uint32_t pen_bits = compute_pen_bits8(
          presence_mask_ptr, base, check_step_tokens, step_tokens);
      eval_penalized_pair_into_keys(
          raw.x, base + 0, pen_bits, penalty, keys[v * 8 + 0], keys[v * 8 + 1], local_best,
          local_nan);
      eval_penalized_pair_into_keys(
          raw.y, base + 2, pen_bits >> 2, penalty, keys[v * 8 + 2], keys[v * 8 + 3], local_best,
          local_nan);
      eval_penalized_pair_into_keys(
          raw.z, base + 4, pen_bits >> 4, penalty, keys[v * 8 + 4], keys[v * 8 + 5], local_best,
          local_nan);
      eval_penalized_pair_into_keys(
          raw.w, base + 6, pen_bits >> 6, penalty, keys[v * 8 + 6], keys[v * 8 + 7], local_best,
          local_nan);
    } else if (base < chunk_end) {
      const uint32_t pen_bits = compute_pen_bits8(
          presence_mask_ptr, base, check_step_tokens, step_tokens);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int idx = base + j;
        if (idx < chunk_end) {
          bool is_nan = false;
          const uint32_t k = penalized_bf16_order_key(
              row_ptr[idx], ((pen_bits >> j) & 1u) != 0u, penalty, is_nan);
          keys[v * 8 + j] = k;
          if (is_nan && idx < local_nan) {
            local_nan = idx;
          }
          const uint64_t cand = pack_candidate(k, idx);
          if (cand > local_best) {
            local_best = cand;
          }
        } else {
          keys[v * 8 + j] = 0u;
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        keys[v * 8 + j] = 0u;
      }
    }
  }

  __shared__ int32_t smem_i32[WARPS + 1];

  uint64_t* out_part =
      part_keys_ptr + static_cast<size_t>(row * splits + split) * TOPK_FAST;

  pick_best_keys<TOPK_FAST>(
      keys, local_best, out_part, tid,
      [&](int i) { return chunk_start + ((i >= 8) ? (THREADS * 8 + (i - 8)) : i) + tid * 8; },
      [&](int32_t id) {
        const int rel = id - chunk_start - tid * 8;
        return (rel >= THREADS * 8) ? (8 + (rel - THREADS * 8)) : rel;
      });

  const int32_t min_nan = block_min_i32(local_nan, smem_i32);
  if (tid == 0) {
    part_nan_ptr[row * splits + split] = min_nan;
  }
}

} // namespace

// Stage 1d (Wave D12 + Wave V2A, --fast-presence-topk20): Vectorized uint4 Split-V top-20
// with fused GPU presence-penalty bitmask + per-row step-token prefix check (`step_tokens[0..=row]`).
// Grid: (splits, M, 1), Block: (256, 1, 1), 0 B dynamic smem, 0 B stack/spills.
//
// Applies exact IEEE FP32 `__fsub_rn(bf16_to_f32(logit), *presence_penalty_ptr)` across
// the entire vocabulary before selecting top-20 using exact 32-bit FP32 order keys
// packed with inverted token IDs (lowest-ID tie-break, -0.0 == +0.0, first NaN wins).
// Reads `presence_mask_ptr`, `step_tokens_ptr`, and `presence_penalty_ptr` from fixed
// device pointers so one CUDA graph bucket serves any presence penalty value.
extern "C" __global__ void __launch_bounds__(THREADS, 4) lm_topk20_penalized_split_cuda(
    const uint16_t* __restrict__ logits_ptr,
    uint64_t* __restrict__ part_keys_ptr,
    int32_t* __restrict__ part_nan_ptr,
    const uint32_t* __restrict__ presence_mask_ptr,
    const int32_t* __restrict__ step_tokens_ptr,
    const float* __restrict__ presence_penalty_ptr,
    int32_t has_step_tokens,
    int32_t V) {
  const int row = static_cast<int>(blockIdx.y);
  // Uniform scalar register loads for step_tokens[0..=row] (0 B local stack).
  // Matches runtime/src/executor/sample.rs `SlotSampler::rows`: row r counts reply
  // tokens among inputs[..=r] (non-reply prompt slots are encoded as -1 by host staging).
  const int32_t step_tokens[8] = {
      (has_step_tokens != 0 && row >= 0) ? step_tokens_ptr[0] : -1,
      (has_step_tokens != 0 && row >= 1) ? step_tokens_ptr[1] : -1,
      (has_step_tokens != 0 && row >= 2) ? step_tokens_ptr[2] : -1,
      (has_step_tokens != 0 && row >= 3) ? step_tokens_ptr[3] : -1,
      (has_step_tokens != 0 && row >= 4) ? step_tokens_ptr[4] : -1,
      (has_step_tokens != 0 && row >= 5) ? step_tokens_ptr[5] : -1,
      (has_step_tokens != 0 && row >= 6) ? step_tokens_ptr[6] : -1,
      (has_step_tokens != 0 && row >= 7) ? step_tokens_ptr[7] : -1,
  };
  const float penalty = *presence_penalty_ptr;

  lm_topk20_penalized_split_vec8_impl(
      logits_ptr,
      part_keys_ptr,
      part_nan_ptr,
      presence_mask_ptr,
      penalty,
      has_step_tokens != 0,
      step_tokens,
      V);
}

// Stage 2d (Wave D12, --fast-presence-topk20): Merge splits * 20 exact-FP32 penalized
// candidates into top-20 + argmax inside the existing stride-64 output buffer (slots
// 20..64 filled with (-inf, 0), 0 B VRAM delta).
// Grid: (M, 1, 1), Block: (256, 1, 1), 0 B dynamic smem, 0 B stack/spills.
extern "C" __global__ void __launch_bounds__(THREADS) lm_topk20_penalized_merge_cuda(
    const uint64_t* __restrict__ part_keys_ptr,
    const int32_t* __restrict__ part_nan_ptr,
    float* __restrict__ out_logits_ptr,
    int32_t* __restrict__ out_ids_ptr,
    int32_t* __restrict__ out_argmax_ptr,
    const int32_t* __restrict__ map_ptr,
    int32_t splits,
    int32_t V,
    int32_t mapped) {
  constexpr int MERGE_ELEMS = (MAX_SPLITS * TOPK_FAST + THREADS - 1) / THREADS;
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int total_cands = splits * TOPK_FAST;

  const uint64_t* row_cands =
      part_keys_ptr + static_cast<size_t>(row) * static_cast<size_t>(total_cands);

  uint64_t cands[MERGE_ELEMS];
  uint64_t local_best = load_candidates(row_cands, total_cands, tid, cands);

  __shared__ uint64_t smem_u64[WARPS + 1];
  __shared__ int32_t smem_i32[WARPS + 1];

  const int32_t local_nan = (tid < splits) ? part_nan_ptr[row * splits + tid] : V;
  const int32_t row_nan = block_min_i32(local_nan, smem_i32);

  float* row_logits = out_logits_ptr + static_cast<size_t>(row) * TOPK;
  int32_t* row_ids = out_ids_ptr + static_cast<size_t>(row) * TOPK;

  int32_t pick0_id = 0;
  for (int pick = 0; pick < TOPK_FAST; ++pick) {
    const uint64_t best = block_max_u64(local_best, smem_u64);
    if (tid == 0) {
      if (best != 0ull) {
        const uint32_t key = static_cast<uint32_t>(best >> 32);
        const int32_t id = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best));
        row_logits[pick] = order_key_f32_to_f32(key);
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
      local_best = drop_candidate(best, cands);
    }
  }

  if (tid >= TOPK_FAST && tid < TOPK) {
    row_logits[tid] = __uint_as_float(0xFF800000u);
    row_ids[tid] = 0;
  }

  if (tid == 0) {
    int32_t argmax_id = pick0_id;
    if (row_nan < V) {
      row_logits[0] = __uint_as_float(0x7FC00000u);
      row_ids[0] = row_nan;
      argmax_id = row_nan;
    }
    out_argmax_ptr[row] = (mapped != 0) ? map_ptr[argmax_id] : argmax_id;
  }
}

namespace {

constexpr int BATCH_VEC_TILE_ELEMS = THREADS * 8;
constexpr int BATCH_BUF_CAP = 1280;
constexpr int BATCH_FLUSH_CAP = BATCH_BUF_CAP + TOPK_FAST;
constexpr int BATCH_FLUSH_ELEMS = (BATCH_FLUSH_CAP + THREADS - 1) / THREADS;

__device__ __forceinline__ void flush_batch_topk20(
    uint64_t* s_top,
    uint64_t* s_buf,
    uint32_t count,
    uint64_t* smem_u64,
    int tid) {
  if (tid < TOPK_FAST) {
    s_buf[count + static_cast<uint32_t>(tid)] = s_top[tid];
  }
  __syncthreads();

  const int total = static_cast<int>(count) + TOPK_FAST;
  uint64_t cands[BATCH_FLUSH_ELEMS];
  uint64_t local_best = load_candidates(s_buf, total, tid, cands);

  for (int pick = 0; pick < TOPK_FAST; ++pick) {
    const uint64_t best = block_max_u64(local_best, smem_u64);
    if (tid == 0) {
      s_top[pick] = best;
    }
    if (best == 0ull) {
      continue;
    }
    if (local_best == best) {
      local_best = drop_candidate(best, cands);
    }
  }
}

} // namespace

// Stage 1e (Wave P4b, --fast-batch-topk): Multi-slot Split-V streaming top-20 with fused
// per-slot GPU presence-penalty bitmask + per-row step-token prefix check for M = 1..64
// and arbitrary splits (e.g. splits = 2, 4, 8, 16, 32, 64).
// Grid: (splits, M, 1), Block: (256, 1, 1), 0 B dynamic smem, 0 B stack/spills.
//
// Reads logits in a single coalesced pass with warp-uniform bitmask broadcast (`chunk_start`
// aligned to 32 tokens), threshold-filtering into a 1280-entry shared buffer (mathematically
// overflow-free even on adversarial ascending inputs). Reuses `lm_topk20_penalized_merge_cuda`
// bit-exact untouched.
extern "C" __global__ void __launch_bounds__(THREADS, 4) lm_topk20_penalized_batch_split_cuda(
    const uint16_t* __restrict__ logits_ptr,
    uint64_t* __restrict__ part_keys_ptr,
    int32_t* __restrict__ part_nan_ptr,
    const uint32_t* __restrict__ presence_mask_ptr,
    const int32_t* __restrict__ row_to_slot_ptr,
    const int32_t* __restrict__ row_to_step_offset_ptr,
    const int32_t* __restrict__ step_tokens_ptr,
    const float* __restrict__ presence_penalty_ptr,
    int32_t vocab_words,
    int32_t has_step_tokens,
    int32_t V) {
  const int split = static_cast<int>(blockIdx.x);
  const int splits = static_cast<int>(gridDim.x);
  const int row = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  const int total_words = (V + 31) >> 5;
  const int words_per_split = (total_words + splits - 1) / splits;
  const int chunk_start = split * (words_per_split << 5);
  const int chunk_end =
      (chunk_start + (words_per_split << 5) < V) ? (chunk_start + (words_per_split << 5)) : V;

  const uint16_t* row_ptr = logits_ptr + static_cast<size_t>(row) * static_cast<size_t>(V);

  const int32_t slot_id = row_to_slot_ptr[row];
  const float penalty = presence_penalty_ptr[row];
  const bool apply_pen = (slot_id >= 0 && penalty != 0.0f);
  const int32_t local_row = apply_pen ? row_to_step_offset_ptr[row] : -1;
  const uint32_t* slot_mask_ptr =
      apply_pen
          ? (presence_mask_ptr + static_cast<size_t>(slot_id) * static_cast<size_t>(vocab_words))
          : nullptr;
  const int32_t* slot_st_ptr =
      (apply_pen && has_step_tokens != 0)
          ? (step_tokens_ptr + static_cast<size_t>(slot_id) * 8)
          : nullptr;

  const int32_t step_tokens[8] = {
      (slot_st_ptr != nullptr && local_row >= 0) ? slot_st_ptr[0] : -1,
      (slot_st_ptr != nullptr && local_row >= 1) ? slot_st_ptr[1] : -1,
      (slot_st_ptr != nullptr && local_row >= 2) ? slot_st_ptr[2] : -1,
      (slot_st_ptr != nullptr && local_row >= 3) ? slot_st_ptr[3] : -1,
      (slot_st_ptr != nullptr && local_row >= 4) ? slot_st_ptr[4] : -1,
      (slot_st_ptr != nullptr && local_row >= 5) ? slot_st_ptr[5] : -1,
      (slot_st_ptr != nullptr && local_row >= 6) ? slot_st_ptr[6] : -1,
      (slot_st_ptr != nullptr && local_row >= 7) ? slot_st_ptr[7] : -1,
  };

  __shared__ uint64_t s_top[TOPK_FAST];
  __shared__ uint64_t s_buf[BATCH_FLUSH_CAP];
  __shared__ uint32_t s_count;
  __shared__ uint64_t smem_u64[WARPS + 1];
  __shared__ int32_t smem_i32[WARPS + 1];

  if (tid < TOPK_FAST) {
    s_top[tid] = 0ull;
  }
  if (tid == 0) {
    s_count = 0u;
  }
  __syncthreads();

  int32_t local_nan = V;
  uint64_t thresh = 0ull;

  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(row_ptr + chunk_start) & 15u) == 0u);
  const bool check_step_tokens = (slot_st_ptr != nullptr);

  auto push_penalized_bf16 = [&](uint16_t raw_bf16, int32_t idx, bool present) {
    bool is_nan = false;
    const uint32_t k = penalized_bf16_order_key(raw_bf16, present, penalty, is_nan);
    if (is_nan && idx < local_nan) {
      local_nan = idx;
    }
    const uint64_t cand = pack_candidate(k, idx);
    if (cand > thresh) {
      const uint32_t pos = atomicAdd(&s_count, 1u);
      s_buf[pos] = cand;
    }
  };

  auto maybe_flush = [&]() {
    __syncthreads();
    const uint32_t cur_count = s_count;
    __syncthreads();
    if (cur_count >= static_cast<uint32_t>(THREADS) || (thresh == 0ull && cur_count > 0u)) {
      flush_batch_topk20(s_top, s_buf, cur_count, smem_u64, tid);
      if (tid == 0) {
        s_count = 0u;
      }
      __syncthreads();
      thresh = s_top[TOPK_FAST - 1];
    }
  };

  for (int tile_base = chunk_start; tile_base < chunk_end; tile_base += BATCH_VEC_TILE_ELEMS) {
    const int base = tile_base + tid * 8;
    const int valid_n =
        (base < chunk_end) ? (((chunk_end - base) < 8) ? (chunk_end - base) : 8) : 0;
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    uint32_t pen_bits = 0u;
    if (valid_n == 8 && aligned16) {
      raw = *reinterpret_cast<const uint4*>(row_ptr + base);
    } else if (valid_n > 0) {
      const uint16_t e0 = (valid_n > 0) ? row_ptr[base + 0] : 0u;
      const uint16_t e1 = (valid_n > 1) ? row_ptr[base + 1] : 0u;
      const uint16_t e2 = (valid_n > 2) ? row_ptr[base + 2] : 0u;
      const uint16_t e3 = (valid_n > 3) ? row_ptr[base + 3] : 0u;
      const uint16_t e4 = (valid_n > 4) ? row_ptr[base + 4] : 0u;
      const uint16_t e5 = (valid_n > 5) ? row_ptr[base + 5] : 0u;
      const uint16_t e6 = (valid_n > 6) ? row_ptr[base + 6] : 0u;
      const uint16_t e7 = (valid_n > 7) ? row_ptr[base + 7] : 0u;
      raw.x = static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
      raw.y = static_cast<uint32_t>(e2) | (static_cast<uint32_t>(e3) << 16);
      raw.z = static_cast<uint32_t>(e4) | (static_cast<uint32_t>(e5) << 16);
      raw.w = static_cast<uint32_t>(e6) | (static_cast<uint32_t>(e7) << 16);
    }
    if (apply_pen && valid_n > 0) {
      pen_bits = compute_pen_bits8(
          slot_mask_ptr, base, check_step_tokens, step_tokens);
    }

    // Half 0 (<= 4 pushes/thread -> s_count <= 255 + 1024 = 1279 < 1280 = BATCH_BUF_CAP).
    if (valid_n > 0) {
      push_penalized_bf16(static_cast<uint16_t>(raw.x & 0xFFFFu), base + 0, (pen_bits & 1u) != 0u);
    }
    if (valid_n > 1) {
      push_penalized_bf16(static_cast<uint16_t>(raw.x >> 16), base + 1, (pen_bits & 2u) != 0u);
    }
    if (valid_n > 2) {
      push_penalized_bf16(static_cast<uint16_t>(raw.y & 0xFFFFu), base + 2, (pen_bits & 4u) != 0u);
    }
    if (valid_n > 3) {
      push_penalized_bf16(static_cast<uint16_t>(raw.y >> 16), base + 3, (pen_bits & 8u) != 0u);
    }
    maybe_flush();

    // Half 1 (<= 4 pushes/thread -> mathematically overflow-free).
    if (valid_n > 4) {
      push_penalized_bf16(static_cast<uint16_t>(raw.z & 0xFFFFu), base + 4, (pen_bits & 16u) != 0u);
    }
    if (valid_n > 5) {
      push_penalized_bf16(static_cast<uint16_t>(raw.z >> 16), base + 5, (pen_bits & 32u) != 0u);
    }
    if (valid_n > 6) {
      push_penalized_bf16(static_cast<uint16_t>(raw.w & 0xFFFFu), base + 6, (pen_bits & 64u) != 0u);
    }
    if (valid_n > 7) {
      push_penalized_bf16(static_cast<uint16_t>(raw.w >> 16), base + 7, (pen_bits & 128u) != 0u);
    }
    maybe_flush();
  }

  const uint32_t rem_count = s_count;
  if (rem_count > 0u) {
    flush_batch_topk20(s_top, s_buf, rem_count, smem_u64, tid);
    __syncthreads();
  }

  uint64_t* out_part =
      part_keys_ptr + static_cast<size_t>(row * splits + split) * TOPK_FAST;
  if (tid < TOPK_FAST) {
    out_part[tid] = s_top[tid];
  }

  const int32_t min_nan = block_min_i32(local_nan, smem_i32);
  if (tid == 0) {
    part_nan_ptr[row * splits + split] = min_nan;
  }
}
