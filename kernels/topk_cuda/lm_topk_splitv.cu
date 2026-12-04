#include <cuda_runtime.h>
#include <stdint.h>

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

__device__ __forceinline__ uint64_t pack_candidate(uint16_t key_p1, int32_t id) {
  if (key_p1 == 0) {
    return 0ull;
  }
  return (static_cast<uint64_t>(key_p1) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(id));
}

__device__ __forceinline__ uint64_t block_max_u64(uint64_t val, uint64_t* smem_warp) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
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
      uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, wv, offset);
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
    int32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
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
      int32_t other = __shfl_xor_sync(0xFFFFFFFFu, wv, offset);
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

  __shared__ uint64_t smem_u64[WARPS + 1];
  __shared__ int32_t smem_i32[WARPS + 1];

  uint64_t* out_part = part_keys_ptr + static_cast<size_t>(row * splits + split) * K;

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
      const int slot = (win_id - chunk_start) / THREADS;
      uint64_t next_best = 0ull;
#pragma unroll
      for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
        if (i == slot) {
          keys[i] = 0;
        }
        const uint16_t k = keys[i];
        if (k != 0) {
          const uint64_t cand = pack_candidate(k, chunk_start + i * THREADS + tid);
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
  uint64_t local_best = 0ull;

#pragma unroll
  for (int i = 0; i < MERGE_ELEMS; ++i) {
    const int idx = i * THREADS + tid;
    const uint64_t c = (idx < total_cands) ? row_cands[idx] : 0ull;
    cands[i] = c;
    if (c > local_best) {
      local_best = c;
    }
  }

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
      uint64_t next_best = 0ull;
#pragma unroll
      for (int i = 0; i < MERGE_ELEMS; ++i) {
        if (cands[i] == best) {
          cands[i] = 0ull;
        } else if (cands[i] > next_best) {
          next_best = cands[i];
        }
      }
      local_best = next_best;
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
      for (int idx = tail_start + tid; idx < chunk_end; idx += THREADS) {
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
    } else {
      for (int idx = chunk_start + tid; idx < chunk_end; idx += THREADS) {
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

constexpr int CHAIN_LINK_THREADS = 128;
#ifndef CHAIN_HIDDEN_SIZE
#define CHAIN_HIDDEN_SIZE 2560
#endif
constexpr int CHAIN_HC_STREAMS = 4;
constexpr int CHAIN_VEC_COUNT = (CHAIN_HIDDEN_SIZE * 2) / 16;
constexpr int CHAIN_HC_WIDTH = CHAIN_HC_STREAMS * CHAIN_HIDDEN_SIZE;
constexpr int CHAIN_HC_VEC_COUNT = (CHAIN_HC_WIDTH * 2) / 16;

__device__ __forceinline__ void mtp_chain_step_link_impl(
    const float* __restrict__ topk_vals_ptr,
    const int32_t* __restrict__ topk_ids_ptr,
    const int32_t* __restrict__ argmax_id_ptr,
    const int32_t* __restrict__ id_map_ptr,
    const double* __restrict__ uniform_u_ptr,
    const float* __restrict__ sampling_params_ptr,
    const int32_t* __restrict__ vocab_to_local_ptr,
    const uint16_t* __restrict__ pre_normed_embed_ptr,
    uint16_t* __restrict__ attn_input_out_ptr,
    uint16_t* __restrict__ pending_injection_out_ptr,
    int32_t* __restrict__ qsa_positions_ptr,
    int32_t* __restrict__ chain_tokens_out_ptr,
    float* __restrict__ chain_topk_vals_out_ptr,
    int32_t* __restrict__ chain_topk_ids_out_ptr,
    int32_t* __restrict__ chain_argmax_out_ptr,
    int32_t step_idx,
    int32_t eff_src_row,
    int32_t is_greedy,
    int32_t mapped,
    int32_t vocab_size,
    int32_t vocab_len,
    int32_t advance_step) {
  const int tid = static_cast<int>(threadIdx.x);

  __shared__ float s_vals[TOPK];
  __shared__ int32_t s_ids[TOPK];
  __shared__ double s_weights[TOPK];
  __shared__ int32_t s_picked_id;

  if (is_greedy == 0 && tid < TOPK) {
    const float v = topk_vals_ptr[static_cast<size_t>(eff_src_row) * TOPK + tid];
    int32_t id = topk_ids_ptr[static_cast<size_t>(eff_src_row) * TOPK + tid];
    if (mapped != 0 && id >= 0 && id < vocab_len) {
      id = id_map_ptr[id];
    }
    s_vals[tid] = v;
    s_ids[tid] = id;
  }
  __syncthreads();

  if (tid == 0) {
    const int32_t argmax_id = argmax_id_ptr[eff_src_row];
    int32_t picked_id = argmax_id;
    if (is_greedy == 0) {
      const float top_f32 = s_vals[0];
      if (isfinite(top_f32)) {
        // Tie-break equal logits by ascending global vocab ID, matching
        // runtime/src/executor/sample.rs (`b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))`).
        for (int i = 1; i < TOPK; ++i) {
          const float v = s_vals[i];
          const int32_t id = s_ids[i];
          int j = i - 1;
          while (j >= 0 && s_vals[j] == v && s_ids[j] > id) {
            s_ids[j + 1] = s_ids[j];
            --j;
          }
          s_ids[j + 1] = id;
        }
        const double temperature = static_cast<double>(sampling_params_ptr[0]);
        const double top_p = static_cast<double>(sampling_params_ptr[1]);
        int32_t kept = static_cast<int32_t>(sampling_params_ptr[2]);
        if (kept < 1) {
          kept = 1;
        } else if (kept > TOPK) {
          kept = TOPK;
        }
        const double top = static_cast<double>(top_f32);
        double total = 0.0;
        for (int i = 0; i < kept; ++i) {
          const double w = exp((static_cast<double>(s_vals[i]) - top) / temperature);
          s_weights[i] = w;
          total += w;
        }
        const double cutoff = top_p * total;
        int nucleus_len = 0;
        double mass = 0.0;
        for (int i = 0; i < kept; ++i) {
          mass += s_weights[i];
          nucleus_len = i + 1;
          if (mass >= cutoff) {
            break;
          }
        }
        double draw = uniform_u_ptr[step_idx] * mass;
        picked_id = s_ids[nucleus_len - 1];
        for (int i = 0; i < nucleus_len; ++i) {
          const double w = s_weights[i];
          if (draw < w) {
            picked_id = s_ids[i];
            break;
          }
          draw -= w;
        }
      }
    }
    s_picked_id = picked_id;
    chain_tokens_out_ptr[step_idx] = picked_id;
    chain_argmax_out_ptr[step_idx] = argmax_id;
    if (advance_step != 0) {
      if (step_idx == 0) {
        qsa_positions_ptr[0] = qsa_positions_ptr[eff_src_row] + 1;
      } else {
        qsa_positions_ptr[0] = qsa_positions_ptr[0] + 1;
      }
    }
  }
  __syncthreads();

  if (is_greedy == 0 && tid < TOPK) {
    chain_topk_vals_out_ptr[static_cast<size_t>(step_idx) * TOPK + tid] = s_vals[tid];
    chain_topk_ids_out_ptr[static_cast<size_t>(step_idx) * TOPK + tid] = s_ids[tid];
  }

  if (advance_step != 0) {
    const int32_t picked_id = s_picked_id;
    int32_t local_idx = 0;
    if (picked_id >= 0 && picked_id < vocab_size) {
      const int32_t mapped_local = vocab_to_local_ptr[picked_id];
      if (mapped_local >= 0 && mapped_local < vocab_len) {
        local_idx = mapped_local;
      }
    }
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(
        pre_normed_embed_ptr + static_cast<size_t>(local_idx) * CHAIN_HIDDEN_SIZE);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(attn_input_out_ptr);
    for (int i = tid; i < CHAIN_VEC_COUNT; i += CHAIN_LINK_THREADS) {
      dst[i] = src[i];
    }
    if (tid < CHAIN_HC_STREAMS) {
      pending_injection_out_ptr[tid] = 0;
    }
  }
}

} // namespace

// Stage 3 (Wave Q24, --mtp-single-graph): On-device MTP chain step link.
// Grid: (1, 1, 1), Block: (128, 1, 1), 0 B dynamic smem, 0 B local stack/spills.
//
// Reads the current step's argmax (and top-64 candidates when is_greedy == 0),
// selects the next draft token matching runtime/src/executor/sample.rs (f64 softmax
// + top-k + top-p nucleus + inverse-CDF), records step outputs into fixed chain
// output buffers, and (when advance_step != 0) copies the pre-normed BF16 embedding
// row into scratch.attn_input, zeroes scratch.pending_injection[0..4], and advances
// qsa_positions[0] in place for the next chained step inside the same CUDA graph.
extern "C" __global__ void __launch_bounds__(CHAIN_LINK_THREADS, 1) mtp_chain_step_link_cuda(
    const float* __restrict__ topk_vals_ptr,
    const int32_t* __restrict__ topk_ids_ptr,
    const int32_t* __restrict__ argmax_id_ptr,
    const int32_t* __restrict__ id_map_ptr,
    const double* __restrict__ uniform_u_ptr,
    const float* __restrict__ sampling_params_ptr,
    const int32_t* __restrict__ vocab_to_local_ptr,
    const uint16_t* __restrict__ pre_normed_embed_ptr,
    uint16_t* __restrict__ attn_input_out_ptr,
    uint16_t* __restrict__ pending_injection_out_ptr,
    int32_t* __restrict__ qsa_positions_ptr,
    int32_t* __restrict__ chain_tokens_out_ptr,
    float* __restrict__ chain_topk_vals_out_ptr,
    int32_t* __restrict__ chain_topk_ids_out_ptr,
    int32_t* __restrict__ chain_argmax_out_ptr,
    int32_t step_idx,
    int32_t src_row,
    int32_t is_greedy,
    int32_t mapped,
    int32_t vocab_size,
    int32_t vocab_len,
    int32_t advance_step) {
  mtp_chain_step_link_impl(
      topk_vals_ptr,
      topk_ids_ptr,
      argmax_id_ptr,
      id_map_ptr,
      uniform_u_ptr,
      sampling_params_ptr,
      vocab_to_local_ptr,
      pre_normed_embed_ptr,
      attn_input_out_ptr,
      pending_injection_out_ptr,
      qsa_positions_ptr,
      chain_tokens_out_ptr,
      chain_topk_vals_out_ptr,
      chain_topk_ids_out_ptr,
      chain_argmax_out_ptr,
      step_idx,
      src_row,
      is_greedy,
      mapped,
      vocab_size,
      vocab_len,
      advance_step);
}

// Stage 3b (Wave Q29, --mtp-single-graph): Device-indirected MTP chain step link.
// Grid: (1, 1, 1), Block: (128, 1, 1), 0 B dynamic smem, 0 B local stack/spills.
//
// Resolves `eff_src_row = (step_idx == 0 && src_row < 0) ? absorb_last_row_ptr[0] : src_row`
// on device and, when advancing from step 0 with `eff_src_row > 0`, copies row `eff_src_row`
// of `streams_a` (HC_WIDTH = 4 * 2560 BF16 = 20480 B = 1280 uint4s) into row 0 so the
// following `mtp_hidden_norm` always reads row 0 and a single captured chain graph serves
// every absorb length.
extern "C" __global__ void __launch_bounds__(CHAIN_LINK_THREADS, 1) mtp_chain_step_link_v2_cuda(
    const float* __restrict__ topk_vals_ptr,
    const int32_t* __restrict__ topk_ids_ptr,
    const int32_t* __restrict__ argmax_id_ptr,
    const int32_t* __restrict__ id_map_ptr,
    const double* __restrict__ uniform_u_ptr,
    const float* __restrict__ sampling_params_ptr,
    const int32_t* __restrict__ vocab_to_local_ptr,
    const uint16_t* __restrict__ pre_normed_embed_ptr,
    uint16_t* __restrict__ attn_input_out_ptr,
    uint16_t* __restrict__ pending_injection_out_ptr,
    int32_t* __restrict__ qsa_positions_ptr,
    int32_t* __restrict__ chain_tokens_out_ptr,
    float* __restrict__ chain_topk_vals_out_ptr,
    int32_t* __restrict__ chain_topk_ids_out_ptr,
    int32_t* __restrict__ chain_argmax_out_ptr,
    int32_t step_idx,
    int32_t src_row,
    int32_t is_greedy,
    int32_t mapped,
    int32_t vocab_size,
    int32_t vocab_len,
    int32_t advance_step,
    const int32_t* __restrict__ absorb_last_row_ptr,
    uint16_t* __restrict__ streams_a_ptr) {
  const int32_t eff_src_row =
      (step_idx == 0 && src_row < 0) ? absorb_last_row_ptr[0] : src_row;
  mtp_chain_step_link_impl(
      topk_vals_ptr,
      topk_ids_ptr,
      argmax_id_ptr,
      id_map_ptr,
      uniform_u_ptr,
      sampling_params_ptr,
      vocab_to_local_ptr,
      pre_normed_embed_ptr,
      attn_input_out_ptr,
      pending_injection_out_ptr,
      qsa_positions_ptr,
      chain_tokens_out_ptr,
      chain_topk_vals_out_ptr,
      chain_topk_ids_out_ptr,
      chain_argmax_out_ptr,
      step_idx,
      eff_src_row,
      is_greedy,
      mapped,
      vocab_size,
      vocab_len,
      advance_step);
  if (step_idx == 0 && advance_step != 0 && eff_src_row > 0) {
    const int tid = static_cast<int>(threadIdx.x);
    const uint4* __restrict__ src_streams = reinterpret_cast<const uint4*>(
        streams_a_ptr + static_cast<size_t>(eff_src_row) * CHAIN_HC_WIDTH);
    uint4* __restrict__ dst_streams = reinterpret_cast<uint4*>(streams_a_ptr);
    for (int i = tid; i < CHAIN_HC_VEC_COUNT; i += CHAIN_LINK_THREADS) {
      dst_streams[i] = src_streams[i];
    }
  }
}

// Stage 3c (Wave D2 / Q42): Warp-parallel FP64 device-indirected MTP chain step link.
// Grid: (1, 1, 1), Block: (128, 1, 1), 0 B dynamic smem, 0 B local stack/spills.
//
// Identical 24-arg ABI to mtp_chain_step_link_v2_cuda and 100% bit-exact FP64 output:
// - Skips O(TOPK^2) tie-break via single hardware BAR.RED.OR (`__syncthreads_or`) when
//   equal-logit runs are already ascending in global ID (common case).
// - Evaluates `exp((double(s_vals[tid]) - top) / temperature)` in parallel across lanes
//   `tid < kept` (up to 64 lanes / 2 warps), then executes the exact same 0..kept-1 FP64
//   prefix sum and inverse-CDF draw order as v2 and runtime/src/executor/sample.rs.
extern "C" __global__ void __launch_bounds__(CHAIN_LINK_THREADS, 1) mtp_chain_step_link_v3_cuda(
    const float* __restrict__ topk_vals_ptr,
    const int32_t* __restrict__ topk_ids_ptr,
    const int32_t* __restrict__ argmax_id_ptr,
    const int32_t* __restrict__ id_map_ptr,
    const double* __restrict__ uniform_u_ptr,
    const float* __restrict__ sampling_params_ptr,
    const int32_t* __restrict__ vocab_to_local_ptr,
    const uint16_t* __restrict__ pre_normed_embed_ptr,
    uint16_t* __restrict__ attn_input_out_ptr,
    uint16_t* __restrict__ pending_injection_out_ptr,
    int32_t* __restrict__ qsa_positions_ptr,
    int32_t* __restrict__ chain_tokens_out_ptr,
    float* __restrict__ chain_topk_vals_out_ptr,
    int32_t* __restrict__ chain_topk_ids_out_ptr,
    int32_t* __restrict__ chain_argmax_out_ptr,
    int32_t step_idx,
    int32_t src_row,
    int32_t is_greedy,
    int32_t mapped,
    int32_t vocab_size,
    int32_t vocab_len,
    int32_t advance_step,
    const int32_t* __restrict__ absorb_last_row_ptr,
    uint16_t* __restrict__ streams_a_ptr) {
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t eff_src_row =
      (step_idx == 0 && src_row < 0) ? absorb_last_row_ptr[0] : src_row;

  __shared__ float s_vals[TOPK];
  __shared__ int32_t s_ids[TOPK];
  __shared__ double s_weights[TOPK];
  __shared__ int32_t s_picked_id;

  if (is_greedy == 0) {
    if (tid < TOPK) {
      const float v = topk_vals_ptr[static_cast<size_t>(eff_src_row) * TOPK + tid];
      int32_t id = topk_ids_ptr[static_cast<size_t>(eff_src_row) * TOPK + tid];
      if (mapped != 0 && id >= 0 && id < vocab_len) {
        id = id_map_ptr[id];
      }
      s_vals[tid] = v;
      s_ids[tid] = id;
    }
    __syncthreads();

    const float top_f32 = s_vals[0];
    if (isfinite(top_f32)) {
      const bool needs_tie_sort =
          (tid > 0 && tid < TOPK && s_vals[tid - 1] == s_vals[tid] &&
           s_ids[tid - 1] > s_ids[tid]);
      if (__syncthreads_or(needs_tie_sort)) {
        if (tid == 0) {
          for (int i = 1; i < TOPK; ++i) {
            const float v = s_vals[i];
            const int32_t id = s_ids[i];
            int j = i - 1;
            while (j >= 0 && s_vals[j] == v && s_ids[j] > id) {
              s_ids[j + 1] = s_ids[j];
              --j;
            }
            s_ids[j + 1] = id;
          }
        }
        __syncthreads();
      }

      int32_t kept = static_cast<int32_t>(sampling_params_ptr[2]);
      if (kept < 1) {
        kept = 1;
      } else if (kept > TOPK) {
        kept = TOPK;
      }
      if (tid < kept) {
        const double temperature = static_cast<double>(sampling_params_ptr[0]);
        const double top = static_cast<double>(top_f32);
        s_weights[tid] = exp((static_cast<double>(s_vals[tid]) - top) / temperature);
      }
      __syncthreads();

      if (tid == 0) {
        const int32_t argmax_id = argmax_id_ptr[eff_src_row];
        const double top_p = static_cast<double>(sampling_params_ptr[1]);
        double total = 0.0;
        for (int i = 0; i < kept; ++i) {
          total += s_weights[i];
        }
        const double cutoff = top_p * total;
        int nucleus_len = 0;
        double mass = 0.0;
        for (int i = 0; i < kept; ++i) {
          mass += s_weights[i];
          nucleus_len = i + 1;
          if (mass >= cutoff) {
            break;
          }
        }
        double draw = uniform_u_ptr[step_idx] * mass;
        int32_t picked_id = s_ids[nucleus_len - 1];
        for (int i = 0; i < nucleus_len; ++i) {
          const double w = s_weights[i];
          if (draw < w) {
            picked_id = s_ids[i];
            break;
          }
          draw -= w;
        }
        s_picked_id = picked_id;
        chain_tokens_out_ptr[step_idx] = picked_id;
        chain_argmax_out_ptr[step_idx] = argmax_id;
        if (advance_step != 0) {
          if (step_idx == 0) {
            qsa_positions_ptr[0] = qsa_positions_ptr[eff_src_row] + 1;
          } else {
            qsa_positions_ptr[0] = qsa_positions_ptr[0] + 1;
          }
        }
      }
    } else {
      if (tid == 0) {
        const int32_t argmax_id = argmax_id_ptr[eff_src_row];
        s_picked_id = argmax_id;
        chain_tokens_out_ptr[step_idx] = argmax_id;
        chain_argmax_out_ptr[step_idx] = argmax_id;
        if (advance_step != 0) {
          if (step_idx == 0) {
            qsa_positions_ptr[0] = qsa_positions_ptr[eff_src_row] + 1;
          } else {
            qsa_positions_ptr[0] = qsa_positions_ptr[0] + 1;
          }
        }
      }
    }
    __syncthreads();

    if (tid < TOPK) {
      chain_topk_vals_out_ptr[static_cast<size_t>(step_idx) * TOPK + tid] = s_vals[tid];
      chain_topk_ids_out_ptr[static_cast<size_t>(step_idx) * TOPK + tid] = s_ids[tid];
    }
  } else {
    if (tid == 0) {
      const int32_t argmax_id = argmax_id_ptr[eff_src_row];
      s_picked_id = argmax_id;
      chain_tokens_out_ptr[step_idx] = argmax_id;
      chain_argmax_out_ptr[step_idx] = argmax_id;
      if (advance_step != 0) {
        if (step_idx == 0) {
          qsa_positions_ptr[0] = qsa_positions_ptr[eff_src_row] + 1;
        } else {
          qsa_positions_ptr[0] = qsa_positions_ptr[0] + 1;
        }
      }
    }
    __syncthreads();
  }

  if (advance_step != 0) {
    const int32_t picked_id = s_picked_id;
    int32_t local_idx = 0;
    if (picked_id >= 0 && picked_id < vocab_size) {
      const int32_t mapped_local = vocab_to_local_ptr[picked_id];
      if (mapped_local >= 0 && mapped_local < vocab_len) {
        local_idx = mapped_local;
      }
    }
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(
        pre_normed_embed_ptr + static_cast<size_t>(local_idx) * CHAIN_HIDDEN_SIZE);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(attn_input_out_ptr);
    for (int i = tid; i < CHAIN_VEC_COUNT; i += CHAIN_LINK_THREADS) {
      dst[i] = src[i];
    }
    if (tid < CHAIN_HC_STREAMS) {
      pending_injection_out_ptr[tid] = 0;
    }
    if (step_idx == 0 && eff_src_row > 0) {
      const uint4* __restrict__ src_streams = reinterpret_cast<const uint4*>(
          streams_a_ptr + static_cast<size_t>(eff_src_row) * CHAIN_HC_WIDTH);
      uint4* __restrict__ dst_streams = reinterpret_cast<uint4*>(streams_a_ptr);
      for (int i = tid; i < CHAIN_HC_VEC_COUNT; i += CHAIN_LINK_THREADS) {
        dst_streams[i] = src_streams[i];
      }
    }
  }
}

namespace {

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t mtp_norm_elem_bf16(
    uint16_t x_bits,
    uint16_t w_bits,
    float scale) {
  const float x = bf16_bits_to_f32(x_bits);
  const float w = bf16_bits_to_f32(w_bits);
  const float y = __fmul_rn(__fmul_rn(x, scale), __fadd_rn(1.0f, w));
  const uint32_t bits = __float_as_uint(y);
  return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint32_t mtp_norm_pair_bf16(
    uint32_t x_pair,
    uint32_t w_pair,
    float scale) {
  const uint16_t y0 =
      mtp_norm_elem_bf16(static_cast<uint16_t>(x_pair & 0xFFFFu), static_cast<uint16_t>(w_pair & 0xFFFFu), scale);
  const uint16_t y1 =
      mtp_norm_elem_bf16(static_cast<uint16_t>(x_pair >> 16), static_cast<uint16_t>(w_pair >> 16), scale);
  return static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16);
}

} // namespace

// Stage 3d (Wave D10b / Q50): Warp-parallel device-indirected MTP chain step link with
// optional fused bit-identical `mtp_hidden_norm` (eliminates 1-CTA Triton `mtp_hidden_norm`
// 5-6x/round inside `--mtp-single-graph`).
// Grid: (1, 1, 1), Block: (128, 1, 1), 0 B dynamic smem, 0 B local stack/spills.
//
// Matches `kernels/layer0/hc.py:mtp_hidden_norm_kernel` and `runtime/src/executor/mtp.rs`
// bit-for-bit: 1024-lane accumulation over W=10240 (10 chunks of 1024, 8 lanes per thread
// via coalesced uint4 loads), exact pairwise binary-tree reduction, IEEE non-FMA multiply by
// 1/10240 + eps, 3 Newton rsqrt steps, x * scale * (1.0 + weight), and round-to-nearest-even BF16.
extern "C" __global__ void __launch_bounds__(CHAIN_LINK_THREADS, 1) mtp_chain_step_link_v4_cuda(
    const float* __restrict__ topk_vals_ptr,
    const int32_t* __restrict__ topk_ids_ptr,
    const int32_t* __restrict__ argmax_id_ptr,
    const int32_t* __restrict__ id_map_ptr,
    const double* __restrict__ uniform_u_ptr,
    const float* __restrict__ sampling_params_ptr,
    const int32_t* __restrict__ vocab_to_local_ptr,
    const uint16_t* __restrict__ pre_normed_embed_ptr,
    uint16_t* __restrict__ attn_input_out_ptr,
    uint16_t* __restrict__ pending_injection_out_ptr,
    int32_t* __restrict__ qsa_positions_ptr,
    int32_t* __restrict__ chain_tokens_out_ptr,
    float* __restrict__ chain_topk_vals_out_ptr,
    int32_t* __restrict__ chain_topk_ids_out_ptr,
    int32_t* __restrict__ chain_argmax_out_ptr,
    int32_t step_idx,
    int32_t src_row,
    int32_t is_greedy,
    int32_t mapped,
    int32_t vocab_size,
    int32_t vocab_len,
    int32_t advance_step,
    const int32_t* __restrict__ absorb_last_row_ptr,
    uint16_t* __restrict__ streams_a_ptr,
    const uint16_t* __restrict__ hidden_norm_weight_ptr,
    uint16_t* __restrict__ hidden_norm_out_ptr,
    float eps) {
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t eff_src_row =
      (step_idx == 0 && src_row < 0) ? absorb_last_row_ptr[0] : src_row;

  __shared__ float s_vals[TOPK];
  __shared__ int32_t s_ids[TOPK];
  __shared__ double s_weights[TOPK];
  __shared__ int32_t s_picked_id;
  __shared__ float s_norm_warps[CHAIN_LINK_THREADS / 32];

  if (is_greedy == 0) {
    if (tid < TOPK) {
      const float v = topk_vals_ptr[static_cast<size_t>(eff_src_row) * TOPK + tid];
      int32_t id = topk_ids_ptr[static_cast<size_t>(eff_src_row) * TOPK + tid];
      if (mapped != 0 && id >= 0 && id < vocab_len) {
        id = id_map_ptr[id];
      }
      s_vals[tid] = v;
      s_ids[tid] = id;
    }
    __syncthreads();

    const float top_f32 = s_vals[0];
    if (isfinite(top_f32)) {
      const bool needs_tie_sort =
          (tid > 0 && tid < TOPK && s_vals[tid - 1] == s_vals[tid] &&
           s_ids[tid - 1] > s_ids[tid]);
      if (__syncthreads_or(needs_tie_sort)) {
        if (tid == 0) {
          for (int i = 1; i < TOPK; ++i) {
            const float v = s_vals[i];
            const int32_t id = s_ids[i];
            int j = i - 1;
            while (j >= 0 && s_vals[j] == v && s_ids[j] > id) {
              s_ids[j + 1] = s_ids[j];
              --j;
            }
            s_ids[j + 1] = id;
          }
        }
        __syncthreads();
      }

      int32_t kept = static_cast<int32_t>(sampling_params_ptr[2]);
      if (kept < 1) {
        kept = 1;
      } else if (kept > TOPK) {
        kept = TOPK;
      }
      if (tid < kept) {
        const double temperature = static_cast<double>(sampling_params_ptr[0]);
        const double top = static_cast<double>(top_f32);
        s_weights[tid] = exp((static_cast<double>(s_vals[tid]) - top) / temperature);
      }
      __syncthreads();

      if (tid == 0) {
        const int32_t argmax_id = argmax_id_ptr[eff_src_row];
        const double top_p = static_cast<double>(sampling_params_ptr[1]);
        double total = 0.0;
        for (int i = 0; i < kept; ++i) {
          total += s_weights[i];
        }
        const double cutoff = top_p * total;
        int nucleus_len = 0;
        double mass = 0.0;
        for (int i = 0; i < kept; ++i) {
          mass += s_weights[i];
          nucleus_len = i + 1;
          if (mass >= cutoff) {
            break;
          }
        }
        double draw = uniform_u_ptr[step_idx] * mass;
        int32_t picked_id = s_ids[nucleus_len - 1];
        for (int i = 0; i < nucleus_len; ++i) {
          const double w = s_weights[i];
          if (draw < w) {
            picked_id = s_ids[i];
            break;
          }
          draw -= w;
        }
        s_picked_id = picked_id;
        chain_tokens_out_ptr[step_idx] = picked_id;
        chain_argmax_out_ptr[step_idx] = argmax_id;
        if (advance_step != 0) {
          if (step_idx == 0) {
            qsa_positions_ptr[0] = qsa_positions_ptr[eff_src_row] + 1;
          } else {
            qsa_positions_ptr[0] = qsa_positions_ptr[0] + 1;
          }
        }
      }
    } else {
      if (tid == 0) {
        const int32_t argmax_id = argmax_id_ptr[eff_src_row];
        s_picked_id = argmax_id;
        chain_tokens_out_ptr[step_idx] = argmax_id;
        chain_argmax_out_ptr[step_idx] = argmax_id;
        if (advance_step != 0) {
          if (step_idx == 0) {
            qsa_positions_ptr[0] = qsa_positions_ptr[eff_src_row] + 1;
          } else {
            qsa_positions_ptr[0] = qsa_positions_ptr[0] + 1;
          }
        }
      }
    }
    __syncthreads();

    if (tid < TOPK) {
      chain_topk_vals_out_ptr[static_cast<size_t>(step_idx) * TOPK + tid] = s_vals[tid];
      chain_topk_ids_out_ptr[static_cast<size_t>(step_idx) * TOPK + tid] = s_ids[tid];
    }
  } else {
    if (tid == 0) {
      const int32_t argmax_id = argmax_id_ptr[eff_src_row];
      s_picked_id = argmax_id;
      chain_tokens_out_ptr[step_idx] = argmax_id;
      chain_argmax_out_ptr[step_idx] = argmax_id;
      if (advance_step != 0) {
        if (step_idx == 0) {
          qsa_positions_ptr[0] = qsa_positions_ptr[eff_src_row] + 1;
        } else {
          qsa_positions_ptr[0] = qsa_positions_ptr[0] + 1;
        }
      }
    }
    __syncthreads();
  }

  if (advance_step != 0) {
    const int32_t picked_id = s_picked_id;
    int32_t local_idx = 0;
    if (picked_id >= 0 && picked_id < vocab_size) {
      const int32_t mapped_local = vocab_to_local_ptr[picked_id];
      if (mapped_local >= 0 && mapped_local < vocab_len) {
        local_idx = mapped_local;
      }
    }
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(
        pre_normed_embed_ptr + static_cast<size_t>(local_idx) * CHAIN_HIDDEN_SIZE);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(attn_input_out_ptr);
    for (int i = tid; i < CHAIN_VEC_COUNT; i += CHAIN_LINK_THREADS) {
      dst[i] = src[i];
    }
    if (tid < CHAIN_HC_STREAMS) {
      pending_injection_out_ptr[tid] = 0;
    }

    const bool copy_streams = (step_idx == 0 && eff_src_row > 0);
    const int32_t norm_row = copy_streams ? eff_src_row : 0;
    const uint4* src_streams = reinterpret_cast<const uint4*>(
        streams_a_ptr + static_cast<size_t>(norm_row) * CHAIN_HC_WIDTH);
    uint4* dst_streams = reinterpret_cast<uint4*>(streams_a_ptr);

    if (hidden_norm_weight_ptr != nullptr && hidden_norm_out_ptr != nullptr) {
      // Exact 1024-lane accumulation: 10 chunks of 1024 BF16s (128 uint4s/chunk),
      // thread tid owns 8 consecutive lanes [tid*8 .. tid*8+7].
      constexpr int NORM_CHUNKS = CHAIN_HC_WIDTH / (CHAIN_LINK_THREADS * 8);
      static_assert(
          CHAIN_HC_WIDTH % (CHAIN_LINK_THREADS * 8) == 0 &&
              NORM_CHUNKS == CHAIN_HC_WIDTH / 1024,
          "CHAIN_HC_WIDTH must be divisible by 1024 (128 threads x 8 lanes)");
      float sq0 = 0.0f;
      float sq1 = 0.0f;
      float sq2 = 0.0f;
      float sq3 = 0.0f;
      float sq4 = 0.0f;
      float sq5 = 0.0f;
      float sq6 = 0.0f;
      float sq7 = 0.0f;
      for (int c = 0; c < NORM_CHUNKS; ++c) {
        const int vec_idx = c * CHAIN_LINK_THREADS + tid;
        const uint4 v = src_streams[vec_idx];
        if (copy_streams) {
          dst_streams[vec_idx] = v;
        }
        const float x0 = bf16_bits_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
        const float x1 = bf16_bits_to_f32(static_cast<uint16_t>(v.x >> 16));
        const float x2 = bf16_bits_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
        const float x3 = bf16_bits_to_f32(static_cast<uint16_t>(v.y >> 16));
        const float x4 = bf16_bits_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
        const float x5 = bf16_bits_to_f32(static_cast<uint16_t>(v.z >> 16));
        const float x6 = bf16_bits_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
        const float x7 = bf16_bits_to_f32(static_cast<uint16_t>(v.w >> 16));
        sq0 = __fadd_rn(sq0, __fmul_rn(x0, x0));
        sq1 = __fadd_rn(sq1, __fmul_rn(x1, x1));
        sq2 = __fadd_rn(sq2, __fmul_rn(x2, x2));
        sq3 = __fadd_rn(sq3, __fmul_rn(x3, x3));
        sq4 = __fadd_rn(sq4, __fmul_rn(x4, x4));
        sq5 = __fadd_rn(sq5, __fmul_rn(x5, x5));
        sq6 = __fadd_rn(sq6, __fmul_rn(x6, x6));
        sq7 = __fadd_rn(sq7, __fmul_rn(x7, x7));
      }

      // Exact pairwise binary-tree reduction across the 1024 lanes:
      // levels 1..3 inside thread (8 -> 4 -> 2 -> 1).
      float acc = __fadd_rn(
          __fadd_rn(__fadd_rn(sq0, sq1), __fadd_rn(sq2, sq3)),
          __fadd_rn(__fadd_rn(sq4, sq5), __fadd_rn(sq6, sq7)));
      // levels 4..8 across each 32-lane warp.
#pragma unroll
      for (int offset = 1; offset <= 16; offset <<= 1) {
        acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, offset));
      }
      const int warp_id = tid >> 5;
      const int lane_id = tid & 31;
      if (lane_id == 0) {
        s_norm_warps[warp_id] = acc;
      }
      __syncthreads();

      // levels 9..10 across the 4 warps.
      const float sum_all = __fadd_rn(
          __fadd_rn(s_norm_warps[0], s_norm_warps[1]),
          __fadd_rn(s_norm_warps[2], s_norm_warps[3]));
      const float mean =
          __fadd_rn(__fmul_rn(sum_all, 1.0f / static_cast<float>(CHAIN_HC_WIDTH)), eps);
      float scale = __int_as_float(0x5F3759DF - (__float_as_int(mean) >> 1));
#pragma unroll
      for (int it = 0; it < 3; ++it) {
        const float hm = __fmul_rn(0.5f, mean);
        const float hms = __fmul_rn(hm, scale);
        const float hmss = __fmul_rn(hms, scale);
        scale = __fmul_rn(scale, __fsub_rn(1.5f, hmss));
      }

      const uint4* __restrict__ w_vecs = reinterpret_cast<const uint4*>(hidden_norm_weight_ptr);
      uint4* __restrict__ out_vecs = reinterpret_cast<uint4*>(hidden_norm_out_ptr);
      for (int c = 0; c < NORM_CHUNKS; ++c) {
        const int vec_idx = c * CHAIN_LINK_THREADS + tid;
        const uint4 x_vec = copy_streams ? dst_streams[vec_idx] : src_streams[vec_idx];
        const uint4 w_vec = w_vecs[vec_idx];
        uint4 out_vec;
        out_vec.x = mtp_norm_pair_bf16(x_vec.x, w_vec.x, scale);
        out_vec.y = mtp_norm_pair_bf16(x_vec.y, w_vec.y, scale);
        out_vec.z = mtp_norm_pair_bf16(x_vec.z, w_vec.z, scale);
        out_vec.w = mtp_norm_pair_bf16(x_vec.w, w_vec.w, scale);
        out_vecs[vec_idx] = out_vec;
      }
    } else if (copy_streams) {
      for (int i = tid; i < CHAIN_HC_VEC_COUNT; i += CHAIN_LINK_THREADS) {
        dst_streams[i] = src_streams[i];
      }
    }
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

__device__ __forceinline__ uint64_t pack_candidate_f32(uint32_t key, int32_t id) {
  if (key == 0u) {
    return 0ull;
  }
  return (static_cast<uint64_t>(key) << 32) |
         static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(id));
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
    int32_t st0,
    int32_t st1,
    int32_t st2,
    int32_t st3,
    int32_t st4,
    int32_t st5,
    int32_t st6,
    int32_t st7) {
  uint32_t bits =
      (mask_ptr != nullptr) ? ((mask_ptr[base >> 5] >> (base & 31)) & 0xFFu) : 0u;
  if (check_step_tokens) {
    if (static_cast<uint32_t>(st0 - base) < 8u) {
      bits |= (1u << (st0 - base));
    }
    if (static_cast<uint32_t>(st1 - base) < 8u) {
      bits |= (1u << (st1 - base));
    }
    if (static_cast<uint32_t>(st2 - base) < 8u) {
      bits |= (1u << (st2 - base));
    }
    if (static_cast<uint32_t>(st3 - base) < 8u) {
      bits |= (1u << (st3 - base));
    }
    if (static_cast<uint32_t>(st4 - base) < 8u) {
      bits |= (1u << (st4 - base));
    }
    if (static_cast<uint32_t>(st5 - base) < 8u) {
      bits |= (1u << (st5 - base));
    }
    if (static_cast<uint32_t>(st6 - base) < 8u) {
      bits |= (1u << (st6 - base));
    }
    if (static_cast<uint32_t>(st7 - base) < 8u) {
      bits |= (1u << (st7 - base));
    }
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
  const uint64_t c0 = pack_candidate_f32(k0, base_idx);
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
  const uint64_t c1 = pack_candidate_f32(k1, idx1);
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
    int32_t st0,
    int32_t st1,
    int32_t st2,
    int32_t st3,
    int32_t st4,
    int32_t st5,
    int32_t st6,
    int32_t st7,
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
          presence_mask_ptr, base, check_step_tokens, st0, st1, st2, st3, st4, st5, st6, st7);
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
          presence_mask_ptr, base, check_step_tokens, st0, st1, st2, st3, st4, st5, st6, st7);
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
          const uint64_t cand = pack_candidate_f32(k, idx);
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

  __shared__ uint64_t smem_u64[WARPS + 1];
  __shared__ int32_t smem_i32[WARPS + 1];

  uint64_t* out_part =
      part_keys_ptr + static_cast<size_t>(row * splits + split) * TOPK_FAST;

  for (int pick = 0; pick < TOPK_FAST; ++pick) {
    const uint64_t best = block_max_u64(local_best, smem_u64);
    if (tid == 0) {
      out_part[pick] = best;
    }
    if (best == 0ull) {
      continue;
    }
    if (local_best == best) {
      const int32_t win_id = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best));
      const int rel = win_id - chunk_start - tid * 8;
      const int slot = (rel >= THREADS * 8) ? (8 + (rel - THREADS * 8)) : rel;
      uint64_t next_best = 0ull;
#pragma unroll
      for (int i = 0; i < MAX_ELEMS_PER_THREAD; ++i) {
        if (i == slot) {
          keys[i] = 0u;
        }
        const uint32_t k = keys[i];
        if (k != 0u) {
          const int32_t elem_id =
              chunk_start + ((i >= 8) ? (THREADS * 8 + (i - 8)) : i) + tid * 8;
          const uint64_t cand = pack_candidate_f32(k, elem_id);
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
  const int32_t st0 = (has_step_tokens != 0 && row >= 0) ? step_tokens_ptr[0] : -1;
  const int32_t st1 = (has_step_tokens != 0 && row >= 1) ? step_tokens_ptr[1] : -1;
  const int32_t st2 = (has_step_tokens != 0 && row >= 2) ? step_tokens_ptr[2] : -1;
  const int32_t st3 = (has_step_tokens != 0 && row >= 3) ? step_tokens_ptr[3] : -1;
  const int32_t st4 = (has_step_tokens != 0 && row >= 4) ? step_tokens_ptr[4] : -1;
  const int32_t st5 = (has_step_tokens != 0 && row >= 5) ? step_tokens_ptr[5] : -1;
  const int32_t st6 = (has_step_tokens != 0 && row >= 6) ? step_tokens_ptr[6] : -1;
  const int32_t st7 = (has_step_tokens != 0 && row >= 7) ? step_tokens_ptr[7] : -1;
  const float penalty = *presence_penalty_ptr;

  lm_topk20_penalized_split_vec8_impl(
      logits_ptr,
      part_keys_ptr,
      part_nan_ptr,
      presence_mask_ptr,
      penalty,
      has_step_tokens != 0,
      st0,
      st1,
      st2,
      st3,
      st4,
      st5,
      st6,
      st7,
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
  uint64_t local_best = 0ull;

#pragma unroll
  for (int i = 0; i < MERGE_ELEMS; ++i) {
    const int idx = i * THREADS + tid;
    const uint64_t c = (idx < total_cands) ? row_cands[idx] : 0ull;
    cands[i] = c;
    if (c > local_best) {
      local_best = c;
    }
  }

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
      uint64_t next_best = 0ull;
#pragma unroll
      for (int i = 0; i < MERGE_ELEMS; ++i) {
        if (cands[i] == best) {
          cands[i] = 0ull;
        } else if (cands[i] > next_best) {
          next_best = cands[i];
        }
      }
      local_best = next_best;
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

// Stage 4a (Wave P4a, --mtp-batch-fast): Gather each request's last row from an uneven
// multi-request MTP absorb (`B` requests, `M > B` total rows) into contiguous rows `0..B`
// in disjoint scratch buffers (`inputs`, `mlp_input`, `attn_input`) so final HC +
// `draft_head` + `lm_argmax`/`lm_topk` run on ONLY `B` rows instead of `M`.
// Grid: (batch, 1, 1), Block: (128, 1, 1), 0 B dynamic smem, 0 B local stack/spills.
extern "C" __global__ void __launch_bounds__(CHAIN_LINK_THREADS, 1) mtp_gather_last_rows_cuda(
    const uint16_t* __restrict__ streams_b_ptr,
    const uint16_t* __restrict__ pending_block_ptr,
    const uint16_t* __restrict__ pending_injection_ptr,
    const int32_t* __restrict__ query_starts_ptr,
    uint16_t* __restrict__ out_streams_ptr,
    uint16_t* __restrict__ out_block_ptr,
    uint16_t* __restrict__ out_injection_ptr) {
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t src_row = query_starts_ptr[b + 1] - 1;
  if (src_row < 0) {
    return;
  }

  const uint4* __restrict__ src_s = reinterpret_cast<const uint4*>(
      streams_b_ptr + static_cast<size_t>(src_row) * CHAIN_HC_WIDTH);
  uint4* __restrict__ dst_s = reinterpret_cast<uint4*>(
      out_streams_ptr + static_cast<size_t>(b) * CHAIN_HC_WIDTH);
  for (int i = tid; i < CHAIN_HC_VEC_COUNT; i += CHAIN_LINK_THREADS) {
    dst_s[i] = src_s[i];
  }

  const uint4* __restrict__ src_b = reinterpret_cast<const uint4*>(
      pending_block_ptr + static_cast<size_t>(src_row) * CHAIN_HIDDEN_SIZE);
  uint4* __restrict__ dst_b = reinterpret_cast<uint4*>(
      out_block_ptr + static_cast<size_t>(b) * CHAIN_HIDDEN_SIZE);
  for (int i = tid; i < CHAIN_VEC_COUNT; i += CHAIN_LINK_THREADS) {
    dst_b[i] = src_b[i];
  }

  if (tid < CHAIN_HC_STREAMS) {
    out_injection_ptr[static_cast<size_t>(b) * CHAIN_HC_STREAMS + tid] =
        pending_injection_ptr[static_cast<size_t>(src_row) * CHAIN_HC_STREAMS + tid];
  }
}

// Stage 4b (Wave P4a, --mtp-batch-fast + --mtp-single-graph): Multi-request MTP chain
// step link (1 CTA per request `b in 0..batch_size`) with per-request greedy/FP64-nucleus
// draft selection, pre-normed embedding gather, QSA position/metadata update, and fused
// bit-identical `mtp_hidden_norm` into `hidden_norm_out[b]`.
// Grid: (batch_size, 1, 1), Block: (128, 1, 1), 0 B dynamic smem, 0 B local stack/spills.
//
// Expects `streams_a_ptr`, `argmax_id_ptr`, `topk_vals_ptr`, and `topk_ids_ptr` to hold
// request `b`'s row at compact index `b` (guaranteed by batch `head_last_row_only` on
// absorb and by uniform `batch_size`-row chained steps).
extern "C" __global__ void __launch_bounds__(CHAIN_LINK_THREADS, 1) mtp_chain_step_link_batch_cuda(
    const float* __restrict__ topk_vals_ptr,
    const int32_t* __restrict__ topk_ids_ptr,
    const int32_t* __restrict__ argmax_id_ptr,
    const int32_t* __restrict__ id_map_ptr,
    const double* __restrict__ uniform_u_ptr,
    const float* __restrict__ sampling_params_ptr,
    const int32_t* __restrict__ vocab_to_local_ptr,
    const uint16_t* __restrict__ pre_normed_embed_ptr,
    uint16_t* __restrict__ attn_input_out_ptr,
    uint16_t* __restrict__ pending_injection_out_ptr,
    int32_t* __restrict__ qsa_positions_ptr,
    const int32_t* __restrict__ init_positions_ptr,
    int32_t* __restrict__ token_request_ptr,
    int32_t* __restrict__ query_starts_ptr,
    int32_t* __restrict__ chain_tokens_out_ptr,
    float* __restrict__ chain_topk_vals_out_ptr,
    int32_t* __restrict__ chain_topk_ids_out_ptr,
    int32_t* __restrict__ chain_argmax_out_ptr,
    int32_t step_idx,
    int32_t batch_size,
    int32_t is_greedy,
    int32_t mapped,
    int32_t vocab_size,
    int32_t vocab_len,
    int32_t advance_step,
    const uint16_t* __restrict__ streams_a_ptr,
    const uint16_t* __restrict__ hidden_norm_weight_ptr,
    uint16_t* __restrict__ hidden_norm_out_ptr,
    float eps) {
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int out_slot = step_idx * batch_size + b;
  const float* req_params = sampling_params_ptr + static_cast<size_t>(b) * 4;
  const bool req_is_greedy = (is_greedy != 0) || (req_params[3] != 0.0f);

  __shared__ float s_vals[TOPK];
  __shared__ int32_t s_ids[TOPK];
  __shared__ double s_weights[TOPK];
  __shared__ int32_t s_picked_id;
  __shared__ float s_norm_warps[CHAIN_LINK_THREADS / 32];

  if (!req_is_greedy) {
    if (tid < TOPK) {
      const float v = topk_vals_ptr[static_cast<size_t>(b) * TOPK + tid];
      int32_t id = topk_ids_ptr[static_cast<size_t>(b) * TOPK + tid];
      if (mapped != 0 && id >= 0 && id < vocab_len) {
        id = id_map_ptr[id];
      }
      s_vals[tid] = v;
      s_ids[tid] = id;
    }
    __syncthreads();

    const float top_f32 = s_vals[0];
    if (isfinite(top_f32)) {
      const bool needs_tie_sort =
          (tid > 0 && tid < TOPK && s_vals[tid - 1] == s_vals[tid] &&
           s_ids[tid - 1] > s_ids[tid]);
      if (__syncthreads_or(needs_tie_sort)) {
        if (tid == 0) {
          for (int i = 1; i < TOPK; ++i) {
            const float v = s_vals[i];
            const int32_t id = s_ids[i];
            int j = i - 1;
            while (j >= 0 && s_vals[j] == v && s_ids[j] > id) {
              s_ids[j + 1] = s_ids[j];
              --j;
            }
            s_ids[j + 1] = id;
          }
        }
        __syncthreads();
      }

      int32_t kept = static_cast<int32_t>(req_params[2]);
      if (kept < 1) {
        kept = 1;
      } else if (kept > TOPK) {
        kept = TOPK;
      }
      if (tid < kept) {
        const double temperature = static_cast<double>(req_params[0]);
        const double top = static_cast<double>(top_f32);
        s_weights[tid] = exp((static_cast<double>(s_vals[tid]) - top) / temperature);
      }
      __syncthreads();

      if (tid == 0) {
        const int32_t argmax_id = argmax_id_ptr[b];
        const double top_p = static_cast<double>(req_params[1]);
        double total = 0.0;
        for (int i = 0; i < kept; ++i) {
          total += s_weights[i];
        }
        const double cutoff = top_p * total;
        int nucleus_len = 0;
        double mass = 0.0;
        for (int i = 0; i < kept; ++i) {
          mass += s_weights[i];
          nucleus_len = i + 1;
          if (mass >= cutoff) {
            break;
          }
        }
        double draw = uniform_u_ptr[out_slot] * mass;
        int32_t picked_id = s_ids[nucleus_len - 1];
        for (int i = 0; i < nucleus_len; ++i) {
          const double w = s_weights[i];
          if (draw < w) {
            picked_id = s_ids[i];
            break;
          }
          draw -= w;
        }
        s_picked_id = picked_id;
        chain_tokens_out_ptr[out_slot] = picked_id;
        chain_argmax_out_ptr[out_slot] = argmax_id;
      }
    } else {
      if (tid == 0) {
        const int32_t argmax_id = argmax_id_ptr[b];
        s_picked_id = argmax_id;
        chain_tokens_out_ptr[out_slot] = argmax_id;
        chain_argmax_out_ptr[out_slot] = argmax_id;
      }
    }
    __syncthreads();

    if (tid < TOPK) {
      chain_topk_vals_out_ptr[static_cast<size_t>(out_slot) * TOPK + tid] = s_vals[tid];
      chain_topk_ids_out_ptr[static_cast<size_t>(out_slot) * TOPK + tid] = s_ids[tid];
    }
  } else {
    if (tid == 0) {
      const int32_t argmax_id = argmax_id_ptr[b];
      s_picked_id = argmax_id;
      chain_tokens_out_ptr[out_slot] = argmax_id;
      chain_argmax_out_ptr[out_slot] = argmax_id;
    }
    __syncthreads();
  }

  if (advance_step != 0) {
    if (tid == 0) {
      if (step_idx == 0) {
        qsa_positions_ptr[b] = init_positions_ptr[b];
        token_request_ptr[b] = b;
        query_starts_ptr[b] = b;
        if (b == batch_size - 1) {
          query_starts_ptr[batch_size] = batch_size;
        }
      } else {
        qsa_positions_ptr[b] = qsa_positions_ptr[b] + 1;
      }
    }

    const int32_t picked_id = s_picked_id;
    int32_t local_idx = 0;
    if (picked_id >= 0 && picked_id < vocab_size) {
      const int32_t mapped_local = vocab_to_local_ptr[picked_id];
      if (mapped_local >= 0 && mapped_local < vocab_len) {
        local_idx = mapped_local;
      }
    }
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(
        pre_normed_embed_ptr + static_cast<size_t>(local_idx) * CHAIN_HIDDEN_SIZE);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(
        attn_input_out_ptr + static_cast<size_t>(b) * CHAIN_HIDDEN_SIZE);
    for (int i = tid; i < CHAIN_VEC_COUNT; i += CHAIN_LINK_THREADS) {
      dst[i] = src[i];
    }
    if (tid < CHAIN_HC_STREAMS) {
      pending_injection_out_ptr[static_cast<size_t>(b) * CHAIN_HC_STREAMS + tid] = 0;
    }

    if (hidden_norm_weight_ptr != nullptr && hidden_norm_out_ptr != nullptr) {
      constexpr int NORM_CHUNKS = CHAIN_HC_WIDTH / (CHAIN_LINK_THREADS * 8);
      static_assert(
          CHAIN_HC_WIDTH % (CHAIN_LINK_THREADS * 8) == 0 &&
              NORM_CHUNKS == CHAIN_HC_WIDTH / 1024,
          "CHAIN_HC_WIDTH must be divisible by 1024 (128 threads x 8 lanes)");
      const uint4* __restrict__ src_streams = reinterpret_cast<const uint4*>(
          streams_a_ptr + static_cast<size_t>(b) * CHAIN_HC_WIDTH);
      float sq0 = 0.0f;
      float sq1 = 0.0f;
      float sq2 = 0.0f;
      float sq3 = 0.0f;
      float sq4 = 0.0f;
      float sq5 = 0.0f;
      float sq6 = 0.0f;
      float sq7 = 0.0f;
      for (int c = 0; c < NORM_CHUNKS; ++c) {
        const int vec_idx = c * CHAIN_LINK_THREADS + tid;
        const uint4 v = src_streams[vec_idx];
        const float x0 = bf16_bits_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
        const float x1 = bf16_bits_to_f32(static_cast<uint16_t>(v.x >> 16));
        const float x2 = bf16_bits_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
        const float x3 = bf16_bits_to_f32(static_cast<uint16_t>(v.y >> 16));
        const float x4 = bf16_bits_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
        const float x5 = bf16_bits_to_f32(static_cast<uint16_t>(v.z >> 16));
        const float x6 = bf16_bits_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
        const float x7 = bf16_bits_to_f32(static_cast<uint16_t>(v.w >> 16));
        sq0 = __fadd_rn(sq0, __fmul_rn(x0, x0));
        sq1 = __fadd_rn(sq1, __fmul_rn(x1, x1));
        sq2 = __fadd_rn(sq2, __fmul_rn(x2, x2));
        sq3 = __fadd_rn(sq3, __fmul_rn(x3, x3));
        sq4 = __fadd_rn(sq4, __fmul_rn(x4, x4));
        sq5 = __fadd_rn(sq5, __fmul_rn(x5, x5));
        sq6 = __fadd_rn(sq6, __fmul_rn(x6, x6));
        sq7 = __fadd_rn(sq7, __fmul_rn(x7, x7));
      }

      float acc = __fadd_rn(
          __fadd_rn(__fadd_rn(sq0, sq1), __fadd_rn(sq2, sq3)),
          __fadd_rn(__fadd_rn(sq4, sq5), __fadd_rn(sq6, sq7)));
#pragma unroll
      for (int offset = 1; offset <= 16; offset <<= 1) {
        acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFFu, acc, offset));
      }
      const int warp_id = tid >> 5;
      const int lane_id = tid & 31;
      if (lane_id == 0) {
        s_norm_warps[warp_id] = acc;
      }
      __syncthreads();

      const float sum_all = __fadd_rn(
          __fadd_rn(s_norm_warps[0], s_norm_warps[1]),
          __fadd_rn(s_norm_warps[2], s_norm_warps[3]));
      const float mean =
          __fadd_rn(__fmul_rn(sum_all, 1.0f / static_cast<float>(CHAIN_HC_WIDTH)), eps);
      float scale = __int_as_float(0x5F3759DF - (__float_as_int(mean) >> 1));
#pragma unroll
      for (int it = 0; it < 3; ++it) {
        const float hm = __fmul_rn(0.5f, mean);
        const float hms = __fmul_rn(hm, scale);
        const float hmss = __fmul_rn(hms, scale);
        scale = __fmul_rn(scale, __fsub_rn(1.5f, hmss));
      }

      const uint4* __restrict__ w_vecs = reinterpret_cast<const uint4*>(hidden_norm_weight_ptr);
      uint4* __restrict__ out_vecs = reinterpret_cast<uint4*>(
          hidden_norm_out_ptr + static_cast<size_t>(b) * CHAIN_HC_WIDTH);
      for (int c = 0; c < NORM_CHUNKS; ++c) {
        const int vec_idx = c * CHAIN_LINK_THREADS + tid;
        const uint4 x_vec = src_streams[vec_idx];
        const uint4 w_vec = w_vecs[vec_idx];
        uint4 out_vec;
        out_vec.x = mtp_norm_pair_bf16(x_vec.x, w_vec.x, scale);
        out_vec.y = mtp_norm_pair_bf16(x_vec.y, w_vec.y, scale);
        out_vec.z = mtp_norm_pair_bf16(x_vec.z, w_vec.z, scale);
        out_vec.w = mtp_norm_pair_bf16(x_vec.w, w_vec.w, scale);
        out_vecs[vec_idx] = out_vec;
      }
    }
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
  uint64_t local_best = 0ull;
#pragma unroll
  for (int i = 0; i < BATCH_FLUSH_ELEMS; ++i) {
    const int idx = i * THREADS + tid;
    const uint64_t c = (idx < total) ? s_buf[idx] : 0ull;
    cands[i] = c;
    if (c > local_best) {
      local_best = c;
    }
  }

  for (int pick = 0; pick < TOPK_FAST; ++pick) {
    const uint64_t best = block_max_u64(local_best, smem_u64);
    if (tid == 0) {
      s_top[pick] = best;
    }
    if (best == 0ull) {
      continue;
    }
    if (local_best == best) {
      uint64_t next_best = 0ull;
#pragma unroll
      for (int i = 0; i < BATCH_FLUSH_ELEMS; ++i) {
        if (cands[i] == best) {
          cands[i] = 0ull;
        } else if (cands[i] > next_best) {
          next_best = cands[i];
        }
      }
      local_best = next_best;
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

  const int32_t st0 = (slot_st_ptr != nullptr && local_row >= 0) ? slot_st_ptr[0] : -1;
  const int32_t st1 = (slot_st_ptr != nullptr && local_row >= 1) ? slot_st_ptr[1] : -1;
  const int32_t st2 = (slot_st_ptr != nullptr && local_row >= 2) ? slot_st_ptr[2] : -1;
  const int32_t st3 = (slot_st_ptr != nullptr && local_row >= 3) ? slot_st_ptr[3] : -1;
  const int32_t st4 = (slot_st_ptr != nullptr && local_row >= 4) ? slot_st_ptr[4] : -1;
  const int32_t st5 = (slot_st_ptr != nullptr && local_row >= 5) ? slot_st_ptr[5] : -1;
  const int32_t st6 = (slot_st_ptr != nullptr && local_row >= 6) ? slot_st_ptr[6] : -1;
  const int32_t st7 = (slot_st_ptr != nullptr && local_row >= 7) ? slot_st_ptr[7] : -1;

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
    const uint64_t cand = pack_candidate_f32(k, idx);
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
          slot_mask_ptr, base, check_step_tokens, st0, st1, st2, st3, st4, st5, st6, st7);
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

// Stage 1e (MTP Tree Speculation + Wave V2A): Vectorized uint4 exact-FP32
// presence-penalized Split-V Top-20 for speculative trees (M <= 8).
// Identical to `lm_topk20_penalized_split_cuda`, except row `row` penalizes only
// its own ancestor path tokens via `step_anc_mask_ptr[row]` (bit k set iff node k
// is an ancestor of `row` or `k == row`; siblings are never penalized).
// Shares `lm_topk20_penalized_merge_cuda` unchanged.
// Grid: (splits, M, 1), Block: (256, 1, 1), 0 B dynamic smem, 0 B stack/spills.
extern "C" __global__ void __launch_bounds__(THREADS, 4) lm_topk20_penalized_tree_split_cuda(
    const uint16_t* __restrict__ logits_ptr,
    uint64_t* __restrict__ part_keys_ptr,
    int32_t* __restrict__ part_nan_ptr,
    const uint32_t* __restrict__ presence_mask_ptr,
    const int32_t* __restrict__ step_tokens_ptr,
    const float* __restrict__ presence_penalty_ptr,
    int32_t has_step_tokens,
    int32_t V,
    const uint32_t* __restrict__ step_anc_mask_ptr) {
  const int row = static_cast<int>(blockIdx.y);
  const uint32_t anc_mask = (has_step_tokens != 0 && row < 8) ? step_anc_mask_ptr[row] : 0u;
  const int32_t st0 = ((anc_mask & (1u << 0)) != 0u) ? step_tokens_ptr[0] : -1;
  const int32_t st1 = ((anc_mask & (1u << 1)) != 0u) ? step_tokens_ptr[1] : -1;
  const int32_t st2 = ((anc_mask & (1u << 2)) != 0u) ? step_tokens_ptr[2] : -1;
  const int32_t st3 = ((anc_mask & (1u << 3)) != 0u) ? step_tokens_ptr[3] : -1;
  const int32_t st4 = ((anc_mask & (1u << 4)) != 0u) ? step_tokens_ptr[4] : -1;
  const int32_t st5 = ((anc_mask & (1u << 5)) != 0u) ? step_tokens_ptr[5] : -1;
  const int32_t st6 = ((anc_mask & (1u << 6)) != 0u) ? step_tokens_ptr[6] : -1;
  const int32_t st7 = ((anc_mask & (1u << 7)) != 0u) ? step_tokens_ptr[7] : -1;
  const float penalty = *presence_penalty_ptr;

  lm_topk20_penalized_split_vec8_impl(
      logits_ptr,
      part_keys_ptr,
      part_nan_ptr,
      presence_mask_ptr,
      penalty,
      anc_mask != 0u,
      st0,
      st1,
      st2,
      st3,
      st4,
      st5,
      st6,
      st7,
      V);
}
