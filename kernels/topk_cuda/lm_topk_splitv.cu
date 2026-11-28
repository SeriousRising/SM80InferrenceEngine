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

constexpr int CHAIN_LINK_THREADS = 128;
constexpr int CHAIN_HIDDEN_SIZE = 2560;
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
