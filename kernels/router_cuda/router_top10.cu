// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA kernels for Unit P6b:
// - 1-warp-per-token exact FP32 softmax + top-10 router (zero smem, strided input)
// - Zero-copy strided shared-expert SiLU*mul and MoE reduce+shared-gate kernels
// - Single-launch vectorized split kernels replacing cuMemcpy2DAsync split copies

#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

// 1 warp (32 lanes) per token, 4 warps (128 threads) per CTA, 0 bytes shared memory.
// Each lane holds 16 experts in registers (lane + i * 32 for i in 0..15 -> 512 experts).
// Exact FP32 softmax over all 512 logits, 10-round warp-shuffle argmax with exact
// lower-index tie-breaking matching Triton router_top10_kernel, and FP32 weight renorm.
extern "C" __global__ void router_top10_cuda(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    int32_t logits_stride,
    int32_t tokens) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int token = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (token >= tokens) {
    return;
  }

  const __nv_bfloat16* row =
      logits + static_cast<int64_t>(token) * static_cast<int64_t>(logits_stride);

  float vals[16];
  float local_max = -INFINITY;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float v = __bfloat162float(row[(i << 5) + lane]);
    vals[i] = v;
    local_max = fmaxf(local_max, v);
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, local_max, offset);
    local_max = fmaxf(local_max, other);
  }
  const float max_logit = local_max;

  float probs[16];
  float local_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float e = expf(vals[i] - max_logit);
    probs[i] = e;
    local_sum += e;
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
  }
  const float total_sum = local_sum;

  // Guard NaN, +Inf, and all--Inf inputs: never write OOB expert IDs or fabricate
  // finite weights; emit safe in-bounds IDs 0..9 and propagate quiet NaN weights.
  if (!isfinite(total_sum) || !(total_sum > 0.0f)) {
    if (lane < 10) {
      const int64_t out_idx = static_cast<int64_t>(token) * 10 + lane;
      ids[out_idx] = lane;
      weights[out_idx] = __int_as_float(0x7fc00000);
    }
    return;
  }

#pragma unroll
  for (int i = 0; i < 16; ++i) {
    probs[i] = probs[i] / total_sum;
  }

  uint32_t selected_mask = 0u;
  float selected_sum = 0.0f;
  int32_t my_id = 0;
  float my_prob = 0.0f;
  bool invalid_pick = false;

#pragma unroll
  for (int rank = 0; rank < 10; ++rank) {
    float best_val = -1.0f;
    int32_t best_idx = 512;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (((selected_mask >> i) & 1u) == 0u) {
        const float v = probs[i];
        // Strict > preserves lower index when two slots in the same lane tie.
        if (v > best_val) {
          best_val = v;
          best_idx = lane + (i << 5);
        }
      }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float other_val = __shfl_xor_sync(0xffffffffu, best_val, offset);
      const int32_t other_idx = __shfl_xor_sync(0xffffffffu, best_idx, offset);
      if (other_val > best_val ||
          (other_val == best_val && other_idx < best_idx)) {
        best_val = other_val;
        best_idx = other_idx;
      }
    }

    if (best_idx < 0 || best_idx >= 512) {
      invalid_pick = true;
    } else if ((best_idx & 31) == lane) {
      selected_mask |= (1u << (best_idx >> 5));
    }
    selected_sum += best_val;
    if (lane == rank) {
      my_id = best_idx;
      my_prob = best_val;
    }
  }

  if (lane < 10) {
    const int64_t out_idx = static_cast<int64_t>(token) * 10 + lane;
    if (invalid_pick || !isfinite(selected_sum) || !(selected_sum > 0.0f)) {
      ids[out_idx] = lane;
      weights[out_idx] = __int_as_float(0x7fc00000);
    } else {
      ids[out_idx] = my_id;
      weights[out_idx] = my_prob / selected_sum;
    }
  }
}

// Strided SiLU*mul for the shared expert (N = 640): reads gate at row[col] and
// up at row[col + 640] from rows strided by row_stride BF16 elements (e.g. 1800
// padded FUSED_MLP_N directly in small_gemm_fused + 512, or 1280 in shared_gate_up).
// Grid: (M, 5, 1), Block: (128, 1, 1).
extern "C" __global__ void silu_and_mul_strided_bf16(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int32_t row_stride,
    int32_t tokens) {
  const int token = static_cast<int>(blockIdx.x);
  const int col = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
  if (token >= tokens || col >= 640) {
    return;
  }
  const __nv_bfloat16* row =
      x + static_cast<int64_t>(token) * static_cast<int64_t>(row_stride);
  const float gate = __bfloat162float(row[col]);
  const float up = __bfloat162float(row[col + 640]);
  const float sig = 1.0f / (1.0f + expf(-gate));
  out[static_cast<int64_t>(token) * 640 + col] =
      __float2bfloat16_rn(gate * sig * up);
}

// Strided MoE reduce + shared-expert gate (H = 2560, TOPK = 10): accumulates
// partial[token * 10 + 0..9, col] in exact rank order and adds
// shared[token, col] * sigmoid(shared_gate[token * shared_gate_stride]).
// Grid: (M, 10, 1), Block: (128, 1, 1) (each thread processes 2 BF16 elements).
extern "C" __global__ void moe_reduce_shared_gate_strided_bf16(
    const __nv_bfloat16* __restrict__ partial,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ out,
    int32_t shared_gate_stride,
    int32_t tokens) {
  const int token = static_cast<int>(blockIdx.x);
  const int pair_col =
      static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
  if (token >= tokens || pair_col >= 1280) {
    return;
  }
  const __nv_bfloat162* partial2 = reinterpret_cast<const __nv_bfloat162*>(partial);
  const __nv_bfloat162* shared2 = reinterpret_cast<const __nv_bfloat162*>(shared);
  __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(out);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  const int64_t base_pair = static_cast<int64_t>(token) * 10 * 1280 + pair_col;
#pragma unroll
  for (int rank = 0; rank < 10; ++rank) {
    const float2 f =
        __bfloat1622float2(partial2[base_pair + static_cast<int64_t>(rank) * 1280]);
    acc0 += f.x;
    acc1 += f.y;
  }
  const float2 sh =
      __bfloat1622float2(shared2[static_cast<int64_t>(token) * 1280 + pair_col]);
  const float g_raw = __bfloat162float(
      shared_gate[static_cast<int64_t>(token) * static_cast<int64_t>(shared_gate_stride)]);
  const float gate = 1.0f / (1.0f + expf(-g_raw));
  out2[static_cast<int64_t>(token) * 1280 + pair_col] = __halves2bfloat162(
      __float2bfloat16_rn(acc0 + sh.x * gate),
      __float2bfloat16_rn(acc1 + sh.y * gate));
}

// Bit-exact vectorized split of GDN in_proj_ba [tokens, 96] BF16 into
// b = ba[:, 0:48] and a = ba[:, 48:96], replacing two cuMemcpy2DAsync calls.
// Row sizes: 96 BF16 = 192 B = 12 uint4, 48 BF16 = 96 B = 6 uint4 (all 16B aligned).
// Grid: (cdiv(M, 4), 1, 1), Block: (128, 1, 1) (1 warp per token).
extern "C" __global__ void split_ba_bf16(
    const __nv_bfloat16* __restrict__ ba,
    __nv_bfloat16* __restrict__ a,
    __nv_bfloat16* __restrict__ b,
    int32_t tokens) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int token = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (token >= tokens || lane >= 12) {
    return;
  }
  const uint4* ba4 = reinterpret_cast<const uint4*>(ba);
  const uint4 val = ba4[static_cast<int64_t>(token) * 12 + lane];
  if (lane < 6) {
    reinterpret_cast<uint4*>(b)[static_cast<int64_t>(token) * 6 + lane] = val;
  } else {
    reinterpret_cast<uint4*>(a)[static_cast<int64_t>(token) * 6 + (lane - 6)] = val;
  }
}

// Bit-exact vectorized split of legacy HC down_projection [tokens, 336] BF16 into
// lowrank = down[:, 0:320] and injection = down[:, 320:324], replacing two
// cuMemcpy2DAsync calls on the legacy HC mix path.
// Row sizes: 336 BF16 = 672 B = 42 uint4, 320 BF16 = 640 B = 40 uint4, 4 BF16 = 8 B = 1 uint2.
// Grid: (M, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void split_hc_down_bf16(
    const __nv_bfloat16* __restrict__ down,
    __nv_bfloat16* __restrict__ lowrank,
    __nv_bfloat16* __restrict__ injection,
    int32_t tokens) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (token >= tokens) {
    return;
  }
  if (tid < 40) {
    const uint4* down4 = reinterpret_cast<const uint4*>(down);
    reinterpret_cast<uint4*>(lowrank)[static_cast<int64_t>(token) * 40 + tid] =
        down4[static_cast<int64_t>(token) * 42 + tid];
  } else if (tid == 40) {
    const __nv_bfloat16* src = down + static_cast<int64_t>(token) * 336 + 320;
    reinterpret_cast<uint2*>(injection)[token] =
        *reinterpret_cast<const uint2*>(src);
  }
}

namespace {

template <int moe_block_size>
__device__ __forceinline__ void marlin_moe_align_fast_e512_k10_impl(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  constexpr int experts = 512;
  constexpr int topk = 10;
  constexpr int max_tokens = 4096;
  constexpr int fast_single_pass_tokens = 2048;
  constexpr int threads = 1024;
  constexpr int max_steps = fast_single_pass_tokens * topk / threads;
  constexpr int warps = threads / 32;
  constexpr unsigned full_warp = 0xffffffffu;
  // The extra 32-bit word gives each row an odd stride in shared-memory banks.
  // Worst-case count per expert is 4096 * 10 = 40960 <= UINT16_MAX (65535).
  __shared__ uint16_t warp_counts[warps][experts + 2];
  __shared__ int offsets[experts + 1];
  __shared__ int warp_sums[experts / 32];

  if (tokens < 0 || tokens > max_tokens || blockDim.x != threads ||
      max_num_tokens_padded < 0 || max_num_m_blocks < 0) {
    __trap();
    return;
  }

  const int tid = threadIdx.x;
  if (tokens == 0) {
    if (tid == 0) *total_tokens_post_pad = 0;
    for (unsigned b = tid; b < static_cast<unsigned>(max_num_m_blocks); b += threads) {
      expert_ids[b] = -1;
    }
    return;
  }

  const int pairs = tokens * topk;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int pair_steps = (pairs + 31) / 32;
  const int extra_warps = pair_steps % warps;
  const int base_steps = pair_steps / warps;
  // Distribute the remainder without leaving idle warps in larger batches.
  const int steps_per_warp = base_steps + (warp < extra_warps);
  const int warp_base = (warp * base_steps + min(warp, extra_warps)) * 32;
  const int active_warps = min(pair_steps, warps);
  const unsigned lower_lanes = (1u << lane) - 1;
  uint16_t* const counts = warp_counts[warp];
  // Pack (int16_t expert << 16) | uint16_t rank into 20 registers (zero spills at 1024 threads)
  // for the single-pass fast path (tokens <= 2048); larger batches (2049..=4096) use a 2-pass
  // histogram + scatter with zero extra registers and zero extra shared memory.
  uint32_t er_reg[max_steps];

  if (steps_per_warp > 0) {
#pragma unroll
    for (int expert = lane; expert < experts; expert += 32) counts[expert] = 0;
    __syncwarp();
  }
  if (tokens <= fast_single_pass_tokens) {
#pragma unroll
    for (int step = 0; step < max_steps; ++step) {
      if (step < steps_per_warp) {
        const int pair = warp_base + step * 32 + lane;
        const int expert = pair < pairs ? topk_ids[pair] : -1;
        const bool valid = static_cast<unsigned>(expert) < experts;
        const int16_t e_val = valid ? static_cast<int16_t>(expert) : static_cast<int16_t>(-1);
        const unsigned peers = __match_any_sync(full_warp, static_cast<int>(e_val));
        const int prior = step > 0 && valid ? counts[expert] : 0;
        const uint16_t r_val = static_cast<uint16_t>(prior + __popc(peers & lower_lanes));
        er_reg[step] = (static_cast<uint32_t>(static_cast<uint16_t>(e_val)) << 16) |
                       static_cast<uint32_t>(r_val);
        // Read the old count in all peers before the leader updates it.
        if (step > 0) __syncwarp();
        if (valid && lane == __ffs(peers) - 1) counts[expert] = prior + __popc(peers);
        if (step + 1 < steps_per_warp) __syncwarp();
      }
    }
  } else {
    for (int step = 0; step < steps_per_warp; ++step) {
      const int pair = warp_base + step * 32 + lane;
      const int expert = pair < pairs ? topk_ids[pair] : -1;
      const bool valid = static_cast<unsigned>(expert) < experts;
      const int e_val = valid ? expert : -1;
      const unsigned peers = __match_any_sync(full_warp, e_val);
      if (valid && lane == __ffs(peers) - 1) {
        counts[expert] = static_cast<uint16_t>(counts[expert] + __popc(peers));
      }
      if (step + 1 < steps_per_warp) __syncwarp();
    }
  }
  __syncthreads();

  int padded = 0;
  int inclusive = 0;
  if (tid < experts) {
    int count = 0;
#pragma unroll 1
    for (int w = 0; w < active_warps; ++w) {
      const int next = count + warp_counts[w][tid];
      warp_counts[w][tid] = count;
      count = next;
    }
    padded = (count + moe_block_size - 1) / moe_block_size * moe_block_size;
    inclusive = padded;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
      const int previous = __shfl_up_sync(full_warp, inclusive, delta);
      if (lane >= delta) inclusive += previous;
    }
    if (lane == 31) warp_sums[warp] = inclusive;
  }
  __syncthreads();

  if (tid < experts) {
    int offset = inclusive - padded;
    for (int w = 0; w < warp; ++w) offset += warp_sums[w];
    offsets[tid] = offset;
    if (tid == experts - 1) offsets[experts] = offset + padded;
  }
  __syncthreads();

  const int total = offsets[experts];
  const int total_m_blocks = total / moe_block_size;
  if (total > max_num_tokens_padded || total_m_blocks > max_num_m_blocks) {
    __trap();
    return;
  }
  if (tid == 0) *total_tokens_post_pad = total;
  for (unsigned b = total_m_blocks + tid; b < static_cast<unsigned>(max_num_m_blocks); b += threads) {
    expert_ids[b] = -1;
  }

  const int misalignment = (reinterpret_cast<uintptr_t>(sorted_token_ids) / sizeof(int32_t)) & 3u;
  const int to_alignment = (4 - misalignment) & 3;
  const int head = total < to_alignment ? total : to_alignment;
  const int vectors = (total - head) / 4;
  if (tid < head) sorted_token_ids[tid] = pairs;
  for (int i = tid; i < vectors; i += threads) {
    reinterpret_cast<int4*>(sorted_token_ids + head)[i] = make_int4(pairs, pairs, pairs, pairs);
  }
  const int tail = head + vectors * 4 + tid;
  if (tail < total) sorted_token_ids[tail] = pairs;
  if (tid < experts) {
    for (int index = offsets[tid]; index < offsets[tid + 1]; index += moe_block_size) {
      expert_ids[index / moe_block_size] = tid;
    }
  }
  __syncthreads();

  // Contiguous warp ranges and step/lane ranks preserve ascending pair order.
  if (tokens <= fast_single_pass_tokens) {
#pragma unroll
    for (int step = 0; step < max_steps; ++step) {
      if (step < steps_per_warp) {
        const uint32_t er = er_reg[step];
        const int expert = static_cast<int16_t>(er >> 16);
        if (expert >= 0) {
          const int rank = static_cast<int>(er & 0xffffu);
          const int index = offsets[expert] + counts[expert] + rank;
          sorted_token_ids[index] = warp_base + step * 32 + lane;
        }
      }
    }
  } else {
    for (int step = 0; step < steps_per_warp; ++step) {
      const int pair = warp_base + step * 32 + lane;
      const int expert = pair < pairs ? topk_ids[pair] : -1;
      const bool valid = static_cast<unsigned>(expert) < experts;
      const int e_val = valid ? expert : -1;
      const unsigned peers = __match_any_sync(full_warp, e_val);
      const int base = valid ? static_cast<int>(counts[expert]) : 0;
      const int rank = base + __popc(peers & lower_lanes);
      if (valid) {
        sorted_token_ids[offsets[expert] + rank] = pair;
      }
      if (step + 1 < steps_per_warp) {
        // All peers must finish reading counts[expert] before the leader advances it.
        __syncwarp();
        if (valid && lane == __ffs(peers) - 1) {
          counts[expert] = static_cast<uint16_t>(base + __popc(peers));
        }
        __syncwarp();
      }
    }
  }
}

}  // namespace

#define DEFINE_MOE_ALIGN_FAST(block_size)                                              \
  extern "C" __global__ __launch_bounds__(1024) void                                    \
      marlin_moe_align##block_size##_fast_e512_k10(                                      \
          const int32_t* __restrict__ topk_ids,                                         \
          int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ expert_ids,      \
          int32_t* __restrict__ total_tokens_post_pad, int tokens,                      \
          int max_num_tokens_padded, int max_num_m_blocks) {                            \
    marlin_moe_align_fast_e512_k10_impl<block_size>(                                    \
        topk_ids, sorted_token_ids, expert_ids, total_tokens_post_pad, tokens,           \
        max_num_tokens_padded, max_num_m_blocks);                                      \
  }

DEFINE_MOE_ALIGN_FAST(8)
DEFINE_MOE_ALIGN_FAST(16)
DEFINE_MOE_ALIGN_FAST(32)
DEFINE_MOE_ALIGN_FAST(64)

#undef DEFINE_MOE_ALIGN_FAST

// Fused single-CTA exact FP32 softmax + top-10 router + Marlin M=8 alignment
// for decode batches M <= 16 (Wave Q6b).
// Grid: (1, 1, 1), Block: (512, 1, 1) (16 warps, 1 warp per token in Phase 1;
// 1 thread per expert in Phase 2). Matches router_top10_cuda +
// marlin_moe_align8_fast_e512_k10 bit-for-bit on all outputs for M = 0..16.
extern "C" __global__ __launch_bounds__(512) void router_top10_align8_fused_e512_k10(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t logits_stride,
    int32_t tokens,
    int32_t max_num_tokens_padded,
    int32_t max_num_m_blocks) {
  constexpr int experts = 512;
  constexpr int topk = 10;
  constexpr int max_tokens = 16;
  constexpr int threads = 512;
  constexpr int moe_block_size = 8;
  constexpr int max_pair_warps = (max_tokens * topk + 31) / 32;  // 5
  constexpr unsigned full_warp = 0xffffffffu;

  __shared__ int32_t s_ids[max_tokens * topk];
  __shared__ uint32_t warp_counts[max_pair_warps][experts];
  __shared__ int32_t offsets[experts + 1];
  __shared__ int32_t warp_sums[experts / 32];

  if (tokens < 0 || tokens > max_tokens || blockDim.x != threads ||
      max_num_tokens_padded < 0 || max_num_m_blocks < 0) {
    __trap();
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  if (tokens == 0) {
    if (tid == 0) {
      *total_tokens_post_pad = 0;
    }
    for (unsigned b = static_cast<unsigned>(tid);
         b < static_cast<unsigned>(max_num_m_blocks); b += threads) {
      expert_ids[b] = -1;
    }
    return;
  }

  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int pairs = tokens * topk;
  const int active_warps = (pairs + 31) >> 5;

  // Zero only the active warp histogram rows before the Phase-1 barrier so
  // idle warps (warp_id >= tokens) hide the initialization latency.
  for (int w = 0; w < active_warps; ++w) {
    warp_counts[w][tid] = 0u;
  }

  // Phase 1: 1 warp per token (warp_id < tokens) computes exact FP32 softmax +
  // top-10 with identical reduction order, tie-breaking, and NaN/Inf guard to
  // router_top10_cuda.
  if (warp_id < tokens) {
    const __nv_bfloat16* row =
        logits + static_cast<int64_t>(warp_id) * static_cast<int64_t>(logits_stride);

    float vals[16];
    float local_max = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float v = __bfloat162float(row[(i << 5) + lane]);
      vals[i] = v;
      local_max = fmaxf(local_max, v);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float other = __shfl_xor_sync(full_warp, local_max, offset);
      local_max = fmaxf(local_max, other);
    }
    const float max_logit = local_max;

    float probs[16];
    float local_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float e = expf(vals[i] - max_logit);
      probs[i] = e;
      local_sum += e;
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      local_sum += __shfl_xor_sync(full_warp, local_sum, offset);
    }
    const float total_sum = local_sum;

    if (!isfinite(total_sum) || !(total_sum > 0.0f)) {
      if (lane < topk) {
        const int out_idx = warp_id * topk + lane;
        s_ids[out_idx] = lane;
        if (topk_ids != nullptr) {
          topk_ids[out_idx] = lane;
        }
        topk_weights[out_idx] = __int_as_float(0x7fc00000);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        probs[i] = probs[i] / total_sum;
      }

      uint32_t selected_mask = 0u;
      float selected_sum = 0.0f;
      int32_t my_id = 0;
      float my_prob = 0.0f;
      bool invalid_pick = false;

#pragma unroll
      for (int rank = 0; rank < topk; ++rank) {
        float best_val = -1.0f;
        int32_t best_idx = experts;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          if (((selected_mask >> i) & 1u) == 0u) {
            const float v = probs[i];
            // Strict > preserves lower index when two slots in the same lane tie.
            if (v > best_val) {
              best_val = v;
              best_idx = lane + (i << 5);
            }
          }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          const float other_val = __shfl_xor_sync(full_warp, best_val, offset);
          const int32_t other_idx = __shfl_xor_sync(full_warp, best_idx, offset);
          if (other_val > best_val ||
              (other_val == best_val && other_idx < best_idx)) {
            best_val = other_val;
            best_idx = other_idx;
          }
        }

        if (best_idx < 0 || best_idx >= experts) {
          invalid_pick = true;
        } else if ((best_idx & 31) == lane) {
          selected_mask |= (1u << (best_idx >> 5));
        }
        selected_sum += best_val;
        if (lane == rank) {
          my_id = best_idx;
          my_prob = best_val;
        }
      }

      if (lane < topk) {
        const int out_idx = warp_id * topk + lane;
        int32_t final_id;
        float final_weight;
        if (invalid_pick || !isfinite(selected_sum) || !(selected_sum > 0.0f)) {
          final_id = lane;
          final_weight = __int_as_float(0x7fc00000);
        } else {
          final_id = my_id;
          final_weight = my_prob / selected_sum;
        }
        s_ids[out_idx] = final_id;
        if (topk_ids != nullptr) {
          topk_ids[out_idx] = final_id;
        }
        topk_weights[out_idx] = final_weight;
      }
    }
  }
  __syncthreads();

  // Phase 2a: Warps 0..active_warps-1 (<= 5 warps for <= 160 pairs) histogram
  // s_ids into per-warp counts and compute intra-warp stable ranks.
  int my_expert = -1;
  int my_rank_in_warp = 0;
  if (warp_id < active_warps) {
    const int e = (tid < pairs) ? s_ids[tid] : -1;
    const bool valid = static_cast<unsigned>(e) < static_cast<unsigned>(experts);
    my_expert = valid ? e : -1;
    const unsigned peers = __match_any_sync(full_warp, my_expert);
    const unsigned lower_lanes = (1u << lane) - 1u;
    my_rank_in_warp = __popc(peers & lower_lanes);
    if (valid && lane == __ffs(peers) - 1) {
      warp_counts[warp_id][my_expert] = static_cast<uint32_t>(__popc(peers));
    }
  }
  __syncthreads();

  // Phase 2b: All 512 threads (1 thread per expert) compute per-warp exclusive
  // prefix sums and padded block_size=8 offsets across all 512 experts.
  uint32_t count = 0u;
  for (int w = 0; w < active_warps; ++w) {
    const uint32_t c = warp_counts[w][tid];
    warp_counts[w][tid] = count;
    count += c;
  }
  const int padded = static_cast<int>(
      (count + moe_block_size - 1u) / moe_block_size * moe_block_size);
  int inclusive = padded;
#pragma unroll
  for (int delta = 1; delta < 32; delta <<= 1) {
    const int previous = __shfl_up_sync(full_warp, inclusive, delta);
    if (lane >= delta) {
      inclusive += previous;
    }
  }
  if (lane == 31) {
    warp_sums[warp_id] = inclusive;
  }
  __syncthreads();

  int offset = inclusive - padded;
  for (int w = 0; w < warp_id; ++w) {
    offset += warp_sums[w];
  }
  offsets[tid] = offset;
  if (tid == experts - 1) {
    offsets[experts] = offset + padded;
  }
  __syncthreads();

  // Phase 2c: Check output capacities, emit total_tokens_post_pad, fill
  // sorted_token_ids with pairs sentinel, populate expert_ids (with -1 tail),
  // and stably scatter 0..pairs in ascending pair order.
  const int total = offsets[experts];
  const int total_m_blocks = total / moe_block_size;
  if (total > max_num_tokens_padded || total_m_blocks > max_num_m_blocks) {
    __trap();
    return;
  }
  if (tid == 0) {
    *total_tokens_post_pad = total;
  }
  for (unsigned b = static_cast<unsigned>(total_m_blocks) + static_cast<unsigned>(tid);
       b < static_cast<unsigned>(max_num_m_blocks); b += threads) {
    expert_ids[b] = -1;
  }

  const int misalignment =
      (reinterpret_cast<uintptr_t>(sorted_token_ids) / sizeof(int32_t)) & 3u;
  const int to_alignment = (4 - misalignment) & 3;
  const int head = total < to_alignment ? total : to_alignment;
  const int vectors = (total - head) / 4;
  if (tid < head) {
    sorted_token_ids[tid] = pairs;
  }
  for (int i = tid; i < vectors; i += threads) {
    reinterpret_cast<int4*>(sorted_token_ids + head)[i] =
        make_int4(pairs, pairs, pairs, pairs);
  }
  const int tail = head + vectors * 4 + tid;
  if (tail < total) {
    sorted_token_ids[tail] = pairs;
  }
  for (int index = offsets[tid]; index < offsets[tid + 1]; index += moe_block_size) {
    expert_ids[index / moe_block_size] = tid;
  }
  __syncthreads();

  if (my_expert >= 0) {
    const int index = offsets[my_expert] +
                      static_cast<int>(warp_counts[warp_id][my_expert]) +
                      my_rank_in_warp;
    sorted_token_ids[index] = tid;
  }
}

// Byte-packed per-warp histograms for large prefill chunks (Unit P22):
// supports up to 256 tokens (2,560 pairs = 80 warps) in one CTA within the
// 48 KB default SM80 shared-memory limit. Identical to the entry in
// kernels/marlin_moe/repack.cu so rebuilding router_cuda alone enables M <= 256.
// Grid: (1, 1, 1), Block: (256, 1, 1) (8 warps, 0 dynamic smem).
extern "C" __global__ void marlin_moe_align8_chunk256(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  constexpr int experts = 512;
  constexpr int max_warps = 80;  // 256 * 10 / 32
  __shared__ uint32_t counts[max_warps][experts / 4];
  __shared__ int offsets[experts + 1];
  __shared__ int warp_sums[8];
  const int pairs = tokens * 10;
  if (tokens < 0 || pairs > max_warps * 32 || blockDim.x != 256) __trap();
  const int warps = (pairs + 31) / 32;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  (void)max_num_tokens_padded;
  (void)max_num_m_blocks;

  uint32_t* const flat_counts = &counts[0][0];
  const int count_words = warps * (experts / 4);
  for (int i = tid; i < count_words; i += 256) flat_counts[i] = 0;
  __syncthreads();
  for (int base = 0; base < pairs; base += 256) {
    const int pair = base + tid;
    const int expert = pair < pairs ? topk_ids[pair] : -1;
    const unsigned peers = __match_any_sync(0xffffffff, expert);
    if (expert >= 0 && expert < experts && lane == __ffs(peers) - 1) {
      // Each byte holds <= 32. Atomic additions cannot carry into the
      // adjacent expert's byte lane, even when four experts share a word.
      atomicAdd(&counts[pair / 32][expert / 4],
                static_cast<unsigned>(__popc(peers)) << ((expert & 3) * 8));
    }
  }
  __syncthreads();
  int padded[2] = {0, 0};
  const int word_col = tid / 2;
  const int byte_base = (tid & 1) * 16;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    int count = 0;
    const int shift = byte_base + half * 8;
    for (int w = 0; w < warps; ++w)
      count += (counts[w][word_col] >> shift) & 0xff;
    padded[half] = (count + 7) / 8 * 8;
  }
  const int local = padded[0] + padded[1];
  int inclusive = local;
#pragma unroll
  for (int delta = 1; delta < 32; delta *= 2) {
    const int previous = __shfl_up_sync(0xffffffff, inclusive, delta);
    if (lane >= delta) inclusive += previous;
  }
  if (lane == 31) warp_sums[tid / 32] = inclusive;
  __syncthreads();
  int offset = inclusive - local;
  for (int w = 0; w < tid / 32; ++w) offset += warp_sums[w];
  offsets[2 * tid] = offset;
  offsets[2 * tid + 1] = offset + padded[0];
  if (tid == 255) {
    offsets[experts] = offset + local;
    *total_tokens_post_pad = offset + local;
  }
  __syncthreads();
  const int total = offsets[experts];
  for (int index = tid; index < total; index += 256)
    sorted_token_ids[index] = pairs;
  for (int expert = tid; expert < experts; expert += 256)
    for (int index = offsets[expert]; index < offsets[expert + 1]; index += 8)
      expert_ids[index / 8] = expert;
  __syncthreads();
  for (int base = 0; base < pairs; base += 256) {
    const int pair = base + tid;
    const int expert = pair < pairs ? topk_ids[pair] : -1;
    const unsigned peers = __match_any_sync(0xffffffff, expert);
    if (expert >= 0 && expert < experts) {
      int rank = __popc(peers & ((1u << lane) - 1));
      const int col = expert / 4;
      const int shift = (expert & 3) * 8;
      for (int w = 0; w < pair / 32; ++w)
        rank += (counts[w][col] >> shift) & 0xff;
      sorted_token_ids[offsets[expert] + rank] = pair;
    }
  }
}
