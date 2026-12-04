// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA kernels for Unit P6b:
// - 1-warp-per-token exact FP32 softmax + top-10 router (zero smem, strided input)
// - Zero-copy strided shared-expert SiLU*mul and MoE reduce+shared-gate kernels
// - Single-launch vectorized split kernels replacing cuMemcpy2DAsync split copies

#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

#ifndef ROUTER_EXPERTS
#define ROUTER_EXPERTS 512
#endif

#ifndef ROUTER_TOPK
#define ROUTER_TOPK 10
#endif

#ifndef ROUTER_H
#define ROUTER_H 2560
#endif

#ifndef ROUTER_INTER
#define ROUTER_INTER 640
#endif

#ifndef ROUTER_BA_TOTAL
#define ROUTER_BA_TOTAL 96
#endif

#ifndef ROUTER_HC_DOWN_N
#define ROUTER_HC_DOWN_N 336
#endif

#ifndef ROUTER_HC_R
#define ROUTER_HC_R 320
#endif

#ifndef ROUTER_PLE_C
#define ROUTER_PLE_C 10240
#endif

// 1 warp (32 lanes) per token, 4 warps (128 threads) per CTA, 0 bytes shared memory.
// Each lane holds ROUTER_EXPERTS / 32 experts in registers (lane + i * 32).
// Exact FP32 softmax over all ROUTER_EXPERTS logits, ROUTER_TOPK-round warp-shuffle
// argmax with exact lower-index tie-breaking matching Triton router_top10_kernel,
// and FP32 weight renorm.
extern "C" __global__ void router_top10_cuda(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    int32_t logits_stride,
    int32_t tokens) {
  constexpr int EXPERTS = ROUTER_EXPERTS;
  constexpr int TOPK = ROUTER_TOPK;
  constexpr int VALS_PER_LANE = EXPERTS / 32;
  static_assert(EXPERTS % 32 == 0 && VALS_PER_LANE <= 32, "ROUTER_EXPERTS must be a multiple of 32 <= 1024");
  static_assert(TOPK > 0 && TOPK <= 32, "ROUTER_TOPK must be in 1..32");

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int token = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (token >= tokens) {
    return;
  }

  const __nv_bfloat16* row =
      logits + static_cast<int64_t>(token) * static_cast<int64_t>(logits_stride);

  float vals[VALS_PER_LANE];
  float local_max = -INFINITY;
#pragma unroll
  for (int i = 0; i < VALS_PER_LANE; ++i) {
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

  float probs[VALS_PER_LANE];
  float local_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < VALS_PER_LANE; ++i) {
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
  // finite weights; emit safe in-bounds IDs 0..TOPK-1 and propagate quiet NaN weights.
  if (!isfinite(total_sum) || !(total_sum > 0.0f)) {
    if (lane < TOPK) {
      const int64_t out_idx = static_cast<int64_t>(token) * TOPK + lane;
      ids[out_idx] = lane;
      weights[out_idx] = __int_as_float(0x7fc00000);
    }
    return;
  }

#pragma unroll
  for (int i = 0; i < VALS_PER_LANE; ++i) {
    probs[i] = probs[i] / total_sum;
  }

  uint32_t selected_mask = 0u;
  float selected_sum = 0.0f;
  int32_t my_id = 0;
  float my_prob = 0.0f;
  bool invalid_pick = false;

#pragma unroll
  for (int rank = 0; rank < TOPK; ++rank) {
    float best_val = -1.0f;
    int32_t best_idx = EXPERTS;
#pragma unroll
    for (int i = 0; i < VALS_PER_LANE; ++i) {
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

    if (best_idx < 0 || best_idx >= EXPERTS) {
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

  if (lane < TOPK) {
    const int64_t out_idx = static_cast<int64_t>(token) * TOPK + lane;
    if (invalid_pick || !isfinite(selected_sum) || !(selected_sum > 0.0f)) {
      ids[out_idx] = lane;
      weights[out_idx] = __int_as_float(0x7fc00000);
    } else {
      ids[out_idx] = my_id;
      weights[out_idx] = my_prob / selected_sum;
    }
  }
}

// Strided SiLU*mul for the shared expert (N = ROUTER_INTER): reads gate at row[col]
// and up at row[col + ROUTER_INTER] from rows strided by row_stride BF16 elements.
// Grid: (M, ROUTER_INTER / 128, 1), Block: (128, 1, 1).
extern "C" __global__ void silu_and_mul_strided_bf16(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int32_t row_stride,
    int32_t tokens) {
  constexpr int N = ROUTER_INTER;
  const int token = static_cast<int>(blockIdx.x);
  const int col = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
  if (token >= tokens || col >= N) {
    return;
  }
  const __nv_bfloat16* row =
      x + static_cast<int64_t>(token) * static_cast<int64_t>(row_stride);
  const float gate = __bfloat162float(row[col]);
  const float up = __bfloat162float(row[col + N]);
  const float sig = 1.0f / (1.0f + expf(-gate));
  out[static_cast<int64_t>(token) * N + col] =
      __float2bfloat16_rn(gate * sig * up);
}

// Strided MoE reduce + shared-expert gate (H = ROUTER_H, TOPK = ROUTER_TOPK):
// accumulates partial[token * TOPK + 0..TOPK-1, col] in exact rank order and adds
// shared[token, col] * sigmoid(shared_gate[token * shared_gate_stride]).
// Grid: (M, ROUTER_H / 256, 1), Block: (128, 1, 1) (each thread processes 2 BF16 elements).
extern "C" __global__ void moe_reduce_shared_gate_strided_bf16(
    const __nv_bfloat16* __restrict__ partial,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ out,
    int32_t shared_gate_stride,
    int32_t tokens) {
  constexpr int H_PAIRS = ROUTER_H / 2;
  constexpr int TOPK = ROUTER_TOPK;
  const int token = static_cast<int>(blockIdx.x);
  const int pair_col =
      static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
  if (token >= tokens || pair_col >= H_PAIRS) {
    return;
  }
  const __nv_bfloat162* partial2 = reinterpret_cast<const __nv_bfloat162*>(partial);
  const __nv_bfloat162* shared2 = reinterpret_cast<const __nv_bfloat162*>(shared);
  __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(out);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  const int64_t base_pair = static_cast<int64_t>(token) * TOPK * H_PAIRS + pair_col;
#pragma unroll
  for (int rank = 0; rank < TOPK; ++rank) {
    const float2 f =
        __bfloat1622float2(partial2[base_pair + static_cast<int64_t>(rank) * H_PAIRS]);
    acc0 += f.x;
    acc1 += f.y;
  }
  const float2 sh =
      __bfloat1622float2(shared2[static_cast<int64_t>(token) * H_PAIRS + pair_col]);
  const float g_raw = __bfloat162float(
      shared_gate[static_cast<int64_t>(token) * static_cast<int64_t>(shared_gate_stride)]);
  const float gate = 1.0f / (1.0f + expf(-g_raw));
  out2[static_cast<int64_t>(token) * H_PAIRS + pair_col] = __halves2bfloat162(
      __float2bfloat16_rn(acc0 + sh.x * gate),
      __float2bfloat16_rn(acc1 + sh.y * gate));
}

// Vectorized uint4 (16B / 8 BF16 per thread) MoE reduce + shared-expert gate
// (Wave D9 / Q49): accumulates partial[token * TOPK + 0..TOPK-1, col] in exact rank
// order and adds shared[token, col] * sigmoid(shared_gate[token * shared_gate_stride]).
// Grid: (M, ROUTER_H / 256, 1), Block: (32, 1, 1) (1 warp per CTA).
extern "C" __global__ __launch_bounds__(32) void moe_reduce_shared_gate_strided_bf16_v2(
    const __nv_bfloat16* __restrict__ partial,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ out,
    int32_t shared_gate_stride,
    int32_t tokens) {
  constexpr int H_VEC8 = ROUTER_H / 8;
  constexpr int TOPK = ROUTER_TOPK;
  const int token = static_cast<int>(blockIdx.x);
  const int vec_col =
      static_cast<int>(blockIdx.y) * 32 + static_cast<int>(threadIdx.x);
  if (token >= tokens || vec_col >= H_VEC8) {
    return;
  }
  const uint4* partial4 = reinterpret_cast<const uint4*>(partial);
  const uint4* shared4 = reinterpret_cast<const uint4*>(shared);
  uint4* out4 = reinterpret_cast<uint4*>(out);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  float acc4 = 0.0f;
  float acc5 = 0.0f;
  float acc6 = 0.0f;
  float acc7 = 0.0f;
  const int64_t base_vec = static_cast<int64_t>(token) * TOPK * H_VEC8 + vec_col;
#pragma unroll
  for (int rank = 0; rank < TOPK; ++rank) {
    const uint4 raw = partial4[base_vec + static_cast<int64_t>(rank) * H_VEC8];
    const float2 f0 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 f2 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 f3 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    acc0 += f0.x;
    acc1 += f0.y;
    acc2 += f1.x;
    acc3 += f1.y;
    acc4 += f2.x;
    acc5 += f2.y;
    acc6 += f3.x;
    acc7 += f3.y;
  }

  const uint4 sh_raw = shared4[static_cast<int64_t>(token) * H_VEC8 + vec_col];
  const float2 s0 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_raw.x));
  const float2 s1 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_raw.y));
  const float2 s2 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_raw.z));
  const float2 s3 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_raw.w));

  const float g_raw = __bfloat162float(
      shared_gate[static_cast<int64_t>(token) * static_cast<int64_t>(shared_gate_stride)]);
  const float gate = 1.0f / (1.0f + expf(-g_raw));

  const __nv_bfloat162 o0 = __halves2bfloat162(
      __float2bfloat16_rn(acc0 + s0.x * gate),
      __float2bfloat16_rn(acc1 + s0.y * gate));
  const __nv_bfloat162 o1 = __halves2bfloat162(
      __float2bfloat16_rn(acc2 + s1.x * gate),
      __float2bfloat16_rn(acc3 + s1.y * gate));
  const __nv_bfloat162 o2 = __halves2bfloat162(
      __float2bfloat16_rn(acc4 + s2.x * gate),
      __float2bfloat16_rn(acc5 + s2.y * gate));
  const __nv_bfloat162 o3 = __halves2bfloat162(
      __float2bfloat16_rn(acc6 + s3.x * gate),
      __float2bfloat16_rn(acc7 + s3.y * gate));

  uint4 res;
  res.x = *reinterpret_cast<const uint32_t*>(&o0);
  res.y = *reinterpret_cast<const uint32_t*>(&o1);
  res.z = *reinterpret_cast<const uint32_t*>(&o2);
  res.w = *reinterpret_cast<const uint32_t*>(&o3);
  out4[static_cast<int64_t>(token) * H_VEC8 + vec_col] = res;
}

// Bit-exact vectorized split of GDN in_proj_ba [tokens, ROUTER_BA_TOTAL] BF16 into
// b = ba[:, 0:HALF] and a = ba[:, HALF:TOTAL], replacing two cuMemcpy2DAsync calls.
// Grid: (cdiv(M, 4), 1, 1), Block: (128, 1, 1) (1 warp per token).
extern "C" __global__ void split_ba_bf16(
    const __nv_bfloat16* __restrict__ ba,
    __nv_bfloat16* __restrict__ a,
    __nv_bfloat16* __restrict__ b,
    int32_t tokens) {
  constexpr int BA_VEC8 = ROUTER_BA_TOTAL / 8;
  constexpr int HALF_VEC8 = BA_VEC8 / 2;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int token = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (token >= tokens || lane >= BA_VEC8) {
    return;
  }
  const uint4* ba4 = reinterpret_cast<const uint4*>(ba);
  const uint4 val = ba4[static_cast<int64_t>(token) * BA_VEC8 + lane];
  if (lane < HALF_VEC8) {
    reinterpret_cast<uint4*>(b)[static_cast<int64_t>(token) * HALF_VEC8 + lane] = val;
  } else {
    reinterpret_cast<uint4*>(a)[static_cast<int64_t>(token) * HALF_VEC8 + (lane - HALF_VEC8)] = val;
  }
}

// Bit-exact vectorized split of legacy HC down_projection [tokens, ROUTER_HC_DOWN_N] BF16
// into lowrank = down[:, 0:ROUTER_HC_R] and injection = down[:, ROUTER_HC_R:ROUTER_HC_R+4].
// Grid: (M, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void split_hc_down_bf16(
    const __nv_bfloat16* __restrict__ down,
    __nv_bfloat16* __restrict__ lowrank,
    __nv_bfloat16* __restrict__ injection,
    int32_t tokens) {
  constexpr int DOWN_VEC8 = ROUTER_HC_DOWN_N / 8;
  constexpr int LOWRANK_VEC8 = ROUTER_HC_R / 8;
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (token >= tokens) {
    return;
  }
  if (tid < LOWRANK_VEC8) {
    const uint4* down4 = reinterpret_cast<const uint4*>(down);
    reinterpret_cast<uint4*>(lowrank)[static_cast<int64_t>(token) * LOWRANK_VEC8 + tid] =
        down4[static_cast<int64_t>(token) * DOWN_VEC8 + tid];
  } else if (tid == LOWRANK_VEC8) {
    const __nv_bfloat16* src =
        down + static_cast<int64_t>(token) * ROUTER_HC_DOWN_N + ROUTER_HC_R;
    reinterpret_cast<uint2*>(injection)[token] =
        *reinterpret_cast<const uint2*>(src);
  }
}

namespace {

template <int moe_block_size, int fast_single_pass_tokens = 2048, int max_tokens = 4096>
__device__ __forceinline__ void marlin_moe_align_fast_e512_k10_impl(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad, int tokens,
    int max_num_tokens_padded, int max_num_m_blocks) {
  constexpr int experts = ROUTER_EXPERTS;
  constexpr int topk = ROUTER_TOPK;
  constexpr int threads = 1024;
  constexpr int max_steps = (fast_single_pass_tokens * topk + threads - 1) / threads;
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
  if (tokens <= fast_single_pass_tokens || max_tokens <= fast_single_pass_tokens) {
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
  } else if constexpr (max_tokens > fast_single_pass_tokens) {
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
  if (tokens <= fast_single_pass_tokens || max_tokens <= fast_single_pass_tokens) {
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
  } else if constexpr (max_tokens > fast_single_pass_tokens) {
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

// Wave V3: 1-pass M<=3072 Marlin M=32 MoE alignment (er_reg[30], no 2-pass fallback branch,
// 64 regs / 0 B stack / 0 B spills on SM80 CUDA 12.9 at 1024 threads, bit-exact with marlin_moe_align32_fast_e512_k10).
extern "C" __global__ __launch_bounds__(1024) void marlin_moe_align32_fast3072_e512_k10(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int tokens,
    int max_num_tokens_padded,
    int max_num_m_blocks) {
  marlin_moe_align_fast_e512_k10_impl<32, 3072, 3072>(
      topk_ids, sorted_token_ids, expert_ids, total_tokens_post_pad, tokens,
      max_num_tokens_padded, max_num_m_blocks);
}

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
  constexpr int experts = ROUTER_EXPERTS;
  constexpr int topk = ROUTER_TOPK;
  constexpr int vals_per_lane = experts / 32;
  constexpr int max_tokens = 16;
  constexpr int threads = 512;
  constexpr int moe_block_size = 8;
  constexpr int max_pair_warps = (max_tokens * topk + 31) / 32;  // 5 (k=10) or 4 (k=8)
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
  if (tid < experts) {
    for (int w = 0; w < active_warps; ++w) {
      warp_counts[w][tid] = 0u;
    }
  }

  // Phase 1: 1 warp per token (warp_id < tokens) computes exact FP32 softmax +
  // top-k with identical reduction order, tie-breaking, and NaN/Inf guard to
  // router_top10_cuda.
  if (warp_id < tokens) {
    const __nv_bfloat16* row =
        logits + static_cast<int64_t>(warp_id) * static_cast<int64_t>(logits_stride);

    float vals[vals_per_lane];
    float local_max = -INFINITY;
#pragma unroll
    for (int i = 0; i < vals_per_lane; ++i) {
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

    float probs[vals_per_lane];
    float local_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < vals_per_lane; ++i) {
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
      for (int i = 0; i < vals_per_lane; ++i) {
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
        for (int i = 0; i < vals_per_lane; ++i) {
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

  // Phase 2a: Warps 0..active_warps-1 histogram s_ids into per-warp counts
  // and compute intra-warp stable ranks.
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

  // Phase 2b: Threads 0..experts-1 (1 thread per expert) compute per-warp
  // exclusive prefix sums and padded block_size=8 offsets across all experts.
  int padded = 0;
  int inclusive = 0;
  if (tid < experts) {
    uint32_t count = 0u;
    for (int w = 0; w < active_warps; ++w) {
      const uint32_t c = warp_counts[w][tid];
      warp_counts[w][tid] = count;
      count += c;
    }
    padded = static_cast<int>(
        (count + moe_block_size - 1u) / moe_block_size * moe_block_size);
    inclusive = padded;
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
  }
  __syncthreads();

  if (tid < experts) {
    int offset = inclusive - padded;
    for (int w = 0; w < warp_id; ++w) {
      offset += warp_sums[w];
    }
    offsets[tid] = offset;
    if (tid == experts - 1) {
      offsets[experts] = offset + padded;
    }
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
  if (tid < experts) {
    for (int index = offsets[tid]; index < offsets[tid + 1]; index += moe_block_size) {
      expert_ids[index / moe_block_size] = tid;
    }
  }
  __syncthreads();

  if (my_expert >= 0) {
    const int index = offsets[my_expert] +
                      static_cast<int>(warp_counts[warp_id][my_expert]) +
                      my_rank_in_warp;
    sorted_token_ids[index] = tid;
  }
}

namespace {

__device__ __forceinline__ uint32_t bf16_to_order_key(uint16_t raw) {
  // Canonicalize -0.0 (0x8000) to +0.0 (0x0000) -> 0x8000 so -0.0 == +0.0.
  const uint16_t canon = (raw == 0x8000u) ? 0x0000u : raw;
  const uint16_t u16_key = (canon & 0x8000u)
                               ? static_cast<uint16_t>(~canon)
                               : static_cast<uint16_t>(canon | 0x8000u);
  return static_cast<uint32_t>(u16_key);
}

__device__ __forceinline__ float order_key_to_float(uint16_t u16_key) {
  const uint16_t raw = (u16_key & 0x8000u)
                           ? static_cast<uint16_t>(u16_key & 0x7fffu)
                           : static_cast<uint16_t>(~u16_key);
  return __int_as_float(static_cast<int32_t>(static_cast<uint32_t>(raw) << 16));
}

__device__ __forceinline__ uint32_t warp_bitonic_merge32(
    uint32_t v, int lane, bool ascending) {
  constexpr unsigned full_warp = 0xffffffffu;
#pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const uint32_t other = __shfl_xor_sync(full_warp, v, j);
    const bool keep_min = ((lane & j) == 0) ? ascending : !ascending;
    v = keep_min ? (v < other ? v : other) : (v > other ? v : other);
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_bitonic_sort32(
    uint32_t v, int lane, bool ascending) {
  constexpr unsigned full_warp = 0xffffffffu;
#pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
    const bool dir = ((lane & k) == 0) ? ascending : !ascending;
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const uint32_t other = __shfl_xor_sync(full_warp, v, j);
      const bool keep_min = ((lane & j) == 0) ? dir : !dir;
      v = keep_min ? (v < other ? v : other) : (v > other ? v : other);
    }
  }
  return v;
}

__device__ __forceinline__ void warp_bitonic_merge64(
    uint32_t& a, uint32_t& b, int lane, bool ascending) {
  const uint32_t mn = a < b ? a : b;
  const uint32_t mx = a > b ? a : b;
  if (ascending) {
    a = mn;
    b = mx;
  } else {
    a = mx;
    b = mn;
  }
  a = warp_bitonic_merge32(a, lane, ascending);
  b = warp_bitonic_merge32(b, lane, ascending);
}

__device__ __forceinline__ void warp_bitonic_sort64(
    uint32_t& a, uint32_t& b, int lane, bool ascending) {
  a = warp_bitonic_sort32(a, lane, true);
  b = warp_bitonic_sort32(b, lane, false);
  warp_bitonic_merge64(a, b, lane, ascending);
}

}  // namespace

// Wave D9 (Q49): Fused single-CTA no-512-exp/div top-10 router + M<=8 bitonic
// Marlin M=8 alignment for decode batches 1 <= M <= 8 (E=512, top_k=10, block=8).
// - Phase 1 (2 warps/token, 8 contiguous BF16 logits per lane via uint4 load):
//   selects exact top-10 directly on order-preserving BF16 keys with identical
//   lowest-index tie-breaking and NaN/+Inf/all--Inf guards to router_top10_cuda,
//   then runs only 10 parallel expf() + warp renorm per token (51x less SFU work).
// - Phase 2 (M<=8 invariant: every unique active expert appears 1..8 times and
//   owns exactly one m8 block): 128-element bitonic sort in registers/smem +
//   segment-start warp scan emits sorted_token_ids[0..num_unique*8),
//   expert_ids[0..num_unique), and *total_tokens_post_pad = num_unique * 8 with
//   zero 512-bin histogram, zero tail writes past num_unique, and 0 B spills.
// Grid: (1, 1, 1), Block: (512, 1, 1) (16 warps, 0 dynamic smem).
extern "C" __global__ __launch_bounds__(512) void router_top10_align8_m8_v2_e512_k10(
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
  constexpr int experts = ROUTER_EXPERTS;
  constexpr int topk = ROUTER_TOPK;
  constexpr int vals_per_lane = experts / 64;  // 8 (E=512) or 4 (E=256)
  constexpr uint32_t expert_mask = static_cast<uint32_t>(experts - 1);
  constexpr int max_tokens = 8;
  constexpr int threads = 512;
  constexpr int moe_block_size = 8;
  constexpr unsigned full_warp = 0xffffffffu;
  static_assert(vals_per_lane == 8 || vals_per_lane == 4, "ROUTER_EXPERTS must be 512 or 256");

  __shared__ uint32_t s_cand[max_tokens][2][topk];
  __shared__ uint32_t s_bad[max_tokens][2];
  __shared__ uint32_t s_pairs[128];
  __shared__ uint32_t s_sorted[128];
  __shared__ int32_t s_block_start[max_tokens * topk + 1];
  __shared__ int32_t s_block_expert[max_tokens * topk];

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
    return;
  }

  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int tok = warp_id >> 1;
  const int half = warp_id & 1;
  const int pairs = tokens * topk;

  // Phase 1a: 2 warps per token independently load experts/2 contiguous BF16 logits
  // and extract exact half-row top-k packed keys with zero expf/div.
  if (tok < tokens) {
    const __nv_bfloat16* row =
        logits + static_cast<int64_t>(tok) * static_cast<int64_t>(logits_stride);
    const int t_lane = (half << 5) | lane;
    const int base_expert = t_lane * vals_per_lane;

    uint16_t raw_vals[vals_per_lane];
    if constexpr (vals_per_lane == 8) {
      if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
        const uint4 vec = reinterpret_cast<const uint4*>(row)[t_lane];
        raw_vals[0] = static_cast<uint16_t>(vec.x & 0xffffu);
        raw_vals[1] = static_cast<uint16_t>(vec.x >> 16);
        raw_vals[2] = static_cast<uint16_t>(vec.y & 0xffffu);
        raw_vals[3] = static_cast<uint16_t>(vec.y >> 16);
        raw_vals[4] = static_cast<uint16_t>(vec.z & 0xffffu);
        raw_vals[5] = static_cast<uint16_t>(vec.z >> 16);
        raw_vals[6] = static_cast<uint16_t>(vec.w & 0xffffu);
        raw_vals[7] = static_cast<uint16_t>(vec.w >> 16);
      } else {
        const uint16_t* row_u16 =
            reinterpret_cast<const uint16_t*>(row) + base_expert;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          raw_vals[i] = row_u16[i];
        }
      }
    } else {
      if ((reinterpret_cast<uintptr_t>(row) & 7u) == 0u) {
        const uint2 vec = reinterpret_cast<const uint2*>(row)[t_lane];
        raw_vals[0] = static_cast<uint16_t>(vec.x & 0xffffu);
        raw_vals[1] = static_cast<uint16_t>(vec.x >> 16);
        raw_vals[2] = static_cast<uint16_t>(vec.y & 0xffffu);
        raw_vals[3] = static_cast<uint16_t>(vec.y >> 16);
      } else {
        const uint16_t* row_u16 =
            reinterpret_cast<const uint16_t*>(row) + base_expert;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          raw_vals[i] = row_u16[i];
        }
      }
    }

    uint32_t keys[vals_per_lane];
    uint32_t bad_flag = 0u;
#pragma unroll
    for (int i = 0; i < vals_per_lane; ++i) {
      const uint16_t r = raw_vals[i];
      if ((r & 0x7fffu) >= 0x7f80u && r != 0xff80u) {
        bad_flag = 1u;
      }
      const uint32_t expert = static_cast<uint32_t>(base_expert + i);
      keys[i] = (bf16_to_order_key(r) << 16) | (static_cast<uint32_t>(experts - 1) - expert);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      bad_flag |= __shfl_xor_sync(full_warp, bad_flag, offset);
    }
    if (lane == 0) {
      s_bad[tok][half] = bad_flag;
    }

    uint32_t my_top = 0u;
#pragma unroll
    for (int rank = 0; rank < topk; ++rank) {
      uint32_t best = keys[0];
#pragma unroll
      for (int i = 1; i < vals_per_lane; ++i) {
        best = keys[i] > best ? keys[i] : best;
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const uint32_t other = __shfl_xor_sync(full_warp, best, offset);
        best = other > best ? other : best;
      }
#pragma unroll
      for (int i = 0; i < vals_per_lane; ++i) {
        if (keys[i] == best) {
          keys[i] = 0u;
        }
      }
      if (lane == rank) {
        my_top = best;
      }
    }

    if (lane < topk) {
      s_cand[tok][half][lane] = my_top;
    }
  }
  __syncthreads();

  // Phase 1b: Warp 2*tok merges the two sorted topk-element halves via a single
  // 5-step bitonic merge (32 lanes), computes topk parallel expf(val - max_val)
  // + warp renorm, stores topk_ids/topk_weights, and packs (expert << 8) | pair
  // into s_pairs[0..pairs). Padding entries [pairs..128) are set to 0xffffffffu.
  if (tok < tokens && half == 0) {
    uint32_t k = 0u;
    if (lane < topk) {
      k = s_cand[tok][0][lane];
    } else if (lane >= 32 - topk) {
      k = s_cand[tok][1][31 - lane];
    }
    k = warp_bitonic_merge32(k, lane, false);

    const uint32_t max_key = __shfl_sync(full_warp, k, 0);
    const uint16_t max_u16 = static_cast<uint16_t>(max_key >> 16);
    const bool row_bad =
        ((s_bad[tok][0] | s_bad[tok][1]) != 0u) || (max_u16 <= 0x007fu);

    float w = 0.0f;
    if (!row_bad && lane < topk) {
      const float max_val = order_key_to_float(max_u16);
      const float val = order_key_to_float(static_cast<uint16_t>(k >> 16));
      w = expf(val - max_val);
    }

    float selected_sum = w;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      selected_sum += __shfl_xor_sync(full_warp, selected_sum, offset);
    }

    if (lane < topk) {
      const int pair_idx = tok * topk + lane;
      int32_t final_id;
      float final_weight;
      if (row_bad || !isfinite(selected_sum) || !(selected_sum > 0.0f)) {
        final_id = lane;
        final_weight = __int_as_float(0x7fc00000);
      } else {
        final_id = (experts - 1) - static_cast<int32_t>(k & expert_mask);
        final_weight = w / selected_sum;
      }
      if (topk_ids != nullptr) {
        topk_ids[pair_idx] = final_id;
      }
      topk_weights[pair_idx] = final_weight;
      s_pairs[pair_idx] =
          (static_cast<uint32_t>(final_id) << 8) | static_cast<uint32_t>(pair_idx);
    }
  }
  if (tid >= pairs && tid < 128) {
    s_pairs[tid] = 0xffffffffu;
  }
  __syncthreads();

  // Phase 2a: 128-element bitonic sort part 1 — Warp 0 sorts s_pairs[0..63]
  // ascending in registers; Warp 1 sorts s_pairs[64..127] descending in registers.
  if (warp_id < 2) {
    const int base = warp_id * 64;
    uint32_t a = s_pairs[base + lane];
    uint32_t b = s_pairs[base + 32 + lane];
    warp_bitonic_sort64(a, b, lane, warp_id == 0);
    s_pairs[base + lane] = a;
    s_pairs[base + 32 + lane] = b;
  }
  __syncthreads();

  // Phase 2b: 128-element bitonic merge — Warp 0 takes min(lo, hi) and merges
  // ascending into s_sorted[0..63]; Warp 1 takes max(lo, hi) and merges
  // ascending into s_sorted[64..127].
  if (warp_id < 2) {
    const uint32_t lo0 = s_pairs[lane];
    const uint32_t hi0 = s_pairs[lane + 64];
    const uint32_t lo1 = s_pairs[lane + 32];
    const uint32_t hi1 = s_pairs[lane + 96];
    uint32_t a = (warp_id == 0) ? (lo0 < hi0 ? lo0 : hi0) : (lo0 > hi0 ? lo0 : hi0);
    uint32_t b = (warp_id == 0) ? (lo1 < hi1 ? lo1 : hi1) : (lo1 > hi1 ? lo1 : hi1);
    warp_bitonic_merge64(a, b, lane, true);
    const int base = warp_id * 64;
    s_sorted[base + lane] = a;
    s_sorted[base + 32 + lane] = b;
  }
  __syncthreads();

  // Phase 2c: Segment-start scan over sorted pairs (<= 80 entries -> <= 3 chunks)
  // in Warp 0. Under M <= 8, each unique active expert has count in 1..8 and
  // owns exactly one m8 block. Emits total_tokens_post_pad, expert_ids[0..num_unique),
  // and sorted_token_ids[0..num_unique*8) with zero writes past num_unique.
  if (warp_id == 0) {
    int base_blocks = 0;
    const int num_chunks = (pairs + 31) >> 5;
    for (int c = 0; c < num_chunks; ++c) {
      const int idx = (c << 5) + lane;
      const bool valid = idx < pairs;
      const int32_t e = valid ? static_cast<int32_t>(s_sorted[idx] >> 8) : -1;
      const int32_t prev_e =
          (valid && idx > 0) ? static_cast<int32_t>(s_sorted[idx - 1] >> 8) : -2;
      const int is_start = (valid && (idx == 0 || e != prev_e)) ? 1 : 0;
      int inc = is_start;
#pragma unroll
      for (int delta = 1; delta < 32; delta <<= 1) {
        const int prev = __shfl_up_sync(full_warp, inc, delta);
        if (lane >= delta) {
          inc += prev;
        }
      }
      if (is_start) {
        const int b_idx = base_blocks + inc - 1;
        s_block_start[b_idx] = idx;
        s_block_expert[b_idx] = e;
      }
      base_blocks += __shfl_sync(full_warp, inc, 31);
    }

    const int num_unique = base_blocks;
    const int total = num_unique * moe_block_size;
    if (lane == 0) {
      s_block_start[num_unique] = pairs;
    }
    __syncwarp();

    if (total > max_num_tokens_padded || num_unique > max_num_m_blocks) {
      __trap();
      return;
    }
    if (lane == 0) {
      *total_tokens_post_pad = total;
    }
    for (int b = lane; b < num_unique; b += 32) {
      expert_ids[b] = s_block_expert[b];
    }
    for (int slot = lane; slot < total; slot += 32) {
      const int b = slot >> 3;
      const int k = slot & 7;
      const int start = s_block_start[b];
      const int count = s_block_start[b + 1] - start;
      sorted_token_ids[slot] =
          (k < count) ? static_cast<int32_t>(s_sorted[start + k] & 0xffu) : pairs;
    }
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
#ifndef MARLIN_ALIGN_EXPERTS
#ifdef ROUTER_EXPERTS
#define MARLIN_ALIGN_EXPERTS ROUTER_EXPERTS
#else
#define MARLIN_ALIGN_EXPERTS 512
#endif
#endif
#ifndef MARLIN_ALIGN_TOPK
#ifdef ROUTER_TOPK
#define MARLIN_ALIGN_TOPK ROUTER_TOPK
#else
#define MARLIN_ALIGN_TOPK 10
#endif
#endif
  constexpr int experts = MARLIN_ALIGN_EXPERTS;
  constexpr int topk = MARLIN_ALIGN_TOPK;
  constexpr int max_warps = (256 * topk + 31) / 32;  // 80 (k=10) or 64 (k=8)
  static_assert(experts == 512 || experts == 256,
                "MARLIN_ALIGN_EXPERTS must be 512 or 256");
  __shared__ uint32_t counts[max_warps][experts / 4];
  __shared__ int offsets[experts + 1];
  __shared__ int warp_sums[8];
  const int pairs = tokens * topk;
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
  int padded0 = 0;
  int local = 0;
  if constexpr (experts == 512) {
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
    padded0 = padded[0];
    local = padded[0] + padded[1];
  } else {
    const int word_col = tid / 4;
    const int shift = (tid & 3) * 8;
    int count = 0;
    for (int w = 0; w < warps; ++w)
      count += (counts[w][word_col] >> shift) & 0xff;
    local = (count + 7) / 8 * 8;
  }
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
  if constexpr (experts == 512) {
    offsets[2 * tid] = offset;
    offsets[2 * tid + 1] = offset + padded0;
  } else {
    offsets[tid] = offset;
  }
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

// Wave v16 (Neon A3): GPU-side 1x embed broadcast (4 HC streams) + raw FP8 PLE LUT dequant.
// Cuts GPU 0 PCIe Gen2 x4 H2D traffic from 78.64 MB -> 23.59 MB at M=3072 (-55.05 MB/chunk,
// ~-38.5 ms/chunk), 0 B extra steady-state VRAM (reuses streams_b), 0 ULP bit-exact.
// Grid: (M, 5, 1), Block: (64, 1, 1) — 5 chunks * 64 threads * 8 elems = 2560 exact.
extern "C" __global__ __launch_bounds__(64) void embed_broadcast_ple_fp8_lut_cuda(
    const __nv_bfloat16* __restrict__ embed_1x,
    __nv_bfloat16* __restrict__ streams_out,
    const uint8_t* __restrict__ ple_fp8,
    const uint16_t* __restrict__ ple_lut,
    __nv_bfloat16* __restrict__ ple_out,
    int32_t tokens) {
  constexpr int64_t H_VEC8 = ROUTER_H / 8;  // 320 (H=2560) or 256 (H=2048)
  constexpr int CHUNKS = ROUTER_H / 512;    // 5 (H=2560) or 4 (H=2048)
  const int64_t tok = static_cast<int64_t>(blockIdx.x);
  const int chunk = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (tokens <= 0 || tok >= static_cast<int64_t>(tokens) || chunk >= CHUNKS || tid >= 64) {
    return;
  }
  const int64_t col_vec = static_cast<int64_t>(chunk) * 64 + tid;

  const uint4 emb = reinterpret_cast<const uint4*>(embed_1x)[tok * H_VEC8 + col_vec];
  uint4* dst_base = reinterpret_cast<uint4*>(streams_out) + tok * (4 * H_VEC8) + col_vec;
  dst_base[0 * H_VEC8] = emb;
  dst_base[1 * H_VEC8] = emb;
  dst_base[2 * H_VEC8] = emb;
  dst_base[3 * H_VEC8] = emb;

  if (ple_out != nullptr && ple_fp8 != nullptr && ple_lut != nullptr) {
    __shared__ uint16_t s_lut[256];
    s_lut[tid] = ple_lut[tid];
    s_lut[tid + 64] = ple_lut[tid + 64];
    s_lut[tid + 128] = ple_lut[tid + 128];
    s_lut[tid + 192] = ple_lut[tid + 192];
    __syncthreads();

    const uint2 raw8 = reinterpret_cast<const uint2*>(ple_fp8)[tok * H_VEC8 + col_vec];
    const uint32_t lo = raw8.x;
    const uint32_t hi = raw8.y;
    uint4 out_v;
    out_v.x = static_cast<uint32_t>(s_lut[lo & 0xffu]) |
              (static_cast<uint32_t>(s_lut[(lo >> 8) & 0xffu]) << 16);
    out_v.y = static_cast<uint32_t>(s_lut[(lo >> 16) & 0xffu]) |
              (static_cast<uint32_t>(s_lut[(lo >> 24) & 0xffu]) << 16);
    out_v.z = static_cast<uint32_t>(s_lut[hi & 0xffu]) |
              (static_cast<uint32_t>(s_lut[(hi >> 8) & 0xffu]) << 16);
    out_v.w = static_cast<uint32_t>(s_lut[(hi >> 16) & 0xffu]) |
              (static_cast<uint32_t>(s_lut[(hi >> 24) & 0xffu]) << 16);
    reinterpret_cast<uint4*>(ple_out)[tok * H_VEC8 + col_vec] = out_v;
  }
}

// Wave V3: Raw SM80 CUDA dilated causal PLE short-conv prefill kernel replacing Triton
// `ple_short_conv_prefill_kernel` (C=10240, STATE_LEN=9, DILATION=3, KERNEL_SIZE=4, TILE_T=8).
// Each thread owns 4 contiguous channels (uint2 loads/stores, 100% coalesced across 128 threads),
// loads its 4x4 BF16 conv weights ONCE via two 128-bit uint4 loads and reuses them across 8 tokens
// (8x less weight bandwidth, 0 B smem, 0 B spills, 0-1 ULP parity matching every BF16 rounding
// boundary in kernels/layer0/ple.py).
// Grid: (cdiv(M, 8), 20, 1), Block: (128, 1, 1) (20 * 128 * 4 = 10240 exact).
extern "C" __global__ __launch_bounds__(128) void ple_short_conv_prefill_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ state_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const __nv_bfloat16* outer_residual_ptr,  // May alias out_ptr; do NOT __restrict__.
    __nv_bfloat16* out_ptr,
    const int32_t* __restrict__ state_indices_ptr,
    const int32_t* __restrict__ token_request_ptr,
    const int32_t* __restrict__ query_start_ptr,
    int32_t tokens) {
  constexpr int64_t C = ROUTER_PLE_C;
  constexpr int STATE_LEN = 9;
  constexpr int DILATION = 3;
  constexpr int KERNEL_SIZE = 4;
  constexpr int TILE_T = 8;

  const int t_base = static_cast<int>(blockIdx.x) * TILE_T;
  const int64_t c_base =
      static_cast<int64_t>(blockIdx.y) * 512 + static_cast<int64_t>(threadIdx.x) * 4;
  if (tokens <= 0 || t_base >= tokens || c_base >= C) {
    return;
  }

  // Load 4 channels x 4 taps of conv1d weights once into registers via two 16B uint4 loads.
  const uint4 w_raw0 = *reinterpret_cast<const uint4*>(w_ptr + c_base * KERNEL_SIZE);
  const uint4 w_raw1 = *reinterpret_cast<const uint4*>(w_ptr + c_base * KERNEL_SIZE + 8);
  const float2 w0_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_raw0.x));
  const float2 w0_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_raw0.y));
  const float2 w1_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_raw0.z));
  const float2 w1_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_raw0.w));
  const float2 w2_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_raw1.x));
  const float2 w2_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_raw1.y));
  const float2 w3_01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_raw1.z));
  const float2 w3_23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_raw1.w));

  const float w0[4] = {w0_01.x, w0_01.y, w0_23.x, w0_23.y};
  const float w1[4] = {w1_01.x, w1_01.y, w1_23.x, w1_23.y};
  const float w2[4] = {w2_01.x, w2_01.y, w2_23.x, w2_23.y};
  const float w3[4] = {w3_01.x, w3_01.y, w3_23.x, w3_23.y};

  const int t_end = (t_base + TILE_T) < tokens ? (t_base + TILE_T) : tokens;
  for (int t = t_base; t < t_end; ++t) {
    const int r = token_request_ptr[t];
    const int q_start = query_start_ptr[r];
    const int j = t - q_start;
    const int64_t sid = static_cast<int64_t>(state_indices_ptr[r]);
    const int64_t state_ch_base = (sid * C + c_base) * STATE_LEN;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
#pragma unroll
    for (int k = 0; k < KERNEL_SIZE; ++k) {
      const int h = j + DILATION * k;
      float t0, t1, t2, t3;
      if (h <= STATE_LEN - 1) {
        t0 = __bfloat162float(state_ptr[state_ch_base + 0 * STATE_LEN + h]);
        t1 = __bfloat162float(state_ptr[state_ch_base + 1 * STATE_LEN + h]);
        t2 = __bfloat162float(state_ptr[state_ch_base + 2 * STATE_LEN + h]);
        t3 = __bfloat162float(state_ptr[state_ch_base + 3 * STATE_LEN + h]);
      } else {
        const int64_t src_tok = static_cast<int64_t>(q_start + h - STATE_LEN);
        const uint2 raw_x = *reinterpret_cast<const uint2*>(x_ptr + src_tok * C + c_base);
        const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_x.x));
        const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_x.y));
        t0 = x01.x;
        t1 = x01.y;
        t2 = x23.x;
        t3 = x23.y;
      }
      acc0 += w0[k] * t0;
      acc1 += w1[k] * t1;
      acc2 += w2[k] * t2;
      acc3 += w3[k] * t3;
    }

    // Match eager/Triton BF16 intermediate rounding boundaries (kernels/layer0/ple.py:177-184).
    const float c0 = __bfloat162float(__float2bfloat16_rn(acc0));
    const float c1 = __bfloat162float(__float2bfloat16_rn(acc1));
    const float c2 = __bfloat162float(__float2bfloat16_rn(acc2));
    const float c3 = __bfloat162float(__float2bfloat16_rn(acc3));

    const float co0 = __bfloat162float(__float2bfloat16_rn(c0 / (1.0f + expf(-c0))));
    const float co1 = __bfloat162float(__float2bfloat16_rn(c1 / (1.0f + expf(-c1))));
    const float co2 = __bfloat162float(__float2bfloat16_rn(c2 / (1.0f + expf(-c2))));
    const float co3 = __bfloat162float(__float2bfloat16_rn(c3 / (1.0f + expf(-c3))));

    const int64_t row_off = static_cast<int64_t>(t) * C + c_base;
    const uint2 res_raw = *reinterpret_cast<const uint2*>(residual_ptr + row_off);
    const float2 res01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&res_raw.x));
    const float2 res23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&res_raw.y));

    const float p0 = __bfloat162float(__float2bfloat16_rn(res01.x + co0));
    const float p1 = __bfloat162float(__float2bfloat16_rn(res01.y + co1));
    const float p2 = __bfloat162float(__float2bfloat16_rn(res23.x + co2));
    const float p3 = __bfloat162float(__float2bfloat16_rn(res23.y + co3));

    const uint2 out_res_raw = *reinterpret_cast<const uint2*>(outer_residual_ptr + row_off);
    const float2 or01 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&out_res_raw.x));
    const float2 or23 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&out_res_raw.y));

    const __nv_bfloat162 o01 =
        __halves2bfloat162(__float2bfloat16_rn(or01.x + p0), __float2bfloat16_rn(or01.y + p1));
    const __nv_bfloat162 o23 =
        __halves2bfloat162(__float2bfloat16_rn(or23.x + p2), __float2bfloat16_rn(or23.y + p3));

    uint2 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&o01);
    out_v.y = *reinterpret_cast<const uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(out_ptr + row_off) = out_v;
  }
}

// Wave V3 (Astra A13, --pp-prefill-lossless-pack): Lossless bit-exact BF16 exponent-delta
// block encoder (128 BF16 = 256 raw bytes per warp; 4 warps/CTA).
// Stream layout in `packed_buf` (uint8_t*):
//   [0..16):              uint32_t meta[4] = { total_packed_bytes, num_blocks, raw_bytes, data_base_off }
//                         Caller initializes meta[0] = data_base_off before launch.
//   [16..data_base_off):  uint32_t block_offsets[num_blocks] (8-byte-aligned byte offsets)
//   [data_base_off..):    Variable-length 8-byte-aligned records:
//                           8B header: uint32_t word0 = min_exp | (bw << 8), word1 = block_idx
//                           bw in 0..=7 (compressed, 136 + 16*bw <= 248 B < 256 B):
//                             [+8 .. +136):         128 B sign+7-bit mantissa (4 B/lane coalesced)
//                             [+136 .. +136+16*bw): 4*bw uint32_t bitplanes (__ballot_sync)
//                           bw == 8 (literal fallback, 264 B):
//                             [+8 .. +264):         256 B raw BF16 (uint2/lane coalesced)
// 100% bit-exact across ALL 65,536 BF16 bit patterns (NaNs, Infs, +/-0, subnormals, normals).
// Grid: (cdiv(num_blocks, 4), 1, 1), Block: (128, 1, 1) (0 B smem, 0 B spills).
extern "C" __global__ __launch_bounds__(128) void bf16_pp_pack_cuda(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ packed_buf,
    int32_t num_blocks,
    int32_t max_packed_bytes) {
  constexpr unsigned full_warp = 0xffffffffu;
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int block_idx = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (block_idx >= num_blocks) {
    return;
  }

  const uint2 raw_v =
      reinterpret_cast<const uint2*>(src)[static_cast<int64_t>(block_idx) * 32 + lane];
  const uint32_t r0 = raw_v.x & 0xffffu;
  const uint32_t r1 = raw_v.x >> 16;
  const uint32_t r2 = raw_v.y & 0xffffu;
  const uint32_t r3 = raw_v.y >> 16;

  const uint32_t e0 = (r0 >> 7) & 0xffu;
  const uint32_t e1 = (r1 >> 7) & 0xffu;
  const uint32_t e2 = (r2 >> 7) & 0xffu;
  const uint32_t e3 = (r3 >> 7) & 0xffu;

  uint32_t min_e = e0 < e1 ? e0 : e1;
  const uint32_t t_min = e2 < e3 ? e2 : e3;
  min_e = min_e < t_min ? min_e : t_min;

  uint32_t max_e = e0 > e1 ? e0 : e1;
  const uint32_t t_max = e2 > e3 ? e2 : e3;
  max_e = max_e > t_max ? max_e : t_max;

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const uint32_t o_min = __shfl_xor_sync(full_warp, min_e, offset);
    const uint32_t o_max = __shfl_xor_sync(full_warp, max_e, offset);
    min_e = o_min < min_e ? o_min : min_e;
    max_e = o_max > max_e ? o_max : max_e;
  }

  const uint32_t span = max_e - min_e;
  const uint32_t bw =
      (span == 0u) ? 0u : static_cast<uint32_t>(32 - __clz(static_cast<int>(span)));
  const uint32_t block_bytes = (bw <= 7u) ? (136u + 16u * bw) : 264u;

  uint32_t* meta = reinterpret_cast<uint32_t*>(packed_buf);
  uint32_t* block_offsets = meta + 4;
  uint32_t data_off = 0u;
  if (lane == 0) {
    data_off = atomicAdd(&meta[0], block_bytes);
    block_offsets[block_idx] = data_off;
  }
  data_off = __shfl_sync(full_warp, data_off, 0);

  if (max_packed_bytes < 0 ||
      static_cast<uint64_t>(data_off) + static_cast<uint64_t>(block_bytes) >
          static_cast<uint64_t>(static_cast<uint32_t>(max_packed_bytes))) {
    return;
  }

  uint8_t* rec = packed_buf + data_off;
  if (lane == 0) {
    uint2 hdr;
    hdr.x = (min_e & 0xffu) | ((bw & 0xffu) << 8);
    hdr.y = static_cast<uint32_t>(block_idx);
    *reinterpret_cast<uint2*>(rec) = hdr;
  }

  if (bw >= 8u) {
    reinterpret_cast<uint2*>(rec + 8)[lane] = raw_v;
    return;
  }

  const uint32_t sm0 = ((r0 >> 8) & 0x80u) | (r0 & 0x7fu);
  const uint32_t sm1 = ((r1 >> 8) & 0x80u) | (r1 & 0x7fu);
  const uint32_t sm2 = ((r2 >> 8) & 0x80u) | (r2 & 0x7fu);
  const uint32_t sm3 = ((r3 >> 8) & 0x80u) | (r3 & 0x7fu);
  const uint32_t sm_word = sm0 | (sm1 << 8) | (sm2 << 16) | (sm3 << 24);
  reinterpret_cast<uint32_t*>(rec + 8)[lane] = sm_word;

  const uint32_t d0 = e0 - min_e;
  const uint32_t d1 = e1 - min_e;
  const uint32_t d2 = e2 - min_e;
  const uint32_t d3 = e3 - min_e;

  uint32_t* planes = reinterpret_cast<uint32_t*>(rec + 136);
  for (uint32_t b = 0u; b < bw; ++b) {
    const uint32_t p0 = __ballot_sync(full_warp, static_cast<int>((d0 >> b) & 1u));
    const uint32_t p1 = __ballot_sync(full_warp, static_cast<int>((d1 >> b) & 1u));
    const uint32_t p2 = __ballot_sync(full_warp, static_cast<int>((d2 >> b) & 1u));
    const uint32_t p3 = __ballot_sync(full_warp, static_cast<int>((d3 >> b) & 1u));
    if (lane < 4) {
      const uint32_t p = (lane == 0) ? p0 : ((lane == 1) ? p1 : ((lane == 2) ? p2 : p3));
      planes[b * 4u + static_cast<uint32_t>(lane)] = p;
    }
  }
}

// Wave V3 (Astra A13, --pp-prefill-lossless-pack): Lossless bit-exact BF16 exponent-delta
// block decoder (128 BF16 per warp; 4 warps/CTA; 0 B smem, 0 B spills).
// Grid: (cdiv(num_blocks, 4), 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void bf16_pp_unpack_cuda(
    const uint8_t* __restrict__ packed_buf,
    __nv_bfloat16* __restrict__ dst,
    int32_t num_blocks) {
  const int warp_id = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const int block_idx = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (block_idx >= num_blocks) {
    return;
  }

  const uint32_t* meta = reinterpret_cast<const uint32_t*>(packed_buf);
  const uint32_t total_packed_bytes = meta[0];
  const uint32_t data_base_offset = meta[3];
  const uint32_t* block_offsets = meta + 4;
  const uint32_t data_off = block_offsets[block_idx];
  if (data_off < data_base_offset || data_off + 8u > total_packed_bytes) {
    return;
  }

  const uint8_t* rec = packed_buf + data_off;
  const uint32_t hdr_x = *reinterpret_cast<const uint32_t*>(rec);
  const uint32_t min_e = hdr_x & 0xffu;
  const uint32_t bw = (hdr_x >> 8) & 0xffu;

  uint2* dst2 = reinterpret_cast<uint2*>(dst) + static_cast<int64_t>(block_idx) * 32;
  if (bw >= 8u) {
    dst2[lane] = reinterpret_cast<const uint2*>(rec + 8)[lane];
    return;
  }

  const uint32_t sm_word = reinterpret_cast<const uint32_t*>(rec + 8)[lane];
  uint32_t d0 = 0u;
  uint32_t d1 = 0u;
  uint32_t d2 = 0u;
  uint32_t d3 = 0u;

  const uint32_t* planes = reinterpret_cast<const uint32_t*>(rec + 136);
  for (uint32_t b = 0u; b < bw; ++b) {
    const uint32_t p0 = planes[b * 4u + 0u];
    const uint32_t p1 = planes[b * 4u + 1u];
    const uint32_t p2 = planes[b * 4u + 2u];
    const uint32_t p3 = planes[b * 4u + 3u];
    d0 |= ((p0 >> lane) & 1u) << b;
    d1 |= ((p1 >> lane) & 1u) << b;
    d2 |= ((p2 >> lane) & 1u) << b;
    d3 |= ((p3 >> lane) & 1u) << b;
  }

  const uint32_t sm0 = sm_word & 0xffu;
  const uint32_t sm1 = (sm_word >> 8) & 0xffu;
  const uint32_t sm2 = (sm_word >> 16) & 0xffu;
  const uint32_t sm3 = (sm_word >> 24) & 0xffu;

  const uint32_t r0 = ((sm0 & 0x80u) << 8) | ((min_e + d0) << 7) | (sm0 & 0x7fu);
  const uint32_t r1 = ((sm1 & 0x80u) << 8) | ((min_e + d1) << 7) | (sm1 & 0x7fu);
  const uint32_t r2 = ((sm2 & 0x80u) << 8) | ((min_e + d2) << 7) | (sm2 & 0x7fu);
  const uint32_t r3 = ((sm3 & 0x80u) << 8) | ((min_e + d3) << 7) | (sm3 & 0x7fu);

  uint2 out_v;
  out_v.x = r0 | (r1 << 16);
  out_v.y = r2 | (r3 << 16);
  dst2[lane] = out_v;
}

// Wave V5B (--qwen-router-align-v2-batch): Fused single-CTA no-512-exp/div top-10 router +
// Marlin M=8 alignment for batched decode 1 <= M <= 64 (E=512, top_k=10, block=8).
// - Phase 1 (32 warps = 1024 threads, 1..2 tokens/warp, two 16B uint4 loads per lane):
//   selects exact top-10 directly on order-preserving BF16 keys with identical lowest-index
//   tie-breaking and NaN/+Inf/all--Inf guards to router_top10_cuda, then runs exact IEEE
//   expf(val - max_val) on top-10 lanes only + warp renorm (51x less SFU work).
// - Phase 2 (<= 640 pairs -> <= 20 active warps, 1 pair/thread, 0 scatter loops):
//   bank-conflict-free uint32_t[20][512] per-warp histogram + 512-thread exclusive prefix
//   sum + 1024-thread vectorized int4 sentinel fill + exact ascending-pair scatter with
//   zero tail writes past total_m_blocks and 0 B spills.
// Grid: (1, 1, 1), Block: (1024, 1, 1) (32 warps, 0 dynamic smem).
extern "C" __global__ __launch_bounds__(1024) void router_top10_align8_m64_v2_e512_k10(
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
  constexpr int experts = ROUTER_EXPERTS;
  constexpr int topk = ROUTER_TOPK;
  constexpr int vals_per_lane = experts / 32;  // 16 (E=512) or 8 (E=256)
  constexpr uint32_t expert_mask = static_cast<uint32_t>(experts - 1);
  constexpr int max_tokens = 64;
  constexpr int threads = 1024;
  constexpr int moe_block_size = 8;
  constexpr int max_pair_warps = (max_tokens * topk + 31) / 32;  // 20 (k=10) or 16 (k=8)
  constexpr unsigned full_warp = 0xffffffffu;
  static_assert(vals_per_lane == 16 || vals_per_lane == 8, "ROUTER_EXPERTS must be 512 or 256");

  __shared__ uint16_t s_ids[max_tokens * topk];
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
    return;
  }

  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int pairs = tokens * topk;
  const int active_warps = (pairs + 31) >> 5;

  // Zero only the active warp histogram rows across all 1024 threads.
  uint32_t* const flat_counts = &warp_counts[0][0];
  const int zero_words = active_warps * experts;
  for (int i = tid; i < zero_words; i += threads) {
    flat_counts[i] = 0u;
  }

  // Phase 1: 32 warps process tokens [0..tokens) (1..2 tokens per warp), computing exact
  // order-preserving BF16 top-k + exact IEEE expf() on top-k lanes only.
  for (int tok = warp_id; tok < tokens; tok += 32) {
    const __nv_bfloat16* row =
        logits + static_cast<int64_t>(tok) * static_cast<int64_t>(logits_stride);
    uint32_t keys[vals_per_lane];
    uint32_t bad_flag = 0u;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;

    if (aligned16) {
      const uint4* row4 = reinterpret_cast<const uint4*>(row);
      const uint4 v0 = row4[lane];
      const uint16_t lo[8] = {
          static_cast<uint16_t>(v0.x & 0xffffu), static_cast<uint16_t>(v0.x >> 16),
          static_cast<uint16_t>(v0.y & 0xffffu), static_cast<uint16_t>(v0.y >> 16),
          static_cast<uint16_t>(v0.z & 0xffffu), static_cast<uint16_t>(v0.z >> 16),
          static_cast<uint16_t>(v0.w & 0xffffu), static_cast<uint16_t>(v0.w >> 16),
      };
      const uint32_t base0 = static_cast<uint32_t>(lane << 3);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint16_t r0 = lo[i];
        if ((r0 & 0x7fffu) >= 0x7f80u && r0 != 0xff80u) {
          bad_flag = 1u;
        }
        keys[i] = (bf16_to_order_key(r0) << 16) |
                  (static_cast<uint32_t>(experts - 1) - (base0 + static_cast<uint32_t>(i)));
      }
      if constexpr (vals_per_lane == 16) {
        const uint4 v1 = row4[lane + 32];
        const uint16_t hi[8] = {
            static_cast<uint16_t>(v1.x & 0xffffu), static_cast<uint16_t>(v1.x >> 16),
            static_cast<uint16_t>(v1.y & 0xffffu), static_cast<uint16_t>(v1.y >> 16),
            static_cast<uint16_t>(v1.z & 0xffffu), static_cast<uint16_t>(v1.z >> 16),
            static_cast<uint16_t>(v1.w & 0xffffu), static_cast<uint16_t>(v1.w >> 16),
        };
        const uint32_t base1 = static_cast<uint32_t>((lane + 32) << 3);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint16_t r1 = hi[i];
          if ((r1 & 0x7fffu) >= 0x7f80u && r1 != 0xff80u) {
            bad_flag = 1u;
          }
          keys[i + 8] = (bf16_to_order_key(r1) << 16) |
                        (static_cast<uint32_t>(experts - 1) - (base1 + static_cast<uint32_t>(i)));
        }
      }
    } else {
      const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(row);
      const uint32_t base0 = static_cast<uint32_t>(lane << 3);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint16_t r0 = row_u16[base0 + static_cast<uint32_t>(i)];
        if ((r0 & 0x7fffu) >= 0x7f80u && r0 != 0xff80u) {
          bad_flag = 1u;
        }
        keys[i] = (bf16_to_order_key(r0) << 16) |
                  (static_cast<uint32_t>(experts - 1) - (base0 + static_cast<uint32_t>(i)));
      }
      if constexpr (vals_per_lane == 16) {
        const uint32_t base1 = static_cast<uint32_t>((lane + 32) << 3);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint16_t r1 = row_u16[base1 + static_cast<uint32_t>(i)];
          if ((r1 & 0x7fffu) >= 0x7f80u && r1 != 0xff80u) {
            bad_flag = 1u;
          }
          keys[i + 8] = (bf16_to_order_key(r1) << 16) |
                        (static_cast<uint32_t>(experts - 1) - (base1 + static_cast<uint32_t>(i)));
        }
      }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      bad_flag |= __shfl_xor_sync(full_warp, bad_flag, offset);
    }

    uint32_t my_top = 0u;
#pragma unroll 1
    for (int rank = 0; rank < topk; ++rank) {
      uint32_t best = keys[0];
#pragma unroll
      for (int i = 1; i < vals_per_lane; ++i) {
        best = keys[i] > best ? keys[i] : best;
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        const uint32_t other = __shfl_xor_sync(full_warp, best, offset);
        best = other > best ? other : best;
      }
#pragma unroll
      for (int i = 0; i < vals_per_lane; ++i) {
        if (keys[i] == best) {
          keys[i] = 0u;
        }
      }
      if (lane == rank) {
        my_top = best;
      }
    }

    const uint32_t max_key = __shfl_sync(full_warp, my_top, 0);
    const uint16_t max_u16 = static_cast<uint16_t>(max_key >> 16);
    const bool row_bad = (bad_flag != 0u) || (max_u16 <= 0x007fu);

    float w = 0.0f;
    if (!row_bad && lane < topk) {
      const float max_val = order_key_to_float(max_u16);
      const float val = order_key_to_float(static_cast<uint16_t>(my_top >> 16));
      w = expf(val - max_val);
    }

    float selected_sum = w;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      selected_sum += __shfl_xor_sync(full_warp, selected_sum, offset);
    }

    if (lane < topk) {
      const int pair_idx = tok * topk + lane;
      int32_t final_id;
      float final_weight;
      if (row_bad || !isfinite(selected_sum) || !(selected_sum > 0.0f)) {
        final_id = lane;
        final_weight = __int_as_float(0x7fc00000);
      } else {
        final_id = (experts - 1) - static_cast<int32_t>(my_top & expert_mask);
        final_weight = w / selected_sum;
      }
      if (topk_ids != nullptr) {
        topk_ids[pair_idx] = final_id;
      }
      topk_weights[pair_idx] = final_weight;
      s_ids[pair_idx] = static_cast<uint16_t>(final_id);
    }
  }
  __syncthreads();

  // Phase 2a: Warps 0..active_warps-1 (<= 20 warps for <= 640 pairs) histogram s_ids
  // in a single step with zero register arrays and compute intra-warp stable ranks.
  int my_expert = -1;
  int my_rank_in_warp = 0;
  if (warp_id < active_warps) {
    const int e = (tid < pairs) ? static_cast<int>(s_ids[tid]) : -1;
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

  // Phase 2b: Threads 0..511 (1 thread per expert) compute exclusive per-warp prefix sums
  // and padded block_size=8 offsets across all 512 experts.
  int padded = 0;
  int inclusive = 0;
  if (tid < experts) {
    uint32_t count = 0u;
#pragma unroll 1
    for (int w = 0; w < active_warps; ++w) {
      const uint32_t c = warp_counts[w][tid];
      warp_counts[w][tid] = count;
      count += c;
    }
    padded = static_cast<int>(
        (count + moe_block_size - 1u) / moe_block_size * moe_block_size);
    inclusive = padded;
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
  }
  __syncthreads();

  if (tid < experts) {
    int offset = inclusive - padded;
    for (int w = 0; w < warp_id; ++w) {
      offset += warp_sums[w];
    }
    offsets[tid] = offset;
    if (tid == experts - 1) {
      offsets[experts] = offset + padded;
    }
  }
  __syncthreads();

  // Phase 2c: Capacity check, total_tokens_post_pad, vectorized int4 sentinel fill of
  // sorted_token_ids[0..total), exact expert_ids[0..total_m_blocks) (zero tail writes),
  // and stable ascending-pair scatter.
  const int total = offsets[experts];
  const int total_m_blocks = total / moe_block_size;
  if (total > max_num_tokens_padded || total_m_blocks > max_num_m_blocks) {
    __trap();
    return;
  }
  if (tid == 0) {
    *total_tokens_post_pad = total;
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
  if (tid < experts) {
    for (int index = offsets[tid]; index < offsets[tid + 1]; index += moe_block_size) {
      expert_ids[index / moe_block_size] = tid;
    }
  }
  __syncthreads();

  if (my_expert >= 0) {
    const int index = offsets[my_expert] +
                      static_cast<int>(warp_counts[warp_id][my_expert]) +
                      my_rank_in_warp;
    sorted_token_ids[index] = tid;
  }
}

namespace {

__device__ __forceinline__ float bf16_round(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float2 unpack_bf16_pair(uint32_t word) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&word));
}

__device__ __forceinline__ uint32_t pack_bf16_pair(float a, float b) {
  const __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&pair);
}

__device__ __forceinline__ float sigmoid_ieee(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float triton_div(float a, float b) {
  float result;
  asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
  return result;
}

__device__ __forceinline__ float triton_sigmoid(float x) {
  float e;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(-x * 0x1.715476p+0f));
  return triton_div(1.0f, 1.0f + e);
}

}  // namespace

extern "C" __global__ __launch_bounds__(2 * (ROUTER_INTER / 8)) void silu_and_mul_strided_bf16_v2(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int32_t row_stride,
    int32_t tokens) {
  constexpr int N = ROUTER_INTER;
  constexpr int VEC_PER_TOK = N / 8;  // 80 (N=640) or 64 (N=512)
  const int token = blockIdx.x * 2 + threadIdx.x / VEC_PER_TOK;
  const int col = (threadIdx.x % VEC_PER_TOK) * 8;
  if (token >= tokens) return;

  const __nv_bfloat16* row = x + static_cast<int64_t>(token) * row_stride + col;
  __nv_bfloat16* dst = out + static_cast<int64_t>(token) * N + col;
  if ((row_stride % 8 == 0) && (reinterpret_cast<uintptr_t>(row) % 16 == 0)) {
    const uint4 gate = *reinterpret_cast<const uint4*>(row);
    const uint4 up = *reinterpret_cast<const uint4*>(row + N);
    const uint32_t g[] = {gate.x, gate.y, gate.z, gate.w};
    const uint32_t u[] = {up.x, up.y, up.z, up.w};
    uint32_t result[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 g2 = unpack_bf16_pair(g[i]);
      const float2 u2 = unpack_bf16_pair(u[i]);
      result[i] = pack_bf16_pair(g2.x * sigmoid_ieee(g2.x) * u2.x,
                                 g2.y * sigmoid_ieee(g2.y) * u2.y);
    }
    *reinterpret_cast<uint4*>(dst) = make_uint4(result[0], result[1], result[2], result[3]);
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float gate = __bfloat162float(row[i]);
      dst[i] = __float2bfloat16_rn(gate * sigmoid_ieee(gate) * __bfloat162float(row[N + i]));
    }
  }
}

extern "C" __global__ __launch_bounds__(ROUTER_H / 16) void moe_reduce_shared_gate_strided_bf16_v4(
    const __nv_bfloat16* __restrict__ partial,
    const __nv_bfloat16* __restrict__ shared,
    const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ out,
    int32_t shared_gate_stride,
    int32_t tokens) {
  constexpr int H_VEC8 = ROUTER_H / 8;   // 320 (H=2560) or 256 (H=2048)
  constexpr int THREADS = H_VEC8 / 2;    // 160 (H=2560) or 128 (H=2048)
  constexpr int TOPK = ROUTER_TOPK;
  const int64_t token = blockIdx.x;
  if (token >= tokens) return;
  const int col = blockIdx.y * THREADS + threadIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(partial) + token * TOPK * H_VEC8 + col;
  const int64_t out_idx = token * H_VEC8 + col;
  float gate = 0.0f;
  if ((threadIdx.x & 31) == 0) {
    gate = sigmoid_ieee(__bfloat162float(shared_gate[token * shared_gate_stride]));
  }
  gate = __shfl_sync(0xffffffffu, gate, 0);

  float2 sum[4] = {};
  #pragma unroll
  for (int rank = 0; rank < TOPK; ++rank) {
    const uint4 raw = src[rank * H_VEC8];
    const uint32_t words[] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = unpack_bf16_pair(words[i]);
      sum[i].x += f.x;
      sum[i].y += f.y;
    }
  }
  const uint4 sh = reinterpret_cast<const uint4*>(shared)[out_idx];
  const uint32_t words[] = {sh.x, sh.y, sh.z, sh.w};
  uint32_t result[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = unpack_bf16_pair(words[i]);
    result[i] = pack_bf16_pair(sum[i].x + f.x * gate, sum[i].y + f.y * gate);
  }
  reinterpret_cast<uint4*>(out)[out_idx] = make_uint4(result[0], result[1], result[2], result[3]);
}

namespace {

__device__ __forceinline__ void ple_sum_warp(float sum, float* warp_sums) {
  #pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, offset);
  }
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sum;
}

__device__ __forceinline__ float ple_sum_head(const float* warp_sums) {
  return (warp_sums[0] + warp_sums[2]) + (warp_sums[1] + warp_sums[3]);
}

__device__ __forceinline__ float ple_rms_scale(float sq, float eps) {
  const float d = triton_div(sq, static_cast<float>(ROUTER_H)) + eps;
  float result;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(d));
  return result;
}

}  // namespace

// The head-wide dot and RMS reductions use the Triton 128-thread layout and order.
extern "C" __global__ __launch_bounds__(128) void ple_gate_cuda(
    const __nv_bfloat16* __restrict__ key_ptr,
    const __nv_bfloat16* __restrict__ value_ptr,
    const __nv_bfloat16* __restrict__ hidden_ptr,
    const __nv_bfloat16* __restrict__ nk_ptr,
    const __nv_bfloat16* __restrict__ nq_ptr,
    const __nv_bfloat16* __restrict__ ncw_ptr,
    __nv_bfloat16* __restrict__ gated_ptr,
    __nv_bfloat16* __restrict__ normed_ptr,
    int32_t key_rs,
    int32_t value_rs,
    float eps) {
  constexpr int H = ROUTER_H;
  constexpr int C = 4 * H;
  const int64_t t = blockIdx.x;
  const int head = blockIdx.y * H;
  const int lane = threadIdx.x;
  const auto* key = key_ptr + t * key_rs + head;
  const auto* query = hidden_ptr + t * C + head;
  const auto* value = value_ptr + t * value_rs;
  const auto* nk = nk_ptr + head;
  const auto* nq = nq_ptr + head;
  const auto* ncw = ncw_ptr + head;
  auto* gated = gated_ptr + t * C + head;
  auto* normed = normed_ptr + t * C + head;
  __shared__ float sums[4][4];

  float k_sq = 0.0f, q_sq = 0.0f;
  #pragma unroll 4
  for (int c = lane; c < H; c += 128) {
    const float k = __bfloat162float(key[c]);
    const float q = __bfloat162float(query[c]);
    k_sq = fmaf(k, k, k_sq);
    q_sq = fmaf(q, q, q_sq);
  }
  ple_sum_warp(k_sq, sums[0]);
  ple_sum_warp(q_sq, sums[1]);
  __syncthreads();
  const float ks = ple_rms_scale(ple_sum_head(sums[0]), eps);
  const float qs = ple_rms_scale(ple_sum_head(sums[1]), eps);

  float dot = 0.0f;
  #pragma unroll 4
  for (int c = lane; c < H; c += 128) {
    const float k = bf16_round(__bfloat162float(key[c]) * ks * (1.0f + __bfloat162float(nk[c])));
    const float q = bf16_round(__bfloat162float(query[c]) * qs * (1.0f + __bfloat162float(nq[c])));
    dot += bf16_round(k * q);
  }
  ple_sum_warp(dot, sums[2]);
  __syncthreads();
#if ROUTER_H == 2560
  constexpr float kSqrtH = 0x1.94c584p+5f;  // sqrtf(2560.0f)
#elif ROUTER_H == 2048
  constexpr float kSqrtH = 0x1.6a09e6p+5f;  // sqrtf(2048.0f)
#else
  const float kSqrtH = sqrtf(static_cast<float>(ROUTER_H));
#endif
  const float d = bf16_round(triton_div(bf16_round(ple_sum_head(sums[2])), kSqrtH));
  const float abs_d = fmaxf(fabsf(d), 1e-6f);
  float magnitude;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(magnitude) : "f"(abs_d));
  const float sign = (d > 0.0f) ? 1.0f : (d < 0.0f) ? -1.0f : 0.0f;
  const float gate = bf16_round(triton_sigmoid(sign * bf16_round(magnitude)));

  float g_sq = 0.0f;
  #pragma unroll 4
  for (int c = lane; c < H; c += 128) {
    const __nv_bfloat16 g = __float2bfloat16_rn(gate * __bfloat162float(value[c]));
    gated[c] = g;
    const float f = __bfloat162float(g);
    g_sq = fmaf(f, f, g_sq);
  }
  ple_sum_warp(g_sq, sums[3]);
  __syncthreads();
  const float gs = ple_rms_scale(ple_sum_head(sums[3]), eps);
  #pragma unroll 4
  for (int c = lane * 4; c < H; c += 512) {
    const uint2 v = *reinterpret_cast<const uint2*>(value + c);
    const uint2 w = *reinterpret_cast<const uint2*>(ncw + c);
    const float2 a = unpack_bf16_pair(v.x), b = unpack_bf16_pair(v.y);
    const float2 wa = unpack_bf16_pair(w.x), wb = unpack_bf16_pair(w.y);
    *reinterpret_cast<uint2*>(normed + c) = make_uint2(
        pack_bf16_pair(bf16_round(gate * a.x) * gs * (1.0f + wa.x),
                       bf16_round(gate * a.y) * gs * (1.0f + wa.y)),
        pack_bf16_pair(bf16_round(gate * b.x) * gs * (1.0f + wb.x),
                       bf16_round(gate * b.y) * gs * (1.0f + wb.y)));
  }
}

extern "C" __global__ __launch_bounds__(128) void ple_short_conv_decode_k8_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ state_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    const __nv_bfloat16* __restrict__ residual_ptr,
    const __nv_bfloat16* outer_residual_ptr,
    __nv_bfloat16* out_ptr,
    __nv_bfloat16* __restrict__ history_ptr,
    const int32_t* __restrict__ state_indices_ptr,
    const int32_t* __restrict__ token_request_ptr,
    const int32_t* __restrict__ query_start_ptr,
    int32_t snapshot_stride) {
  constexpr int C = ROUTER_PLE_C;
  constexpr int WINDOW = 9;
  const int r = blockIdx.x;
  const int c = blockIdx.y * 512 + threadIdx.x * 4;
  const int begin = query_start_ptr[r], end = query_start_ptr[r + 1];
  const int64_t slot = state_indices_ptr[r];
  if (slot <= 0 || begin >= end || end - begin > snapshot_stride ||
      token_request_ptr[begin] != r) return;

  // Four channel-major windows occupy 72 bytes, so adjacent lanes are 8-byte aligned.
  alignas(8) __nv_bfloat16 history[4 * WINDOW];
  const auto* init = state_ptr + (slot * C + c) * WINDOW;
  const auto* init_vec = reinterpret_cast<const uint2*>(init);
  #pragma unroll
  for (int i = 0; i < WINDOW; ++i) {
    reinterpret_cast<uint2*>(history)[i] = init_vec[i];
  }
  const uint4 wa = reinterpret_cast<const uint4*>(w_ptr)[c / 2];
  const uint4 wb = reinterpret_cast<const uint4*>(w_ptr)[c / 2 + 1];
  const uint32_t w01[] = {wa.x, wa.z, wb.x, wb.z};
  const uint32_t w23[] = {wa.y, wa.w, wb.y, wb.w};

  for (int t = begin; t < end; ++t) {
    const int64_t row = static_cast<int64_t>(t) * C + c;
    const uint2 in = *reinterpret_cast<const uint2*>(x_ptr + row);
    const uint2 res = *reinterpret_cast<const uint2*>(residual_ptr + row);
    const uint2 outer = *reinterpret_cast<const uint2*>(outer_residual_ptr + row);
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(&in);
    const __nv_bfloat16* residual = reinterpret_cast<const __nv_bfloat16*>(&res);
    const __nv_bfloat16* original = reinterpret_cast<const __nv_bfloat16*>(&outer);
    float output[4];
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      const float2 a = unpack_bf16_pair(w01[ch]), b = unpack_bf16_pair(w23[ch]);
      float acc = fmaf(a.x, __bfloat162float(history[ch * WINDOW + 0]), 0.0f);
      acc = fmaf(a.y, __bfloat162float(history[ch * WINDOW + 3]), acc);
      acc = fmaf(b.x, __bfloat162float(history[ch * WINDOW + 6]), acc);
      acc = fmaf(b.y, __bfloat162float(x[ch]), acc);
      const float conv = bf16_round(acc);
      const float silu = bf16_round(conv * triton_sigmoid(conv));
      output[ch] = __bfloat162float(original[ch]) +
                   bf16_round(__bfloat162float(residual[ch]) + silu);
      #pragma unroll
      for (int i = 0; i < WINDOW - 1; ++i) history[ch * WINDOW + i] = history[ch * WINDOW + i + 1];
      history[ch * WINDOW + WINDOW - 1] = x[ch];
    }
    *reinterpret_cast<uint2*>(out_ptr + row) = make_uint2(
        pack_bf16_pair(output[0], output[1]), pack_bf16_pair(output[2], output[3]));

    auto* snap = history_ptr + (((slot - 1) * snapshot_stride + t - begin) * C + c) * WINDOW;
    #pragma unroll
    for (int i = 0; i < WINDOW; ++i) {
      reinterpret_cast<uint2*>(snap)[i] = reinterpret_cast<const uint2*>(history)[i];
    }
  }
}
