// SPDX-License-Identifier: Apache-2.0
// Raw SM80 CUDA MoE support kernels for Inkling-2-Mini (Unit I4):
// - router_sigmoid_top8_bf16_cuda / router_sigmoid_top8_f32_cuda:
//     1 warp/token, 4 warps/CTA, 0 smem; E=128 (4 experts/lane), FP32 sigmoid,
//     biased top-8 selection (lower-index tie-break), unbiased renorm * route_scale.
// - softcapped_swiglu_interleaved_cuda:
//     Reads interleaved BF16 [rows, 2 * inter] ([g0, u0, g1, u1, ...]), computes
//     FP32 (tanh(g/gc)*gc) * sigmoid(g) * (tanh(u/uc)*uc) -> BF16 [rows, inter].
// - moe_reduce_top8_bf16_cuda:
//     Deterministic rank-0..7 FP32 reduction of [tokens, 8, hidden] (optional
//     FP32 topk_weights multiply when apply_weights != 0) -> BF16 [tokens, hidden].

#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

namespace {

__device__ inline float load_router_logit(const __nv_bfloat16* row, int idx) {
  return __bfloat162float(row[idx]);
}

__device__ inline float load_router_logit(const float* row, int idx) {
  return row[idx];
}

template <typename LogitT>
__device__ inline void router_sigmoid_top8_impl(
    const LogitT* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    float route_scale,
    int32_t logits_stride,
    int32_t tokens) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int token = static_cast<int>(blockIdx.x) * 4 + warp_id;
  if (token >= tokens) {
    return;
  }

  const LogitT* row =
      logits + static_cast<int64_t>(token) * static_cast<int64_t>(logits_stride);

  float scores[4];
  float biased[4];
  uint32_t bad_local = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = (i << 5) + lane;
    const float x = load_router_logit(row, e);
    const float b = bias[e];
    if (!isfinite(x) || !isfinite(b)) {
      bad_local = 1u;
    }
    const float s = 1.0f / (1.0f + expf(-x));
    const float sb = s + b;
    if (!isfinite(s) || !isfinite(sb)) {
      bad_local = 1u;
    }
    scores[i] = s;
    biased[i] = sb;
  }

  // Guard NaN and +/-Inf inputs: never write OOB expert IDs or fabricate finite
  // weights; emit safe in-bounds IDs 0..7 and propagate quiet NaN weights.
  if (__any_sync(0xffffffffu, bad_local != 0u) || !isfinite(route_scale)) {
    if (lane < 8) {
      const int64_t out_idx = static_cast<int64_t>(token) * 8 + lane;
      ids[out_idx] = lane;
      weights[out_idx] = __int_as_float(0x7fc00000);
    }
    return;
  }

  uint32_t selected_mask = 0u;
  float selected_score_sum = 0.0f;
  int32_t my_id = 0;
  float my_score = 0.0f;
  bool invalid_pick = false;

#pragma unroll
  for (int rank = 0; rank < 8; ++rank) {
    float best_val = -INFINITY;
    int32_t best_idx = 128;
    float best_score = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (((selected_mask >> i) & 1u) == 0u) {
        const float v = biased[i];
        const int32_t idx = lane + (i << 5);
        if (v > best_val || (v == best_val && idx < best_idx)) {
          best_val = v;
          best_idx = idx;
          best_score = scores[i];
        }
      }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float other_val = __shfl_xor_sync(0xffffffffu, best_val, offset);
      const int32_t other_idx = __shfl_xor_sync(0xffffffffu, best_idx, offset);
      const float other_score = __shfl_xor_sync(0xffffffffu, best_score, offset);
      if (other_val > best_val ||
          (other_val == best_val && other_idx < best_idx)) {
        best_val = other_val;
        best_idx = other_idx;
        best_score = other_score;
      }
    }

    if (best_idx < 0 || best_idx >= 128) {
      invalid_pick = true;
    } else if ((best_idx & 31) == lane) {
      selected_mask |= (1u << (best_idx >> 5));
    }
    selected_score_sum += best_score;
    if (lane == rank) {
      my_id = best_idx;
      my_score = best_score;
    }
  }

  if (lane < 8) {
    const int64_t out_idx = static_cast<int64_t>(token) * 8 + lane;
    const float denom = selected_score_sum + 1e-20f;
    if (invalid_pick || !isfinite(denom) || !(denom > 0.0f)) {
      ids[out_idx] = lane;
      weights[out_idx] = __int_as_float(0x7fc00000);
    } else {
      ids[out_idx] = my_id;
      weights[out_idx] = (my_score / denom) * route_scale;
    }
  }
}

__device__ inline float softcapped_swiglu_scalar(
    float gate, float up, float gate_cap, float up_cap) {
  const float g_cap = tanhf(gate / gate_cap) * gate_cap;
  const float sig = 1.0f / (1.0f + expf(-gate));
  const float u_cap = tanhf(up / up_cap) * up_cap;
  return (g_cap * sig) * u_cap;
}

}  // namespace

// Grid: (cdiv(tokens, 4), 1, 1), Block: (128, 1, 1), 0 smem.
extern "C" __global__ void router_sigmoid_top8_bf16_cuda(
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    float route_scale,
    int32_t logits_stride,
    int32_t tokens) {
  router_sigmoid_top8_impl(logits, bias, ids, weights, route_scale,
                           logits_stride, tokens);
}

// Grid: (cdiv(tokens, 4), 1, 1), Block: (128, 1, 1), 0 smem.
extern "C" __global__ void router_sigmoid_top8_f32_cuda(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    float route_scale,
    int32_t logits_stride,
    int32_t tokens) {
  router_sigmoid_top8_impl(logits, bias, ids, weights, route_scale,
                           logits_stride, tokens);
}

// Reads interleaved BF16 [rows, 2 * inter] where row[2*i] = gate, row[2*i+1] = up.
// Computes FP32 SoftcappedSwiGLU -> BF16 [rows, inter].
// Grid: (rows, cdiv(inter, 256), 1), Block: (128, 1, 1), 0 smem.
extern "C" __global__ void softcapped_swiglu_interleaved_cuda(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t inter,
    float gate_cap,
    float up_cap) {
  const int row = static_cast<int>(blockIdx.x);
  const int pair_col =
      static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
      static_cast<int>(threadIdx.x);
  if (row >= rows) {
    return;
  }

  const int64_t row_out_base =
      static_cast<int64_t>(row) * static_cast<int64_t>(inter);
  const int64_t row_in_base = row_out_base * 2;
  const __nv_bfloat162* x2 =
      reinterpret_cast<const __nv_bfloat162*>(x + row_in_base);

  if ((inter & 1) == 0) {
    const int half_inter = inter >> 1;
    if (pair_col >= half_inter) {
      return;
    }
    const float2 p0 = __bfloat1622float2(x2[pair_col * 2 + 0]);
    const float2 p1 = __bfloat1622float2(x2[pair_col * 2 + 1]);
    const float y0 = softcapped_swiglu_scalar(p0.x, p0.y, gate_cap, up_cap);
    const float y1 = softcapped_swiglu_scalar(p1.x, p1.y, gate_cap, up_cap);
    __nv_bfloat162* out2 =
        reinterpret_cast<__nv_bfloat162*>(out + row_out_base);
    out2[pair_col] =
        __halves2bfloat162(__float2bfloat16_rn(y0), __float2bfloat16_rn(y1));
  } else {
    const int col0 = pair_col * 2;
    if (col0 >= inter) {
      return;
    }
    const float2 p0 = __bfloat1622float2(x2[col0]);
    out[row_out_base + col0] = __float2bfloat16_rn(
        softcapped_swiglu_scalar(p0.x, p0.y, gate_cap, up_cap));
    if (col0 + 1 < inter) {
      const float2 p1 = __bfloat1622float2(x2[col0 + 1]);
      out[row_out_base + col0 + 1] = __float2bfloat16_rn(
          softcapped_swiglu_scalar(p1.x, p1.y, gate_cap, up_cap));
    }
  }
}

// Deterministic FP32 reduction of [tokens, 8, hidden] -> BF16 [tokens, hidden]
// in exact rank order 0..7. When apply_weights != 0, multiplies each rank by
// topk_weights[token * 8 + rank] in FP32 before accumulation; when apply_weights == 0,
// topk_weights is not dereferenced (Marlin w2 already applied mul_topk_weights=1).
// Grid: (tokens, cdiv(hidden, 256), 1), Block: (128, 1, 1), 0 smem.
extern "C" __global__ void moe_reduce_top8_bf16_cuda(
    const __nv_bfloat16* __restrict__ partial,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out,
    int32_t tokens,
    int32_t hidden,
    int32_t apply_weights) {
  const int token = static_cast<int>(blockIdx.x);
  const int pair_col =
      static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
      static_cast<int>(threadIdx.x);
  if (token >= tokens) {
    return;
  }

  if ((hidden & 1) == 0) {
    const int half_h = hidden >> 1;
    if (pair_col >= half_h) {
      return;
    }
    const __nv_bfloat162* partial2 =
        reinterpret_cast<const __nv_bfloat162*>(partial);
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(out);
    const int64_t base_pair =
        static_cast<int64_t>(token) * 8 * half_h + pair_col;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (apply_weights) {
      const float* w_row = topk_weights + static_cast<int64_t>(token) * 8;
#pragma unroll
      for (int rank = 0; rank < 8; ++rank) {
        const float w = w_row[rank];
        const float2 f = __bfloat1622float2(
            partial2[base_pair + static_cast<int64_t>(rank) * half_h]);
        acc0 += f.x * w;
        acc1 += f.y * w;
      }
    } else {
#pragma unroll
      for (int rank = 0; rank < 8; ++rank) {
        const float2 f = __bfloat1622float2(
            partial2[base_pair + static_cast<int64_t>(rank) * half_h]);
        acc0 += f.x;
        acc1 += f.y;
      }
    }
    out2[static_cast<int64_t>(token) * half_h + pair_col] =
        __halves2bfloat162(__float2bfloat16_rn(acc0),
                           __float2bfloat16_rn(acc1));
  } else {
    const int col0 = pair_col * 2;
    if (col0 >= hidden) {
      return;
    }
    const int64_t base =
        static_cast<int64_t>(token) * 8 * static_cast<int64_t>(hidden) + col0;
    const float* w_row =
        apply_weights ? (topk_weights + static_cast<int64_t>(token) * 8) : nullptr;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const bool has1 = (col0 + 1 < hidden);
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
      const int64_t idx = base + static_cast<int64_t>(rank) * hidden;
      const float w = apply_weights ? w_row[rank] : 1.0f;
      acc0 += __bfloat162float(partial[idx]) * w;
      if (has1) {
        acc1 += __bfloat162float(partial[idx + 1]) * w;
      }
    }
    const int64_t out_base =
        static_cast<int64_t>(token) * static_cast<int64_t>(hidden) + col0;
    out[out_base] = __float2bfloat16_rn(acc0);
    if (has1) {
      out[out_base + 1] = __float2bfloat16_rn(acc1);
    }
  }
}
