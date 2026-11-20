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
