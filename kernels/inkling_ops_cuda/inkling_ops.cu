// SPDX-License-Identifier: Apache-2.0
// SM80 CUDA kernels for Inkling-2-Mini & DSpark (Unit I6):
// - AttentionResidual (1, 3, or 4 queries; up to 15 blocks + partial; fixed eps=1e-6)
// - MessageGate (split cuBLASLt helpers: dual_rmsnorm_concat_bf16 + message_gate_apply,
//   plus single-launch small-M message_gate_fused)
// - RMSNorm & residual/cast utility helpers (rmsnorm_f32_to_bf16, rmsnorm_bf16_to_bf16,
//   bf16_to_f32, residual_add_f32_to_bf16)
// - Static & Dynamic K=4 short convolutions with speculative snapshot windows + O(1) commit
// - DSpark drafter helpers (dflare_mix_norm, fused_add_rmsnorm_bf16, silu_mul_bf16,
//   dspark_markov_rnn_step, dspark_add_bias_softcap_bf16)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int ATTN_RES_MAX_STATES = 16;
constexpr int ATTN_RES_MAX_QUERIES = 4;
constexpr int MSG_GATE_MAX_H = 4096;
constexpr int MSG_GATE_MAX_RANK = 128;
constexpr int FAST_H_ELEMS = 9; // 9 * 256 = 2304 (Inkling-2-Mini H)
constexpr int FAST_H_MAX = FAST_H_ELEMS * THREADS;

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
  return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  if (x >= 0.0f) {
    return 1.0f / (1.0f + expf(-x));
  }
  const float e = expf(x);
  return e / (1.0f + e);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem_warp) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;

  val = warp_reduce_sum(val);
  if (lane_id == 0) {
    smem_warp[warp_id] = val;
  }
  __syncthreads();

  if (warp_id == 0) {
    float wv = (lane_id < WARPS) ? smem_warp[lane_id] : 0.0f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      wv += __shfl_xor_sync(0xFFFFFFFFu, wv, offset);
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
// 1. AttentionResidual (language.py:80-85, fixed eps = 1e-6f)
//    Grid: (M, 1, 1), Block: (256, 1, 1), Static smem: 612 B.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(THREADS) attn_residual_cuda(
    const float* __restrict__ blocks_ptr,
    const float* __restrict__ partial_ptr,
    const float* __restrict__ queries_ptr,
    float* __restrict__ out_ptr,
    int32_t M,
    int32_t H,
    int32_t num_blocks,
    int32_t num_queries,
    int32_t normalize_values) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (token >= M || H <= 0 || num_blocks < 0 || num_blocks >= ATTN_RES_MAX_STATES ||
      num_queries <= 0 || num_queries > ATTN_RES_MAX_QUERIES) {
    return;
  }

  const int num_states = num_blocks + 1;
  const float inv_h = 1.0f / static_cast<float>(H);
  const float inv_sqrt_h = rsqrtf(static_cast<float>(H));

  __shared__ float smem_reduce[WARPS + 1];
  __shared__ float smem_inv_rms[ATTN_RES_MAX_STATES];
  __shared__ float smem_scores[ATTN_RES_MAX_QUERIES][ATTN_RES_MAX_STATES];
  __shared__ float smem_weights[ATTN_RES_MAX_QUERIES][ATTN_RES_MAX_STATES];

  // Pass 1: for each state s, compute RMSNorm inverse scale and unnormalized dot(state, query[q]).
  for (int s = 0; s < num_states; ++s) {
    const float* st_ptr =
        (s < num_blocks)
            ? (blocks_ptr + (static_cast<int64_t>(s) * static_cast<int64_t>(M) + token) * H)
            : (partial_ptr + static_cast<int64_t>(token) * H);

    float local_sq = 0.0f;
    float local_dots[ATTN_RES_MAX_QUERIES];
#pragma unroll
    for (int q = 0; q < ATTN_RES_MAX_QUERIES; ++q) {
      local_dots[q] = 0.0f;
    }

    for (int d = tid; d < H; d += THREADS) {
      const float v = st_ptr[d];
      local_sq += v * v;
#pragma unroll
      for (int q = 0; q < ATTN_RES_MAX_QUERIES; ++q) {
        if (q < num_queries) {
          local_dots[q] += v * queries_ptr[static_cast<int64_t>(q) * H + d];
        }
      }
    }

    const float total_sq = block_reduce_sum(local_sq, smem_reduce);
    const float inv_rms = rsqrtf(total_sq * inv_h + 1e-6f);
    if (tid == 0) {
      smem_inv_rms[s] = inv_rms;
    }

#pragma unroll
    for (int q = 0; q < ATTN_RES_MAX_QUERIES; ++q) {
      if (q < num_queries) {
        const float total_dot = block_reduce_sum(local_dots[q], smem_reduce);
        if (tid == 0) {
          smem_scores[q][s] = (total_dot * inv_rms) * inv_sqrt_h;
        }
      }
    }
  }
  __syncthreads();

  // Softmax across states for each query (1 thread per query).
  if (tid < num_queries) {
    const int q = tid;
    float max_s = smem_scores[q][0];
    for (int s = 1; s < num_states; ++s) {
      max_s = fmaxf(max_s, smem_scores[q][s]);
    }
    float sum_e = 0.0f;
    for (int s = 0; s < num_states; ++s) {
      const float e = expf(smem_scores[q][s] - max_s);
      smem_weights[q][s] = e;
      sum_e += e;
    }
    const float inv_sum = 1.0f / sum_e;
    for (int s = 0; s < num_states; ++s) {
      smem_weights[q][s] *= inv_sum;
    }
  }
  __syncthreads();

  // Pass 2: weighted sum across states -> out[q, token, d] ([num_queries, M, H]),
  // matching blocks_ptr's [num_blocks, M, H] layout so out_ptr + q * M * H is a
  // zero-copy contiguous [M, H] tensor for every downstream consumer.
  for (int d = tid; d < H; d += THREADS) {
    float acc[ATTN_RES_MAX_QUERIES];
#pragma unroll
    for (int q = 0; q < ATTN_RES_MAX_QUERIES; ++q) {
      acc[q] = 0.0f;
    }

    for (int s = 0; s < num_states; ++s) {
      const float* st_ptr =
          (s < num_blocks)
              ? (blocks_ptr + (static_cast<int64_t>(s) * static_cast<int64_t>(M) + token) * H)
              : (partial_ptr + static_cast<int64_t>(token) * H);
      float v = st_ptr[d];
      if (normalize_values != 0) {
        v *= smem_inv_rms[s];
      }
#pragma unroll
      for (int q = 0; q < ATTN_RES_MAX_QUERIES; ++q) {
        if (q < num_queries) {
          acc[q] += smem_weights[q][s] * v;
        }
      }
    }

#pragma unroll
    for (int q = 0; q < ATTN_RES_MAX_QUERIES; ++q) {
      if (q < num_queries) {
        out_ptr[(static_cast<int64_t>(q) * static_cast<int64_t>(M) + token) * H + d] = acc[q];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. MessageGate helpers & fused small-M path (language.py:551-561)
// ---------------------------------------------------------------------------

// Dual no-gamma RMSNorm + concat: [M, H] f32 + [M, H] f32 -> [M, 2*H] bf16.
// Grid: (M, 1, 1), Block: (256, 1, 1), Static smem: 36 B.
extern "C" __global__ void __launch_bounds__(THREADS) dual_rmsnorm_concat_bf16_cuda(
    const float* __restrict__ hidden_ptr,
    const float* __restrict__ message_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t M,
    int32_t H,
    float eps) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (token >= M || H <= 0) {
    return;
  }

  const float* h_row = hidden_ptr + static_cast<int64_t>(token) * H;
  const float* m_row = message_ptr + static_cast<int64_t>(token) * H;
  __nv_bfloat16* out_row = out_ptr + static_cast<int64_t>(token) * (2 * H);

  __shared__ float smem_reduce[WARPS + 1];

  float sq_h = 0.0f;
  float sq_m = 0.0f;
  for (int d = tid; d < H; d += THREADS) {
    const float hv = h_row[d];
    const float mv = m_row[d];
    sq_h += hv * hv;
    sq_m += mv * mv;
  }

  const float inv_h_dim = 1.0f / static_cast<float>(H);
  const float inv_rms_h = rsqrtf(block_reduce_sum(sq_h, smem_reduce) * inv_h_dim + eps);
  const float inv_rms_m = rsqrtf(block_reduce_sum(sq_m, smem_reduce) * inv_h_dim + eps);

  for (int d = tid; d < H; d += THREADS) {
    out_row[d] = f32_to_bf16(h_row[d] * inv_rms_h);
    out_row[H + d] = f32_to_bf16(m_row[d] * inv_rms_m);
  }
}

// Elementwise MessageGate apply after cuBLASLt forget_proj / gain_proj GEMMs.
// Grid: (M, cdiv(H, 256), 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) message_gate_apply_cuda(
    const float* __restrict__ hidden_ptr,
    const float* __restrict__ message_ptr,
    const float* __restrict__ forget_pre_ptr,
    const float* __restrict__ gain_pre_ptr,
    float* __restrict__ out_ptr,
    int32_t M,
    int32_t H) {
  const int token = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(blockIdx.y) * THREADS + static_cast<int>(threadIdx.x);
  if (token >= M || d >= H) {
    return;
  }
  const int64_t idx = static_cast<int64_t>(token) * H + d;
  const float forget = tanhf(forget_pre_ptr[idx]);
  const float gain = tanhf(gain_pre_ptr[idx]);
  out_ptr[idx] = (1.0f - forget) * hidden_ptr[idx] + gain * message_ptr[idx];
}

// Single-launch fused MessageGate for small-M decode/verify (M = 1..8).
// Grid: (M, 1, 1), Block: (256, 1, 1), Static smem: 16,932 B (~16.5 KiB).
extern "C" __global__ void __launch_bounds__(THREADS) message_gate_fused_cuda(
    const float* __restrict__ hidden_ptr,
    const float* __restrict__ message_ptr,
    const __nv_bfloat16* __restrict__ down_w_ptr,
    const __nv_bfloat16* __restrict__ forget_w_ptr,
    const __nv_bfloat16* __restrict__ gain_w_ptr,
    float* __restrict__ out_ptr,
    int32_t M,
    int32_t H,
    int32_t rank,
    float eps) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  if (token >= M || H <= 0 || rank <= 0 || rank > MSG_GATE_MAX_RANK) {
    return;
  }

  const float* h_row = hidden_ptr + static_cast<int64_t>(token) * H;
  const float* m_row = message_ptr + static_cast<int64_t>(token) * H;
  float* out_row = out_ptr + static_cast<int64_t>(token) * H;

  __shared__ float smem_reduce[WARPS + 1];
  __shared__ float smem_gate[MSG_GATE_MAX_RANK];
  __shared__ __nv_bfloat16 smem_cat[2 * MSG_GATE_MAX_H];

  float sq_h = 0.0f;
  float sq_m = 0.0f;
  for (int d = tid; d < H; d += THREADS) {
    const float hv = h_row[d];
    const float mv = m_row[d];
    sq_h += hv * hv;
    sq_m += mv * mv;
  }
  const float inv_h_dim = 1.0f / static_cast<float>(H);
  const float inv_rms_h = rsqrtf(block_reduce_sum(sq_h, smem_reduce) * inv_h_dim + eps);
  const float inv_rms_m = rsqrtf(block_reduce_sum(sq_m, smem_reduce) * inv_h_dim + eps);

  const bool use_smem_cat = (H <= MSG_GATE_MAX_H);
  if (use_smem_cat) {
    for (int d = tid; d < H; d += THREADS) {
      smem_cat[d] = f32_to_bf16(h_row[d] * inv_rms_h);
      smem_cat[H + d] = f32_to_bf16(m_row[d] * inv_rms_m);
    }
    __syncthreads();
  }

  // Stage 1: gate = bf16(cat @ down_w.T), 1 warp per output rank row.
  const int64_t two_h = static_cast<int64_t>(2) * H;
  for (int r = warp_id; r < rank; r += WARPS) {
    const __nv_bfloat16* w_row = down_w_ptr + static_cast<int64_t>(r) * two_h;
    float acc = 0.0f;
    if (use_smem_cat) {
      for (int j = lane_id; j < 2 * H; j += 32) {
        acc += bf16_to_f32(smem_cat[j]) * bf16_to_f32(w_row[j]);
      }
    } else {
      for (int d = lane_id; d < H; d += 32) {
        const float hn = bf16_to_f32(f32_to_bf16(h_row[d] * inv_rms_h));
        const float mn = bf16_to_f32(f32_to_bf16(m_row[d] * inv_rms_m));
        acc += hn * bf16_to_f32(w_row[d]) + mn * bf16_to_f32(w_row[H + d]);
      }
    }
    acc = warp_reduce_sum(acc);
    if (lane_id == 0) {
      smem_gate[r] = bf16_to_f32(f32_to_bf16(acc));
    }
  }
  __syncthreads();

  // Stage 2: forget/gain GEMV (1 warp per hidden channel d, coalesced over rank).
  for (int d = warp_id; d < H; d += WARPS) {
    const __nv_bfloat16* fw = forget_w_ptr + static_cast<int64_t>(d) * rank;
    const __nv_bfloat16* gw = gain_w_ptr + static_cast<int64_t>(d) * rank;
    float f_acc = 0.0f;
    float g_acc = 0.0f;
    for (int r = lane_id; r < rank; r += 32) {
      const float gv = smem_gate[r];
      f_acc += gv * bf16_to_f32(fw[r]);
      g_acc += gv * bf16_to_f32(gw[r]);
    }
    f_acc = warp_reduce_sum(f_acc);
    g_acc = warp_reduce_sum(g_acc);
    if (lane_id == 0) {
      out_row[d] = (1.0f - tanhf(f_acc)) * h_row[d] + tanhf(g_acc) * m_row[d];
    }
  }
}

// ---------------------------------------------------------------------------
// 3. RMSNorm & Residual / Cast Utility Kernels for Inkling2Executor
// ---------------------------------------------------------------------------

// FP32 input + BF16 gamma -> BF16 output.
// Grid: (M, 1, 1), Block: (256, 1, 1), Static smem: 36 B.
extern "C" __global__ void __launch_bounds__(THREADS) rmsnorm_f32_to_bf16_cuda(
    const float* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t M,
    int32_t H,
    float eps) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (token >= M || H <= 0) {
    return;
  }

  const float* x_row = x_ptr + static_cast<int64_t>(token) * H;
  __nv_bfloat16* out_row = out_ptr + static_cast<int64_t>(token) * H;
  __shared__ float smem_reduce[WARPS + 1];

  if (H <= FAST_H_MAX) {
    float vals[FAST_H_ELEMS];
    float local_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      const float v = (d < H) ? x_row[d] : 0.0f;
      vals[i] = v;
      local_sq += v * v;
    }
    const float inv_rms =
        rsqrtf(block_reduce_sum(local_sq, smem_reduce) / static_cast<float>(H) + eps);
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      if (d < H) {
        out_row[d] = f32_to_bf16((vals[i] * inv_rms) * bf16_to_f32(w_ptr[d]));
      }
    }
  } else {
    float local_sq = 0.0f;
    for (int d = tid; d < H; d += THREADS) {
      const float v = x_row[d];
      local_sq += v * v;
    }
    const float inv_rms =
        rsqrtf(block_reduce_sum(local_sq, smem_reduce) / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += THREADS) {
      out_row[d] = f32_to_bf16((x_row[d] * inv_rms) * bf16_to_f32(w_ptr[d]));
    }
  }
}

// BF16 input + BF16 gamma -> BF16 output.
// Grid: (M, 1, 1), Block: (256, 1, 1), Static smem: 36 B.
extern "C" __global__ void __launch_bounds__(THREADS) rmsnorm_bf16_to_bf16_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t M,
    int32_t H,
    float eps) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (token >= M || H <= 0) {
    return;
  }

  const __nv_bfloat16* x_row = x_ptr + static_cast<int64_t>(token) * H;
  __nv_bfloat16* out_row = out_ptr + static_cast<int64_t>(token) * H;
  __shared__ float smem_reduce[WARPS + 1];

  if (H <= FAST_H_MAX) {
    float vals[FAST_H_ELEMS];
    float local_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      const float v = (d < H) ? bf16_to_f32(x_row[d]) : 0.0f;
      vals[i] = v;
      local_sq += v * v;
    }
    const float inv_rms =
        rsqrtf(block_reduce_sum(local_sq, smem_reduce) / static_cast<float>(H) + eps);
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      if (d < H) {
        out_row[d] = f32_to_bf16((vals[i] * inv_rms) * bf16_to_f32(w_ptr[d]));
      }
    }
  } else {
    float local_sq = 0.0f;
    for (int d = tid; d < H; d += THREADS) {
      const float v = bf16_to_f32(x_row[d]);
      local_sq += v * v;
    }
    const float inv_rms =
        rsqrtf(block_reduce_sum(local_sq, smem_reduce) / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += THREADS) {
      out_row[d] = f32_to_bf16((bf16_to_f32(x_row[d]) * inv_rms) * bf16_to_f32(w_ptr[d]));
    }
  }
}

// Elementwise BF16 -> FP32 cast.
// Grid: (cdiv(N, 256), 1, 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) bf16_to_f32_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    float* __restrict__ out_ptr,
    int32_t N) {
  const int idx = static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx < N) {
    out_ptr[idx] = bf16_to_f32(x_ptr[idx]);
  }
}

// Elementwise FP32 residual add -> BF16 output.
// Grid: (cdiv(N, 256), 1, 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) residual_add_f32_to_bf16_cuda(
    const float* __restrict__ a_ptr,
    const float* __restrict__ b_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t N) {
  const int idx = static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx < N) {
    out_ptr[idx] = f32_to_bf16(a_ptr[idx] + b_ptr[idx]);
  }
}

// ---------------------------------------------------------------------------
// 4. Static & Dynamic K=4 Short Convolutions + O(1) Speculative Commit
//    (language.py:173-240, reference_inkling2.py:758-824, 1206-1210)
// ---------------------------------------------------------------------------

// Static K=4 depthwise causal short convolution, batched over request slots.
// weight: [C, 4] BF16 (j=0 -> t-3, j=3 -> t).
// state:  [max_slots, 3, C] FP32 (idx 0 = t-3, idx 2 = t-1).
// window: [max_slots, window_stride, C] FP32 (populated when record_window != 0).
// Grid: (B, cdiv(C, 256), 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) static_sconv4_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ weight_ptr,
    float* __restrict__ state_ptr,
    float* __restrict__ window_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ seq_starts_ptr,
    int32_t B,
    int32_t C,
    int32_t window_stride,
    int32_t record_window) {
  const int b = static_cast<int>(blockIdx.x);
  const int c = static_cast<int>(blockIdx.y) * THREADS + static_cast<int>(threadIdx.x);
  if (b >= B || c >= C) {
    return;
  }

  const int32_t slot = slot_ids_ptr[b];
  const int32_t tok_start = seq_starts_ptr[b];
  const int32_t tok_end = seq_starts_ptr[b + 1];
  const int32_t len = tok_end - tok_start;
  if (slot < 0 || len <= 0) {
    return;
  }

  float* st_base = state_ptr + static_cast<int64_t>(slot) * 3 * C;
  float h0 = st_base[0 * C + c];
  float h1 = st_base[1 * C + c];
  float h2 = st_base[2 * C + c];

  float* win_base = nullptr;
  if (record_window != 0) {
    win_base = window_ptr + static_cast<int64_t>(slot) * window_stride * C;
    if (window_stride >= 3) {
      win_base[0 * C + c] = h0;
      win_base[1 * C + c] = h1;
      win_base[2 * C + c] = h2;
    }
  }

  const __nv_bfloat16* w_row = weight_ptr + static_cast<int64_t>(c) * 4;
  const float w0 = bf16_to_f32(w_row[0]);
  const float w1 = bf16_to_f32(w_row[1]);
  const float w2 = bf16_to_f32(w_row[2]);
  const float w3 = bf16_to_f32(w_row[3]);
  const float inv_scale = rsqrtf(5.0f);

  for (int t = 0; t < len; ++t) {
    const int64_t tok = static_cast<int64_t>(tok_start + t);
    const float xt = bf16_to_f32(x_ptr[tok * C + c]);
    if (record_window != 0 && (3 + t) < window_stride) {
      win_base[static_cast<int64_t>(3 + t) * C + c] = xt;
    }
    const float conv = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
    out_ptr[tok * C + c] = f32_to_bf16((conv + xt) * inv_scale);
    h0 = h1;
    h1 = h2;
    h2 = xt;
  }

  st_base[0 * C + c] = h0;
  st_base[1 * C + c] = h1;
  st_base[2 * C + c] = h2;
}

// Dynamic K=4 depthwise causal short convolution, batched over request slots.
// static_w: [4, C] BF16 (lag=0 -> t, lag=1 -> t-1, lag=2 -> t-2, lag=3 -> t-3).
// dynamic:  [M, num_kv_heads, 4] BF16 (from weight_proj(dynamic_input)).
// state:    [max_slots, 3, C] FP32 (idx 0 = t-3, idx 2 = t-1).
// window:   [max_slots, window_stride, C] FP32 (populated when record_window != 0).
// Grid: (B, cdiv(C, 256), 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) dynamic_sconv4_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ static_w_ptr,
    const __nv_bfloat16* __restrict__ dynamic_ptr,
    float* __restrict__ state_ptr,
    float* __restrict__ window_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ seq_starts_ptr,
    int32_t B,
    int32_t C,
    int32_t head_dim,
    int32_t window_stride,
    int32_t record_window) {
  const int b = static_cast<int>(blockIdx.x);
  const int c = static_cast<int>(blockIdx.y) * THREADS + static_cast<int>(threadIdx.x);
  if (b >= B || c >= C || head_dim <= 0 || (C % head_dim) != 0) {
    return;
  }

  const int32_t slot = slot_ids_ptr[b];
  const int32_t tok_start = seq_starts_ptr[b];
  const int32_t tok_end = seq_starts_ptr[b + 1];
  const int32_t len = tok_end - tok_start;
  if (slot < 0 || len <= 0) {
    return;
  }

  const int num_kv_heads = C / head_dim;
  const int kv_head = c / head_dim;

  float* st_base = state_ptr + static_cast<int64_t>(slot) * 3 * C;
  float h0 = st_base[0 * C + c]; // t - 3
  float h1 = st_base[1 * C + c]; // t - 2
  float h2 = st_base[2 * C + c]; // t - 1

  float* win_base = nullptr;
  if (record_window != 0) {
    win_base = window_ptr + static_cast<int64_t>(slot) * window_stride * C;
    if (window_stride >= 3) {
      win_base[0 * C + c] = h0;
      win_base[1 * C + c] = h1;
      win_base[2 * C + c] = h2;
    }
  }

  const float sw0 = bf16_to_f32(static_w_ptr[0 * C + c]); // lag = 0 (t)
  const float sw1 = bf16_to_f32(static_w_ptr[1 * C + c]); // lag = 1 (t - 1)
  const float sw2 = bf16_to_f32(static_w_ptr[2 * C + c]); // lag = 2 (t - 2)
  const float sw3 = bf16_to_f32(static_w_ptr[3 * C + c]); // lag = 3 (t - 3)
  const float inv_scale = rsqrtf(9.0f);

  for (int t = 0; t < len; ++t) {
    const int64_t tok = static_cast<int64_t>(tok_start + t);
    const float xt = bf16_to_f32(x_ptr[tok * C + c]);
    if (record_window != 0 && (3 + t) < window_stride) {
      win_base[static_cast<int64_t>(3 + t) * C + c] = xt;
    }
    const __nv_bfloat16* dyn =
        dynamic_ptr + (tok * static_cast<int64_t>(num_kv_heads) + kv_head) * 4;
    const float d0 = bf16_to_f32(dyn[0]);
    const float d1 = bf16_to_f32(dyn[1]);
    const float d2 = bf16_to_f32(dyn[2]);
    const float d3 = bf16_to_f32(dyn[3]);

    // Exact lag order matching language.py:236-238 (lag = 0, 1, 2, 3).
    const float conv =
        xt * (sw0 + d0) + h2 * (sw1 + d1) + h1 * (sw2 + d2) + h0 * (sw3 + d3);
    out_ptr[tok * C + c] = f32_to_bf16((conv + xt) * inv_scale);
    h0 = h1;
    h1 = h2;
    h2 = xt;
  }

  st_base[0 * C + c] = h0;
  st_base[1 * C + c] = h1;
  st_base[2 * C + c] = h2;
}

// O(1) speculative rollback/commit for static or dynamic sconv4.
// Copies window[slot, keep .. keep+3, c] -> state[slot, 0..3, c] where keep = accepted + 1.
// Grid: (B, cdiv(C, 256), 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) sconv4_commit_cuda(
    const float* __restrict__ window_ptr,
    float* __restrict__ state_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ accepted_ptr,
    int32_t B,
    int32_t C,
    int32_t window_stride) {
  const int b = static_cast<int>(blockIdx.x);
  const int c = static_cast<int>(blockIdx.y) * THREADS + static_cast<int>(threadIdx.x);
  if (b >= B || c >= C) {
    return;
  }

  const int32_t slot = slot_ids_ptr[b];
  const int32_t acc = accepted_ptr[b];
  if (slot < 0 || acc < 0) {
    return;
  }
  const int32_t keep = acc + 1;
  if (keep + 3 > window_stride) {
    return;
  }

  const float* win_base = window_ptr + static_cast<int64_t>(slot) * window_stride * C;
  float* st_base = state_ptr + static_cast<int64_t>(slot) * 3 * C;
  st_base[0 * C + c] = win_base[static_cast<int64_t>(keep + 0) * C + c];
  st_base[1 * C + c] = win_base[static_cast<int64_t>(keep + 1) * C + c];
  st_base[2 * C + c] = win_base[static_cast<int64_t>(keep + 2) * C + c];
}

// ---------------------------------------------------------------------------
// 5. DSpark Drafter Utility Kernels (dspark.py)
// ---------------------------------------------------------------------------

// DFlare 4-tap softmax mix + RMSNorm -> BF16 (dspark.py:246-256).
// taps: [M, 4, H] BF16, fuse_w: [4, 4] BF16, norm_w: [H] BF16 -> out: [M, H] BF16.
// Grid: (M, 1, 1), Block: (256, 1, 1), Static smem: 36 B.
extern "C" __global__ void __launch_bounds__(THREADS) dflare_mix_norm_cuda(
    const __nv_bfloat16* __restrict__ taps_ptr,
    const __nv_bfloat16* __restrict__ fuse_w_ptr,
    const __nv_bfloat16* __restrict__ norm_w_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t M,
    int32_t H,
    int32_t row_idx,
    float eps) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (token >= M || H <= 0 || row_idx < 0) {
    return;
  }

  float fw[4];
  float fw_max = -INFINITY;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    fw[i] = bf16_to_f32(fuse_w_ptr[row_idx * 4 + i]);
    fw_max = fmaxf(fw_max, fw[i]);
  }
  float fw_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    fw[i] = expf(fw[i] - fw_max);
    fw_sum += fw[i];
  }
  float alpha[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    alpha[i] = bf16_to_f32(f32_to_bf16(fw[i] / fw_sum));
  }

  const __nv_bfloat16* tok_taps = taps_ptr + static_cast<int64_t>(token) * 4 * H;
  __nv_bfloat16* out_row = out_ptr + static_cast<int64_t>(token) * H;
  __shared__ float smem_reduce[WARPS + 1];

  if (H <= FAST_H_MAX) {
    float vals[FAST_H_ELEMS];
    float local_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      float mixed = 0.0f;
      if (d < H) {
        mixed = bf16_to_f32(tok_taps[0 * H + d]) * alpha[0] +
                bf16_to_f32(tok_taps[1 * H + d]) * alpha[1] +
                bf16_to_f32(tok_taps[2 * H + d]) * alpha[2] +
                bf16_to_f32(tok_taps[3 * H + d]) * alpha[3];
      }
      vals[i] = mixed;
      local_sq += mixed * mixed;
    }
    const float inv_rms =
        rsqrtf(block_reduce_sum(local_sq, smem_reduce) / static_cast<float>(H) + eps);
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      if (d < H) {
        out_row[d] = f32_to_bf16((vals[i] * inv_rms) * bf16_to_f32(norm_w_ptr[d]));
      }
    }
  } else {
    float local_sq = 0.0f;
    for (int d = tid; d < H; d += THREADS) {
      const float mixed = bf16_to_f32(tok_taps[0 * H + d]) * alpha[0] +
                          bf16_to_f32(tok_taps[1 * H + d]) * alpha[1] +
                          bf16_to_f32(tok_taps[2 * H + d]) * alpha[2] +
                          bf16_to_f32(tok_taps[3 * H + d]) * alpha[3];
      local_sq += mixed * mixed;
    }
    const float inv_rms =
        rsqrtf(block_reduce_sum(local_sq, smem_reduce) / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += THREADS) {
      const float mixed = bf16_to_f32(tok_taps[0 * H + d]) * alpha[0] +
                          bf16_to_f32(tok_taps[1 * H + d]) * alpha[1] +
                          bf16_to_f32(tok_taps[2 * H + d]) * alpha[2] +
                          bf16_to_f32(tok_taps[3 * H + d]) * alpha[3];
      out_row[d] = f32_to_bf16((mixed * inv_rms) * bf16_to_f32(norm_w_ptr[d]));
    }
  }
}

// Fused residual add + RMSNorm normalizing the unrounded FP32 sum (dspark.py:116-126).
// Writes res_out = bf16(summed) and norm_out = bf16(rms_norm(summed, w, eps)).
// Safe when res_out_ptr == res_ptr.
// Grid: (M, 1, 1), Block: (256, 1, 1), Static smem: 36 B.
extern "C" __global__ void __launch_bounds__(THREADS) fused_add_rmsnorm_bf16_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* res_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* res_out_ptr,
    __nv_bfloat16* __restrict__ norm_out_ptr,
    int32_t M,
    int32_t H,
    int32_t has_residual,
    float eps) {
  const int token = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (token >= M || H <= 0) {
    return;
  }

  const __nv_bfloat16* x_row = x_ptr + static_cast<int64_t>(token) * H;
  const __nv_bfloat16* r_row =
      (has_residual != 0) ? (res_ptr + static_cast<int64_t>(token) * H) : nullptr;
  __nv_bfloat16* res_out_row = res_out_ptr + static_cast<int64_t>(token) * H;
  __nv_bfloat16* norm_out_row = norm_out_ptr + static_cast<int64_t>(token) * H;
  __shared__ float smem_reduce[WARPS + 1];

  if (H <= FAST_H_MAX) {
    float vals[FAST_H_ELEMS];
    float local_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      float s = 0.0f;
      if (d < H) {
        s = bf16_to_f32(x_row[d]) + ((has_residual != 0) ? bf16_to_f32(r_row[d]) : 0.0f);
        res_out_row[d] = f32_to_bf16(s);
      }
      vals[i] = s;
      local_sq += s * s;
    }
    const float inv_rms =
        rsqrtf(block_reduce_sum(local_sq, smem_reduce) / static_cast<float>(H) + eps);
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      if (d < H) {
        norm_out_row[d] = f32_to_bf16((vals[i] * inv_rms) * bf16_to_f32(w_ptr[d]));
      }
    }
  } else {
    float local_sq = 0.0f;
    for (int d = tid; d < H; d += THREADS) {
      const float s =
          bf16_to_f32(x_row[d]) + ((has_residual != 0) ? bf16_to_f32(r_row[d]) : 0.0f);
      local_sq += s * s;
    }
    const float inv_rms =
        rsqrtf(block_reduce_sum(local_sq, smem_reduce) / static_cast<float>(H) + eps);
    for (int d = tid; d < H; d += THREADS) {
      const float s =
          bf16_to_f32(x_row[d]) + ((has_residual != 0) ? bf16_to_f32(r_row[d]) : 0.0f);
      res_out_row[d] = f32_to_bf16(s);
      norm_out_row[d] = f32_to_bf16((s * inv_rms) * bf16_to_f32(w_ptr[d]));
    }
  }
}

// Elementwise SiLU(gate) * up -> BF16 for DSpark dense MLP (intermediate_size = 9216).
// Grid: (cdiv(N, 256), 1, 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) silu_mul_bf16_cuda(
    const __nv_bfloat16* __restrict__ gate_ptr,
    const __nv_bfloat16* __restrict__ up_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t N) {
  const int idx = static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx < N) {
    const float g = bf16_to_f32(gate_ptr[idx]);
    const float u = bf16_to_f32(up_ptr[idx]);
    out_ptr[idx] = f32_to_bf16((g * sigmoid_f32(g)) * u);
  }
}

// One step of DSpark MarkovHead RNN (dspark.py:184-188, rank = 256).
// state_in: [B, rank] BF16, raw: [B, 3*rank] BF16 -> state_out, latent_out: [B, rank] BF16.
// Safe when state_out_ptr == state_in_ptr.
// Grid: (B, cdiv(rank, 256), 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) dspark_markov_rnn_step_cuda(
    const __nv_bfloat16* state_in_ptr,
    const __nv_bfloat16* __restrict__ raw_ptr,
    __nv_bfloat16* state_out_ptr,
    __nv_bfloat16* __restrict__ latent_out_ptr,
    int32_t B,
    int32_t rank) {
  const int b = static_cast<int>(blockIdx.x);
  const int r = static_cast<int>(blockIdx.y) * THREADS + static_cast<int>(threadIdx.x);
  if (b >= B || r >= rank) {
    return;
  }

  const int64_t sr_idx = static_cast<int64_t>(b) * rank + r;
  const int64_t raw_base = static_cast<int64_t>(b) * (3 * rank);

  const float s_prev = bf16_to_f32(state_in_ptr[sr_idx]);
  const float g_raw = bf16_to_f32(raw_ptr[raw_base + r]);
  const float c_raw = bf16_to_f32(raw_ptr[raw_base + rank + r]);
  const float o_raw = bf16_to_f32(raw_ptr[raw_base + 2 * rank + r]);

  const float gate = bf16_to_f32(f32_to_bf16(sigmoid_f32(g_raw)));
  const float cand = bf16_to_f32(f32_to_bf16(tanhf(c_raw)));
  const float one_minus_gate = bf16_to_f32(f32_to_bf16(1.0f - gate));
  const float term1 = bf16_to_f32(f32_to_bf16(gate * s_prev));
  const float term2 = bf16_to_f32(f32_to_bf16(one_minus_gate * cand));

  state_out_ptr[sr_idx] = f32_to_bf16(term1 + term2);
  latent_out_ptr[sr_idx] = f32_to_bf16(tanhf(o_raw));
}

// DSpark logits add + softcap over active unpadded vocabulary (dspark.py:422-428).
// Computes out = bf16(cap * tanhf(bf16(base + bias) / cap)) for v in 0..V_active.
// Grid: (B, cdiv(V_active, 256), 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) dspark_add_bias_softcap_bf16_cuda(
    const __nv_bfloat16* __restrict__ base_ptr,
    const __nv_bfloat16* __restrict__ bias_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int32_t B,
    int32_t V_stride,
    int32_t V_active,
    float cap) {
  const int b = static_cast<int>(blockIdx.x);
  const int v = static_cast<int>(blockIdx.y) * THREADS + static_cast<int>(threadIdx.x);
  if (b >= B || v >= V_active || V_stride < V_active) {
    return;
  }
  const int64_t idx = static_cast<int64_t>(b) * V_stride + v;
  const __nv_bfloat16 sum_bf16 =
      f32_to_bf16(bf16_to_f32(base_ptr[idx]) + bf16_to_f32(bias_ptr[idx]));
  if (cap > 0.0f) {
    out_ptr[idx] = f32_to_bf16(cap * tanhf(bf16_to_f32(sum_bf16) / cap));
  } else {
    out_ptr[idx] = sum_bf16;
  }
}

// ---------------------------------------------------------------------------
// 6. Inkling2Executor Speed Levers (Unit IK3):
//    - unpack_qrsg_bf16_cuda / unpack_kv_bf16_cuda (L2-resident uint4 unpack)
//    - message_gate_apply_fg_cuda (zero-unpack packed [M, 2*H] FP32 apply)
//    - static_sconv4_epilogue_cuda (fused sconv4 + BF16/FP32 residual epilogue)
// ---------------------------------------------------------------------------

// Splits packed [M, q_dim + r_dim + s_dim + g_dim] BF16 -> separate [M, q_dim],
// [M, r_dim], [M, s_dim], [M, g_dim] BF16 buffers in one L2-resident pass.
// Inkling-2-Mini: 3072 + 384 + 24 + 3072 = 6552 (every slice is 8-BF16 / 16-byte aligned).
// Grid: (M, cdiv(q_dim + r_dim + s_dim + g_dim, 2048), 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) unpack_qrsg_bf16_cuda(
    const __nv_bfloat16* __restrict__ packed_ptr,
    __nv_bfloat16* __restrict__ q_out_ptr,
    __nv_bfloat16* __restrict__ r_out_ptr,
    __nv_bfloat16* __restrict__ sink_out_ptr,
    __nv_bfloat16* __restrict__ gate_out_ptr,
    int32_t M,
    int32_t q_dim,
    int32_t r_dim,
    int32_t s_dim,
    int32_t g_dim) {
  const int token = static_cast<int>(blockIdx.x);
  const int vec_idx = static_cast<int>(blockIdx.y) * THREADS + static_cast<int>(threadIdx.x);
  if (token >= M || q_dim <= 0 || r_dim <= 0 || s_dim <= 0 || g_dim <= 0) {
    return;
  }

  const int32_t qr_dim = q_dim + r_dim;
  const int32_t qrs_dim = qr_dim + s_dim;
  const int32_t total_dim = qrs_dim + g_dim;
  const bool aligned16 =
      (((q_dim | r_dim | s_dim | g_dim) & 7) == 0) &&
      (((reinterpret_cast<uintptr_t>(packed_ptr) |
         reinterpret_cast<uintptr_t>(q_out_ptr) |
         reinterpret_cast<uintptr_t>(r_out_ptr) |
         reinterpret_cast<uintptr_t>(sink_out_ptr) |
         reinterpret_cast<uintptr_t>(gate_out_ptr)) &
        15u) == 0u);

  if (aligned16) {
    const int total_v = total_dim >> 3;
    if (vec_idx >= total_v) {
      return;
    }
    const int q_v = q_dim >> 3;
    const int r_v = r_dim >> 3;
    const int s_v = s_dim >> 3;
    const int g_v = g_dim >> 3;
    const int qr_v = q_v + r_v;
    const int qrs_v = qr_v + s_v;
    const int64_t tok = static_cast<int64_t>(token);
    const uint4 val = reinterpret_cast<const uint4*>(packed_ptr)[tok * total_v + vec_idx];
    if (vec_idx < q_v) {
      reinterpret_cast<uint4*>(q_out_ptr)[tok * q_v + vec_idx] = val;
    } else if (vec_idx < qr_v) {
      reinterpret_cast<uint4*>(r_out_ptr)[tok * r_v + (vec_idx - q_v)] = val;
    } else if (vec_idx < qrs_v) {
      reinterpret_cast<uint4*>(sink_out_ptr)[tok * s_v + (vec_idx - qr_v)] = val;
    } else {
      reinterpret_cast<uint4*>(gate_out_ptr)[tok * g_v + (vec_idx - qrs_v)] = val;
    }
    return;
  }

  const int base = vec_idx * 8;
  if (base >= total_dim) {
    return;
  }
  const int64_t tok = static_cast<int64_t>(token);
  const __nv_bfloat16* src = packed_ptr + tok * total_dim;
  __nv_bfloat16* q_row = q_out_ptr + tok * q_dim;
  __nv_bfloat16* r_row = r_out_ptr + tok * r_dim;
  __nv_bfloat16* s_row = sink_out_ptr + tok * s_dim;
  __nv_bfloat16* g_row = gate_out_ptr + tok * g_dim;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = base + i;
    if (col < total_dim) {
      const __nv_bfloat16 v = src[col];
      if (col < q_dim) {
        q_row[col] = v;
      } else if (col < qr_dim) {
        r_row[col - q_dim] = v;
      } else if (col < qrs_dim) {
        s_row[col - qr_dim] = v;
      } else {
        g_row[col - qrs_dim] = v;
      }
    }
  }
}

// Splits packed [M, k_dim + v_dim] BF16 -> separate [M, k_dim] and [M, v_dim] BF16 buffers.
// Inkling-2-Mini: 1024 + 1024 = 2048 (1 CTA per token with 128-bit uint4 loads/stores).
// Grid: (M, cdiv(k_dim + v_dim, 2048), 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) unpack_kv_bf16_cuda(
    const __nv_bfloat16* __restrict__ packed_kv_ptr,
    __nv_bfloat16* __restrict__ k_out_ptr,
    __nv_bfloat16* __restrict__ v_out_ptr,
    int32_t M,
    int32_t k_dim,
    int32_t v_dim) {
  const int token = static_cast<int>(blockIdx.x);
  const int vec_idx = static_cast<int>(blockIdx.y) * THREADS + static_cast<int>(threadIdx.x);
  if (token >= M || k_dim <= 0 || v_dim <= 0) {
    return;
  }

  const int32_t total_dim = k_dim + v_dim;
  const bool aligned16 =
      (((k_dim | v_dim) & 7) == 0) &&
      (((reinterpret_cast<uintptr_t>(packed_kv_ptr) |
         reinterpret_cast<uintptr_t>(k_out_ptr) |
         reinterpret_cast<uintptr_t>(v_out_ptr)) &
        15u) == 0u);

  if (aligned16) {
    const int total_v = total_dim >> 3;
    if (vec_idx >= total_v) {
      return;
    }
    const int k_v = k_dim >> 3;
    const int v_v = v_dim >> 3;
    const int64_t tok = static_cast<int64_t>(token);
    const uint4 val = reinterpret_cast<const uint4*>(packed_kv_ptr)[tok * total_v + vec_idx];
    if (vec_idx < k_v) {
      reinterpret_cast<uint4*>(k_out_ptr)[tok * k_v + vec_idx] = val;
    } else {
      reinterpret_cast<uint4*>(v_out_ptr)[tok * v_v + (vec_idx - k_v)] = val;
    }
    return;
  }

  const int base = vec_idx * 8;
  if (base >= total_dim) {
    return;
  }
  const int64_t tok = static_cast<int64_t>(token);
  const __nv_bfloat16* src = packed_kv_ptr + tok * total_dim;
  __nv_bfloat16* k_row = k_out_ptr + tok * k_dim;
  __nv_bfloat16* v_row = v_out_ptr + tok * v_dim;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = base + i;
    if (col < total_dim) {
      const __nv_bfloat16 v = src[col];
      if (col < k_dim) {
        k_row[col] = v;
      } else {
        v_row[col - k_dim] = v;
      }
    }
  }
}

// Elementwise MessageGate apply reading packed [M, 2*H] FP32 [forget, gain] pre-activations
// directly with zero unpack copy. Bit-exact identical to `message_gate_apply_cuda`.
// Grid: (M, cdiv(H, 256), 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) message_gate_apply_fg_cuda(
    const float* __restrict__ hidden_ptr,
    const float* __restrict__ message_ptr,
    const float* __restrict__ fg_pre_ptr,
    float* __restrict__ out_ptr,
    int32_t M,
    int32_t H) {
  const int token = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(blockIdx.y) * THREADS + static_cast<int>(threadIdx.x);
  if (token >= M || d >= H || H <= 0) {
    return;
  }
  const int64_t idx = static_cast<int64_t>(token) * H + d;
  const int64_t fg_base = static_cast<int64_t>(token) * (2 * static_cast<int64_t>(H)) + d;
  const float forget = tanhf(fg_pre_ptr[fg_base]);
  const float gain = tanhf(fg_pre_ptr[fg_base + H]);
  out_ptr[idx] = (1.0f - forget) * hidden_ptr[idx] + gain * message_ptr[idx];
}

// Static K=4 depthwise causal short convolution with fused BF16/FP32 residual epilogue.
// Preserves exact `static_sconv4_cuda` state, `sconv4_commit_cuda` rollback windows, and
// bit-exact BF16/FP32 rounding across all three modes:
//   mode 1 (block-boundary attn_sconv): residual_out = f32(y_bf16)
//   mode 2 (non-boundary attn_sconv):   residual_out = residual_in + f32(y_bf16)
//   mode 3 (mlp_sconv):                 xb = bf16(residual_in + f32(y_bf16));
//                                       x_bf16_out = xb; residual_out = f32(xb)
// Grid: (B, cdiv(C, 256), 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) static_sconv4_epilogue_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ weight_ptr,
    float* __restrict__ state_ptr,
    float* __restrict__ window_ptr,
    const float* __restrict__ residual_in_ptr,
    float* __restrict__ residual_out_ptr,
    __nv_bfloat16* __restrict__ x_bf16_out_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ seq_starts_ptr,
    int32_t B,
    int32_t C,
    int32_t window_stride,
    int32_t record_window,
    int32_t epilogue_mode) {
  const int b = static_cast<int>(blockIdx.x);
  const int c = static_cast<int>(blockIdx.y) * THREADS + static_cast<int>(threadIdx.x);
  if (b >= B || c >= C || epilogue_mode < 1 || epilogue_mode > 3) {
    return;
  }

  const int32_t slot = slot_ids_ptr[b];
  const int32_t tok_start = seq_starts_ptr[b];
  const int32_t tok_end = seq_starts_ptr[b + 1];
  const int32_t len = tok_end - tok_start;
  if (slot < 0 || len <= 0) {
    return;
  }

  float* st_base = state_ptr + static_cast<int64_t>(slot) * 3 * C;
  float h0 = st_base[0 * C + c];
  float h1 = st_base[1 * C + c];
  float h2 = st_base[2 * C + c];

  float* win_base = nullptr;
  if (record_window != 0) {
    win_base = window_ptr + static_cast<int64_t>(slot) * window_stride * C;
    if (window_stride >= 3) {
      win_base[0 * C + c] = h0;
      win_base[1 * C + c] = h1;
      win_base[2 * C + c] = h2;
    }
  }

  const __nv_bfloat16* w_row = weight_ptr + static_cast<int64_t>(c) * 4;
  const float w0 = bf16_to_f32(w_row[0]);
  const float w1 = bf16_to_f32(w_row[1]);
  const float w2 = bf16_to_f32(w_row[2]);
  const float w3 = bf16_to_f32(w_row[3]);
  const float inv_scale = rsqrtf(5.0f);

  for (int t = 0; t < len; ++t) {
    const int64_t tok = static_cast<int64_t>(tok_start + t);
    const int64_t idx = tok * C + c;
    const float xt = bf16_to_f32(x_ptr[idx]);
    if (record_window != 0 && (3 + t) < window_stride) {
      win_base[static_cast<int64_t>(3 + t) * C + c] = xt;
    }
    const float conv = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
    const __nv_bfloat16 y_bf16 = f32_to_bf16((conv + xt) * inv_scale);
    const float y_f32 = bf16_to_f32(y_bf16);
    if (epilogue_mode == 1) {
      residual_out_ptr[idx] = y_f32;
    } else if (epilogue_mode == 2) {
      residual_out_ptr[idx] = residual_in_ptr[idx] + y_f32;
    } else {
      const __nv_bfloat16 xb = f32_to_bf16(residual_in_ptr[idx] + y_f32);
      x_bf16_out_ptr[idx] = xb;
      residual_out_ptr[idx] = bf16_to_f32(xb);
    }
    h0 = h1;
    h1 = h2;
    h2 = xt;
  }

  st_base[0 * C + c] = h0;
  st_base[1 * C + c] = h1;
  st_base[2 * C + c] = h2;
}

namespace {
constexpr int QMAX = ATTN_RES_MAX_QUERIES;

template<int States, int PartialStates = States>
struct ResidualStorage {
  float partial[PartialStates][1 + QMAX][WARPS];
  float inv[States];
  float weights[QMAX][States];
  float norm[QMAX][WARPS];
  float out_inv[QMAX];
};

using ResidualScratch = ResidualStorage<ATTN_RES_MAX_STATES>;

__device__ __forceinline__ void save_warp_sum(float v, float* w) {
  const int warp = threadIdx.x >> 5;
  // Bit-reverse warp IDs so adjacent pairs reproduce block_reduce_sum's XOR 4,2,1.
  const int i = ((warp & 1) << 2) | (warp & 2) | (warp >> 2);
  const float sum = warp_reduce_sum(v);
  if ((threadIdx.x & 31) == 0) w[i] = sum;
}

__device__ __forceinline__ float finish_warp_sums(const float* w) {
  return ((w[0] + w[1]) + (w[2] + w[3])) + ((w[4] + w[5]) + (w[6] + w[7]));
}

__device__ __forceinline__ void residual_softmax(float* w, const float* inv, int ns, float scale) {
  float peak = -INFINITY;
#pragma unroll 1
  for (int s = 0; s < ns; ++s) {
    w[s] = (w[s] * inv[s]) * scale;
    peak = fmaxf(peak, w[s]);
  }
  float sum = 0;
#pragma unroll 1
  for (int s = 0; s < ns; ++s) {
    w[s] = expf(w[s] - peak);
    sum += w[s];
  }
  const float inv_sum = 1.0f / sum;
#pragma unroll 1
  for (int s = 0; s < ns; ++s) w[s] *= inv_sum;
}

// `#pragma unroll 1` state loops shrink sm_80 SASS from 146,176 -> 27,904 B (fast) and
// 171,776 -> 44,928 B (fused) and registers from 128 -> 32 / 48 (0 spills), cutting M=1
// 48-visit graphed decode median from 13.84 -> 11.55 ms on A100 SM80 while preserving the
// 3-barrier (fast) and 5-barrier (fused) structure.
template<bool Fused, int FixedNq, bool CompactFallback = false, int PartialStates = ATTN_RES_MAX_STATES>
__device__ __forceinline__ void residual_compact(
    const float* __restrict__ blocks, const float* __restrict__ partial,
    const float* __restrict__ queries, float* __restrict__ out,
    const __nv_bfloat16* __restrict__ gamma, __nv_bfloat16* __restrict__ bfout,
    ResidualStorage<ATTN_RES_MAX_STATES, PartialStates>& sm,
    int M, int H, int nb, int nq_rt, int normalize, float eps) {
  const int tid = static_cast<int>(threadIdx.x);
  const int nq = (FixedNq > 0) ? FixedNq : nq_rt;
  const int ns = nb + 1;
  const int64_t pitch = static_cast<int64_t>(M) * H;

  // v4 reuses its eight-state workspace when the scalar fallback has more states.
#pragma unroll 1
  for (int first = 0; first < ns; first += PartialStates) {
    const int count = PartialStates == ATTN_RES_MAX_STATES || ns - first < PartialStates
        ? ns - first : PartialStates;
#pragma unroll 1
    for (int s = first; s < first + count; ++s) {
      const float* row = (s < nb) ? (blocks + static_cast<int64_t>(s) * pitch) : partial;
      float sq = 0.0f;
      float dots[QMAX] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int d = tid; d < H; d += THREADS) {
        const float v = __ldg(row + d);
        sq += v * v;
        if constexpr (FixedNq > 0) {
#pragma unroll
          for (int q = 0; q < FixedNq; ++q) {
            dots[q] += v * __ldg(queries + static_cast<int64_t>(q) * H + d);
          }
        } else {
#pragma unroll
          for (int q = 0; q < QMAX; ++q) {
            if (q < nq) dots[q] += v * __ldg(queries + static_cast<int64_t>(q) * H + d);
          }
        }
      }
      save_warp_sum(sq, sm.partial[s - first][0]);
      if constexpr (FixedNq > 0) {
#pragma unroll
        for (int q = 0; q < FixedNq; ++q) save_warp_sum(dots[q], sm.partial[s - first][1 + q]);
      } else {
#pragma unroll
        for (int q = 0; q < QMAX; ++q) {
          if (q < nq) save_warp_sum(dots[q], sm.partial[s - first][1 + q]);
        }
      }
    }
    __syncthreads();

    if (tid < count * (1 + nq)) {
      const int s = first + tid % count, metric = tid / count;
      const float total = finish_warp_sums(sm.partial[s - first][metric]);
      if (metric == 0) sm.inv[s] = rsqrtf(total * (1.0f / static_cast<float>(H)) + 1e-6f);
      else sm.weights[metric - 1][s] = total;
    }
    __syncthreads();
    if constexpr (PartialStates == ATTN_RES_MAX_STATES) break;
  }

  if constexpr (CompactFallback) {
    if (tid < nq) residual_softmax(sm.weights[tid], sm.inv, ns, rsqrtf(float(H)));
  } else if (tid < nq) {
    float* w = sm.weights[tid];
    const float scale = rsqrtf(static_cast<float>(H));
    float peak = -INFINITY;
    for (int s = 0; s < ns; ++s) {
      w[s] = (w[s] * sm.inv[s]) * scale;
      peak = fmaxf(peak, w[s]);
    }
    float sum = 0.0f;
    for (int s = 0; s < ns; ++s) {
      w[s] = expf(w[s] - peak);
      sum += w[s];
    }
    const float inv_sum = 1.0f / sum;
    for (int s = 0; s < ns; ++s) w[s] *= inv_sum;
  }
  __syncthreads();

  if constexpr (!Fused) {
    for (int d = tid; d < H; d += THREADS) {
      float acc[QMAX] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
      for (int s = 0; s < ns; ++s) {
        const float* row = (s < nb) ? (blocks + static_cast<int64_t>(s) * pitch) : partial;
        float v = __ldg(row + d);
        if (normalize) v *= sm.inv[s];
        if constexpr (FixedNq > 0) {
#pragma unroll
          for (int q = 0; q < FixedNq; ++q) acc[q] += sm.weights[q][s] * v;
        } else {
#pragma unroll
          for (int q = 0; q < QMAX; ++q) if (q < nq) acc[q] += sm.weights[q][s] * v;
        }
      }
      if constexpr (FixedNq > 0) {
#pragma unroll
        for (int q = 0; q < FixedNq; ++q) out[q * pitch + d] = acc[q];
      } else {
#pragma unroll
        for (int q = 0; q < QMAX; ++q) if (q < nq) out[q * pitch + d] = acc[q];
      }
    }
  } else if constexpr (FixedNq == 1) {
    if (H <= FAST_H_MAX) {
      float vals[FAST_H_ELEMS];
      float sq0 = 0.0f;
#pragma unroll
      for (int i = 0; i < FAST_H_ELEMS; ++i) {
        const int d = i * THREADS + tid;
        float a0 = 0.0f;
        if (d < H) {
#pragma unroll 1
          for (int s = 0; s < ns; ++s) {
            const float* row = (s < nb) ? (blocks + static_cast<int64_t>(s) * pitch) : partial;
            float v = __ldg(row + d);
            if (normalize) v *= sm.inv[s];
            a0 += sm.weights[0][s] * v;
          }
          sq0 += a0 * a0;
        }
        vals[i] = a0;
      }
      save_warp_sum(sq0, sm.norm[0]);
      __syncthreads();
      if (tid == 0) sm.out_inv[0] = rsqrtf(finish_warp_sums(sm.norm[0]) / static_cast<float>(H) + eps);
      __syncthreads();
      const float inv = sm.out_inv[0];
#pragma unroll
      for (int i = 0; i < FAST_H_ELEMS; ++i) {
        const int d = i * THREADS + tid;
        if (d < H) bfout[d] = f32_to_bf16((vals[i] * inv) * bf16_to_f32(gamma[d]));
      }
    } else {
      float sq0 = 0.0f;
      for (int d = tid; d < H; d += THREADS) {
        float a0 = 0.0f;
        for (int s = 0; s < ns; ++s) {
          const float* row = (s < nb) ? (blocks + static_cast<int64_t>(s) * pitch) : partial;
          float v = __ldg(row + d);
          if (normalize) v *= sm.inv[s];
          a0 += sm.weights[0][s] * v;
        }
        sq0 += a0 * a0;
      }
      save_warp_sum(sq0, sm.norm[0]);
      __syncthreads();
      if (tid == 0) sm.out_inv[0] = rsqrtf(finish_warp_sums(sm.norm[0]) / static_cast<float>(H) + eps);
      __syncthreads();
      const float inv = sm.out_inv[0];
      for (int d = tid; d < H; d += THREADS) {
        float a0 = 0.0f;
        for (int s = 0; s < ns; ++s) {
          const float* row = (s < nb) ? (blocks + static_cast<int64_t>(s) * pitch) : partial;
          float v = __ldg(row + d);
          if (normalize) v *= sm.inv[s];
          a0 += sm.weights[0][s] * v;
        }
        bfout[d] = f32_to_bf16((a0 * inv) * bf16_to_f32(gamma[d]));
      }
    }
  } else {
    float sq[QMAX] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int d = tid; d < H; d += THREADS) {
      float acc[QMAX] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
      for (int s = 0; s < ns; ++s) {
        const float* row = (s < nb) ? (blocks + static_cast<int64_t>(s) * pitch) : partial;
        float v = __ldg(row + d);
        if (normalize) v *= sm.inv[s];
#pragma unroll
        for (int q = 0; q < QMAX; ++q) if (q < nq) acc[q] += sm.weights[q][s] * v;
      }
#pragma unroll
      for (int q = 0; q < QMAX; ++q) if (q < nq) sq[q] += acc[q] * acc[q];
    }
#pragma unroll
    for (int q = 0; q < QMAX; ++q) if (q < nq) save_warp_sum(sq[q], sm.norm[q]);
    __syncthreads();
    if (tid < nq) sm.out_inv[tid] = rsqrtf(finish_warp_sums(sm.norm[tid]) / static_cast<float>(H) + eps);
    __syncthreads();
    for (int d = tid; d < H; d += THREADS) {
      float acc[QMAX] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
      for (int s = 0; s < ns; ++s) {
        const float* row = (s < nb) ? (blocks + static_cast<int64_t>(s) * pitch) : partial;
        float v = __ldg(row + d);
        if (normalize) v *= sm.inv[s];
#pragma unroll
        for (int q = 0; q < QMAX; ++q) if (q < nq) acc[q] += sm.weights[q][s] * v;
      }
#pragma unroll
      for (int q = 0; q < QMAX; ++q) {
        if (q < nq) {
          bfout[q * pitch + d] = f32_to_bf16(
              (acc[q] * sm.out_inv[q]) * bf16_to_f32(gamma[static_cast<int64_t>(q) * H + d]));
        }
      }
    }
  }
}

template<bool Fused, bool CompactFallback = false, int PartialStates = ATTN_RES_MAX_STATES>
__device__ __forceinline__ void residual_token(
    const float* blocks, const float* partial, const float* queries, float* out,
    const __nv_bfloat16* gamma, __nv_bfloat16* bfout,
    int M, int H, int nb, int nq, int normalize, float eps,
    ResidualStorage<ATTN_RES_MAX_STATES, PartialStates>& sm) {
  const int token = blockIdx.x;
  if (token >= M || H <= 0 || nb < 0 || nb >= ATTN_RES_MAX_STATES || nq <= 0 || nq > QMAX)
    return;
  const int64_t offset = static_cast<int64_t>(token) * H;
  const float* b_tok = nb ? (blocks + offset) : nullptr;
  const float* p_tok = partial + offset;
  if constexpr (Fused) bfout += offset;
  else out += offset;
  if (!CompactFallback && nq == 1) {
    residual_compact<Fused, 1>(b_tok, p_tok, queries, out, gamma, bfout, sm, M, H, nb, 1, normalize, eps);
  } else {
    residual_compact<Fused, 0, CompactFallback>(b_tok, p_tok, queries, out, gamma, bfout, sm, M, H, nb, nq, normalize, eps);
  }
}
} // namespace

extern "C" __global__ void __launch_bounds__(THREADS) attn_residual_fast_cuda(
    const float* __restrict__ blocks_ptr, const float* __restrict__ partial_ptr,
    const float* __restrict__ queries_ptr, float* __restrict__ out_ptr,
    int32_t M, int32_t H, int32_t num_blocks, int32_t num_queries, int32_t normalize_values) {
  __shared__ ResidualScratch sm;
  residual_token<false>(blocks_ptr, partial_ptr, queries_ptr, out_ptr, nullptr, nullptr,
                        M, H, num_blocks, num_queries, normalize_values, 0.0f, sm);
}

extern "C" __global__ void __launch_bounds__(THREADS) attn_residual_rmsnorm_bf16_cuda(
    const float* __restrict__ blocks_ptr, const float* __restrict__ partial_ptr,
    const float* __restrict__ queries_ptr, const __nv_bfloat16* __restrict__ norm_w_ptr,
    __nv_bfloat16* __restrict__ out_bf16_ptr, int32_t M, int32_t H, int32_t num_blocks,
    int32_t num_queries, int32_t normalize_values, float eps) {
  __shared__ ResidualScratch sm;
  residual_token<true>(blocks_ptr, partial_ptr, queries_ptr, nullptr, norm_w_ptr, out_bf16_ptr,
                       M, H, num_blocks, num_queries, normalize_values, eps, sm);
}

namespace {
struct FirTaps {
  float h0, h1, h2, xt;

  __device__ __forceinline__ __nv_bfloat16 static_output(const __nv_bfloat16* w) const {
    const float conv = h0 * bf16_to_f32(w[0]) + h1 * bf16_to_f32(w[1]) +
                       h2 * bf16_to_f32(w[2]) + xt * bf16_to_f32(w[3]);
    return f32_to_bf16((conv + xt) * rsqrtf(5.0f));
  }
};

// All token CTAs see the entry state. Advance it in stream order after the reads.
__device__ __forceinline__ bool load_taps(
    const __nv_bfloat16* x, const float* state, const int32_t* slots,
    const int32_t* starts, int B, int C, int tok, int c, FirTaps& taps) {
  if (c >= C || B <= 0 || tok >= starts[B]) return false;
  int lo = 0, hi = B;
  while (lo + 1 < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (starts[mid] <= tok) lo = mid;
    else hi = mid;
  }
  const int slot = slots[lo], t = tok - starts[lo];
  if (slot < 0 || t < 0) return false;
  const float* st = state + static_cast<int64_t>(slot) * 3 * C + c;
  const __nv_bfloat16* cur = x + static_cast<int64_t>(tok) * C + c;
  taps.xt = bf16_to_f32(*cur);
  taps.h2 = t >= 1 ? bf16_to_f32(cur[-C]) : st[2LL * C];
  taps.h1 = t >= 2 ? bf16_to_f32(cur[-2LL * C]) : st[(1LL + t) * C];
  taps.h0 = t >= 3 ? bf16_to_f32(cur[-3LL * C]) : st[static_cast<int64_t>(t) * C];
  return true;
}
} // namespace

extern "C" __global__ void __launch_bounds__(THREADS) static_sconv4_par_cuda(
    const __nv_bfloat16* __restrict__ x_ptr, const __nv_bfloat16* __restrict__ weight_ptr,
    const float* __restrict__ state_ptr, __nv_bfloat16* __restrict__ out_ptr,
    const int32_t* __restrict__ slot_ids_ptr, const int32_t* __restrict__ seq_starts_ptr,
    int32_t B, int32_t C) {
  const int tok = blockIdx.x, c = blockIdx.y * THREADS + threadIdx.x;
  FirTaps taps;
  if (!load_taps(x_ptr, state_ptr, slot_ids_ptr, seq_starts_ptr, B, C, tok, c, taps)) return;
  out_ptr[static_cast<int64_t>(tok) * C + c] = taps.static_output(weight_ptr + 4LL * c);
}

extern "C" __global__ void __launch_bounds__(THREADS) static_sconv4_epilogue_par_cuda(
    const __nv_bfloat16* __restrict__ x_ptr, const __nv_bfloat16* __restrict__ weight_ptr,
    const float* __restrict__ state_ptr, const float* residual_in_ptr, float* residual_out_ptr,
    __nv_bfloat16* __restrict__ x_bf16_out_ptr, const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ seq_starts_ptr, int32_t B, int32_t C, int32_t epilogue_mode) {
  const int tok = blockIdx.x, c = blockIdx.y * THREADS + threadIdx.x;
  FirTaps taps;
  if (epilogue_mode < 1 || epilogue_mode > 3 ||
      !load_taps(x_ptr, state_ptr, slot_ids_ptr, seq_starts_ptr, B, C, tok, c, taps)) return;
  const int64_t idx = static_cast<int64_t>(tok) * C + c;
  float y = bf16_to_f32(taps.static_output(weight_ptr + 4LL * c));
  if (epilogue_mode != 1) y = residual_in_ptr[idx] + y;
  if (epilogue_mode == 3) {
    const __nv_bfloat16 xb = f32_to_bf16(y);
    x_bf16_out_ptr[idx] = xb;
    y = bf16_to_f32(xb);
  }
  residual_out_ptr[idx] = y;
}

extern "C" __global__ void __launch_bounds__(THREADS) dynamic_sconv4_par_cuda(
    const __nv_bfloat16* __restrict__ x_ptr, const __nv_bfloat16* __restrict__ static_w_ptr,
    const __nv_bfloat16* __restrict__ dynamic_ptr, const float* __restrict__ state_ptr,
    __nv_bfloat16* __restrict__ out_ptr, const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ seq_starts_ptr, int32_t B, int32_t C, int32_t head_dim) {
  const int tok = blockIdx.x, c = blockIdx.y * THREADS + threadIdx.x;
  FirTaps taps;
  if (head_dim <= 0 || C % head_dim != 0 ||
      !load_taps(x_ptr, state_ptr, slot_ids_ptr, seq_starts_ptr, B, C, tok, c, taps)) return;
  const __nv_bfloat16* dyn = dynamic_ptr +
      (static_cast<int64_t>(tok) * (C / head_dim) + c / head_dim) * 4;
  float w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    w[i] = bf16_to_f32(static_w_ptr[static_cast<int64_t>(i) * C + c]) + bf16_to_f32(dyn[i]);
  const float conv = taps.xt * w[0] + taps.h2 * w[1] + taps.h1 * w[2] + taps.h0 * w[3];
  out_ptr[static_cast<int64_t>(tok) * C + c] = f32_to_bf16((conv + taps.xt) * rsqrtf(9.0f));
}

// Active items (len > 0 && slot >= 0) must use distinct slots in a launch.
// Inkling2Executor::run_step_impl enforces this before staging.
namespace {
__device__ __forceinline__ void advance_channel(int b, int c, const __nv_bfloat16* x_ptr,
    float* state_ptr, const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr, int B, int C) {
  if (b >= B || c >= C) return;
  const int end = seq_starts_ptr[b + 1], len = end - seq_starts_ptr[b], slot = slot_ids_ptr[b];
  if (len <= 0 || slot < 0) return;
  float* st = state_ptr + static_cast<int64_t>(slot) * 3 * C + c;
  const __nv_bfloat16* last = x_ptr + static_cast<int64_t>(end - 1) * C + c;
  const float h0 = len >= 3 ? bf16_to_f32(last[-2LL * C]) : st[static_cast<int64_t>(len) * C];
  const float h1 = len >= 2 ? bf16_to_f32(last[-C]) : st[2LL * C];
  st[0] = h0;
  st[C] = h1;
  st[2LL * C] = bf16_to_f32(*last);
}
} // namespace

extern "C" __global__ void __launch_bounds__(THREADS) sconv4_advance_state_cuda(
    const __nv_bfloat16* __restrict__ x_ptr, float* __restrict__ state_ptr,
    const int32_t* __restrict__ slot_ids_ptr, const int32_t* __restrict__ seq_starts_ptr,
    int32_t B, int32_t C) {
  advance_channel(blockIdx.x, blockIdx.y * THREADS + threadIdx.x, x_ptr, state_ptr,
                  slot_ids_ptr, seq_starts_ptr, B, C);
}

extern "C" __global__ void __launch_bounds__(THREADS) sconv4_commit_batched_cuda(
    const uint8_t* __restrict__ pool_ptrs_bytes, const int32_t* __restrict__ pool_channels_ptr,
    const int32_t* __restrict__ slot_ids_ptr, const int32_t* __restrict__ accepted_ptr,
    int32_t B, int32_t num_pools, int32_t window_stride) {
  const int b = blockIdx.x, c = blockIdx.y * THREADS + threadIdx.x, p = blockIdx.z;
  if (b >= B || p >= num_pools) return;
  const int C = pool_channels_ptr[p], slot = slot_ids_ptr[b], acc = accepted_ptr[b];
  const int64_t keep = static_cast<int64_t>(acc) + 1;
  if (c >= C || slot < 0 || acc < 0 || keep + 3 > window_stride) return;
  const uint64_t* table = reinterpret_cast<const uint64_t*>(pool_ptrs_bytes);
  const float* src = reinterpret_cast<const float*>(table[2 * p]) +
      (static_cast<int64_t>(slot) * window_stride + keep) * C + c;
  float* dst = reinterpret_cast<float*>(table[2 * p + 1]) + static_cast<int64_t>(slot) * 3 * C + c;
#pragma unroll
  for (int i = 0; i < 3; ++i) dst[static_cast<int64_t>(i) * C] = src[static_cast<int64_t>(i) * C];
}

extern "C" __global__ void __launch_bounds__(THREADS) dspark_pack_rnn_in_cuda(
    const __nv_bfloat16* __restrict__ state_ptr, const __nv_bfloat16* __restrict__ markov_w1_ptr,
    const int32_t* __restrict__ prev_tokens_ptr, const __nv_bfloat16* __restrict__ final_x_step_ptr,
    __nv_bfloat16* __restrict__ rnn_in_aug_ptr, int32_t B, int32_t rank, int32_t H,
    int32_t rnn_in_aug_stride, int32_t vocab_size) {
  const int b = blockIdx.x, col = blockIdx.y * THREADS + threadIdx.x;
  if (b >= B || col >= 2LL * rank + H || col >= rnn_in_aug_stride) return;
  __nv_bfloat16 value;
  if (col < rank) {
    value = state_ptr[static_cast<int64_t>(b) * rank + col];
  } else if (col < 2LL * rank) {
    const int tok = prev_tokens_ptr[b];
    value = tok >= 0 && tok < vocab_size
        ? markov_w1_ptr[static_cast<int64_t>(tok) * rank + (col - rank)] : f32_to_bf16(0.0f);
  } else {
    value = final_x_step_ptr[static_cast<int64_t>(b) * H + (col - 2LL * rank)];
  }
  rnn_in_aug_ptr[static_cast<int64_t>(b) * rnn_in_aug_stride + col] = value;
}

extern "C" __global__ void __launch_bounds__(THREADS) dspark_markov_rnn_step_aug_cuda(
    const __nv_bfloat16* state_in_ptr, const __nv_bfloat16* __restrict__ raw_ptr,
    __nv_bfloat16* state_out_ptr, __nv_bfloat16* __restrict__ latent_aug_out_ptr,
    int32_t B, int32_t rank, int32_t rank_aug_stride) {
  const int b = blockIdx.x, r = blockIdx.y * THREADS + threadIdx.x;
  if (b >= B || r >= rank_aug_stride) return;
  const int64_t idx = static_cast<int64_t>(b) * rank_aug_stride + r;
  if (r >= rank) {
    latent_aug_out_ptr[idx] = f32_to_bf16(r == rank ? 1.0f : 0.0f);
    return;
  }
  const int64_t sr = static_cast<int64_t>(b) * rank + r;
  const __nv_bfloat16* raw = raw_ptr + static_cast<int64_t>(b) * 3 * rank + r;
  const float prev = bf16_to_f32(state_in_ptr[sr]);
  const float gate = bf16_to_f32(f32_to_bf16(sigmoid_f32(bf16_to_f32(raw[0]))));
  const float cand = bf16_to_f32(f32_to_bf16(tanhf(bf16_to_f32(raw[rank]))));
  const float complement = bf16_to_f32(f32_to_bf16(1.0f - gate));
  const float term1 = bf16_to_f32(f32_to_bf16(gate * prev));
  const float term2 = bf16_to_f32(f32_to_bf16(complement * cand));
  state_out_ptr[sr] = f32_to_bf16(term1 + term2);
  latent_aug_out_ptr[idx] = f32_to_bf16(tanhf(bf16_to_f32(raw[2LL * rank])));
}

namespace {

// Each 32-bit word holds two adjacent K values. A warp reading four words
// from each of eight rows hits a different shared-memory bank in every lane.
__device__ __forceinline__ int gate_word(int row, int pair) {
  return pair ^ ((row & 7) * 4);
}

template <int Rows>
__device__ __forceinline__ void stage_gate_rows(
    uint32_t (&tile)[Rows][32], const __nv_bfloat16* src, int first, int limit) {
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int row = threadIdx.x / 32; row < Rows; row += WARPS) {
    uint32_t bits = 0;
    if (first + row < limit) {
      // A BF16 subview may start on a two-byte boundary.
      const __nv_bfloat16* pair = src + size_t(first + row) * 64 + lane * 2;
      if ((reinterpret_cast<uintptr_t>(src) & 3) == 0) {
        bits = *reinterpret_cast<const uint32_t*>(pair);
      } else {
        bits = uint32_t(__bfloat16_as_ushort(pair[0])) |
               (uint32_t(__bfloat16_as_ushort(pair[1])) << 16);
      }
    }
    tile[row][gate_word(row, lane)] = bits;
  }
}

__device__ __forceinline__ void gate_mma(
    float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#ifdef INKLING_HOST_MMA
  INKLING_HOST_MMA(acc, a0, a1, a2, a3, b0, b1);
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

} // namespace

extern "C" __global__ void __launch_bounds__(THREADS, 4) message_gate_up_apply_tc_cuda(
    const float* hidden_ptr, const float* message_ptr, const __nv_bfloat16* gate_bf16_ptr,
    const __nv_bfloat16* forget_gain_w_ptr, float* out_ptr, int32_t M, int32_t H, int32_t rank) {
  if (rank <= 0 || M <= 0 || H <= 0) return;
  const int m0 = blockIdx.y * 16;
  const int d0 = blockIdx.x * 32;
  const int tid = threadIdx.x;
  __shared__ float pre[2][16][40];

  if (rank == 64) {
    __shared__ uint32_t gate[16][32];
    __shared__ uint32_t weights[2][32][32];
    stage_gate_rows(gate, gate_bf16_ptr, m0, M);
    stage_gate_rows(weights[0], forget_gain_w_ptr, d0, H);
    stage_gate_rows(weights[1], forget_gain_w_ptr + size_t(H) * 64, d0, H);
    __syncthreads();

    const int warp = tid / 32;
    const int lane = tid % 32;
    const int group = lane / 4;
    const int col0 = (warp % 4) * 8;
    const int wrow = col0 + group;
    const auto& w = weights[warp / 4][wrow];
    float acc[4] = {};
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int pair = step * 8 + lane % 4;
      const int a = gate_word(group, pair);
      const int b = gate_word(wrow, pair);
      gate_mma(acc, gate[group][a], gate[group + 8][a],
               gate[group][a ^ 4], gate[group + 8][a ^ 4], w[b], w[b ^ 4]);
    }
    const int col = col0 + 2 * (lane % 4);
    auto& out = pre[warp / 4];
    out[group][col] = acc[0];
    out[group][col + 1] = acc[1];
    out[group + 8][col] = acc[2];
    out[group + 8][col + 1] = acc[3];
    __syncthreads();
  }

  const int col = tid % 32;
  const int d = d0 + col;
  if (d >= H) return;
#pragma unroll
  for (int row = tid / 32; row < 16; row += WARPS) {
    const int m = m0 + row;
    if (m >= M) continue;
    float f = 0.0f, g = 0.0f;
    if (rank == 64) {
      f = pre[0][row][col];
      g = pre[1][row][col];
    } else {
      const __nv_bfloat16* gate = gate_bf16_ptr + size_t(m) * rank;
      const __nv_bfloat16* forget = forget_gain_w_ptr + size_t(d) * rank;
      const __nv_bfloat16* gain = forget + size_t(H) * rank;
      for (int r = 0; r < rank; ++r) {
        const float x = bf16_to_f32(gate[r]);
        f = fmaf(x, bf16_to_f32(forget[r]), f);
        g = fmaf(x, bf16_to_f32(gain[r]), g);
      }
    }
    const size_t idx = size_t(m) * H + d;
    out_ptr[idx] = (1.0f - tanhf(f)) * hidden_ptr[idx] + tanhf(g) * message_ptr[idx];
  }
}

namespace {
constexpr int V2_STATES = 5;
constexpr int ROW4 = FAST_H_MAX / 4;
static_assert(ROW4 == 2 * THREADS + 64);
struct StagedResidual {
  float4 states[V2_STATES][ROW4];
  ResidualStorage<V2_STATES> sm;
};
union ResidualWorkspace {
  StagedResidual staged;
  ResidualScratch fallback;
};
static_assert(sizeof(ResidualWorkspace) <= 47616);

__device__ __forceinline__ void stage_vector(float4* dst, const float4* src) {
#ifdef __CUDA_ARCH__
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
               :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
#else
  *dst = *src;
#endif
}

__device__ __forceinline__ void stage_states(StagedResidual& staged, const float* blocks,
    const float* partial, int M, int nb, int token) {
  const int tid = threadIdx.x;
#pragma unroll 1
  for (int s = 0; s <= nb; ++s) {
    const float* base = s == nb ? partial : blocks + static_cast<int64_t>(s) * M * FAST_H_MAX;
    const auto* row = reinterpret_cast<const float4*>(base) + static_cast<int64_t>(token) * ROW4;
    auto* dst = staged.states[s];
    stage_vector(dst + tid, row + tid);
    stage_vector(dst + THREADS + tid, row + THREADS + tid);
    if (tid < 64) stage_vector(dst + 512 + tid, row + 512 + tid);
  }
#ifdef __CUDA_ARCH__
  asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
#endif
  __syncthreads();
}

// Each 64-thread group computes one (state, metric). Four vector components
// carry four adjacent legacy lanes through the original XOR reduction tree.
__device__ __forceinline__ void staged_weights(StagedResidual& r, const float4* queries,
                                              int ns, int nq, int H) {
  const int tid = threadIdx.x, lane = tid % 64;
#pragma unroll 1
  for (int job = tid / 64; job < ns * (1 + nq); job += 4) {
    const int s = job / (1 + nq), metric = job % (1 + nq);
    float4 sum{};
#pragma unroll 1
    for (int d = lane; d < ROW4; d += 64) {
      const float4 v = r.states[s][d];
      const float4 q = metric ? queries[(metric - 1) * ROW4 + d] : v;
      sum.x += v.x * q.x;
      sum.y += v.y * q.y;
      sum.z += v.z * q.z;
      sum.w += v.w * q.w;
    }
#pragma unroll 1
    for (int mask = 4; mask; mask >>= 1) {
      sum.x += __shfl_xor_sync(0xffffffff, sum.x, mask);
      sum.y += __shfl_xor_sync(0xffffffff, sum.y, mask);
      sum.z += __shfl_xor_sync(0xffffffff, sum.z, mask);
      sum.w += __shfl_xor_sync(0xffffffff, sum.w, mask);
    }
    if (lane % 8 == 0) {
      const int warp = lane / 8;
      const int i = ((warp & 1) << 2) | (warp & 2) | (warp >> 2);
      r.sm.partial[s][metric][i] = (sum.x + sum.z) + (sum.y + sum.w);
    }
  }
  __syncthreads();
  if (tid < ns * (1 + nq)) {
    const int s = tid % ns, metric = tid / ns;
    const float total = finish_warp_sums(r.sm.partial[s][metric]);
    if (metric == 0) r.sm.inv[s] = rsqrtf(total * (1.0f / static_cast<float>(H)) + 1e-6f);
    else r.sm.weights[metric - 1][s] = total;
  }
  __syncthreads();
  if (tid < nq) {
    residual_softmax(r.sm.weights[tid], r.sm.inv, ns, rsqrtf(static_cast<float>(H)));
  }
  __syncthreads();
}

__device__ __forceinline__ void staged_output(const StagedResidual& r, float4* out,
    int64_t pitch, int ns, int nq, int normalize) {
#pragma unroll 1
  for (int d = threadIdx.x; d < ROW4; d += THREADS) {
    float4 acc[QMAX]{};
#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
      float4 v = r.states[s][d];
      if (normalize) {
        const float inv = r.sm.inv[s];
        v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
      }
#pragma unroll
      for (int q = 0; q < QMAX; ++q) if (q < nq) {
        const float w = r.sm.weights[q][s];
        acc[q].x += w * v.x; acc[q].y += w * v.y;
        acc[q].z += w * v.z; acc[q].w += w * v.w;
      }
    }
#pragma unroll
    for (int q = 0; q < QMAX; ++q) if (q < nq) out[q * pitch + d] = acc[q];
  }
}

__device__ __forceinline__ void staged_norm(StagedResidual& r, const __nv_bfloat16* gamma,
    __nv_bfloat16* out, int64_t pitch, int ns, int normalize, int nq, int H, float eps) {
  const int tid = threadIdx.x;
  float acc[QMAX][FAST_H_ELEMS]{};
#pragma unroll 1
  for (int s = 0; s < ns; ++s) {
    const float* row = reinterpret_cast<const float*>(r.states[s]);
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      float v = row[i * THREADS + tid];
      if (normalize) v *= r.sm.inv[s];
#pragma unroll
      for (int q = 0; q < QMAX; ++q)
        if (q < nq) acc[q][i] += r.sm.weights[q][s] * v;
    }
  }
#pragma unroll
  for (int q = 0; q < QMAX; ++q) if (q < nq) {
    float sq = 0;
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) sq += acc[q][i] * acc[q][i];
    save_warp_sum(sq, r.sm.norm[q]);
  }
  __syncthreads();
  if (tid < nq) r.sm.out_inv[tid] = rsqrtf(finish_warp_sums(r.sm.norm[tid]) / static_cast<float>(H) + eps);
  __syncthreads();
#pragma unroll
  for (int q = 0; q < QMAX; ++q) if (q < nq) {
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      out[q * pitch + d] = f32_to_bf16((acc[q][i] * r.sm.out_inv[q]) *
                                       bf16_to_f32(gamma[q * FAST_H_MAX + d]));
    }
  }
}

template<bool Fused>
__device__ __forceinline__ void residual_v2(const float* blocks, const float* partial,
    const float* queries, float* out, const __nv_bfloat16* gamma, __nv_bfloat16* bfout,
    int M, int H, int nb, int nq, int normalize, float eps) {
  const int token = blockIdx.x;
  if (token >= M || nq <= 0 || nq > QMAX) return;
  __shared__ ResidualWorkspace workspace;
  const uintptr_t addr = (nb > 0 ? reinterpret_cast<uintptr_t>(blocks) : 0) |
      reinterpret_cast<uintptr_t>(partial) | reinterpret_cast<uintptr_t>(queries) |
      reinterpret_cast<uintptr_t>(out);
  if (H != FAST_H_MAX || nb < 0 || nb >= V2_STATES || (addr & 15)) {
    residual_token<Fused, true>(blocks, partial, queries, out, gamma, bfout,
                                M, H, nb, nq, normalize, eps, workspace.fallback);
    return;
  }
  // Keep runtime H opaque to ptxas constant propagation so MUFU.RSQ/FDIV match residual_token bit-for-bit.
  const int h_rt = H + (static_cast<int>(threadIdx.x) >> 31);
  auto& r = workspace.staged;
  stage_states(r, blocks, partial, M, nb, token);
  staged_weights(r, reinterpret_cast<const float4*>(queries), nb + 1, nq, h_rt);
  if constexpr (Fused) {
    staged_norm(r, gamma, bfout + int64_t(token) * H, int64_t(M) * H,
                      nb + 1, normalize, nq, h_rt, eps);
  } else {
    staged_output(r, reinterpret_cast<float4*>(out) + int64_t(token) * ROW4,
                  int64_t(M) * ROW4, nb + 1, nq, normalize);
  }
}
} // namespace

extern "C" __global__ void __launch_bounds__(THREADS) attn_residual_fast_v2_cuda(
    const float* blocks_ptr, const float* partial_ptr, const float* queries_ptr, float* out_ptr,
    int32_t M, int32_t H, int32_t num_blocks, int32_t num_queries, int32_t normalize_values) {
  residual_v2<false>(blocks_ptr, partial_ptr, queries_ptr, out_ptr, nullptr, nullptr,
                     M, H, num_blocks, num_queries, normalize_values, 0.0f);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4) attn_residual_rmsnorm_bf16_v2_cuda(
    const float* blocks_ptr, const float* partial_ptr, const float* queries_ptr,
    const __nv_bfloat16* norm_w_ptr, __nv_bfloat16* out_bf16_ptr, int32_t M, int32_t H,
    int32_t num_blocks, int32_t num_queries, int32_t normalize_values, float eps) {
  residual_v2<true>(blocks_ptr, partial_ptr, queries_ptr, nullptr, norm_w_ptr, out_bf16_ptr,
                    M, H, num_blocks, num_queries, normalize_values, eps);
}

extern "C" __global__ void __launch_bounds__(THREADS) batched_dual_rmsnorm_concat_bf16_cuda(
    const float* hidden_ptr, const float* message_ptr, __nv_bfloat16* out_ptr,
    int32_t M, int32_t H, int32_t branches, int32_t h_branch_stride, float eps) {
  const int token = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
  if (token >= M || b >= branches || H <= 0 || h_branch_stride < 0) return;
  const int64_t row = int64_t(b) * M + token;
  const float* h = hidden_ptr + (int64_t(b) * h_branch_stride + token) * H;
  const float* m = message_ptr + row * H;
  __nv_bfloat16* out = out_ptr + row * (2LL * H);
  __shared__ float reduce[WARPS + 1];
  float hv[FAST_H_ELEMS], mv[FAST_H_ELEMS];
  float sh = 0, sm = 0;
  if (H <= FAST_H_MAX) {
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      hv[i] = d < H ? h[d] : 0;
      mv[i] = d < H ? m[d] : 0;
      sh += hv[i] * hv[i];
      sm += mv[i] * mv[i];
    }
  } else {
    for (int d = tid; d < H; d += THREADS) {
      sh += h[d] * h[d];
      sm += m[d] * m[d];
    }
  }
  const float inv_dim = 1.0f / float(H);
  const float ih = rsqrtf(block_reduce_sum(sh, reduce) * inv_dim + eps);
  const float im = rsqrtf(block_reduce_sum(sm, reduce) * inv_dim + eps);
  if (H <= FAST_H_MAX) {
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      if (d < H) {
        out[d] = f32_to_bf16(hv[i] * ih);
        out[H + d] = f32_to_bf16(mv[i] * im);
      }
    }
  } else {
    for (int d = tid; d < H; d += THREADS) {
      out[d] = f32_to_bf16(h[d] * ih);
      out[H + d] = f32_to_bf16(m[d] * im);
    }
  }
}

namespace {
__device__ __forceinline__ float apply_gate(float h, float m, float forget, float gain) {
#ifdef __CUDA_ARCH__
  // Legacy apply rounds the gain term before the forget-term FFMA.
  return fmaf(1.0f - tanhf(forget), h, __fmul_rn(tanhf(gain), m));
#else
  return (1.0f - tanhf(forget)) * h + tanhf(gain) * m;
#endif
}
} // namespace

extern "C" __global__ void __launch_bounds__(THREADS) message_gate_apply_fg_rmsnorm_bf16_cuda(
    const float* hidden_ptr, const float* message_ptr, const float* fg_pre_ptr,
    const __nv_bfloat16* w_ptr, __nv_bfloat16* out_ptr, int32_t M, int32_t H,
    int32_t branches, int32_t h_branch_stride, int32_t w_branch_stride, float eps) {
  const int token = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
  if (token >= M || b >= branches || H <= 0 || h_branch_stride < 0 || w_branch_stride < 0) return;
  const int64_t row = int64_t(b) * M + token;
  const float* h = hidden_ptr + (int64_t(b) * h_branch_stride + token) * H;
  const float* m = message_ptr + row * H;
  const float* fg = fg_pre_ptr + row * (2LL * H);
  const __nv_bfloat16* w = w_ptr + int64_t(b) * w_branch_stride;
  __nv_bfloat16* out = out_ptr + row * H;
  __shared__ float reduce[WARPS + 1];
  float vals[FAST_H_ELEMS], sq = 0;
  if (H <= FAST_H_MAX) {
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      vals[i] = d < H ? apply_gate(h[d], m[d], fg[d], fg[H + d]) : 0;
      sq += vals[i] * vals[i];
    }
  } else {
    for (int d = tid; d < H; d += THREADS) {
      const float v = apply_gate(h[d], m[d], fg[d], fg[H + d]);
      sq += v * v;
    }
  }
  const float inv = rsqrtf(block_reduce_sum(sq, reduce) / float(H) + eps);
  if (H <= FAST_H_MAX) {
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      if (d < H) out[d] = f32_to_bf16((vals[i] * inv) * bf16_to_f32(w[d]));
    }
  } else {
    for (int d = tid; d < H; d += THREADS)
      out[d] = f32_to_bf16((apply_gate(h[d], m[d], fg[d], fg[H + d]) * inv) * bf16_to_f32(w[d]));
  }
}

namespace {
template<bool ReduceMoE, bool ApplyMoEWeights = true>
__device__ __forceinline__ void static_fir_channel(
    int b, int c, const __nv_bfloat16* x_ptr, const float* topk_weights,
    const __nv_bfloat16* weight_ptr, float* state_ptr, float* window_ptr,
    const float* residual_in_ptr, float* residual_out_ptr, __nv_bfloat16* x_bf16_out_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr, int B, int C,
    int window_stride, int record_window, int epilogue_mode) {
  if (b >= B || c >= C) {
    return;
  }

  const int32_t slot = slot_ids_ptr[b];
  const int32_t tok_start = seq_starts_ptr[b];
  const int32_t tok_end = seq_starts_ptr[b + 1];
  const int32_t len = tok_end - tok_start;
  if (slot < 0 || len <= 0) {
    return;
  }

  float* st_base = state_ptr + static_cast<int64_t>(slot) * 3 * C;
  float h0 = st_base[0 * C + c];
  float h1 = st_base[1 * C + c];
  float h2 = st_base[2 * C + c];

  float* win_base = nullptr;
  if (record_window != 0) {
    win_base = window_ptr + static_cast<int64_t>(slot) * window_stride * C;
    if (window_stride >= 3) {
      win_base[0 * C + c] = h0;
      win_base[1 * C + c] = h1;
      win_base[2 * C + c] = h2;
    }
  }

  const __nv_bfloat16* w_row = weight_ptr + static_cast<int64_t>(c) * 4;
  const float w0 = bf16_to_f32(w_row[0]);
  const float w1 = bf16_to_f32(w_row[1]);
  const float w2 = bf16_to_f32(w_row[2]);
  const float w3 = bf16_to_f32(w_row[3]);
  const float inv_scale = rsqrtf(5.0f);

  for (int t = 0; t < len; ++t) {
    const int64_t tok = static_cast<int64_t>(tok_start + t);
    const int64_t idx = tok * C + c;
    float xt;
    if constexpr (ReduceMoE) {
      float acc = 0;
#pragma unroll
      for (int rank = 0; rank < 8; ++rank) {
        const float partial = bf16_to_f32(x_ptr[(tok * 8 + rank) * C + c]);
        if constexpr (ApplyMoEWeights) {
          acc = fmaf(partial, topk_weights[tok * 8 + rank], acc);
        } else {
          acc += partial;
        }
      }
      xt = bf16_to_f32(f32_to_bf16(acc));
    } else {
      xt = bf16_to_f32(x_ptr[idx]);
    }
    const int64_t win_row = static_cast<int64_t>(t) + 3;
    if (record_window != 0 && win_row < static_cast<int64_t>(window_stride)) {
      win_base[win_row * C + c] = xt;
    }
    const float conv = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
    const __nv_bfloat16 y_bf16 = f32_to_bf16((conv + xt) * inv_scale);
    const float y_f32 = bf16_to_f32(y_bf16);
    if (epilogue_mode == 0) {
      x_bf16_out_ptr[idx] = y_bf16;
    } else if (epilogue_mode == 1) {
      residual_out_ptr[idx] = y_f32;
    } else if (epilogue_mode == 2) {
      residual_out_ptr[idx] = residual_in_ptr[idx] + y_f32;
    } else {
      const __nv_bfloat16 xb = f32_to_bf16(residual_in_ptr[idx] + y_f32);
      x_bf16_out_ptr[idx] = xb;
      residual_out_ptr[idx] = bf16_to_f32(xb);
    }
    h0 = h1;
    h1 = h2;
    h2 = xt;
  }

  st_base[0 * C + c] = h0;
  st_base[1 * C + c] = h1;
  st_base[2 * C + c] = h2;
}
} // namespace

extern "C" __global__ void __launch_bounds__(64) static_sconv4_epilogue_64_cuda(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ weight_ptr,
    float* __restrict__ state_ptr,
    float* __restrict__ window_ptr,
    const float* __restrict__ residual_in_ptr,
    float* __restrict__ residual_out_ptr,
    __nv_bfloat16* __restrict__ x_bf16_out_ptr,
    const int32_t* __restrict__ slot_ids_ptr,
    const int32_t* __restrict__ seq_starts_ptr,
    int32_t B,
    int32_t C,
    int32_t window_stride,
    int32_t record_window,
    int32_t epilogue_mode) {
  if (epilogue_mode < 1 || epilogue_mode > 3) return;
  static_fir_channel<false>(blockIdx.x, blockIdx.y * 64 + threadIdx.x, x_ptr, nullptr,
      weight_ptr, state_ptr, window_ptr, residual_in_ptr, residual_out_ptr, x_bf16_out_ptr,
      slot_ids_ptr, seq_starts_ptr, B, C, window_stride, record_window, epilogue_mode);
}

extern "C" __global__ void __launch_bounds__(64) static_sconv4_moe_epilogue_cuda(
    const __nv_bfloat16* moe_partial_ptr, const float* topk_weights_ptr,
    const __nv_bfloat16* weight_ptr, float* state_ptr, float* window_ptr,
    const float* residual_in_ptr, float* residual_out_ptr, __nv_bfloat16* x_bf16_out_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr,
    int32_t B, int32_t C, int32_t window_stride, int32_t record_window) {
  static_fir_channel<true>(blockIdx.x, blockIdx.y * 64 + threadIdx.x, moe_partial_ptr,
      topk_weights_ptr, weight_ptr, state_ptr, window_ptr, residual_in_ptr, residual_out_ptr,
      x_bf16_out_ptr, slot_ids_ptr, seq_starts_ptr, B, C, window_stride, record_window, 3);
}

namespace {
template<int Width>
__device__ __forceinline__ bool kv_channel(int C, bool& value, int& c) {
  if (C <= 0) return false;
  const unsigned tiles = 1 + (C - 1) / Width;
  value = blockIdx.y >= tiles;
  const unsigned tile = blockIdx.y - (value ? tiles : 0);
  if (tile >= tiles) return false;
  c = tile * Width + threadIdx.x;
  return c < C;
}
} // namespace

extern "C" __global__ void __launch_bounds__(64) static_kv_sconv4_cuda(
    const __nv_bfloat16* k_in_ptr, const __nv_bfloat16* v_in_ptr,
    const __nv_bfloat16* k_weight_ptr, const __nv_bfloat16* v_weight_ptr,
    float* k_state_ptr, float* v_state_ptr, float* k_window_ptr, float* v_window_ptr,
    __nv_bfloat16* k_out_ptr, __nv_bfloat16* v_out_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr,
    int32_t B, int32_t C, int32_t window_stride, int32_t record_window) {
  bool v;
  int c;
  if (!kv_channel<64>(C, v, c)) return;
  static_fir_channel<false>(blockIdx.x, c, v ? v_in_ptr : k_in_ptr, nullptr,
      v ? v_weight_ptr : k_weight_ptr, v ? v_state_ptr : k_state_ptr,
      v ? v_window_ptr : k_window_ptr, nullptr, nullptr, v ? v_out_ptr : k_out_ptr,
      slot_ids_ptr, seq_starts_ptr, B, C, window_stride, record_window, 0);
}

extern "C" __global__ void __launch_bounds__(THREADS) static_kv_sconv4_par_cuda(
    const __nv_bfloat16* k_in_ptr, const __nv_bfloat16* v_in_ptr,
    const __nv_bfloat16* k_weight_ptr, const __nv_bfloat16* v_weight_ptr,
    const float* k_state_ptr, const float* v_state_ptr,
    __nv_bfloat16* k_out_ptr, __nv_bfloat16* v_out_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr, int32_t B, int32_t C) {
  bool v;
  int c;
  if (!kv_channel<THREADS>(C, v, c)) return;
  const int tok = blockIdx.x;
  FirTaps taps;
  if (!load_taps(v ? v_in_ptr : k_in_ptr, v ? v_state_ptr : k_state_ptr,
                 slot_ids_ptr, seq_starts_ptr, B, C, tok, c, taps)) return;
  (v ? v_out_ptr : k_out_ptr)[int64_t(tok) * C + c] =
      taps.static_output((v ? v_weight_ptr : k_weight_ptr) + 4LL * c);
}

extern "C" __global__ void __launch_bounds__(64) sconv4_advance_state_dual_cuda(
    const __nv_bfloat16* x0_ptr, float* st0_ptr, const __nv_bfloat16* x1_ptr, float* st1_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr, int32_t B, int32_t C) {
  bool v;
  int c;
  if (!kv_channel<64>(C, v, c)) return;
  advance_channel(blockIdx.x, c, v ? x1_ptr : x0_ptr, v ? st1_ptr : st0_ptr,
                  slot_ids_ptr, seq_starts_ptr, B, C);
}

// Copies src row src_rows[i] to dst row (use_dst_rows ? dst_rows[i] : i) of [*, row_elems] BF16
// tap buffers. A src row outside 0..src_limit zero-fills, a dst row outside 0..dst_limit is skipped.
// Scattered dst rows must be distinct, and no row may be both read and written.
// Grid: (num_rows, cdiv(row_elems, 2048), 1), Block: (256, 1, 1), Static smem: 0 B.
extern "C" __global__ void __launch_bounds__(THREADS) dspark_gather_taps_cuda(
    const __nv_bfloat16* __restrict__ src_ptr, __nv_bfloat16* __restrict__ dst_ptr,
    const int32_t* __restrict__ src_rows_ptr, const int32_t* __restrict__ dst_rows_ptr,
    int32_t num_rows, int32_t row_elems, int32_t src_limit, int32_t dst_limit,
    int32_t use_dst_rows) {
  const int i = blockIdx.x;
  const int64_t col = (static_cast<int64_t>(blockIdx.y) * THREADS + threadIdx.x) * 8;
  if (i >= num_rows || col >= row_elems) return;
  const int dst_row = use_dst_rows ? dst_rows_ptr[i] : i;
  if (dst_row < 0 || dst_row >= dst_limit) return;
  const int src_row = src_rows_ptr[i];
  const bool has_src = src_row >= 0 && src_row < src_limit;
  __nv_bfloat16* dst = dst_ptr + static_cast<int64_t>(dst_row) * row_elems + col;
  const __nv_bfloat16* src = src_ptr + static_cast<int64_t>(has_src ? src_row : 0) * row_elems + col;
  const bool aligned16 = (row_elems & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(src_ptr) | reinterpret_cast<uintptr_t>(dst_ptr)) & 15u) == 0u;
  if (aligned16) {
    *reinterpret_cast<uint4*>(dst) =
        has_src ? *reinterpret_cast<const uint4*>(src) : uint4{0u, 0u, 0u, 0u};
    return;
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (col + k < row_elems) dst[k] = has_src ? src[k] : f32_to_bf16(0.0f);
  }
}

namespace {
__device__ __forceinline__ float packed_bf16_lo(uint32_t pair) {
  return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float packed_bf16_hi(uint32_t pair) {
  return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ uint32_t pack_bf16_pair(float lo, float hi) {
  return static_cast<uint32_t>(__bfloat16_as_ushort(f32_to_bf16(lo))) |
         (static_cast<uint32_t>(__bfloat16_as_ushort(f32_to_bf16(hi))) << 16);
}

__device__ __forceinline__ void store_bf16_vec8(__nv_bfloat16* out, uint4 packed) {
#if defined(__CUDA_ARCH__)
  // NVCC scalarizes the uint4 assignment when the four words are computed separately.
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(__cvta_generic_to_global(out)), "r"(packed.x), "r"(packed.y),
                  "r"(packed.z), "r"(packed.w) : "memory");
#else
  *reinterpret_cast<uint4*>(out) = packed;
#endif
}
} // namespace

extern "C" __global__ void __launch_bounds__(128) router_gemm_bf16_cuda(
    const __nv_bfloat16* __restrict__ x_ptr, const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ out_ptr, int32_t M, int32_t N, int32_t K) {
  const int n = blockIdx.x;
  const int tid = threadIdx.x;
  if (M <= 0 || M > 16 || N <= 0 || K <= 0 || n >= N) return;

  const __nv_bfloat16* w = w_ptr + static_cast<int64_t>(n) * K;
  const bool aligned16 = (K & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(x_ptr) | reinterpret_cast<uintptr_t>(w_ptr) |
        reinterpret_cast<uintptr_t>(out_ptr)) & 15u) == 0u;
  float acc[16] = {};
  if (aligned16) {
    const int chunks = K / 8;
    const auto* w_vec = reinterpret_cast<const uint4*>(w);
    const auto* x_vec = reinterpret_cast<const uint4*>(x_ptr);
    for (int chunk = tid; chunk < chunks; chunk += 128) {
      const uint4 packed_w = w_vec[chunk];
      const uint32_t wp[4] = {packed_w.x, packed_w.y, packed_w.z, packed_w.w};
#pragma unroll
      for (int m = 0; m < 16; ++m) {
        if (m < M) {
          const uint4 packed_x = __ldg(x_vec + static_cast<int64_t>(m) * chunks + chunk);
          const uint32_t xp[4] = {packed_x.x, packed_x.y, packed_x.z, packed_x.w};
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            acc[m] = __fmaf_rn(packed_bf16_lo(xp[p]), packed_bf16_lo(wp[p]), acc[m]);
            acc[m] = __fmaf_rn(packed_bf16_hi(xp[p]), packed_bf16_hi(wp[p]), acc[m]);
          }
        }
      }
    }
  } else {
    for (int64_t col = tid; col < K; col += 128) {
      const float weight = bf16_to_f32(w[col]);
#pragma unroll
      for (int m = 0; m < 16; ++m) {
        if (m < M) {
          const float x = bf16_to_f32(x_ptr[static_cast<int64_t>(m) * K + col]);
          acc[m] = __fmaf_rn(x, weight, acc[m]);
        }
      }
    }
  }

  // Each warp folds lanes with XOR offsets 16, 8, 4, 2, 1. Warp 0 then
  // folds the leaders in pairs, ((w0 + w1) + (w2 + w3)), entirely in the CTA.
  __shared__ float smem[4][16];
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    if (m < M) {
      const float sum = warp_reduce_sum(acc[m]);
      if ((tid & 31) == 0) smem[tid / 32][m] = sum;
    }
  }
  __syncthreads();
  if (tid < M) {
    const float sum = (smem[0][tid] + smem[1][tid]) + (smem[2][tid] + smem[3][tid]);
    out_ptr[static_cast<int64_t>(tid) * N + n] = f32_to_bf16(sum);
  }
}

extern "C" __global__ void __launch_bounds__(32) static_sconv4_moe_epilogue_w16_cuda(
    const __nv_bfloat16* moe_partial_ptr, const float* topk_weights_ptr,
    const __nv_bfloat16* weight_ptr, float* state_ptr, float* window_ptr,
    const float* residual_in_ptr, float* residual_out_ptr, __nv_bfloat16* x_bf16_out_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr,
    int32_t B, int32_t C, int32_t window_stride, int32_t record_window,
    int32_t apply_weights, int32_t epilogue_mode) {
  if (threadIdx.x >= 16 || epilogue_mode < 1 || epilogue_mode > 3) return;
  const int c = blockIdx.y * 16 + threadIdx.x;
  if (apply_weights) {
    static_fir_channel<true>(blockIdx.x, c, moe_partial_ptr, topk_weights_ptr,
        weight_ptr, state_ptr, window_ptr, residual_in_ptr, residual_out_ptr, x_bf16_out_ptr,
        slot_ids_ptr, seq_starts_ptr, B, C, window_stride, record_window, epilogue_mode);
  } else {
    static_fir_channel<true, false>(blockIdx.x, c, moe_partial_ptr, nullptr,
        weight_ptr, state_ptr, window_ptr, residual_in_ptr, residual_out_ptr, x_bf16_out_ptr,
        slot_ids_ptr, seq_starts_ptr, B, C, window_stride, record_window, epilogue_mode);
  }
}

namespace {
template<bool ApplyWeights>
__device__ __forceinline__ float moe_rank_accumulate(float acc, float value, float weight) {
  // The legacy reducer contracts each weighted rank into one FP32 FMA.
  if constexpr (ApplyWeights) return __fmaf_rn(value, weight, acc);
  return acc + value;
}

template<bool ApplyWeights>
__device__ __forceinline__ void moe_reduce_vec8(
    const __nv_bfloat16* partial, const float* weights, __nv_bfloat16* out,
    int hidden, int64_t col, bool aligned16) {
  if (aligned16) {
    const auto* ranks = reinterpret_cast<const uint4*>(partial);
    float lo[4] = {}, hi[4] = {};
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
      const float weight = ApplyWeights ? weights[rank] : 1.0f;
      const uint4 packed = ranks[static_cast<int64_t>(rank) * (hidden / 8)];
      const uint32_t pairs[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        lo[p] = moe_rank_accumulate<ApplyWeights>(lo[p], packed_bf16_lo(pairs[p]), weight);
        hi[p] = moe_rank_accumulate<ApplyWeights>(hi[p], packed_bf16_hi(pairs[p]), weight);
      }
    }
    store_bf16_vec8(out, uint4{
        pack_bf16_pair(lo[0], hi[0]), pack_bf16_pair(lo[1], hi[1]),
        pack_bf16_pair(lo[2], hi[2]), pack_bf16_pair(lo[3], hi[3])});
  } else {
#pragma unroll 1
    for (int k = 0; k < 8 && col + k < hidden; ++k) {
      float acc = 0.0f;
#pragma unroll
      for (int rank = 0; rank < 8; ++rank) {
        const float weight = ApplyWeights ? weights[rank] : 1.0f;
        const float value = bf16_to_f32(partial[static_cast<int64_t>(rank) * hidden + k]);
        acc = moe_rank_accumulate<ApplyWeights>(acc, value, weight);
      }
      out[k] = f32_to_bf16(acc);
    }
  }
}
} // namespace

extern "C" __global__ void __launch_bounds__(128) moe_reduce_top8_vec8_bf16_cuda(
    const __nv_bfloat16* __restrict__ partial, const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out, int32_t tokens, int32_t hidden, int32_t apply_weights) {
  const int tok = blockIdx.x;
  const int64_t col = (static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x) * 8;
  if (tok >= tokens || col >= hidden) return;

  const int64_t row = static_cast<int64_t>(tok) * hidden;
  const bool aligned16 = (hidden & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(partial) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u;
  const __nv_bfloat16* src = partial + row * 8 + col;
  __nv_bfloat16* dst = out + row + col;
  if (apply_weights) {
    moe_reduce_vec8<true>(src, topk_weights + static_cast<int64_t>(tok) * 8, dst, hidden, col, aligned16);
  } else {
    moe_reduce_vec8<false>(src, nullptr, dst, hidden, col, aligned16);
  }
}

namespace {
constexpr int MOE_FIR_CHANNELS = 16;
constexpr int MOE_FIR_TILE = 32;

struct MoeFirScratch {
  alignas(16) float partial[2][8][MOE_FIR_CHANNELS];
};

struct MoeTokenPair {
  float first, second;
};

__device__ __forceinline__ bool aligned_16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15) == 0;
}

template<bool Staged, bool ApplyWeights>
__device__ __forceinline__ float moe_fir_reduce(const __nv_bfloat16* partial,
    const float* weights, const MoeFirScratch& scratch, int tok, int token_in_pair, int C, int c) {
  const int64_t row = int64_t(tok) * 8;
  float acc = 0.0f;
#pragma unroll
  for (int rank = 0; rank < 8; ++rank) {
    const float v = Staged ? scratch.partial[token_in_pair][rank][threadIdx.x]
                           : bf16_to_f32(partial[(row + rank) * C + c]);
    const float w = ApplyWeights ? weights[row + rank] : 0.0f;
    acc = moe_rank_accumulate<ApplyWeights>(acc, v, w);
  }
  return bf16_to_f32(f32_to_bf16(acc));
}

template<bool Staged>
__device__ __forceinline__ MoeTokenPair moe_fir_reduce_pair(const __nv_bfloat16* partial,
    const float* weights, MoeFirScratch& scratch, int tok, int count, int C, int c0,
    bool apply_weights) {
  const int lane = threadIdx.x;
  const int c = c0 + lane;
  if constexpr (Staged) {
    const int token_in_pair = lane / 16;
    const int rank = (lane & 15) / 2, channel = (lane & 1) * 8;
    if (token_in_pair < count) {
      const int64_t row = (int64_t(tok) + token_in_pair) * 8 + rank;
      const uint4 packed = *reinterpret_cast<const uint4*>(partial + row * C + c0 + channel);
      const uint32_t pairs[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        scratch.partial[token_in_pair][rank][channel + 2 * i] = packed_bf16_lo(pairs[i]);
        scratch.partial[token_in_pair][rank][channel + 2 * i + 1] = packed_bf16_hi(pairs[i]);
      }
    }
    __syncwarp();
  }
  MoeTokenPair out{};
  if (lane < MOE_FIR_CHANNELS && c < C) {
    if (apply_weights) {
      out.first = moe_fir_reduce<Staged, true>(partial, weights, scratch, tok, 0, C, c);
      if (count == 2)
        out.second = moe_fir_reduce<Staged, true>(partial, weights, scratch, tok + 1, 1, C, c);
    } else {
      out.first = moe_fir_reduce<Staged, false>(partial, nullptr, scratch, tok, 0, C, c);
      if (count == 2)
        out.second = moe_fir_reduce<Staged, false>(partial, nullptr, scratch, tok + 1, 1, C, c);
    }
  }
  if constexpr (Staged) __syncwarp();
  return out;
}

__device__ __forceinline__ MoeTokenPair moe_fir_pair(const __nv_bfloat16* partial,
    const float* weights, MoeFirScratch& scratch, int tok, int count, int C, int c0,
    bool vector_load, bool apply_weights) {
  if (vector_load)
    return moe_fir_reduce_pair<true>(partial, weights, scratch, tok, count, C, c0, apply_weights);
  return moe_fir_reduce_pair<false>(partial, weights, scratch, tok, count, C, c0, apply_weights);
}

__device__ __forceinline__ void moe_fir_output(MoeFirScratch& scratch, FirTaps& h,
    float xt, float4 w, const float* residual_in, float* residual_out, __nv_bfloat16* bfout,
    float* window, int tok, int64_t win_row, int C, int c0, int mode,
    bool bf16_vector, bool residual_vector) {
  const int lane = threadIdx.x, c = c0 + lane;
  const int64_t base = int64_t(tok) * C + c0;
  // Both reductions have consumed their partials before the warp packs the output.
  float* packed_output = scratch.partial[0][0];
  if (lane < MOE_FIR_CHANNELS && c < C) {
    if (window) window[win_row * C + c] = xt;
    // Both legacy epilogues round h1*w1 first, then fuse taps 0, 2 and 3 in order.
    const float pair01 = __fmaf_rn(h.h0, w.x, __fmul_rn(h.h1, w.y));
    const float pair012 = __fmaf_rn(h.h2, w.z, pair01);
    const float conv = __fmaf_rn(xt, w.w, pair012);
    __nv_bfloat16 y = f32_to_bf16(__fmul_rn(__fadd_rn(conv, xt), rsqrtf(5.0f)));
    float residual = bf16_to_f32(y);
    if (mode >= 2) residual = __fadd_rn(residual_in[base + lane], residual);
    if (mode == 3) {
      y = f32_to_bf16(residual);
      residual = bf16_to_f32(y);
    }
    if ((mode == 0 || mode == 3) && !bf16_vector) bfout[base + lane] = y;
    if (mode != 0 && !residual_vector) residual_out[base + lane] = residual;
    if (bf16_vector || residual_vector) packed_output[lane] = residual;
    h.h0 = h.h1;
    h.h1 = h.h2;
    h.h2 = xt;
  }
  if (bf16_vector || residual_vector) {
    __syncwarp();
    if (bf16_vector && lane < 2) {
      const float* y = packed_output + lane * 8;
      store_bf16_vec8(bfout + base + lane * 8,
          uint4{pack_bf16_pair(y[0], y[1]), pack_bf16_pair(y[2], y[3]),
                pack_bf16_pair(y[4], y[5]), pack_bf16_pair(y[6], y[7])});
    }
    if (residual_vector && lane < 4) {
      auto* dst = reinterpret_cast<float4*>(residual_out + base);
      dst[lane] = reinterpret_cast<const float4*>(packed_output)[lane];
    }
    __syncwarp();
  }
}

template<bool Tiled>
__device__ __forceinline__ void moe_fir_sequence(const __nv_bfloat16* partial,
    const float* weights, const __nv_bfloat16* fir_weights, const float* state, float* state_out,
    float* window, const float* residual_in, float* residual_out, __nv_bfloat16* bfout,
    int slot, int start, int len, int t0, int C, int window_stride, int mode, bool apply_weights) {
  const int c0 = blockIdx.y * MOE_FIR_CHANNELS;
  const int lane = threadIdx.x, c = c0 + lane;
  if (c0 >= C) return;
  const bool full_row = (C & 15) == 0;
  const bool vector_load = full_row && aligned_16(partial);
  const bool bf16_vector = (mode == 0 || mode == 3) && full_row && aligned_16(bfout);
  const bool residual_vector = mode != 0 && full_row && aligned_16(residual_out);
  const bool channel_valid = lane < MOE_FIR_CHANNELS && c < C;
  __shared__ MoeFirScratch scratch;

  FirTaps h{};
  const int64_t state_base = int64_t(slot) * 3 * C;
  if (t0 == 0) {
    if (channel_valid) {
      h.h0 = state[state_base + c];
      h.h1 = state[state_base + C + c];
      h.h2 = state[state_base + 2LL * C + c];
      if (window && window_stride >= 3) {
        window[c] = h.h0;
        window[C + c] = h.h1;
        window[2LL * C + c] = h.h2;
      }
    }
  } else {
    // Noninitial tiles begin at a multiple of 32, so their full FIR halo is in this sequence.
    const auto halo = moe_fir_pair(partial, weights, scratch, start + t0 - 3, 2, C, c0,
                                  vector_load, apply_weights);
    h.h0 = halo.first;
    h.h1 = halo.second;
    h.h2 = moe_fir_pair(partial, weights, scratch, start + t0 - 1, 1, C, c0,
                        vector_load, apply_weights).first;
  }
  float4 w{};
  if (channel_valid) {
    const auto* row = fir_weights + 4LL * c;
    w = float4{bf16_to_f32(row[0]), bf16_to_f32(row[1]), bf16_to_f32(row[2]), bf16_to_f32(row[3])};
  }
  const int end = Tiled && len - t0 > MOE_FIR_TILE ? t0 + MOE_FIR_TILE : len;
  for (int t = t0; t < end;) {
    const int count = end - t >= 2 ? 2 : 1;
    const auto x = moe_fir_pair(partial, weights, scratch, start + t, count, C, c0,
                                vector_load, apply_weights);
    const int64_t row = int64_t(t) + 3;
    moe_fir_output(scratch, h, x.first, w, residual_in, residual_out, bfout,
                   row < window_stride ? window : nullptr, start + t, row, C, c0, mode,
                   bf16_vector, residual_vector);
    if (count == 2) {
      moe_fir_output(scratch, h, x.second, w, residual_in, residual_out, bfout,
                     row + 1 < window_stride ? window : nullptr, start + t + 1, row + 1, C, c0,
                     mode, bf16_vector, residual_vector);
    }
    t += count;
  }
  if constexpr (!Tiled) {
    if (channel_valid) {
      state_out[state_base + c] = h.h0;
      state_out[state_base + C + c] = h.h1;
      state_out[state_base + 2LL * C + c] = h.h2;
    }
  }
}
} // namespace

extern "C" __global__ void __launch_bounds__(32) static_sconv4_moe_epilogue_vec8_cuda(
    const __nv_bfloat16* moe_partial_ptr, const float* topk_weights_ptr,
    const __nv_bfloat16* weight_ptr, float* state_ptr, float* window_ptr,
    const float* residual_in_ptr, float* residual_out_ptr, __nv_bfloat16* x_bf16_out_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr,
    int32_t B, int32_t C, int32_t window_stride, int32_t record_window,
    int32_t apply_weights, int32_t epilogue_mode) {
  const int b = blockIdx.x;
  if (b >= B || epilogue_mode < 1 || epilogue_mode > 3) return;
  const int start = seq_starts_ptr[b], len = seq_starts_ptr[b + 1] - start, slot = slot_ids_ptr[b];
  if (len <= 0 || slot < 0) return;
  float* window = record_window ? window_ptr + int64_t(slot) * window_stride * C : nullptr;
  moe_fir_sequence<false>(moe_partial_ptr, topk_weights_ptr, weight_ptr, state_ptr, state_ptr,
      window, residual_in_ptr, residual_out_ptr, x_bf16_out_ptr, slot, start, len, 0, C,
      window_stride, epilogue_mode, apply_weights != 0);
}

extern "C" __global__ void __launch_bounds__(32) static_sconv4_moe_epilogue_tiled_cuda(
    const __nv_bfloat16* moe_partial_ptr, const float* topk_weights_ptr,
    const __nv_bfloat16* weight_ptr, const float* state_ptr, float* /*window_ptr*/,
    const float* residual_in_ptr, float* residual_out_ptr, __nv_bfloat16* x_bf16_out_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr,
    int32_t B, int32_t C, int32_t /*window_stride*/, int32_t record_window,
    int32_t apply_weights, int32_t epilogue_mode) {
  if (record_window != 0 || epilogue_mode < 0 || epilogue_mode > 3) return;
  unsigned tile = blockIdx.x;
  for (int b = 0; b < B; ++b) {
    const int start = seq_starts_ptr[b], len = seq_starts_ptr[b + 1] - start;
    if (len <= 0) continue;
    const unsigned tiles = 1 + (len - 1) / MOE_FIR_TILE;
    if (tile < tiles) {
      const int slot = slot_ids_ptr[b];
      if (slot >= 0)
        moe_fir_sequence<true>(moe_partial_ptr, topk_weights_ptr, weight_ptr, state_ptr, nullptr,
            nullptr, residual_in_ptr, residual_out_ptr, x_bf16_out_ptr, slot, start, len,
            tile * MOE_FIR_TILE, C, 0, epilogue_mode, apply_weights != 0);
      return;
    }
    tile -= tiles;
  }
}

extern "C" __global__ void __launch_bounds__(32) sconv4_advance_state_moe_cuda(
    const __nv_bfloat16* moe_partial_ptr, const float* topk_weights_ptr, float* state_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr,
    int32_t B, int32_t C, int32_t apply_weights) {
  const int b = blockIdx.x, c0 = blockIdx.y * MOE_FIR_CHANNELS;
  if (b >= B || c0 >= C) return;
  const int end = seq_starts_ptr[b + 1], len = end - seq_starts_ptr[b], slot = slot_ids_ptr[b];
  if (len <= 0 || slot < 0) return;
  const bool vector_load = (C & 15) == 0 && aligned_16(moe_partial_ptr);
  __shared__ MoeFirScratch scratch;
  const int count = len >= 2 ? 2 : 1;
  const auto last = moe_fir_pair(moe_partial_ptr, topk_weights_ptr, scratch, end - count,
                                 count, C, c0, vector_load, apply_weights != 0);
  float third = 0.0f;
  if (len >= 3)
    third = moe_fir_pair(moe_partial_ptr, topk_weights_ptr, scratch, end - 3, 1, C, c0,
                         vector_load, apply_weights != 0).first;
  const int lane = threadIdx.x, c = c0 + lane;
  if (lane < MOE_FIR_CHANNELS && c < C) {
    float* st = state_ptr + int64_t(slot) * 3 * C + c;
    st[0] = len >= 3 ? third : st[int64_t(len) * C];
    st[C] = len >= 2 ? last.first : st[2LL * C];
    st[2LL * C] = len >= 2 ? last.second : last.first;
  }
}

namespace {
constexpr int V3_STATES = 8;
constexpr int V3_STAGED = 5;

struct StagedResidualV3 {
  float4 states[V3_STAGED][ROW4];
  struct {
    float partial[V3_STATES][1 + QMAX][WARPS];
    float inv[V3_STATES];
    float weights[QMAX][V3_STATES];
    float out_inv[QMAX];
  } sm;
};

union ResidualWorkspaceV3 {
  StagedResidualV3 staged;
  ResidualScratch fallback;
};
static_assert(sizeof(ResidualWorkspaceV3) <= 47616);
static_assert(QMAX <= V3_STAGED && QMAX <= V3_STATES);

struct ResidualRowsV3 {
  const float4* blocks;
  const float4* partial;
  int64_t pitch;
  int nb;

  __device__ __forceinline__ const float4* row(int s) const {
    return s == nb ? partial : blocks + s * pitch;
  }

  __device__ __forceinline__ float4 load(const StagedResidualV3& r, int s, int d) const {
    return s < V3_STAGED ? r.states[s][d] : __ldg(row(s) + d);
  }
};

__device__ __forceinline__ void stage_states_v3(StagedResidualV3& r, ResidualRowsV3 rows) {
  const int tid = threadIdx.x;
#pragma unroll 1
  for (int s = 0; s < V3_STAGED && s <= rows.nb; ++s) {
    const auto* src = rows.row(s);
    auto* dst = r.states[s];
    stage_vector(dst + tid, src + tid);
    stage_vector(dst + THREADS + tid, src + THREADS + tid);
    if (tid < 64) stage_vector(dst + 2 * THREADS + tid, src + 2 * THREADS + tid);
  }
#ifdef __CUDA_ARCH__
  asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
#endif
  __syncthreads();
}

template<class Workspace, class Rows>
__device__ __forceinline__ void staged_weights_v3(Workspace& r, Rows rows,
                                                  const float4* queries, int nq, int H) {
  const int ns = rows.nb + 1;
  const int tid = threadIdx.x, lane = tid % 64;
  const int metrics = 1 + nq;
#pragma unroll 1
  for (int job = tid / 64; job < ns * metrics; job += 4) {
    const int s = job / metrics, metric = job % metrics;
    float4 sum{};
#pragma unroll 1
    for (int d = lane; d < ROW4; d += 64) {
      const float4 v = rows.load(r, s, d);
      const float4 q = metric ? __ldg(queries + (metric - 1) * ROW4 + d) : v;
      sum.x += v.x * q.x;
      sum.y += v.y * q.y;
      sum.z += v.z * q.z;
      sum.w += v.w * q.w;
    }
#pragma unroll 1
    for (int mask = 4; mask; mask >>= 1) {
      sum.x += __shfl_xor_sync(0xffffffff, sum.x, mask);
      sum.y += __shfl_xor_sync(0xffffffff, sum.y, mask);
      sum.z += __shfl_xor_sync(0xffffffff, sum.z, mask);
      sum.w += __shfl_xor_sync(0xffffffff, sum.w, mask);
    }
    if (lane % 8 == 0) {
      const int warp = lane / 8;
      const int i = ((warp & 1) << 2) | (warp & 2) | (warp >> 2);
      r.sm.partial[s][metric][i] = (sum.x + sum.z) + (sum.y + sum.w);
    }
  }
  __syncthreads();
  if (tid < ns * metrics) {
    const int s = tid % ns, metric = tid / ns;
    const float total = finish_warp_sums(r.sm.partial[s][metric]);
    if (metric == 0) r.sm.inv[s] = rsqrtf(total * (1.0f / static_cast<float>(H)) + 1e-6f);
    else r.sm.weights[metric - 1][s] = total;
  }
  __syncthreads();
  if (tid < nq)
    residual_softmax(r.sm.weights[tid], r.sm.inv, ns, rsqrtf(static_cast<float>(H)));
  __syncthreads();
}

template<bool Fused>
__device__ __forceinline__ void staged_output_v3(StagedResidualV3& r, ResidualRowsV3 rows,
    float4* out, int nq, int normalize) {
#pragma unroll 1
  for (int d = threadIdx.x; d < ROW4; d += THREADS) {
    float4 acc[QMAX]{};
#pragma unroll 1
    for (int s = 0; s <= rows.nb; ++s) {
      float4 v = rows.load(r, s, d);
      if (normalize) {
        const float inv = r.sm.inv[s];
        v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
      }
#pragma unroll
      for (int q = 0; q < QMAX; ++q) if (q < nq) {
        const float w = r.sm.weights[q][s];
        acc[q].x += w * v.x; acc[q].y += w * v.y;
        acc[q].z += w * v.z; acc[q].w += w * v.w;
      }
    }
#pragma unroll
    for (int q = 0; q < QMAX; ++q) if (q < nq) {
      // Only this thread reads state column d after the weights barrier.
      if constexpr (Fused) r.states[q][d] = acc[q];
      else out[q * rows.pitch + d] = acc[q];
    }
  }
}

__device__ __forceinline__ void output_norm_v3(StagedResidualV3& r, const __nv_bfloat16* gamma,
    __nv_bfloat16* out, int64_t pitch, int H, int nq, float eps) {
  __syncthreads();
  const int tid = threadIdx.x;
  // The norm uses the original scalar lane assignment and square-sum order.
#pragma unroll
  for (int q = 0; q < QMAX; ++q) if (q < nq) {
    const auto* row = reinterpret_cast<const float*>(r.states[q]);
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const float x = row[i * THREADS + tid];
      sq += x * x;
    }
    // The query weights have consumed the state reduction scratch.
    save_warp_sum(sq, r.sm.partial[q][0]);
  }
  __syncthreads();
  if (tid < nq)
    r.sm.out_inv[tid] = rsqrtf(finish_warp_sums(r.sm.partial[tid][0]) / static_cast<float>(H) + eps);
  __syncthreads();
#pragma unroll
  for (int q = 0; q < QMAX; ++q) if (q < nq) {
    const auto* row = reinterpret_cast<const float*>(r.states[q]);
    const float inv = r.sm.out_inv[q];
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      out[q * pitch + d] = f32_to_bf16((row[d] * inv) * bf16_to_f32(__ldg(gamma + q * FAST_H_MAX + d)));
    }
  }
}

template<bool Fused>
__device__ __forceinline__ void residual_v3(const float* blocks, const float* partial,
    const float* queries, float* out, const __nv_bfloat16* gamma, __nv_bfloat16* bfout,
    int M, int H, int nb, int nq, int normalize, float eps) {
  const int token = blockIdx.x;
  if (token >= M || nq <= 0 || nq > QMAX) return;
  __shared__ ResidualWorkspaceV3 workspace;
  if (H != FAST_H_MAX || nb < 0 || nb >= V3_STATES ||
      (nb > 0 && !aligned_16(blocks)) || !aligned_16(partial) ||
      !aligned_16(queries) || !aligned_16(out)) {
    residual_token<Fused, true>(blocks, partial, queries, out, gamma, bfout,
                                M, H, nb, nq, normalize, eps, workspace.fallback);
    return;
  }

  // Keep the runtime reciprocal and rsqrt code generation used by residual_token.
  const int h_rt = H + (static_cast<int>(threadIdx.x) >> 31);
  const int64_t vec_offset = int64_t(token) * ROW4;
  const ResidualRowsV3 rows{
      nb > 0 ? reinterpret_cast<const float4*>(blocks) + vec_offset : nullptr,
      reinterpret_cast<const float4*>(partial) + vec_offset, int64_t(M) * ROW4, nb};
  auto& r = workspace.staged;
  stage_states_v3(r, rows);
  staged_weights_v3(r, rows, reinterpret_cast<const float4*>(queries), nq, h_rt);
  if constexpr (Fused) {
    staged_output_v3<true>(r, rows, nullptr, nq, normalize);
    output_norm_v3(r, gamma, bfout + int64_t(token) * H, int64_t(M) * H, h_rt, nq, eps);
  } else {
    staged_output_v3<false>(r, rows, reinterpret_cast<float4*>(out) + vec_offset, nq, normalize);
  }
}
} // namespace

extern "C" __global__ void __launch_bounds__(THREADS, 3) attn_residual_fast_v3_cuda(
    const float* blocks_ptr, const float* partial_ptr, const float* queries_ptr, float* out_ptr,
    int32_t M, int32_t H, int32_t num_blocks, int32_t num_queries, int32_t normalize_values) {
  residual_v3<false>(blocks_ptr, partial_ptr, queries_ptr, out_ptr, nullptr, nullptr,
                     M, H, num_blocks, num_queries, normalize_values, 0.0f);
}

extern "C" __global__ void __launch_bounds__(THREADS, 3) attn_residual_rmsnorm_bf16_v3_cuda(
    const float* blocks_ptr, const float* partial_ptr, const float* queries_ptr,
    const __nv_bfloat16* norm_w_ptr, __nv_bfloat16* out_bf16_ptr, int32_t M, int32_t H,
    int32_t num_blocks, int32_t num_queries, int32_t normalize_values, float eps) {
  residual_v3<true>(blocks_ptr, partial_ptr, queries_ptr, nullptr, norm_w_ptr, out_bf16_ptr,
                    M, H, num_blocks, num_queries, normalize_values, eps);
}

namespace {
constexpr int NORM_VEC_CHUNKS = 3;
constexpr int NORM_VEC_MAX_H = 4 * THREADS * NORM_VEC_CHUNKS;

__device__ __forceinline__ bool norm_vec4_eligible(
    const float* h, const float* m, const __nv_bfloat16* out, int H) {
  return H <= NORM_VEC_MAX_H && (H & 3) == 0 &&
         aligned_16(h) && aligned_16(m) && (reinterpret_cast<uintptr_t>(out) & 7) == 0;
}

__device__ __forceinline__ float accumulate_squares(float sum, float4 v) {
  sum += v.x * v.x;
  sum += v.y * v.y;
  sum += v.z * v.z;
  return sum + v.w * v.w;
}

__device__ __forceinline__ void store_norm_vec4(__nv_bfloat16* out, float4 v) {
  const uint2 bits{pack_bf16_pair(v.x, v.y), pack_bf16_pair(v.z, v.w)};
  *reinterpret_cast<uint2*>(out) = bits;
}

__device__ __forceinline__ void dual_norm_vec4(
    const float* h, const float* m, __nv_bfloat16* out, int H, float eps, float* reduce) {
  const int tid = threadIdx.x;
  float4 hv[NORM_VEC_CHUNKS], mv[NORM_VEC_CHUNKS];
  float sh = 0, sm = 0;
#pragma unroll
  for (int k = 0; k < NORM_VEC_CHUNKS; ++k) {
    const int d = 4 * (k * THREADS + tid);
    hv[k] = d < H ? __ldg(reinterpret_cast<const float4*>(h + d)) : float4{};
    mv[k] = d < H ? __ldg(reinterpret_cast<const float4*>(m + d)) : float4{};
    sh = accumulate_squares(sh, hv[k]);
    sm = accumulate_squares(sm, mv[k]);
  }
  save_warp_sum(sh, reduce);
  save_warp_sum(sm, reduce + WARPS);
  __syncthreads();
  const float inv_dim = 1.0f / float(H);
  const float ih = rsqrtf(finish_warp_sums(reduce) * inv_dim + eps);
  const float im = rsqrtf(finish_warp_sums(reduce + WARPS) * inv_dim + eps);
#pragma unroll
  for (int k = 0; k < NORM_VEC_CHUNKS; ++k) {
    const int d = 4 * (k * THREADS + tid);
    if (d < H) {
      const float4 a = hv[k], b = mv[k];
      store_norm_vec4(out + d, {a.x * ih, a.y * ih, a.z * ih, a.w * ih});
      store_norm_vec4(out + H + d, {b.x * im, b.y * im, b.z * im, b.w * im});
    }
  }
}

template<bool Batched>
__device__ __forceinline__ void dual_norm_scalar(
    const float* h, const float* m, __nv_bfloat16* out, int H, float eps, float* reduce) {
  const int tid = threadIdx.x;
  const int64_t h64 = H;
  const bool cached = Batched && H <= FAST_H_MAX;
  float hv[FAST_H_ELEMS], mv[FAST_H_ELEMS];
  float sh = 0, sm = 0;
  if (cached) {
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      hv[i] = d < H ? h[d] : 0;
      mv[i] = d < H ? m[d] : 0;
      sh += hv[i] * hv[i];
      sm += mv[i] * mv[i];
    }
  } else {
    for (int64_t d = tid; d < h64; d += THREADS) {
      sh += h[d] * h[d];
      sm += m[d] * m[d];
    }
  }
  const float inv_dim = 1.0f / float(H);
  const float ih = rsqrtf(block_reduce_sum(sh, reduce) * inv_dim + eps);
  const float im = rsqrtf(block_reduce_sum(sm, reduce) * inv_dim + eps);
  if (cached) {
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      if (d < H) {
        out[d] = f32_to_bf16(hv[i] * ih);
        out[H + d] = f32_to_bf16(mv[i] * im);
      }
    }
  } else {
    for (int64_t d = tid; d < h64; d += THREADS) {
      out[d] = f32_to_bf16(h[d] * ih);
      out[h64 + d] = f32_to_bf16(m[d] * im);
    }
  }
}

__device__ __forceinline__ void message_gate_norm_vec4(
    const float* h, const float* m, const float* fg, const __nv_bfloat16* w,
    __nv_bfloat16* out, int H, float eps, float* reduce) {
  const int tid = threadIdx.x;
  float4 vals[NORM_VEC_CHUNKS];
  float sq = 0;
#pragma unroll
  for (int k = 0; k < NORM_VEC_CHUNKS; ++k) {
    const int d = 4 * (k * THREADS + tid);
    float4 v{};
    if (d < H) {
      const float4 hv = __ldg(reinterpret_cast<const float4*>(h + d));
      const float4 mv = __ldg(reinterpret_cast<const float4*>(m + d));
      const float4 forget = __ldg(reinterpret_cast<const float4*>(fg + d));
      const float4 gain = __ldg(reinterpret_cast<const float4*>(fg + H + d));
      v = {apply_gate(hv.x, mv.x, forget.x, gain.x), apply_gate(hv.y, mv.y, forget.y, gain.y),
           apply_gate(hv.z, mv.z, forget.z, gain.z), apply_gate(hv.w, mv.w, forget.w, gain.w)};
    }
    vals[k] = v;
    sq = accumulate_squares(sq, v);
  }
  const float inv = rsqrtf(block_reduce_sum(sq, reduce) / float(H) + eps);
#pragma unroll
  for (int k = 0; k < NORM_VEC_CHUNKS; ++k) {
    const int d = 4 * (k * THREADS + tid);
    if (d < H) {
      const uint2 weight = __ldg(reinterpret_cast<const uint2*>(w + d));
      const float4 v = vals[k];
      store_norm_vec4(out + d, {
          (v.x * inv) * packed_bf16_lo(weight.x), (v.y * inv) * packed_bf16_hi(weight.x),
          (v.z * inv) * packed_bf16_lo(weight.y), (v.w * inv) * packed_bf16_hi(weight.y)});
    }
  }
}
} // namespace

extern "C" __global__ void __launch_bounds__(THREADS, 5) dual_rmsnorm_concat_vec4_cuda(
    const float* __restrict__ hidden_ptr, const float* __restrict__ message_ptr,
    __nv_bfloat16* __restrict__ out_ptr, int32_t M, int32_t H, float eps) {
  const int token = blockIdx.x;
  if (token >= M || H <= 0) return;
  const int64_t h64 = H;
  const int64_t row = token;
  const float* h = hidden_ptr + row * h64;
  const float* m = message_ptr + row * h64;
  __nv_bfloat16* out = out_ptr + row * (2 * h64);
  __shared__ float reduce[2 * WARPS];
  if (norm_vec4_eligible(h, m, out, H)) {
    dual_norm_vec4(h, m, out, H, eps, reduce);
  } else {
    dual_norm_scalar<false>(h, m, out, H, eps, reduce);
  }
}

extern "C" __global__ void __launch_bounds__(THREADS, 5) batched_dual_rmsnorm_concat_vec4_cuda(
    const float* hidden_ptr, const float* message_ptr, __nv_bfloat16* out_ptr,
    int32_t M, int32_t H, int32_t branches, int32_t h_branch_stride, float eps) {
  const int token = blockIdx.x, b = blockIdx.y;
  if (token >= M || b >= branches || H <= 0 || h_branch_stride < 0) return;
  const int64_t h64 = H;
  const int64_t row = int64_t(b) * M + token;
  const float* h = hidden_ptr + (int64_t(b) * h_branch_stride + token) * h64;
  const float* m = message_ptr + row * h64;
  __nv_bfloat16* out = out_ptr + row * (2 * h64);
  __shared__ float reduce[2 * WARPS];
  if ((h_branch_stride & 3) == 0 && norm_vec4_eligible(h, m, out, H)) {
    dual_norm_vec4(h, m, out, H, eps, reduce);
  } else {
    dual_norm_scalar<true>(h, m, out, H, eps, reduce);
  }
}

extern "C" __global__ void __launch_bounds__(THREADS, 5) message_gate_apply_fg_rmsnorm_vec4_cuda(
    const float* hidden_ptr, const float* message_ptr, const float* fg_pre_ptr,
    const __nv_bfloat16* w_ptr, __nv_bfloat16* out_ptr, int32_t M, int32_t H,
    int32_t branches, int32_t h_branch_stride, int32_t w_branch_stride, float eps) {
  const int token = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
  if (token >= M || b >= branches || H <= 0 || h_branch_stride < 0 || w_branch_stride < 0) return;
  const int64_t h64 = H;
  const int64_t row = int64_t(b) * M + token;
  const float* h = hidden_ptr + (int64_t(b) * h_branch_stride + token) * h64;
  const float* m = message_ptr + row * h64;
  const float* fg = fg_pre_ptr + row * (2 * h64);
  const __nv_bfloat16* w = w_ptr + int64_t(b) * w_branch_stride;
  __nv_bfloat16* out = out_ptr + row * h64;
  __shared__ float reduce[WARPS + 1];
  if (((h_branch_stride | w_branch_stride) & 3) == 0 && norm_vec4_eligible(h, m, out, H) &&
      aligned_16(fg) && (reinterpret_cast<uintptr_t>(w) & 7) == 0) {
    message_gate_norm_vec4(h, m, fg, w, out, H, eps, reduce);
    return;
  }
  float vals[FAST_H_ELEMS], sq = 0;
  if (H <= FAST_H_MAX) {
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      vals[i] = d < H ? apply_gate(h[d], m[d], fg[d], fg[H + d]) : 0;
      sq += vals[i] * vals[i];
    }
  } else {
    for (int64_t d = tid; d < h64; d += THREADS) {
      const float v = apply_gate(h[d], m[d], fg[d], fg[h64 + d]);
      sq += v * v;
    }
  }
  const float inv = rsqrtf(block_reduce_sum(sq, reduce) / float(H) + eps);
  if (H <= FAST_H_MAX) {
#pragma unroll
    for (int i = 0; i < FAST_H_ELEMS; ++i) {
      const int d = i * THREADS + tid;
      if (d < H) out[d] = f32_to_bf16((vals[i] * inv) * bf16_to_f32(w[d]));
    }
  } else {
    for (int64_t d = tid; d < h64; d += THREADS)
      out[d] = f32_to_bf16((apply_gate(h[d], m[d], fg[d], fg[h64 + d]) * inv) * bf16_to_f32(w[d]));
  }
}

namespace {
constexpr int FIR_WARP_CHANNELS = 16;
constexpr int FIR_PREFILL_CHANNELS = THREADS * 4;

__device__ __forceinline__ float4 fir_unpack4(uint2 bits) {
  return {packed_bf16_lo(bits.x), packed_bf16_hi(bits.x),
          packed_bf16_lo(bits.y), packed_bf16_hi(bits.y)};
}

__device__ __forceinline__ uint32_t fir_bf16_pair(float lo, float hi) {
  return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
}

__device__ __forceinline__ uint2 fir_pack4(float4 v) {
  return {fir_bf16_pair(v.x, v.y), fir_bf16_pair(v.z, v.w)};
}

__device__ __forceinline__ float4 fir_load4(const __nv_bfloat16* p) {
  return fir_unpack4(*reinterpret_cast<const uint2*>(p));
}

// Keep vector stores when ptxas schedules the four channels independently.
__device__ __forceinline__ void fir_store4(__nv_bfloat16* p, float4 v) {
  const uint2 bits = fir_pack4(v);
#if defined(__CUDA_ARCH__)
  asm volatile("st.global.v2.u32 [%0], {%1, %2};"
               :: "l"(__cvta_generic_to_global(p)), "r"(bits.x), "r"(bits.y) : "memory");
#else
  *reinterpret_cast<uint2*>(p) = bits;
#endif
}

__device__ __forceinline__ void fir_store4(float* p, float4 v) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(__cvta_generic_to_global(p)), "f"(v.x), "f"(v.y),
                  "f"(v.z), "f"(v.w) : "memory");
#else
  *reinterpret_cast<float4*>(p) = v;
#endif
}

__device__ __forceinline__ float fir_epilogue(FirTaps taps, float4 w, float residual, int mode) {
  const auto [h0, h1, h2, xt] = taps;
  // The scalar SM80 kernels round tap 1's product, then fuse taps 0, 2 and 3.
  const float conv01 = __fmaf_rn(h0, w.x, __fmul_rn(h1, w.y));
  const float conv012 = __fmaf_rn(h2, w.z, conv01);
  const float conv = __fmaf_rn(xt, w.w, conv012);
  float y = bf16_to_f32(f32_to_bf16(__fmul_rn(__fadd_rn(conv, xt), rsqrtf(5.0f))));
  if (mode >= 2) y = __fadd_rn(residual, y);
  if (mode == 3) y = bf16_to_f32(f32_to_bf16(y));
  return y;
}

__device__ __forceinline__ float4 fir_scalar_weights(const __nv_bfloat16* w) {
  return {bf16_to_f32(w[0]), bf16_to_f32(w[1]), bf16_to_f32(w[2]), bf16_to_f32(w[3])};
}

template<int Channels>
__device__ __forceinline__ bool fir_kv_tile(int C, bool& value, int64_t& c0) {
  if (C <= 0) return false;
  const unsigned tiles = 1 + (C - 1) / Channels;
  value = blockIdx.y >= tiles;
  const unsigned tile = blockIdx.y - (value ? tiles : 0);
  c0 = int64_t(tile) * Channels;
  return tile < tiles;
}

struct FirWarpTile {
  float4 state[3][4];
  uint2 weights[FIR_WARP_CHANNELS];
  float4 input[4], residual[4], output[4];
};

__device__ __forceinline__ float fir_lane(const float4* tile, int lane) {
  return reinterpret_cast<const float*>(tile)[lane];
}

__device__ __forceinline__ void fir_set_lane(float4* tile, int lane, float value) {
  reinterpret_cast<float*>(tile)[lane] = value;
}

template<bool Kv>
__device__ __forceinline__ void fir_sequence(
    const __nv_bfloat16* x, const __nv_bfloat16* weights, float* state, float* window,
    const float* residual, float* out, __nv_bfloat16* bfout, const int32_t* slots,
    const int32_t* starts, int B, int C, int64_t c0, int stride, int window_stride,
    int record_window, int mode) {
  const int64_t b = blockIdx.x;
  if (b >= B || c0 >= C) return;
  const int64_t start = starts[b], end = starts[b + 1];
  const int slot = slots[b];
  if (end <= start || slot < 0) return;

  state += int64_t(slot) * 3 * C + c0;
  window = record_window && window_stride >= 3
      ? window + int64_t(slot) * window_stride * C + c0 : nullptr;
  weights += 4 * c0;
  const int lane = threadIdx.x;
  const bool vector = (C & 15) == 0 && (stride & 7) == 0 &&
      aligned_16(x) && aligned_16(weights) && aligned_16(state) && aligned_16(window) &&
      (Kv ? aligned_16(bfout) : aligned_16(out) &&
       (mode == 1 || aligned_16(residual)) && (mode != 3 || aligned_16(bfout)));
  if (!vector) {
    if (lane >= FIR_WARP_CHANNELS || c0 + lane >= C) return;
    FirTaps h{state[lane], state[int64_t(C) + lane], state[2LL * C + lane], 0.0f};
    if (window) {
      window[lane] = h.h0;
      window[int64_t(C) + lane] = h.h1;
      window[2LL * C + lane] = h.h2;
    }
    const float4 w = fir_scalar_weights(weights + 4 * lane);
#pragma unroll 1
    for (int64_t tok = start; tok < end; ++tok) {
      const int64_t c = c0 + lane, idx = tok * C + c, row = tok - start + 3;
      h.xt = bf16_to_f32(x[tok * stride + c]);
      if (window && row < window_stride) window[row * C + lane] = h.xt;
      const float y = fir_epilogue(h, w, !Kv && mode >= 2 ? residual[idx] : 0.0f, mode);
      if (Kv || mode == 3) bfout[idx] = f32_to_bf16(y);
      if constexpr (!Kv) out[idx] = y;
      h = {h.h1, h.h2, h.xt, 0.0f};
    }
    state[lane] = h.h0;
    state[int64_t(C) + lane] = h.h1;
    state[2LL * C + lane] = h.h2;
    return;
  }

  __shared__ FirWarpTile tile;
  if (lane < 8) {
    const auto w = reinterpret_cast<const uint4*>(weights)[lane];
    tile.weights[2 * lane] = {w.x, w.y};
    tile.weights[2 * lane + 1] = {w.z, w.w};
  }
  if (lane < 4) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const float4 h = reinterpret_cast<const float4*>(state + int64_t(i) * C)[lane];
      tile.state[i][lane] = h;
      if (window) reinterpret_cast<float4*>(window + int64_t(i) * C)[lane] = h;
    }
  }
  __syncwarp();

  FirTaps h{};
  float4 w{};
  if (lane < FIR_WARP_CHANNELS) {
    h = {fir_lane(tile.state[0], lane), fir_lane(tile.state[1], lane),
         fir_lane(tile.state[2], lane), 0.0f};
    w = fir_unpack4(tile.weights[lane]);
  }
  for (int64_t tok = start; tok < end; ++tok) {
    const int64_t idx = tok * C + c0, row = tok - start + 3;
    if (lane < 2) {
      const auto bits = reinterpret_cast<const uint4*>(x + tok * stride + c0)[lane];
      const float4 lo = fir_unpack4({bits.x, bits.y}), hi = fir_unpack4({bits.z, bits.w});
      tile.input[2 * lane] = lo;
      tile.input[2 * lane + 1] = hi;
      if (window && row < window_stride) {
        auto* dst = reinterpret_cast<float4*>(window + row * C);
        dst[2 * lane] = lo;
        dst[2 * lane + 1] = hi;
      }
    }
    if (!Kv && mode >= 2 && lane < 4)
      tile.residual[lane] = reinterpret_cast<const float4*>(residual + idx)[lane];
    __syncwarp();
    if (lane < FIR_WARP_CHANNELS) {
      h.xt = fir_lane(tile.input, lane);
      const float r = !Kv && mode >= 2 ? fir_lane(tile.residual, lane) : 0.0f;
      fir_set_lane(tile.output, lane, fir_epilogue(h, w, r, mode));
      h = {h.h1, h.h2, h.xt, 0.0f};
    }
    __syncwarp();
    if (!Kv && lane < 4)
      reinterpret_cast<float4*>(out + idx)[lane] = tile.output[lane];
    if ((Kv || mode == 3) && lane < 2) {
      const uint2 lo = fir_pack4(tile.output[2 * lane]), hi = fir_pack4(tile.output[2 * lane + 1]);
      store_bf16_vec8(bfout + idx + 8 * lane, {lo.x, lo.y, hi.x, hi.y});
    }
  }
  if (lane < FIR_WARP_CHANNELS) {
    fir_set_lane(tile.state[0], lane, h.h0);
    fir_set_lane(tile.state[1], lane, h.h1);
    fir_set_lane(tile.state[2], lane, h.h2);
  }
  __syncwarp();
  if (lane < 4) {
#pragma unroll
    for (int i = 0; i < 3; ++i)
      reinterpret_cast<float4*>(state + int64_t(i) * C)[lane] = tile.state[i][lane];
  }
}

template<bool Kv>
__device__ __forceinline__ void fir_token(
    const __nv_bfloat16* x, const __nv_bfloat16* weights, const float* state, const float* residual,
    float* out, __nv_bfloat16* bfout, const int32_t* slots, const int32_t* starts,
    int B, int C, int64_t c0, int stride, int mode) {
  const int64_t tok = blockIdx.x;
  if (c0 >= C || B <= 0 || tok >= starts[B]) return;
  int lo = 0, hi = B;
  while (lo + 1 < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (starts[mid] <= tok) lo = mid;
    else hi = mid;
  }
  const int slot = slots[lo];
  const int64_t t = tok - starts[lo];
  if (slot < 0 || t < 0) return;

  const auto* cur = x + tok * stride + c0;
  const auto* st = state + int64_t(slot) * 3 * C + c0;
  const auto* w = weights + 4 * c0;
  const int64_t idx = tok * C + c0;

  const bool vector = (C & 3) == 0 && (stride & 3) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 7) == 0 &&
      aligned_16(state) && aligned_16(weights) &&
      (Kv || (aligned_16(out) && (mode == 1 || aligned_16(residual)))) &&
      (!(Kv || mode == 3) || (reinterpret_cast<uintptr_t>(bfout) & 7) == 0);
  if (vector) {
    const float4 xt = fir_load4(cur);
    const float4 h2 = t >= 1 ? fir_load4(cur - stride)
                             : *reinterpret_cast<const float4*>(st + 2LL * C);
    const float4 h1 = t >= 2 ? fir_load4(cur - 2LL * stride)
                             : *reinterpret_cast<const float4*>(st + (1 + t) * C);
    const float4 h0 = t >= 3 ? fir_load4(cur - 3LL * stride)
                             : *reinterpret_cast<const float4*>(st + t * C);
    const auto w01 = reinterpret_cast<const uint4*>(w)[0];
    const auto w23 = reinterpret_cast<const uint4*>(w)[1];
    const float4 r = !Kv && mode >= 2 ? *reinterpret_cast<const float4*>(residual + idx) : float4{};
    const float4 y{
        fir_epilogue({h0.x, h1.x, h2.x, xt.x}, fir_unpack4({w01.x, w01.y}), r.x, mode),
        fir_epilogue({h0.y, h1.y, h2.y, xt.y}, fir_unpack4({w01.z, w01.w}), r.y, mode),
        fir_epilogue({h0.z, h1.z, h2.z, xt.z}, fir_unpack4({w23.x, w23.y}), r.z, mode),
        fir_epilogue({h0.w, h1.w, h2.w, xt.w}, fir_unpack4({w23.z, w23.w}), r.w, mode)};
    if (Kv || mode == 3) fir_store4(bfout + idx, y);
    if constexpr (!Kv) fir_store4(out + idx, y);
    return;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (c0 + i >= C) break;
    const FirTaps taps{
        t >= 3 ? bf16_to_f32(cur[i - 3LL * stride]) : st[t * C + i],
        t >= 2 ? bf16_to_f32(cur[i - 2LL * stride]) : st[(1 + t) * C + i],
        t >= 1 ? bf16_to_f32(cur[i - int64_t(stride)]) : st[2LL * C + i],
        bf16_to_f32(cur[i])};
    const float r = !Kv && mode >= 2 ? residual[idx + i] : 0.0f;
    const float y = fir_epilogue(taps, fir_scalar_weights(w + 4 * i), r, mode);
    if (Kv || mode == 3) bfout[idx + i] = f32_to_bf16(y);
    if constexpr (!Kv) out[idx + i] = y;
  }
}
} // namespace

extern "C" __global__ void __launch_bounds__(32) static_sconv4_epilogue_vec8_cuda(
    const __nv_bfloat16* x_ptr, const __nv_bfloat16* weight_ptr, float* state_ptr, float* window_ptr,
    const float* residual_in_ptr, float* residual_out_ptr, __nv_bfloat16* x_bf16_out_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr,
    int32_t B, int32_t C, int32_t window_stride, int32_t record_window, int32_t epilogue_mode) {
  if (epilogue_mode < 1 || epilogue_mode > 3) return;
  fir_sequence<false>(x_ptr, weight_ptr, state_ptr, window_ptr, residual_in_ptr, residual_out_ptr,
      x_bf16_out_ptr, slot_ids_ptr, seq_starts_ptr, B, C, int64_t(blockIdx.y) * FIR_WARP_CHANNELS,
      C, window_stride, record_window, epilogue_mode);
}

extern "C" __global__ void __launch_bounds__(32) static_kv_sconv4_strided_vec8_cuda(
    const __nv_bfloat16* k_in_ptr, const __nv_bfloat16* v_in_ptr,
    const __nv_bfloat16* k_weight_ptr, const __nv_bfloat16* v_weight_ptr,
    float* k_state_ptr, float* v_state_ptr, float* k_window_ptr, float* v_window_ptr,
    __nv_bfloat16* k_out_ptr, __nv_bfloat16* v_out_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr,
    int32_t B, int32_t C, int32_t window_stride, int32_t record_window, int32_t kv_in_stride) {
  bool v;
  int64_t c0;
  if (kv_in_stride < C || !fir_kv_tile<FIR_WARP_CHANNELS>(C, v, c0)) return;
  fir_sequence<true>(v ? v_in_ptr : k_in_ptr, v ? v_weight_ptr : k_weight_ptr,
      v ? v_state_ptr : k_state_ptr, v ? v_window_ptr : k_window_ptr, nullptr, nullptr,
      v ? v_out_ptr : k_out_ptr, slot_ids_ptr, seq_starts_ptr, B, C, c0,
      kv_in_stride, window_stride, record_window, 0);
}

extern "C" __global__ void __launch_bounds__(THREADS) static_kv_sconv4_strided_par_cuda(
    const __nv_bfloat16* k_in_ptr, const __nv_bfloat16* v_in_ptr,
    const __nv_bfloat16* k_weight_ptr, const __nv_bfloat16* v_weight_ptr,
    const float* k_state_ptr, const float* v_state_ptr,
    __nv_bfloat16* k_out_ptr, __nv_bfloat16* v_out_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr, int32_t B, int32_t C,
    int32_t kv_in_stride) {
  bool v;
  int64_t c0;
  if (kv_in_stride < C || !fir_kv_tile<FIR_PREFILL_CHANNELS>(C, v, c0)) return;
  fir_token<true>(v ? v_in_ptr : k_in_ptr, v ? v_weight_ptr : k_weight_ptr,
      v ? v_state_ptr : k_state_ptr, nullptr, nullptr, v ? v_out_ptr : k_out_ptr,
      slot_ids_ptr, seq_starts_ptr, B, C, c0 + 4LL * threadIdx.x, kv_in_stride, 0);
}

extern "C" __global__ void __launch_bounds__(64) sconv4_advance_state_dual_strided_cuda(
    const __nv_bfloat16* x0_ptr, float* st0_ptr, const __nv_bfloat16* x1_ptr, float* st1_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr, int32_t B, int32_t C,
    int32_t kv_in_stride) {
  bool v;
  int64_t c0;
  const int64_t b = blockIdx.x;
  if (b >= B || kv_in_stride < C || !fir_kv_tile<64>(C, v, c0)) return;
  const int64_t c = c0 + threadIdx.x;
  if (c >= C) return;
  const int64_t end = seq_starts_ptr[b + 1], len = end - seq_starts_ptr[b];
  const int slot = slot_ids_ptr[b];
  if (len <= 0 || slot < 0) return;
  float* st = (v ? st1_ptr : st0_ptr) + int64_t(slot) * 3 * C + c;
  const auto* last = (v ? x1_ptr : x0_ptr) + (end - 1) * kv_in_stride + c;
  st[0] = len >= 3 ? bf16_to_f32(last[-2LL * kv_in_stride]) : st[len * C];
  st[C] = len >= 2 ? bf16_to_f32(last[-int64_t(kv_in_stride)]) : st[2LL * C];
  st[2LL * C] = bf16_to_f32(*last);
}

extern "C" __global__ void __launch_bounds__(THREADS) static_sconv4_epilogue_par_vec4_cuda(
    const __nv_bfloat16* x_ptr, const __nv_bfloat16* weight_ptr, const float* state_ptr,
    const float* residual_in_ptr, float* residual_out_ptr, __nv_bfloat16* x_bf16_out_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr, int32_t B, int32_t C,
    int32_t epilogue_mode) {
  if (epilogue_mode < 1 || epilogue_mode > 3) return;
  fir_token<false>(x_ptr, weight_ptr, state_ptr, residual_in_ptr, residual_out_ptr, x_bf16_out_ptr,
      slot_ids_ptr, seq_starts_ptr, B, C,
      int64_t(blockIdx.y) * FIR_PREFILL_CHANNELS + 4LL * threadIdx.x, C, epilogue_mode);
}

namespace {
struct ResidualVec4Workspace {
  ResidualStorage<ATTN_RES_MAX_STATES, V3_STATES> sm;
};
static_assert(sizeof(ResidualVec4Workspace) <= 2048);

struct ResidualVec4Rows : ResidualRowsV3 {
  __device__ __forceinline__ float4 load(const ResidualVec4Workspace&, int s, int d) const {
    return __ldg(row(s) + d);
  }
};

template<int Queries>
__device__ __forceinline__ void residual_vec4_accumulate(
    const ResidualVec4Workspace& r, ResidualVec4Rows rows, int d, int nq,
    int normalize, float4 (&acc)[Queries]) {
#pragma unroll 1
  for (int s = 0; s <= rows.nb; ++s) {
    float4 v = rows.load(r, s, d);
    if (normalize) {
      const float inv = r.sm.inv[s];
      v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
    }
#pragma unroll
    for (int q = 0; q < Queries; ++q) if (Queries == 1 || q < nq) {
      const float w = r.sm.weights[q][s];
      acc[q].x += w * v.x; acc[q].y += w * v.y;
      acc[q].z += w * v.z; acc[q].w += w * v.w;
    }
  }
}

// Exchange the 4x4 matrix of vector components and eight-lane groups.
__device__ __forceinline__ float4 residual_transpose4(float4 v, int quarter) {
  const bool odd = quarter & 1;
  const float a = __shfl_xor_sync(0xffffffff, odd ? v.x : v.y, 8);
  const float b = __shfl_xor_sync(0xffffffff, odd ? v.z : v.w, 8);
  v = odd ? float4{a, v.y, b, v.w} : float4{v.x, a, v.z, b};
  const bool high = quarter & 2;
  const float c = __shfl_xor_sync(0xffffffff, high ? v.x : v.z, 16);
  const float d = __shfl_xor_sync(0xffffffff, high ? v.y : v.w, 16);
  return high ? float4{c, d, v.z, v.w} : float4{v.x, v.y, c, d};
}

template<int Queries>
__device__ __forceinline__ void residual_vec4_norm(
    ResidualVec4Workspace& r, ResidualVec4Rows rows, const __nv_bfloat16* gamma,
    __nv_bfloat16* out, int nq, int normalize, int H, float eps) {
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  // Keep the four 256-scalar strides in one warp so the nine legacy terms
  // can be summed in order. This permutes the owners of the same 576 vectors.
  const int d0 = (lane % 8) + 8 * warp + 64 * (lane / 8);
  const int quarter = lane / 8;
  float tail[Queries]{};
  {
    float4 tail4[Queries]{};
    if (quarter == 0)
      residual_vec4_accumulate(r, rows, d0 + 2 * THREADS, nq, normalize, tail4);
    // Distribute the third vector's components across the warp to keep nine floats per query.
#pragma unroll
    for (int q = 0; q < Queries; ++q) if (Queries == 1 || q < nq) {
      const auto v = tail4[q];
      const int mask = quarter * 8;
      const float x = __shfl_xor_sync(0xffffffff, v.x, mask);
      const float y = __shfl_xor_sync(0xffffffff, v.y, mask);
      const float z = __shfl_xor_sync(0xffffffff, v.z, mask);
      const float w = __shfl_xor_sync(0xffffffff, v.w, mask);
      tail[q] = quarter == 0 ? x : quarter == 1 ? y : quarter == 2 ? z : w;
    }
  }

  float4 acc[2][Queries]{};
  residual_vec4_accumulate(r, rows, d0, nq, normalize, acc[0]);
  residual_vec4_accumulate(r, rows, d0 + THREADS, nq, normalize, acc[1]);
#pragma unroll
  for (int q = 0; q < Queries; ++q) if (Queries == 1 || q < nq) {
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float4 v = residual_transpose4(acc[i][q], quarter);
      sq += v.x * v.x;
      sq += v.y * v.y;
      sq += v.z * v.z;
      sq += v.w * v.w;
    }
    sq += tail[q] * tail[q];
#pragma unroll
    for (int mask = 4; mask; mask >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, mask);
    sq += __shfl_xor_sync(0xffffffff, sq, 16);
    sq += __shfl_xor_sync(0xffffffff, sq, 8);
    const int i = ((warp & 1) << 2) | (warp & 2) | (warp >> 2);
    if (lane == 0) r.sm.norm[q][i] = sq;
  }
  __syncthreads();
  if (tid < nq) r.sm.out_inv[tid] = rsqrtf(finish_warp_sums(r.sm.norm[tid]) / float(H) + eps);
  __syncthreads();
#pragma unroll
  for (int q = 0; q < Queries; ++q) if (Queries == 1 || q < nq) {
    const float inv = r.sm.out_inv[q];
    const float4 tail4{tail[q], __shfl_xor_sync(0xffffffff, tail[q], 8),
                       __shfl_xor_sync(0xffffffff, tail[q], 16),
                       __shfl_xor_sync(0xffffffff, tail[q], 24)};
#pragma unroll
    for (int i = 0; i < 3; ++i) if (i < 2 || quarter == 0) {
      const int d = 4 * (d0 + i * THREADS);
      const auto* g = reinterpret_cast<const uint2*>(gamma + q * FAST_H_MAX + d);
      const auto w = __ldg(g);
      const float4 v = i < 2 ? acc[i][q] : tail4;
      store_norm_vec4(out + q * rows.pitch * 4 + d, {
          (v.x * inv) * packed_bf16_lo(w.x), (v.y * inv) * packed_bf16_hi(w.x),
          (v.z * inv) * packed_bf16_lo(w.y), (v.w * inv) * packed_bf16_hi(w.y)});
    }
  }
}

template<bool Fused>
__device__ __forceinline__ void residual_vec4(
    const float* blocks, const float* partial, const float* queries, float* out,
    const __nv_bfloat16* gamma, __nv_bfloat16* bfout,
    int M, int H, int nb, int nq, int normalize, float eps) {
  const int token = blockIdx.x;
  if (token >= M || nq < 1 || nq > QMAX) return;
  __shared__ ResidualVec4Workspace r;
  const uintptr_t addr = (nb > 0 ? reinterpret_cast<uintptr_t>(blocks) : 0) |
      reinterpret_cast<uintptr_t>(partial) | reinterpret_cast<uintptr_t>(queries) |
      reinterpret_cast<uintptr_t>(out);
  const uintptr_t bfaddr = reinterpret_cast<uintptr_t>(gamma) | reinterpret_cast<uintptr_t>(bfout);
  if (H != FAST_H_MAX || nb < 0 || nb >= V3_STATES || (addr & 15) || (Fused && (bfaddr & 7))) {
    residual_token<Fused, true>(blocks, partial, queries, out, gamma, bfout,
                               M, H, nb, nq, normalize, eps, r.sm);
    return;
  }

  const int64_t offset = int64_t(token) * ROW4;
  const ResidualVec4Rows rows{{nb ? reinterpret_cast<const float4*>(blocks) + offset : nullptr,
                              reinterpret_cast<const float4*>(partial) + offset,
                              int64_t(M) * ROW4, nb}};
  // Keep the runtime reciprocal and rsqrt rounding used by v3 and the scalar fallback.
  const int h_rt = H + (int(threadIdx.x) >> 31);
  staged_weights_v3(r, rows, reinterpret_cast<const float4*>(queries), nq, h_rt);
  if constexpr (Fused) {
    if (nq == 1) residual_vec4_norm<1>(r, rows, gamma, bfout + 4 * offset, 1, normalize, h_rt, eps);
    else residual_vec4_norm<QMAX>(r, rows, gamma, bfout + 4 * offset, nq, normalize, h_rt, eps);
  } else {
    auto* dst = reinterpret_cast<float4*>(out) + offset;
#pragma unroll 1
    for (int d = threadIdx.x; d < ROW4; d += THREADS) {
      float4 acc[QMAX]{};
      residual_vec4_accumulate(r, rows, d, nq, normalize, acc);
#pragma unroll
      for (int q = 0; q < QMAX; ++q) if (q < nq) dst[q * rows.pitch + d] = acc[q];
    }
  }
}
} // namespace

extern "C" __global__ void __launch_bounds__(THREADS, 5) attn_residual_fast_vec4_cuda(
    const float* __restrict__ blocks_ptr, const float* __restrict__ partial_ptr,
    const float* __restrict__ queries_ptr, float* __restrict__ out_ptr,
    int32_t M, int32_t H, int32_t num_blocks, int32_t num_queries, int32_t normalize_values) {
  residual_vec4<false>(blocks_ptr, partial_ptr, queries_ptr, out_ptr, nullptr, nullptr,
                       M, H, num_blocks, num_queries, normalize_values, 0.0f);
}

extern "C" __global__ void __launch_bounds__(THREADS, 4) attn_residual_rmsnorm_vec4_cuda(
    const float* __restrict__ blocks_ptr, const float* __restrict__ partial_ptr,
    const float* __restrict__ queries_ptr, const __nv_bfloat16* __restrict__ norm_w_ptr,
    __nv_bfloat16* __restrict__ out_bf16_ptr, int32_t M, int32_t H, int32_t num_blocks,
    int32_t num_queries, int32_t normalize_values, float eps) {
  residual_vec4<true>(blocks_ptr, partial_ptr, queries_ptr, nullptr, norm_w_ptr, out_bf16_ptr,
                      M, H, num_blocks, num_queries, normalize_values, eps);
}

namespace {
constexpr int MOE_PAR_TOKENS = 8;
constexpr int MOE_PAR_CHANNELS = 64;
constexpr int FIR_HISTORY = 3;

struct MoeFirTile {
  float xt[MOE_PAR_TOKENS + FIR_HISTORY][MOE_PAR_CHANNELS];
  int starts[MOE_PAR_TOKENS];
  int slots[MOE_PAR_TOKENS];
};
static_assert(sizeof(MoeFirTile) <= 4096);

template<bool ApplyWeights, int Width>
__device__ __forceinline__ void moe_fir_input(
    const __nv_bfloat16* partial, const float* weights, float* dst,
    int64_t tok, int64_t c, int C) {
  const auto* src = partial + tok * 8 * C + c;
  float acc[Width]{};
#pragma unroll
  for (int rank = 0; rank < 8; ++rank) {
    const float w = ApplyWeights ? weights[tok * 8 + rank] : 0.0f;
    const auto* row = src + int64_t(rank) * C;
    if constexpr (Width == 8) {
      const auto packed = __ldg(reinterpret_cast<const uint4*>(row));
      const uint32_t pairs[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        acc[2 * p] = moe_rank_accumulate<ApplyWeights>(acc[2 * p], packed_bf16_lo(pairs[p]), w);
        acc[2 * p + 1] = moe_rank_accumulate<ApplyWeights>(acc[2 * p + 1], packed_bf16_hi(pairs[p]), w);
      }
    } else {
      acc[0] = moe_rank_accumulate<ApplyWeights>(acc[0], bf16_to_f32(__ldg(row)), w);
    }
  }
#pragma unroll
  for (int i = 0; i < Width; ++i) dst[i] = bf16_to_f32(f32_to_bf16(acc[i]));
}

template<int Width>
__device__ __forceinline__ void moe_fir_stage_tile(
    MoeFirTile& tile, const __nv_bfloat16* partial, const float* weights,
    int64_t t0, int64_t c0, int C, bool apply_weights) {
  constexpr int Chunks = MOE_PAR_CHANNELS / Width;
  constexpr int Rows = MOE_PAR_TOKENS + FIR_HISTORY;
  for (int i = threadIdx.x; i < Rows * Chunks; i += THREADS) {
    const int row = i / Chunks, token = row - FIR_HISTORY;
    const int channel = (i % Chunks) * Width;
    const int64_t tok = t0 + token, c = c0 + channel;
    // The left halo can only belong to the sequence containing t0.
    const int owner = token < 0 ? 0 : token;
    if (tile.slots[owner] < 0 || tok < tile.starts[owner] || c >= C) continue;
    auto* dst = tile.xt[row] + channel;
    if (apply_weights) moe_fir_input<true, Width>(partial, weights, dst, tok, c, C);
    else moe_fir_input<false, Width>(partial, nullptr, dst, tok, c, C);
  }
}

template<int Width>
__device__ __forceinline__ void moe_fir_advance(
    const __nv_bfloat16* partial, const float* weights, float* state,
    int64_t end, int len, int64_t c0, int C, bool apply_weights) {
  constexpr int Chunks = MOE_PAR_CHANNELS / Width;
  const int count = len < FIR_HISTORY ? len : FIR_HISTORY;
  // A short sequence retains old history. Shift it before assigning independent token rows.
  if (len < FIR_HISTORY) {
    const int i = threadIdx.x;
    if (i < MOE_PAR_CHANNELS && c0 + i < C) {
#pragma unroll
      for (int h = 0; h < FIR_HISTORY - 1; ++h)
        if (h < FIR_HISTORY - len) state[int64_t(h) * C + i] = state[int64_t(h + len) * C + i];
    }
    __syncthreads();
  }
  const int token = threadIdx.x / Chunks;
  const int channel = (threadIdx.x % Chunks) * Width;
  const int64_t c = c0 + channel;
  if (token >= count || c >= C) return;
  const int64_t tok = end - count + token;
  auto* dst = state + int64_t(FIR_HISTORY - count + token) * C + channel;
  if (apply_weights) moe_fir_input<true, Width>(partial, weights, dst, tok, c, C);
  else moe_fir_input<false, Width>(partial, nullptr, dst, tok, c, C);
}
} // namespace

extern "C" __global__ void __launch_bounds__(THREADS, 4) static_sconv4_moe_epilogue_par8_cuda(
    const __nv_bfloat16* moe_partial_ptr, const float* topk_weights_ptr,
    const __nv_bfloat16* weight_ptr, const float* state_ptr, const float* residual_in_ptr,
    float* residual_out_ptr, __nv_bfloat16* x_bf16_out_ptr, const int32_t* slot_ids_ptr,
    const int32_t* seq_starts_ptr, int32_t B, int32_t C, int32_t apply_weights,
    int32_t epilogue_mode) {
  const int64_t t0 = int64_t(blockIdx.x) * MOE_PAR_TOKENS;
  const int64_t c0 = int64_t(blockIdx.y) * MOE_PAR_CHANNELS;
  if (B <= 0 || c0 >= C || epilogue_mode < 1 || epilogue_mode > 3) return;
  const int end = seq_starts_ptr[B];
  if (t0 >= end) return;

  __shared__ MoeFirTile tile;
  const int tid = threadIdx.x;
  if (tid < MOE_PAR_TOKENS) {
    const int64_t tok = t0 + tid;
    if (tok < end && tok >= seq_starts_ptr[0]) {
      int lo = 0, hi = B;
      while (lo + 1 < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (seq_starts_ptr[mid] <= tok) lo = mid;
        else hi = mid;
      }
      tile.starts[tid] = seq_starts_ptr[lo];
      tile.slots[tid] = slot_ids_ptr[lo];
    } else {
      tile.starts[tid] = end;
      tile.slots[tid] = -1;
    }
  }
  __syncthreads();

  if ((C & 7) == 0 && aligned_16(moe_partial_ptr))
    moe_fir_stage_tile<8>(tile, moe_partial_ptr, topk_weights_ptr, t0, c0, C, apply_weights != 0);
  else
    moe_fir_stage_tile<1>(tile, moe_partial_ptr, topk_weights_ptr, t0, c0, C, apply_weights != 0);
  __syncthreads();

  const int token = tid / 32, slot = tile.slots[token];
  if (slot < 0) return;
  const int64_t tok = t0 + token, t = tok - tile.starts[token];
  const float* st = state_ptr + int64_t(slot) * FIR_HISTORY * C;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int channel = tid % 32 + 32 * i;
    const int64_t c = c0 + channel;
    if (c >= C) continue;
    const int row = token + FIR_HISTORY;
    const FirTaps taps{
        t >= 3 ? tile.xt[row - 3][channel] : st[t * C + c],
        t >= 2 ? tile.xt[row - 2][channel] : st[(1 + t) * C + c],
        t >= 1 ? tile.xt[row - 1][channel] : st[2LL * C + c],
        tile.xt[row][channel]};
    const int64_t idx = tok * C + c;
    const float residual = epilogue_mode >= 2 ? residual_in_ptr[idx] : 0.0f;
    const float y = fir_epilogue(taps, fir_scalar_weights(weight_ptr + 4 * c), residual, epilogue_mode);
    residual_out_ptr[idx] = y;
    if (epilogue_mode == 3) x_bf16_out_ptr[idx] = f32_to_bf16(y);
  }
}

extern "C" __global__ void __launch_bounds__(THREADS, 4) sconv4_advance_state_moe_vec8_cuda(
    const __nv_bfloat16* moe_partial_ptr, const float* topk_weights_ptr, float* state_ptr,
    const int32_t* slot_ids_ptr, const int32_t* seq_starts_ptr,
    int32_t B, int32_t C, int32_t apply_weights) {
  const int64_t b = blockIdx.x, c0 = int64_t(blockIdx.y) * MOE_PAR_CHANNELS;
  if (b >= B || c0 >= C) return;
  const int end = seq_starts_ptr[b + 1], len = end - seq_starts_ptr[b], slot = slot_ids_ptr[b];
  if (len <= 0 || slot < 0) return;
  float* st = state_ptr + int64_t(slot) * FIR_HISTORY * C + c0;
  if ((C & 7) == 0 && aligned_16(moe_partial_ptr))
    moe_fir_advance<8>(moe_partial_ptr, topk_weights_ptr, st, end, len, c0, C, apply_weights != 0);
  else
    moe_fir_advance<1>(moe_partial_ptr, topk_weights_ptr, st, end, len, c0, C, apply_weights != 0);
}
