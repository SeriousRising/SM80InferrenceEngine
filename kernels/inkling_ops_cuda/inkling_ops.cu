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
