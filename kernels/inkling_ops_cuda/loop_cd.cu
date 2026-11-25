// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int MAX_SPLITS = 64;

struct LogitStats {
  float m1;
  float m2;
  double sum_exp;
  int bad;
};

__device__ __forceinline__ LogitStats empty_stats() {
  return {-INFINITY, -INFINITY, 0.0, 0};
}

__device__ __forceinline__ LogitStats merge(LogitStats a, LogitStats b) {
  const int bad = a.bad | b.bad;
  if (a.sum_exp == 0.0) return {b.m1, b.m2, b.sum_exp, bad};
  if (b.sum_exp == 0.0) return {a.m1, a.m2, a.sum_exp, bad};
  const bool a_larger = a.m1 >= b.m1;
  const LogitStats hi = a_larger ? a : b;
  const LogitStats lo = a_larger ? b : a;
  return {hi.m1, fmaxf(hi.m2, lo.m1),
          hi.sum_exp + lo.sum_exp * exp(static_cast<double>(lo.m1) - hi.m1), bad};
}

template <int Width>
__device__ __forceinline__ LogitStats warp_reduce(LogitStats stats) {
#pragma unroll
  for (int offset = Width / 2; offset > 0; offset >>= 1) {
    const LogitStats other = {
        __shfl_xor_sync(0xFFFFFFFFu, stats.m1, offset),
        __shfl_xor_sync(0xFFFFFFFFu, stats.m2, offset),
        __shfl_xor_sync(0xFFFFFFFFu, stats.sum_exp, offset),
        __shfl_xor_sync(0xFFFFFFFFu, stats.bad, offset),
    };
    stats = merge(stats, other);
  }
  return stats;
}

struct VocabChunk {
  uint32_t begin;
  uint32_t end;
};

__device__ __forceinline__ VocabChunk vocab_chunk(uint32_t active, uint32_t split, uint32_t splits) {
  const uint32_t size = (active + splits - 1) / splits;
  const uint32_t end = (split + 1) * size;
  return {split * size, end < active ? end : active};
}

__device__ __forceinline__ float softcap(float logit, float cap) {
  // Keep the original NaN payload for downstream lowest-index NaN handling.
  return cap > 0.0f && !isnan(logit) ? cap * tanhf(logit / cap) : logit;
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256) loop_cd_logits_stats_split_f32_cuda(
    const float* __restrict__ z3_ptr,
    const uint8_t* __restrict__ row_active_mask_ptr,
    float* __restrict__ part_stats_ptr,
    int32_t splits,
    int32_t M,
    int32_t V_stride,
    int32_t V_active,
    float cap) {
  const int row = blockIdx.y;
  const int split = blockIdx.x;
  if (z3_ptr == nullptr || part_stats_ptr == nullptr || M <= 0 || V_active <= 0 ||
      V_stride < V_active || splits <= 0 || splits > MAX_SPLITS ||
      static_cast<int>(gridDim.x) != splits || split >= splits || row >= M) return;
  if (row_active_mask_ptr != nullptr && row_active_mask_ptr[row] == 0u) return;

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const VocabChunk chunk = vocab_chunk(V_active, split, splits);
  const float* z3_row = z3_ptr + static_cast<int64_t>(row) * V_stride;
  LogitStats stats = empty_stats();
  for (uint32_t idx = chunk.begin + tid; idx < chunk.end; idx += THREADS) {
    const float s = softcap(z3_row[idx], cap);
    if (!isfinite(s)) {
      stats.bad = 1;
    } else if (stats.sum_exp == 0.0) {
      stats.m1 = s;
      stats.sum_exp = 1.0;
    } else if (s > stats.m1) {
      stats.sum_exp = stats.sum_exp * exp(static_cast<double>(stats.m1) - s) + 1.0;
      stats.m2 = stats.m1;
      stats.m1 = s;
    } else {
      stats.sum_exp += exp(static_cast<double>(s) - stats.m1);
      if (s > stats.m2) stats.m2 = s;
    }
  }

  __shared__ LogitStats warp_stats[WARPS];
  stats = warp_reduce<32>(stats);
  if (lane == 0) warp_stats[warp] = stats;
  __syncthreads();
  if (warp == 0) {
    stats = warp_reduce<WARPS>(lane < WARPS ? warp_stats[lane] : empty_stats());
    if (lane == 0) {
      float* part = part_stats_ptr + (static_cast<int64_t>(row) * splits + split) * 4;
      // Store the FP64 sum in two FP32 words to keep the four-word split layout.
      const float sum_hi = static_cast<float>(stats.sum_exp);
      part[0] = stats.bad ? __uint_as_float(0x7FC00000u) : stats.m1;
      part[1] = stats.bad ? -INFINITY : stats.m2;
      part[2] = stats.bad ? 0.0f : sum_hi;
      part[3] = stats.bad ? 0.0f : static_cast<float>(stats.sum_exp - static_cast<double>(sum_hi));
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) loop_cd_logits_apply_f32_cuda(
    float* __restrict__ z3_ptr,
    const float* __restrict__ z1_ptr,
    const uint32_t* __restrict__ control_mask_bits_ptr,
    const uint8_t* __restrict__ row_active_mask_ptr,
    const float* __restrict__ part_stats_ptr,
    float omega_max,
    int32_t adaptive,
    float cap,
    int32_t splits,
    int32_t M,
    int32_t V_stride,
    int32_t V_active) {
  const int row = blockIdx.y;
  const int split = blockIdx.x;
  if (z3_ptr == nullptr || M <= 0 || V_active <= 0 || V_stride < V_active ||
      splits <= 0 || splits > MAX_SPLITS || static_cast<int>(gridDim.x) != splits ||
      split >= splits || row >= M) return;

  const int tid = threadIdx.x;
  const bool row_active = row_active_mask_ptr == nullptr || row_active_mask_ptr[row] != 0u;
  const bool want_contrast = z1_ptr != nullptr && row_active && isfinite(omega_max) && omega_max > 0.0f;
  const bool apply_cap = cap > 0.0f;
  if (!want_contrast && !apply_cap) return;
  float omega = 0.0f;
  if (want_contrast && adaptive == 0) {
    omega = omega_max;
  } else if (want_contrast && part_stats_ptr != nullptr) {
    __shared__ LogitStats warp_stats[MAX_SPLITS / 32];
    __shared__ float smem_omega;
    if (tid < MAX_SPLITS) {
      LogitStats stats = empty_stats();
      if (tid < splits) {
        const float* part = part_stats_ptr + (static_cast<int64_t>(row) * splits + tid) * 4;
        const float m1 = part[0];
        stats = {m1, part[1], static_cast<double>(part[2]) + static_cast<double>(part[3]), isnan(m1)};
      }
      stats = warp_reduce<32>(stats);
      if (tid % 32 == 0) warp_stats[tid / 32] = stats;
    }
    __syncthreads();
    if (tid == 0) {
      const LogitStats stats = merge(warp_stats[0], warp_stats[1]);
      if (!stats.bad && stats.sum_exp > 0.0 && isfinite(stats.sum_exp) && isfinite(stats.m1)) {
        const double diff = isfinite(stats.m2) ? -expm1(static_cast<double>(stats.m2) - stats.m1) : 1.0;
        const double margin = fmin(fmax(diff / stats.sum_exp, 0.0), 1.0);
#ifdef LOOP_CD_TEST_MARGIN
        omega = static_cast<float>(margin);
#else
        omega = static_cast<float>(static_cast<double>(omega_max) * (1.0 - margin));
#endif
      }
      smem_omega = omega;
    }
    __syncthreads();
    omega = smem_omega;
  }
  if (omega == 0.0f && !apply_cap) return;

  const VocabChunk chunk = vocab_chunk(V_active, split, splits);
  const int64_t row_offset = static_cast<int64_t>(row) * V_stride;
  float* z3_row = z3_ptr + row_offset;
  for (uint32_t idx = chunk.begin + tid; idx < chunk.end; idx += THREADS) {
    const float s3 = softcap(z3_row[idx], cap);
    const bool is_ctrl = omega > 0.0f && control_mask_bits_ptr != nullptr &&
                         ((control_mask_bits_ptr[idx >> 5] >> (idx & 31)) & 1u) != 0u;
    if (omega > 0.0f && !is_ctrl) {
      const float s1 = softcap(z1_ptr[row_offset + idx], cap);
      z3_row[idx] = fmaf(omega, s3 - s1, s3);
    } else if (apply_cap) {
      z3_row[idx] = s3;
    }
  }
}
