/*
 * Modified by Neural Magic
 * Copyright (C) Marlin.2024 Elias Frantar
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * Adapted from https://github.com/IST-DASLab/marlin
 */

// Ported from vLLM a5a30471ff2bb7f0824f2da10e358af98d304472,
// csrc/libtorch_stable/moe/marlin_moe_wna16/marlin_template.h and
// csrc/libtorch_stable/quantization/marlin/marlin_template.h.
// Parts of the Marlin template that are the same in two or all three of the
// stock MoE, fast MoE and dense forks.
#pragma once

#include "dequant.h"
#include "marlin_mma.h"

namespace MARLIN_NAMESPACE_NAME {

// Instruction for loading a full 16x16 matrix fragment of operand A from shared
// memory, directly in tensor core layout.
template <int count>
__device__ inline void ldsm(FragA& frag_a, const void* smem_ptr) {
  uint32_t* a = reinterpret_cast<uint32_t*>(&frag_a);
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  if constexpr (count == 4) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(smem));
  } else if constexpr (count == 2) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(a[0]), "=r"(a[1])
                 : "r"(smem));
  } else {
    static_assert(count == 2 || count == 4, "invalid count");
  }
}

// Multiply dequantized values by the corresponding quantization scale; used
// only for grouped quantization.
__device__ inline void scale(FragB& frag_b, FragS& frag_s, int i) {
  nv_bfloat162 s = Bf16::num2num2(reinterpret_cast<nv_bfloat16*>(&frag_s)[i]);
  frag_b[0] = __hmul2(frag_b[0], s);
  frag_b[1] = __hmul2(frag_b[1], s);
}

// Wait until barrier reaches `count`, then lock for current threadblock.
__device__ inline void barrier_acquire(int* lock, int count) {
  if (threadIdx.x == 0) {
    int state = -1;
    do
      // Guarantee that subsequent writes by this threadblock will be visible
      // globally.
      asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n"
                   : "=r"(state)
                   : "l"(lock));
    while (state != count);
  }
  __syncthreads();
}

// Release barrier and increment visitation count.
__device__ inline void barrier_release(int* lock, bool reset = false) {
  __syncthreads();
  if (threadIdx.x == 0) {
    if (reset) {
      lock[0] = 0;
      return;
    }
    int val = 1;
    // Make sure that all writes since acquiring this barrier are visible
    // globally, while releasing the barrier.
    asm volatile("fence.acq_rel.gpu;\n");
    asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n"
                 :
                 : "l"(lock), "r"(val));
  }
}

// Wait until value of lock to be negative, and then add 1
__device__ inline void wait_negative_and_add(int* lock) {
  if (threadIdx.x == 0) {
    int state = 0;
    do
      // Guarantee that subsequent writes by this threadblock will be visible
      // globally.
      asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n"
                   : "=r"(state)
                   : "l"(lock));
    while (state >= 0);
    atomicAdd(lock, 1);
  }
  __syncthreads();
}

// To ensure that writing and reading A tiles to/from shared memory, the
// latter in fragment format, is fully bank conflict free, we need to use a
// rather fancy XOR-based layout. The key here is that neither reads nor
// writes of the 16-byte `int4` blocks of 8 consecutive threads involve the
// same shared memory banks. Further, it seems (based on NSight-Compute) that
// each warp must also write a consecutive memory segment?
template <int stride>
__device__ __forceinline__ int transform_a(int i) {
  int row = i / stride;
  return stride * row + (i % stride) ^ (row % 8);
}

// Zero accumulators.
template <typename Frags>
__device__ __forceinline__ void zero_accums(Frags& frag_c) {
  #pragma unroll
  for (int i = 0; i < sizeof(frag_c) / sizeof(float); i++)
    reinterpret_cast<float*>(frag_c)[i] = 0;
}

// Since we slice across the k dimension of a tile in order to increase the
// number of warps while keeping the n dimension of a tile reasonable, we have
// multiple warps that accumulate their partial sums of the same output
// location; which we have to reduce over in the end. We do in shared memory.
// `stride` is the number of threads that hold one copy of the outputs.
template <int threads, int stride, bool m_block_size_8, int m_blocks>
__device__ __forceinline__ void thread_block_reduce(
    int4* sh_red, FragC (&frag_c)[m_blocks][4][2]) {
  constexpr int red_off = threads / stride / 2;
  if constexpr (red_off >= 1) {
    auto red_idx = threadIdx.x / stride;
    constexpr int red_sh_stride = stride * 4 * 2;
    int red_sh_rd =
        red_sh_stride * (threadIdx.x / stride) + (threadIdx.x % stride);

    // Parallel logarithmic shared memory reduction. We make sure to avoid any
    // unnecessary read or write iterations, e.g., for two warps we write only
    // once by warp 1 and read only once by warp 0.

  #pragma unroll
    for (int m_block = 0; m_block < m_blocks; m_block++) {
  #pragma unroll
      for (int i = red_off; i > 0; i /= 2) {
        if (i <= red_idx && red_idx < 2 * i) {
  #pragma unroll
          for (int j = 0; j < 4 * 2; j += (m_block_size_8 ? 2 : 1)) {
            int red_sh_wr = stride * j + (red_sh_rd - red_sh_stride * i);
            if (i < red_off) {
              float* c_rd =
                  reinterpret_cast<float*>(&sh_red[stride * j + red_sh_rd]);
              float* c_wr = reinterpret_cast<float*>(&sh_red[red_sh_wr]);
  #pragma unroll
              for (int k = 0; k < 4; k++)
                reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + j][k] +=
                    c_rd[k] + c_wr[k];
            }
            sh_red[red_sh_wr] =
                reinterpret_cast<int4*>(&frag_c)[4 * 2 * m_block + j];
          }
        }
        __syncthreads();
      }
      if (red_idx == 0) {
  #pragma unroll
        for (int i = 0; i < 4 * 2; i += (m_block_size_8 ? 2 : 1)) {
          float* c_rd =
              reinterpret_cast<float*>(&sh_red[stride * i + red_sh_rd]);
  #pragma unroll
          for (int j = 0; j < 4; j++)
            reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + i][j] += c_rd[j];
        }
      }
      __syncthreads();
    }
  }
}

// Each threadblock computes `iters` tiles in a row and a column slice has
// `k_tiles` of them, so several threadblocks can share one slice. Set their
// number, and this threadblock's index among them (bottom to top).
__device__ __forceinline__ void find_slice_sharers(int iters, int k_tiles,
                                                   int slice_col_par,
                                                   int& slice_count,
                                                   int& slice_idx) {
  slice_count = 1;
  slice_idx = 0;
  int col_first = iters * div_ceil(k_tiles * slice_col_par, iters);
  if (col_first <= k_tiles * (slice_col_par + 1)) {
    int col_off = col_first - k_tiles * slice_col_par;
    slice_count = div_ceil(k_tiles - col_off, iters);
    if (col_off > 0) slice_count++;
    int delta_first = iters * blockIdx.x - col_first;
    if (delta_first < 0 || (col_off == 0 && delta_first == 0))
      slice_idx = slice_count - 1;
    else {
      slice_idx = slice_count - 1 - delta_first / iters;
      if (col_off > 0) slice_idx--;
    }
  }
}

// Zero the `n_rows` output rows of a slice that several threadblocks add to.
template <int threads, int thread_n_blocks>
__device__ __forceinline__ void zero_slice(int4* C, int prob_n, int slice_col,
                                           const int32_t* sorted_ids,
                                           int n_rows, int* lock,
                                           int slice_count) {
  constexpr int threads_per_m = 16 * thread_n_blocks / 8;
  int m_per_thread = div_ceil(n_rows, threads / threads_per_m);
  for (int i = 0; i < m_per_thread; i++) {
    int row = threads / threads_per_m * i + threadIdx.x / threads_per_m;
    if (row < n_rows) {
      int64_t sorted_row = sorted_ids[row];
      int col =
          slice_col * 16 * thread_n_blocks / 8 + threadIdx.x % threads_per_m;
      C[sorted_row * prob_n / 8 + col] = {0, 0, 0, 0};
    }
  }
  // After write zero to output, write a negative value to lock.
  // Every SM that processes the same slice would wait for
  // the negative value, and then atomicAdd 1 to it.
  // After all SMs are processed, the lock value would back to 0 again.
  __syncthreads();
  if (threadIdx.x == 0) lock[0] = 1 - slice_count;
}

// Globally reduce over threadblocks that compute the same column block.
// We use a tmp C buffer to reduce in full fp32 precision.
template <int active_threads, bool m_block_size_8, int m_blocks>
__device__ __forceinline__ void global_reduce_fp32(
    int4* C_tmp, int locks_off, int4* sh_red, FragC (&frag_c)[m_blocks][4][2],
    bool first, bool last) {
  constexpr int th_size = m_blocks * 4 * 2;
  int c_cur_offset = locks_off * (th_size * active_threads);

  if (threadIdx.x >= active_threads) return;

  if (!first) {
    float* frag_c_ptr = reinterpret_cast<float*>(&frag_c);
  #pragma unroll
    for (int k = 0; k < th_size; k += (m_block_size_8 ? 2 : 1)) {
      sh_red[threadIdx.x] =
          C_tmp[c_cur_offset + active_threads * k + threadIdx.x];

      float* sh_c_ptr = reinterpret_cast<float*>(&sh_red[threadIdx.x]);
  #pragma unroll
      for (int f = 0; f < 4; f++) {
        frag_c_ptr[k * 4 + f] += sh_c_ptr[f];
      }
    }
  }

  if (!last) {
    int4* frag_c_ptr = reinterpret_cast<int4*>(&frag_c);
  #pragma unroll
    for (int k = 0; k < th_size; k += (m_block_size_8 ? 2 : 1)) {
      C_tmp[c_cur_offset + active_threads * k + threadIdx.x] = frag_c_ptr[k];
    }
  }
}

// Execute the actual tensor core matmul of a sub-tile of NVFP4 weights.
// `k2` selects one of the two sub-tiles held in the fragment arrays.
template <bool m_block_size_8, int m_blocks>
__device__ __forceinline__ void matmul_nvfp4(
    int k2, FragA (&frag_a)[2][m_blocks], I4 (&frag_b_quant)[2],
    FragS (&frag_s)[2][4], FragC (&frag_c)[m_blocks][4][2]) {
  int s_quant_0 = reinterpret_cast<int*>(frag_s[k2])[0];
  int s_quant_1 = reinterpret_cast<int*>(frag_s[k2])[1];

  auto* dst = reinterpret_cast<nv_bfloat162*>(&frag_s[k2]);
  dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(s_quant_0, dst);
  dequant_fp8_scales<nv_bfloat162, vllm::kFE4M3fn.id()>(s_quant_1, dst + 2);

  // We have the m dimension as the inner loop in order to encourage overlapping
  // dequantization and matmul operations.
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    FragB frag_b0;
    FragB frag_b1;
    int b_quant_1 = frag_b_quant[k2][j];
    int b_quant_0 = b_quant_1 << 8;

    dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(
        b_quant_0, reinterpret_cast<nv_bfloat162*>(&frag_b0));
    dequant<nv_bfloat162, vllm::kFE2M1f.id(), true>(
        b_quant_1, reinterpret_cast<nv_bfloat162*>(&frag_b1));

    scale(frag_b0, frag_s[k2][j], 0);
    scale(frag_b1, frag_s[k2][j], 1);

  #pragma unroll
    for (int i = 0; i < m_blocks; i++) {
      if constexpr (m_block_size_8) {
        mma_trans(frag_a[k2][i], frag_b0, frag_b1, frag_c[i][j][0]);
      } else {
        mma(frag_a[k2][i], frag_b0, frag_c[i][j][0]);
        mma(frag_a[k2][i], frag_b1, frag_c[i][j][1]);
      }
    }
  }
}

// The same for 8-bit weights. `q` holds two words of four weights for each of
// the `n_frags` fragments.
template <bool m_block_size_8, int m_blocks, int n_frags, int n_parts>
__device__ __forceinline__ void matmul_u8(
    const int* q, FragA (&frag_a)[m_blocks],
    FragC (&frag_c)[m_blocks][n_frags][n_parts]) {
  #pragma unroll
  for (int j = 0; j < n_frags; j++) {
    FragB frag_b0;
    FragB frag_b1;
    dequant<nv_bfloat162, vllm::kU8B128.id(), false>(
        q[j * 2 + 0], reinterpret_cast<nv_bfloat162*>(&frag_b0));
    dequant<nv_bfloat162, vllm::kU8B128.id(), false>(
        q[j * 2 + 1], reinterpret_cast<nv_bfloat162*>(&frag_b1));
  #pragma unroll
    for (int m = 0; m < m_blocks; m++) {
      if constexpr (m_block_size_8) {
        mma_trans(frag_a[m], frag_b0, frag_b1, frag_c[m][j][0]);
      } else {
        mma(frag_a[m], frag_b0, frag_c[m][j][0]);
        mma(frag_a[m], frag_b1, frag_c[m][j][1]);
      }
    }
  }
}

}  // namespace MARLIN_NAMESPACE_NAME
