// SPDX-License-Identifier: Apache-2.0
// Wave D5: Zero-lock SM80 3-stage N=32 BF16/U8B128 dense Marlin decode/absorb
// kernel (`thread_n = 32`, `thread_k = 128`, `threads = 128`, `stages = 3`).
//
// Reads the existing 16x64 Marlin-repacked weights (`repack.cu`) and 32-column
// permuted per-output-channel BF16 scales (`scale_perm_single`) with zero extra
// VRAM and zero Stream-K locks: each CTA owns one or more 32-column slices
// (`col32 = blockIdx.x; col32 < prob_n / 32; col32 += gridDim.x`), reading
// half (`half = col32 & 1`) of each 16x64 repacked tile (`col64 = col32 >> 1`).
// On 74-SM SM80 (CMP 170HX), N=2560 produces 80 N-tiles that fit in a single
// multi-CTA wave with sibling halves co-resident in L2 and zero global lock
// synchronization or C_tmp traffic.
#pragma once

// Expects `marlin_template.h` to be included first by `marlin_dense.cu`.

namespace MARLIN_NAMESPACE_NAME {

template <const int threads,          // 128 (4 warps splitting K=128)
          const int thread_m_blocks,  // 1 (m8/m16) or 2 (m32)
          const bool m_block_size_8,  // true for m8 (M<=8), false for m16/m32
          const int stages            // 3 pipeline stages
          >
__device__ inline void MarlinDeviceU8N32(
    const int4* __restrict__ A0,
    const int4* __restrict__ B,
    int4* __restrict__ C0,
    int4* __restrict__ /*C_tmp*/,
    const int4* __restrict__ b_bias_ptr,
    const float* __restrict__ /*a_scales_ptr*/,
    const int4* __restrict__ scales_ptr,
    const float* __restrict__ /*global_scale_ptr*/,
    const int4* __restrict__ /*zp_ptr*/,
    int prob_m,
    int prob_n,
    int prob_k,
    int lda,
    int* /*locks*/,
    bool has_bias,
    bool /*use_atomic_add*/,
    bool /*use_fp32_reduce*/,
    int /*max_shared_mem*/) {
  static_assert(threads == 128, "MarlinDeviceU8N32 requires 128 threads (4 warps)");
  static_assert(stages == 3, "MarlinDeviceU8N32 requires 3 pipeline stages");
  static_assert(thread_m_blocks == 1 || (thread_m_blocks == 2 && !m_block_size_8),
                "MarlinDeviceU8N32 supports m8 (1, true), m16 (1, false), or m32 (2, false)");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  return;
#else
  if (prob_m <= 0 || prob_n <= 0 || prob_k <= 0) {
    return;
  }

  constexpr auto a_type_id = vllm::kBFloat16.id();
  constexpr auto b_type_id = vllm::kU8B128.id();
  constexpr auto c_type_id = vllm::kBFloat16.id();

  using Cdtype = MarlinScalarType<c_type_id>;
  using scalar_t = typename MarlinScalarType<a_type_id>::scalar_t;
  using scalar_32bit_t = typename MarlinScalarType<a_type_id>::scalar_32bit_t;
  using c_scalar_t = typename MarlinScalarType<c_type_id>::scalar_t;
  using c_scalar_t2 = typename MarlinScalarType<c_type_id>::scalar_t2;
  using FragA = typename MarlinScalarType<a_type_id>::FragA;
  using FragB = typename MarlinScalarType<a_type_id>::FragB;
  using FragC = typename MarlinScalarType<a_type_id>::FragC;
  using FragS = typename MarlinScalarType<c_type_id>::FragS;

  constexpr int m_block_size = m_block_size_8 ? 8 : (16 * thread_m_blocks);
  constexpr int thread_n_blocks = 2;  // 32 columns
  constexpr int thread_k_blocks = 8;  // 128 K per stage (2 K-blocks of 16 per warp)

  // Shared memory layout fits within kernel_cache_size_stages(128, 32, thread_m_blocks, 3):
  //   sh_b / sh_red: 3 * 256 = 768 int4s (12,288 B)
  //   sh_s (+ optional sh_bias): 12 int4s (192 B; scales use [0..3], bias uses [4..7])
  //   sh_a: 3 * (16 * m_block_size) int4s (6,144 B for m8; 12,288 B for m16; 24,576 B for m32)
  extern __shared__ int4 sh[];
  constexpr int b_sh_stage = 256;  // 8 K-blocks * 32 lanes * 1 int4/lane
  constexpr int sh_b_size = stages * b_sh_stage;  // 768 int4s
  constexpr int sh_s_budget = stages * 4;         // 12 int4s (192 B)
  int4* sh_b = sh;
  int4* sh_red = sh;
  int4* sh_s = sh + sh_b_size;
  int4* sh_bias = sh_s + 4;
  int4* sh_a = sh_s + sh_s_budget;

  const int k_tiles = prob_k / (16 * thread_k_blocks);
  const int n_tiles_32 = prob_n / (16 * thread_n_blocks);
  if (k_tiles <= 0 || n_tiles_32 <= 0) {
    return;
  }

  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane = tid % 32;

  // A strides (int4 = 8 BF16 elements).
  const int a_gl_stride = lda / 8;
  constexpr int a_sh_stride = 16;  // 128 BF16 / 8
  constexpr int a_gl_rd_delta_o = 16;
  const int a_gl_rd_delta_i = a_gl_stride * 8;
  constexpr int a_sh_wr_delta = a_sh_stride * 8;  // 128 int4s
  constexpr int a_sh_rd_delta_i = a_sh_stride * 16;
  constexpr int a_sh_stage = a_sh_stride * m_block_size;
  constexpr int a_sh_wr_iters = div_ceil(a_sh_stage, a_sh_wr_delta);

  // B global stride: 16 K * prob_n N bytes / 16 bytes per int4 = prob_n int4s per 16-K block.
  const int b_gl_stride = prob_n;
  const int c_gl_stride = prob_n / 8;

  const int a_gl_rd_base = a_gl_stride * (tid / a_gl_rd_delta_o) + (tid % a_gl_rd_delta_o);
  const int a_sh_wr = tid;

  bool a_sh_wr_pred[a_sh_wr_iters];
#pragma unroll
  for (int i = 0; i < a_sh_wr_iters; i++) {
    a_sh_wr_pred[i] = (a_sh_wr_delta * i + a_sh_wr) < (a_sh_stride * prob_m);
  }

  auto transform_a = [&](int idx) {
    int row = idx / a_gl_rd_delta_o;
    return a_gl_rd_delta_o * row + ((idx % a_gl_rd_delta_o) ^ (row % 8));
  };

  int a_sh_wr_trans[a_sh_wr_iters];
#pragma unroll
  for (int i = 0; i < a_sh_wr_iters; i++) {
    a_sh_wr_trans[i] = transform_a(a_sh_wr_delta * i + a_sh_wr);
  }

  // For m8, ldsm<2> only consumes lanes 0..15; masking (lane & 15) / 8 keeps lanes 16..31
  // strictly inside [0, a_sh_stage) as well.
  const int a_sh_rd = m_block_size_8
                          ? (a_sh_stride * (lane % 8) + ((lane & 15) / 8) + 4 * warp_id)
                          : (a_sh_stride * (lane % 16) + (lane / 16) + 4 * warp_id);
  int a_sh_rd_trans[2][thread_m_blocks];
#pragma unroll
  for (int k = 0; k < 2; k++) {
#pragma unroll
    for (int m = 0; m < thread_m_blocks; m++) {
      a_sh_rd_trans[k][m] = transform_a(2 * k + a_sh_rd_delta_i * m + a_sh_rd);
    }
  }

  // Register fragments (half the N-width of N64 -> low register pressure, 0 spills).
  FragA frag_a[2][thread_m_blocks];
  I4 frag_b_quant[2];
  FragC frag_c[thread_m_blocks][2][m_block_size_8 ? 1 : 2];

  constexpr int c_frags_per_thread = thread_m_blocks * (m_block_size_8 ? 2 : 4);
  constexpr int c_sh_stride = 2 * thread_n_blocks + 1;  // 5 int4s = 40 BF16 per row

  const int s_sh_rd = m_block_size_8 ? (lane / 8) : (lane % 4);

  for (int col32 = blockIdx.x; col32 < n_tiles_32; col32 += gridDim.x) {
    const int col64 = col32 >> 1;
    const int half = col32 & 1;
    const int b_col_offset = col64 * 64 + 2 * lane + half;

    auto fetch_to_shared = [&](int pipe, int kt, bool pred) {
      if (pred) {
        int4* sh_a_stage = sh_a + a_sh_stage * pipe;
#pragma unroll
        for (int i = 0; i < a_sh_wr_iters; i++) {
          cp_async4_pred(&sh_a_stage[a_sh_wr_trans[i]],
                         &A0[a_gl_rd_base + a_gl_rd_delta_i * i + a_gl_rd_delta_o * kt],
                         a_sh_wr_pred[i]);
        }
        int4* sh_b_stage = sh_b + b_sh_stage * pipe;
        const int base_kb = kt * thread_k_blocks + warp_id * 2;
#pragma unroll
        for (int i = 0; i < 2; i++) {
          const int b_gl_idx = (base_kb + i) * b_gl_stride + b_col_offset;
          cp_async4(&sh_b_stage[(warp_id * 2 + i) * 32 + lane], &B[b_gl_idx]);
        }
      }
      cp_async_fence();
    };

    auto fetch_to_registers = [&](int k, int pipe) {
      int4* sh_a_stage = sh_a + a_sh_stage * pipe;
#pragma unroll
      for (int m = 0; m < thread_m_blocks; m++) {
        ldsm<m_block_size_8 ? 2 : 4, a_type_id>(
            frag_a[k][m], &sh_a_stage[a_sh_rd_trans[k][m]]);
      }
      int4* sh_b_stage = sh_b + b_sh_stage * pipe;
      frag_b_quant[k] = *reinterpret_cast<I4*>(&sh_b_stage[(warp_id * 2 + k) * 32 + lane]);
    };

    auto matmul = [&](int k) {
      const int* q_ptr = reinterpret_cast<const int*>(&frag_b_quant[k]);
#pragma unroll
      for (int j = 0; j < 2; j++) {
        FragB frag_b0;
        FragB frag_b1;
        dequant<scalar_32bit_t, b_type_id, false>(
            q_ptr[j * 2 + 0], reinterpret_cast<scalar_32bit_t*>(&frag_b0));
        dequant<scalar_32bit_t, b_type_id, false>(
            q_ptr[j * 2 + 1], reinterpret_cast<scalar_32bit_t*>(&frag_b1));
#pragma unroll
        for (int m = 0; m < thread_m_blocks; m++) {
          if constexpr (m_block_size_8) {
            mma_trans<a_type_id, false>(frag_a[k][m], frag_b0, frag_b1, frag_c[m][j][0]);
          } else {
            mma<a_type_id, false>(frag_a[k][m], frag_b0, frag_c[m][j][0]);
            mma<a_type_id, false>(frag_a[k][m], frag_b1, frag_c[m][j][1]);
          }
        }
      }
    };

    // Prologue: fill stages 0 and 1, zero accumulators, wait for stage 0.
    fetch_to_shared(0, 0, true);
    fetch_to_shared(1, 1, 1 < k_tiles);

#pragma unroll
    for (int i = 0; i < c_frags_per_thread * 4; i++) {
      reinterpret_cast<float*>(frag_c)[i] = 0.0f;
    }

    cp_async_wait<1>();
    __syncthreads();
    fetch_to_registers(0, 0);

    // 3-stage unrolled main loop: compile-time stage offsets for every pipe iteration.
    int kt = 0;
    while (kt < k_tiles) {
#pragma unroll
      for (int pipe = 0; pipe < 3; pipe++) {
        const int next_pipe = (pipe + 1) % 3;
        const int fetch_pipe = (pipe + 2) % 3;

        fetch_to_registers(1, pipe);
        fetch_to_shared(fetch_pipe, kt + 2, kt + 2 < k_tiles);
        matmul(0);

        cp_async_wait<1>();
        __syncthreads();

        if (kt + 1 < k_tiles) {
          fetch_to_registers(0, next_pipe);
        }
        matmul(1);

        kt++;
        if (kt >= k_tiles) {
          break;
        }
      }
    }

    // Drain any trailing empty async group, prefetch scales (+ optional bias), then reduce
    // warps 1..3 into warp 0 via sh_red (overlaid on sh_b).
    cp_async_wait<0>();
    if (tid < 4) {
      cp_async4(&sh_s[tid], &scales_ptr[4 * col32 + tid]);
    }
    if (has_bias && tid < 4) {
      cp_async4(&sh_bias[tid], &b_bias_ptr[4 * col32 + tid]);
    }
    cp_async_fence();
    __syncthreads();

    if (warp_id > 0) {
      int4* frag_c_i4 = reinterpret_cast<int4*>(frag_c);
      const int warp_base = (warp_id - 1) * 32 * c_frags_per_thread;
#pragma unroll
      for (int f = 0; f < c_frags_per_thread; f++) {
        sh_red[warp_base + f * 32 + lane] = frag_c_i4[f];
      }
    }
    cp_async_wait<0>();
    __syncthreads();

    FragS frag_s[4];
    FragS frag_bias[4];
    if (warp_id == 0) {
      float* frag_c_f32 = reinterpret_cast<float*>(frag_c);
#pragma unroll
      for (int w = 0; w < 3; w++) {
        const int warp_base = w * 32 * c_frags_per_thread;
#pragma unroll
        for (int f = 0; f < c_frags_per_thread; f++) {
          const float* src = reinterpret_cast<const float*>(&sh_red[warp_base + f * 32 + lane]);
#pragma unroll
          for (int e = 0; e < 4; e++) {
            frag_c_f32[f * 4 + e] += src[e];
          }
        }
      }

      reinterpret_cast<int4*>(frag_s)[0] = sh_s[s_sh_rd];
      if constexpr (m_block_size_8) {
        const bool hi_half = ((lane / 4) & 1) != 0;
        c_scalar_t2* frag_s_h2 = reinterpret_cast<c_scalar_t2*>(frag_s);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          frag_s_h2[i] = Cdtype::num2num2(hi_half ? frag_s_h2[i].y : frag_s_h2[i].x);
        }
      }

      if (has_bias) {
        reinterpret_cast<int4*>(frag_bias)[0] = sh_bias[s_sh_rd];
      }

#pragma unroll
      for (int m = 0; m < thread_m_blocks; m++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
          scale_float<c_type_id>(
              reinterpret_cast<float*>(&frag_c[m][j][0][0]), frag_s[2 * j + 0]);
          scale_float<c_type_id>(
              reinterpret_cast<float*>(&frag_c[m][j][0][2]),
              frag_s[2 * j + (m_block_size_8 ? 1 : 0)]);
          if constexpr (!m_block_size_8) {
            scale_float<c_type_id>(
                reinterpret_cast<float*>(&frag_c[m][j][1][0]), frag_s[2 * j + 1]);
            scale_float<c_type_id>(
                reinterpret_cast<float*>(&frag_c[m][j][1][2]), frag_s[2 * j + 1]);
          }
        }
      }
    }
    // Ensure warp 0 finished reading all of sh_red before writing BF16 outputs into sh_red.
    __syncthreads();

    if (warp_id == 0) {
      auto write_pair = [&](int idx, float c0, float c1, FragS& b_bias) {
        c_scalar_t2 res = Cdtype::nums2num2(Cdtype::float2num(c0), Cdtype::float2num(c1));
        if (has_bias) {
          c_scalar_t2 tmp_bias = b_bias[0];
          if constexpr (m_block_size_8) {
            const bool hi_half = ((lane % 8) / 4) != 0;
            tmp_bias = Cdtype::num2num2(hi_half ? b_bias[0].y : b_bias[0].x);
          }
          res = __hadd2(res, tmp_bias);
        }
        if constexpr (m_block_size_8) {
          reinterpret_cast<c_scalar_t*>(sh_red)[idx] = res.x;
          reinterpret_cast<c_scalar_t*>(sh_red)[idx + 8 * c_sh_stride] = res.y;
        } else {
          reinterpret_cast<c_scalar_t2*>(sh_red)[idx] = res;
        }
      };

      int c_sh_wr = m_block_size_8 ? ((8 * c_sh_stride) * ((lane % 4) * 2) + (lane / 4))
                                   : ((4 * c_sh_stride) * (lane / 4) + (lane % 4));
#pragma unroll
      for (int m = 0; m < thread_m_blocks; m++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
          if constexpr (m_block_size_8) {
            const int wr = c_sh_wr + 16 * j;
            write_pair(wr, frag_c[m][j][0][0], frag_c[m][j][0][1], frag_bias[2 * j + 0]);
            write_pair(wr + 8, frag_c[m][j][0][2], frag_c[m][j][0][3], frag_bias[2 * j + 1]);
          } else {
            const int wr = c_sh_wr + 8 * j;
            write_pair(wr + (4 * c_sh_stride) * 0 + 0,
                       frag_c[m][j][0][0], frag_c[m][j][0][1], frag_bias[2 * j + 0]);
            write_pair(wr + (4 * c_sh_stride) * 8 + 0,
                       frag_c[m][j][0][2], frag_c[m][j][0][3], frag_bias[2 * j + 0]);
            write_pair(wr + (4 * c_sh_stride) * 0 + 4,
                       frag_c[m][j][1][0], frag_c[m][j][1][1], frag_bias[2 * j + 1]);
            write_pair(wr + (4 * c_sh_stride) * 8 + 4,
                       frag_c[m][j][1][2], frag_c[m][j][1][3], frag_bias[2 * j + 1]);
          }
        }
        c_sh_wr += 16 * (4 * c_sh_stride);
      }
    }
    __syncthreads();

    // Coalesced 16-byte stores: 128 threads / 4 int4s per row = 32 rows in one pass.
    const int out_row = tid / 4;
    const int out_col = tid % 4;
    if (out_row < prob_m && out_row < m_block_size) {
      C0[out_row * c_gl_stride + 4 * col32 + out_col] =
          sh_red[out_row * c_sh_stride + out_col];
    }
    __syncthreads();
  }
#endif
}

}  // namespace MARLIN_NAMESPACE_NAME
