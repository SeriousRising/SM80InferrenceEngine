// SPDX-License-Identifier: Apache-2.0
// Wave D8 (Q48): Coalesced N=64 parallel self-cleaning Split-K=4 3-stage SM80
// BF16/U8B128 dense Marlin decode kernel (`M <= 8`, `thread_n = 64`,
// `thread_k = 128`, `threads = 128`, `stages = 3`, `SPLIT_K = 4`).
//
// Reads the existing 16x64 Marlin-repacked weights (`repack.cu`) with 100%
// coalesced 16-byte accesses (zero stride-2 over-fetch) and 32-column permuted
// per-output-channel BF16 scales (`scale_perm_single`) with zero extra VRAM
// and zero local-memory stack frame (`STACK: 0`).
//
// Each CTA `(n_tile = blockIdx.x / split_k, k_split = blockIdx.x % split_k)`
// owns a contiguous slice of `prob_k / 128` K-tiles (for `N = 2560`, 40 * 4 =
// 160 CTAs fit simultaneously at 4 CTAs/SM across 74 SMs with zero wave tail).
// Each split reduces its 4 K-warps in shared memory into FP32 (`128 int4`s =
// `2 KiB` per split in fragment layout), writes its partial directly to L2-hot
// `C_tmp` with L1-bypassing `st.global.cg.v4.s32`, fences, and atomically
// increments `locks[n_tile]`. The first `split_k - 1` arriving CTAs exit
// immediately with zero spin-waiting; the last arriving CTA resets
// `locks[n_tile] = 0` (self-cleaning), reads all 4 partials via L2-coherent
// `ld.global.cg.v4.s32` in fixed deterministic order `((p0 + p1) + (p2 + p3))`,
// applies `scale_perm_single` (register ternary -> `STACK: 0`) and optional
// bias, converts to BF16, and writes `C[0..prob_m, n_tile*64 .. +64]`.
#pragma once

// Expects `marlin_template.h` to be included first by `marlin_dense.cu`.

namespace MARLIN_NAMESPACE_NAME {

__device__ inline int4 ld_global_cg_i4(const int4* ptr) {
  int4 v;
  asm volatile("ld.global.cg.v4.s32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ inline void st_global_cg_i4(int4* ptr, const int4& v) {
  asm volatile("st.global.cg.v4.s32 [%0], {%1, %2, %3, %4};\n"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

template <const int threads,          // 128 (4 warps splitting K=128)
          const int thread_m_blocks,  // 1 (m8)
          const bool m_block_size_8,  // true (M <= 8)
          const int stages,           // 3 pipeline stages
          const int split_k           // 4 parallel K splits per N=64 tile
          >
__device__ inline void MarlinDeviceU8N64SplitK(
    const int4* __restrict__ A0,
    const int4* __restrict__ B,
    int4* __restrict__ C0,
    int4* __restrict__ C_tmp,
    const int4* __restrict__ b_bias_ptr,
    const float* __restrict__ /*a_scales_ptr*/,
    const int4* __restrict__ scales_ptr,
    const float* __restrict__ /*global_scale_ptr*/,
    const int4* __restrict__ /*zp_ptr*/,
    int prob_m,
    int prob_n,
    int prob_k,
    int lda,
    int* locks,
    bool has_bias,
    bool /*use_atomic_add*/,
    bool /*use_fp32_reduce*/,
    int /*max_shared_mem*/) {
  static_assert(threads == 128,
                "MarlinDeviceU8N64SplitK requires 128 threads (4 warps)");
  static_assert(thread_m_blocks == 1 && m_block_size_8,
                "MarlinDeviceU8N64SplitK supports m8 (thread_m_blocks=1, m_block_size_8=true)");
  static_assert(stages == 3,
                "MarlinDeviceU8N64SplitK requires 3 pipeline stages");
  static_assert(split_k == 4,
                "MarlinDeviceU8N64SplitK requires split_k == 4");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
  return;
#else
  if (prob_m <= 0 || prob_n <= 0 || prob_k <= 0 || (prob_n % 64) != 0 ||
      (prob_k % 128) != 0) {
    return;
  }

  constexpr int thread_n_blocks = 4;  // 64 columns
  constexpr int thread_k_blocks = 8;  // 128 K per stage (2 K-blocks of 16 per warp)

  const int k_tiles = prob_k / (16 * thread_k_blocks);
  const int n_tiles = prob_n / (16 * thread_n_blocks);
  if (k_tiles < split_k || n_tiles <= 0 ||
      static_cast<int>(gridDim.x) < n_tiles * split_k) {
    return;
  }

  const int n_tile = static_cast<int>(blockIdx.x) / split_k;
  const int k_split = static_cast<int>(blockIdx.x) % split_k;
  if (n_tile >= n_tiles) {
    return;
  }

  // Contiguous balanced partition of `k_tiles` across `split_k` splits.
  // Because `k_tiles >= split_k`, every split owns at least 1 K-tile.
  const int base_k = k_tiles / split_k;
  const int rem_k = k_tiles % split_k;
  const int kt_start = k_split * base_k + (k_split < rem_k ? k_split : rem_k);
  const int kt_count = base_k + (k_split < rem_k ? 1 : 0);
  const int kt_end = kt_start + kt_count;

  constexpr auto a_type_id = vllm::kBFloat16.id();
  constexpr auto b_type_id = vllm::kU8B128.id();
  constexpr auto c_type_id = vllm::kBFloat16.id();

  using Cdtype = MarlinScalarType<c_type_id>;
  using scalar_32bit_t = typename MarlinScalarType<a_type_id>::scalar_32bit_t;
  using c_scalar_t = typename MarlinScalarType<c_type_id>::scalar_t;
  using c_scalar_t2 = typename MarlinScalarType<c_type_id>::scalar_t2;
  using FragA = typename MarlinScalarType<a_type_id>::FragA;
  using FragB = typename MarlinScalarType<a_type_id>::FragB;
  using FragC = typename MarlinScalarType<a_type_id>::FragC;
  using FragS = typename MarlinScalarType<c_type_id>::FragS;

  // Shared memory layout fits cleanly within kernel_cache_size(128, 64, 1, 3) = 37,248 B:
  //   sh_b / sh_red: 3 * 512 = 1,536 int4s (24,576 B)
  //   sh_s (+ sh_bias + sh_flag): 24 int4s (384 B; scales [0..7], bias [8..15], flag [16])
  //   sh_a: 3 * (16 * 8) = 384 int4s (6,144 B)
  // Total used: 31,104 B (0 B static smem -> 4 CTAs/SM on SM80).
  extern __shared__ int4 sh[];
  constexpr int b_sh_stage = 512;                   // 8 K-blocks * 64 int4s/block
  constexpr int sh_b_size = stages * b_sh_stage;    // 1,536 int4s
  constexpr int sh_s_budget = stages * 8;           // 24 int4s (384 B)
  int4* sh_b = sh;
  int4* sh_red = sh;
  int4* sh_s = sh + sh_b_size;
  int4* sh_bias = sh_s + 8;
  int* sh_flag = reinterpret_cast<int*>(sh_s + 16);
  int4* sh_a = sh_s + sh_s_budget;

  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane = tid % 32;

  // A strides (int4 = 8 BF16 elements). For m8, 128 threads cover all 8x16 int4s in 1 iter.
  const int a_gl_stride = lda / 8;
  constexpr int a_sh_stride = 16;  // 128 BF16 / 8
  constexpr int a_gl_rd_delta_o = 16;
  constexpr int a_sh_stage = a_sh_stride * 8;  // 128 int4s

  // B global stride: 16 K * prob_n N bytes / 16 bytes per int4 = prob_n int4s per 16-K block.
  const int b_gl_stride = prob_n;
  const int c_gl_stride = prob_n / 8;

  const int a_gl_rd_base =
      a_gl_stride * (tid / a_gl_rd_delta_o) + (tid % a_gl_rd_delta_o);
  const bool a_sh_wr_pred = (tid / a_gl_rd_delta_o) < prob_m;

  auto transform_a = [&](int idx) {
    int row = idx / a_gl_rd_delta_o;
    return a_gl_rd_delta_o * row + ((idx % a_gl_rd_delta_o) ^ (row % 8));
  };

  const int a_sh_wr_trans = transform_a(tid);

  // For m8, ldsm<2> only consumes lanes 0..15; masking (lane & 15) / 8 keeps lanes 16..31
  // strictly inside [0, a_sh_stage) as well.
  const int a_sh_rd = a_sh_stride * (lane % 8) + ((lane & 15) / 8) + 4 * warp_id;
  int a_sh_rd_trans[2];
#pragma unroll
  for (int k = 0; k < 2; k++) {
    a_sh_rd_trans[k] = transform_a(2 * k + a_sh_rd);
  }

  // Register fragments (m8 specialized: only 4 FragC = 16 FP32 accumulators per thread).
  FragA frag_a[2];
  I4 frag_b_quant[2][2];
  FragC frag_c[4];

  constexpr int c_frags_per_thread = 4;  // 4 int4s = 16 FP32 values per lane
  constexpr int split_stride_i4 = 32 * c_frags_per_thread;  // 128 int4s = 512 FP32 (2 KiB)
  constexpr int c_sh_stride = 2 * thread_n_blocks + 1;      // 9 int4s = 72 BF16 per row

  const int b_tid_kb = tid / 64;     // 0 for warps 0..1, 1 for warps 2..3
  const int b_tid_col = tid % 64;    // 0..63 coalesced across 64 consecutive int4s
  const int b_col_base = n_tile * 64 + b_tid_col;

  auto fetch_to_shared = [&](int pipe, int kt, bool pred) {
    if (pred) {
      int4* sh_a_stage = sh_a + a_sh_stage * pipe;
      cp_async4_pred(&sh_a_stage[a_sh_wr_trans],
                     &A0[a_gl_rd_base + a_gl_rd_delta_o * kt], a_sh_wr_pred);
      int4* sh_b_stage = sh_b + b_sh_stage * pipe;
      const int b_gl_base =
          (kt * thread_k_blocks + b_tid_kb) * b_gl_stride + b_col_base;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        cp_async4(&sh_b_stage[128 * i + tid],
                  &B[b_gl_base + i * 2 * b_gl_stride]);
      }
    }
    cp_async_fence();
  };

  auto fetch_to_registers = [&](int k, int pipe) {
    int4* sh_a_stage = sh_a + a_sh_stage * pipe;
    ldsm<2, a_type_id>(frag_a[k], &sh_a_stage[a_sh_rd_trans[k]]);
    int4* sh_b_stage = sh_b + b_sh_stage * pipe;
    const int b_idx = (warp_id * 2 + k) * 64 + lane * 2;
    frag_b_quant[k][0] = *reinterpret_cast<I4*>(&sh_b_stage[b_idx + 0]);
    frag_b_quant[k][1] = *reinterpret_cast<I4*>(&sh_b_stage[b_idx + 1]);
  };

  auto matmul = [&](int k) {
    const int* q_ptr = reinterpret_cast<const int*>(frag_b_quant[k]);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      FragB frag_b0;
      FragB frag_b1;
      dequant<scalar_32bit_t, b_type_id, false>(
          q_ptr[j * 2 + 0], reinterpret_cast<scalar_32bit_t*>(&frag_b0));
      dequant<scalar_32bit_t, b_type_id, false>(
          q_ptr[j * 2 + 1], reinterpret_cast<scalar_32bit_t*>(&frag_b1));
      mma_trans<a_type_id, false>(frag_a[k], frag_b0, frag_b1, frag_c[j]);
    }
  };

  // Prologue: fill stages 0 and 1, zero accumulators, wait for stage 0.
  fetch_to_shared(0, kt_start, true);
  fetch_to_shared(1, kt_start + 1, kt_start + 1 < kt_end);

#pragma unroll
  for (int i = 0; i < c_frags_per_thread * 4; i++) {
    reinterpret_cast<float*>(frag_c)[i] = 0.0f;
  }

  cp_async_wait<1>();
  __syncthreads();
  fetch_to_registers(0, 0);

  // 3-stage unrolled main loop: compile-time stage offsets for every pipe iteration.
  int kt = kt_start;
  while (kt < kt_end) {
#pragma unroll
    for (int pipe = 0; pipe < 3; pipe++) {
      const int next_pipe = (pipe + 1) % 3;
      const int fetch_pipe = (pipe + 2) % 3;

      fetch_to_registers(1, pipe);
      fetch_to_shared(fetch_pipe, kt + 2, kt + 2 < kt_end);
      matmul(0);

      cp_async_wait<1>();
      __syncthreads();

      if (kt + 1 < kt_end) {
        fetch_to_registers(0, next_pipe);
      }
      matmul(1);

      kt++;
      if (kt >= kt_end) {
        break;
      }
    }
  }

  // Drain any trailing empty async group and synchronize before reusing sh_b as sh_red.
  cp_async_wait<0>();
  __syncthreads();

  // Intra-CTA K-warp reduction: warps 1..3 write to sh_red, warp 0 reduces into frag_c.
  if (warp_id > 0) {
    int4* frag_c_i4 = reinterpret_cast<int4*>(frag_c);
    const int warp_base = (warp_id - 1) * split_stride_i4;
#pragma unroll
    for (int f = 0; f < c_frags_per_thread; f++) {
      sh_red[warp_base + f * 32 + lane] = frag_c_i4[f];
    }
  }
  __syncthreads();

  // Warp 0 reduces its 4 K-warps and writes its FP32 partial to L2-hot C_tmp
  // via L1-bypassing stores (`st.global.cg.v4.s32`), then fences at GPU scope.
  if (warp_id == 0) {
    float* frag_c_f32 = reinterpret_cast<float*>(frag_c);
#pragma unroll
    for (int w = 0; w < 3; w++) {
      const int warp_base = w * split_stride_i4;
#pragma unroll
      for (int f = 0; f < c_frags_per_thread; f++) {
        const float* src =
            reinterpret_cast<const float*>(&sh_red[warp_base + f * 32 + lane]);
#pragma unroll
        for (int e = 0; e < 4; e++) {
          frag_c_f32[f * 4 + e] += src[e];
        }
      }
    }

    const int4* frag_c_i4 = reinterpret_cast<const int4*>(frag_c);
    const int split_base = (n_tile * split_k + k_split) * split_stride_i4;
#pragma unroll
    for (int f = 0; f < c_frags_per_thread; f++) {
      st_global_cg_i4(&C_tmp[split_base + f * 32 + lane], frag_c_i4[f]);
    }
    __threadfence();
  }
  // Ensure every lane of warp 0 has completed its GPU-scope fence before thread 0
  // signals arrival on locks[n_tile].
  __syncthreads();

  if (tid == 0) {
    const int prev = atomicAdd(&locks[n_tile], 1);
    if (prev == split_k - 1) {
      // Self-cleaning reset: all earlier splits already passed atomicAdd, so no other
      // CTA in this launch will touch locks[n_tile].
      atomicExch(&locks[n_tile], 0);
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      sh_flag[0] = 1;
    } else {
      sh_flag[0] = 0;
    }
  }
  __syncthreads();

  if (!sh_flag[0]) {
    return;
  }

  // Last arriving CTA: prefetch scales (+ optional bias) while warp 0 reads all 4
  // L2-hot FP32 partials in fixed deterministic order `((p0 + p1) + (p2 + p3))`.
  if (tid < 8) {
    cp_async4(&sh_s[tid], &scales_ptr[8 * n_tile + tid]);
  }
  if (has_bias && tid < 8) {
    cp_async4(&sh_bias[tid], &b_bias_ptr[8 * n_tile + tid]);
  }
  cp_async_fence();

  if (warp_id == 0) {
    const int tile_base = n_tile * split_k * split_stride_i4;
#pragma unroll
    for (int f = 0; f < c_frags_per_thread; f++) {
      const int off = f * 32 + lane;
      int4 v0 = ld_global_cg_i4(&C_tmp[tile_base + 0 * split_stride_i4 + off]);
      int4 v1 = ld_global_cg_i4(&C_tmp[tile_base + 1 * split_stride_i4 + off]);
      int4 v2 = ld_global_cg_i4(&C_tmp[tile_base + 2 * split_stride_i4 + off]);
      int4 v3 = ld_global_cg_i4(&C_tmp[tile_base + 3 * split_stride_i4 + off]);
      const float* p0 = reinterpret_cast<const float*>(&v0);
      const float* p1 = reinterpret_cast<const float*>(&v1);
      const float* p2 = reinterpret_cast<const float*>(&v2);
      const float* p3 = reinterpret_cast<const float*>(&v3);
      float* dst = reinterpret_cast<float*>(&frag_c[f]);
#pragma unroll
      for (int e = 0; e < 4; e++) {
        dst[e] = (p0[e] + p1[e]) + (p2[e] + p3[e]);
      }
    }
  }

  cp_async_wait<0>();
  __syncthreads();

  if (warp_id == 0) {
    const int s_sh_rd = lane / 8;
    FragS frag_s[8];
    FragS frag_bias[8];

    reinterpret_cast<int4*>(frag_s)[0] = sh_s[s_sh_rd + 0];
    reinterpret_cast<int4*>(frag_s)[1] = sh_s[s_sh_rd + 4];
    const bool hi_half = ((lane / 4) & 1) != 0;
    c_scalar_t2* frag_s_h2 = reinterpret_cast<c_scalar_t2*>(frag_s);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      frag_s_h2[i] = Cdtype::num2num2(hi_half ? frag_s_h2[i].y : frag_s_h2[i].x);
    }

    if (has_bias) {
      reinterpret_cast<int4*>(frag_bias)[0] = sh_bias[s_sh_rd + 0];
      reinterpret_cast<int4*>(frag_bias)[1] = sh_bias[s_sh_rd + 4];
    }

#pragma unroll
    for (int j = 0; j < 4; j++) {
      scale_float<c_type_id>(reinterpret_cast<float*>(&frag_c[j][0]),
                             frag_s[2 * j + 0]);
      scale_float<c_type_id>(reinterpret_cast<float*>(&frag_c[j][2]),
                             frag_s[2 * j + 1]);
    }

    auto write_pair = [&](int idx, float c0, float c1, FragS& b_bias) {
      c_scalar_t2 res =
          Cdtype::nums2num2(Cdtype::float2num(c0), Cdtype::float2num(c1));
      if (has_bias) {
        const bool bias_hi = ((lane % 8) / 4) != 0;
        c_scalar_t2 tmp_bias =
            Cdtype::num2num2(bias_hi ? b_bias[0].y : b_bias[0].x);
        res = __hadd2(res, tmp_bias);
      }
      reinterpret_cast<c_scalar_t*>(sh_red)[idx] = res.x;
      reinterpret_cast<c_scalar_t*>(sh_red)[idx + 8 * c_sh_stride] = res.y;
    };

    const int c_sh_wr = (8 * c_sh_stride) * ((lane % 4) * 2) + (lane / 4);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int wr = c_sh_wr + 16 * j;
      write_pair(wr, frag_c[j][0], frag_c[j][1], frag_bias[2 * j + 0]);
      write_pair(wr + 8, frag_c[j][2], frag_c[j][3], frag_bias[2 * j + 1]);
    }
  }
  __syncthreads();

  // Coalesced 16-byte global stores: 64 threads cover all 8 rows * 8 int4s/row in 1 pass.
  if (tid < 64) {
    const int out_row = tid / 8;
    const int out_col = tid % 8;
    if (out_row < prob_m) {
      C0[out_row * c_gl_stride + 8 * n_tile + out_col] =
          sh_red[out_row * c_sh_stride + out_col];
    }
  }
#endif
}

}  // namespace MARLIN_NAMESPACE_NAME
