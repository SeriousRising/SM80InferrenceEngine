// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace MARLIN_NAMESPACE_NAME {

// Each warp owns 16 rows and all 64 columns of one panel. Keeping the same
// K=32 accumulator chains as the smaller tiles preserves their reduction order.
template <bool split_k>
__device__ __forceinline__ void MarlinDeviceU8M64(
    const int4* A, const int4* B, int4* C, int4* C_tmp, const int4* bias,
    const int4* scales, int m, int n, int k, int lda, int* locks, bool has_bias) {
  constexpr int tk = split_k ? 128 : 64;
  constexpr int tn = split_k ? 64 : 128;
  constexpr int panel_n = 64;
  constexpr int k_parts = tk / 32;
  const int n_tiles = n / tn, k_tiles = k / tk;
  if (m < 1 || m > 64 || n % tn || k % tk || k_tiles < (split_k ? 4 : 1)) return;

  extern __shared__ int4 sh[];
  constexpr int b_stage = tk / 16 * panel_n;  // one int4 per 16 U8 weights
  constexpr int a_stage = 64 * tk / 8;
  int4* sh_a = sh + 3 * b_stage;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int warp_m = warp * 16;
  constexpr auto dtype = vllm::kBFloat16.id();
  using T = MarlinScalarType<dtype>;
  const int split = split_k ? blockIdx.x % 4 : 0;
  const int first_k = split * (k_tiles / 4) + min(split, k_tiles % 4);
  const int end_k = split_k ? first_k + k_tiles / 4 + (split < k_tiles % 4) : k_tiles;
  for (int tile = split_k ? blockIdx.x / 4 : blockIdx.x; tile < n_tiles;
       tile += split_k ? n_tiles : gridDim.x) {
    // Process the N128 CTA's two N64 panels in turn to bound register use.
#pragma unroll 1
    for (int panel = 0; panel < tn / panel_n; ++panel) {
      const int n_base = tile * tn + panel * panel_n;
      auto fetch = [&](int stage, int kt) {
        if (kt < end_k) {
#pragma unroll
          for (int i = tid; i < a_stage; i += 128) {
            const int row = i / (tk / 8), col = i % (tk / 8);
            cp_async4_pred(&sh_a[stage * a_stage + (i ^ (row % 8))],
                           &A[row * (lda / 8) + kt * (tk / 8) + col], row < m);
          }
#pragma unroll
          for (int i = tid; i < b_stage; i += 128) {
            cp_async4(&sh[stage * b_stage + i],
                      &B[(kt * (tk / 16) + i / panel_n) * n + n_base + i % panel_n]);
          }
        }
        cp_async_fence();
      };

      T::FragC acc[k_parts][4][2] = {};
      fetch(0, first_k);
      fetch(1, first_k + 1);
      for (int kt = first_k; kt < end_k; ++kt) {
        const int stage = (kt - first_k) % 3;
        fetch((stage + 2) % 3, kt + 2);
        cp_async_wait<2>();
        __syncthreads();
#pragma unroll
        for (int part = 0; part < k_parts; ++part) {
#pragma unroll 1
          for (int half_k = 0; half_k < 2; ++half_k) {
            const int sub = 2 * part + half_k;
            const int4* b = &sh[stage * b_stage + sub * panel_n + lane * 2];
            T::FragA a;
            const int row = warp_m + lane % 16;
            const int col = 2 * sub + lane / 16;
            ldsm<4, dtype>(a, &sh_a[stage * a_stage + row * (tk / 8) + (col ^ (row % 8))]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
              for (int half = 0; half < 2; ++half) {
                T::FragB frag;
                dequant<T::scalar_32bit_t, vllm::kU8B128.id(), false>(
                    reinterpret_cast<const int*>(b)[2 * j + half],
                    reinterpret_cast<T::scalar_32bit_t*>(&frag));
                mma<dtype, false>(a, frag, acc[part][j][half]);
              }
            }
          }
        }
        __syncthreads();  // all four warps have consumed this ring slot
      }
      cp_async_wait<0>();

      constexpr int split_stride = 64 * tn / 4;  // int4s per split
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          auto& sum = acc[0][j][half];
#pragma unroll
          for (int part = 1; part < k_parts; ++part) {
#pragma unroll
            for (int e = 0; e < 4; ++e) sum[e] += acc[part][j][half][e];
          }
          if constexpr (split_k) {
            const int off = (tile * 4 + split) * split_stride + (j * 2 + half) * 128 + tid;
            st_global_cg_i4(&C_tmp[off], *reinterpret_cast<const int4*>(&sum));
          }
        }
      }
      if constexpr (split_k) {
        __threadfence();
        __syncthreads();
        if (tid == 0) sh[0].x = atomicInc(reinterpret_cast<unsigned*>(locks + tile), 3) == 3;
        __syncthreads();
        if (!sh[0].x) return;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int col = n_base + j * 16 + half * 8 + 2 * (lane % 4);
          const int phys = (col & ~31) + (col % 8) / 2 * 8 + (col % 32) / 8 * 2;
          const auto s = reinterpret_cast<const nv_bfloat162*>(scales)[phys / 2];
          auto& sum = acc[0][j][half];
          if constexpr (split_k) {
            const int off = tile * 4 * split_stride + (j * 2 + half) * 128 + tid;
            const int4 p0 = ld_global_cg_i4(&C_tmp[off]);
            const int4 p1 = ld_global_cg_i4(&C_tmp[off + split_stride]);
            const int4 p2 = ld_global_cg_i4(&C_tmp[off + 2 * split_stride]);
            const int4 p3 = ld_global_cg_i4(&C_tmp[off + 3 * split_stride]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              sum[e] = (reinterpret_cast<const float*>(&p0)[e] + reinterpret_cast<const float*>(&p1)[e])
                     + (reinterpret_cast<const float*>(&p2)[e] + reinterpret_cast<const float*>(&p3)[e]);
            }
          }
#pragma unroll
          for (int pair = 0; pair < 2; ++pair) {
            const int row = warp_m + lane / 4 + 8 * pair;
            auto v = __floats2bfloat162_rn(sum[2 * pair] * __bfloat162float(s.x),
                                           sum[2 * pair + 1] * __bfloat162float(s.y));
            if (has_bias) v = __hadd2(v, reinterpret_cast<const nv_bfloat162*>(bias)[phys / 2]);
            if (row < m) reinterpret_cast<nv_bfloat162*>(C)[(row * n + col) / 2] = v;
          }
        }
      }
      __syncthreads();
    }
  }
}
}  // namespace MARLIN_NAMESPACE_NAME
