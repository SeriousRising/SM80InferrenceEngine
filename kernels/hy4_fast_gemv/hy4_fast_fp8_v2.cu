// SPDX-License-Identifier: Apache-2.0
#include "../hy4_fast_fp8_ihc/fp8_decode.cuh"
#include "gemv_common.cuh"

namespace {

using hy4_gemv::kThreads;
using hy4_gemv::kWarps;

constexpr int kScaleBlock = 128;
constexpr int kTileElems = 4096;               // 4096 BF16s = 8 KiB static smem
constexpr int kTileQVecs = kTileElems / 16;    // 256 uint4s of FP8 q (= 8 warp steps)

__device__ __forceinline__ int scale_cols(int k) {
    return (k + kScaleBlock - 1) >> 7;
}

}  // namespace

// 7. Upgraded SM80 W8A16 FP8 GEMV (M=1; K % 128 == 0; N % 4 == 0; 128x128 block-scale).
// - 4 warps/CTA = 128 threads, 1 warp per output row -> grid = (ceil(N / 4), 1, 1).
// - Caches x in bank-conflict-free split shared memory (sx_even/sx_odd, 8 KiB total)
//   so x is read ONCE per CTA instead of 4x across warps.
// - Streams 16-byte uint4 FP8 weight loads (16 weights/lane = 512 weights/warp/step)
//   with 2x software-pipelined prefetching to saturate CMP 170HX HBM2e bandwidth.
// - Exact bit-level parity with kernels/hy4_fast_fp8_ihc/fp8_decode.cuh (compiled --ftz=false).
extern "C" __global__ __launch_bounds__(kThreads, 12) void hy4_fp8_gemv_v2_fast(
        const uint16_t* __restrict__ x,
        const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv,
        uint16_t* __restrict__ y,
        int n,
        int k) {
    __shared__ uint4 sx_even[kTileQVecs];  // 4 KiB: BF16 [16*v + 0..7]
    __shared__ uint4 sx_odd[kTileQVecs];   // 4 KiB: BF16 [16*v + 8..15]

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * kWarps + warp;

    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const uint4* qw_row = (row < n) ? reinterpret_cast<const uint4*>(q + size_t(row) * k) : nullptr;
    const float* scales = (row < n) ? (scale_inv + size_t(row >> 7) * scale_cols(k)) : nullptr;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (k <= kTileElems) {
        const int x_vecs = k >> 3;
        for (int i = tid; i < x_vecs; i += kThreads) {
            const uint4 v = __ldg(xv + i);
            if (i & 1) {
                sx_odd[i >> 1] = v;
            } else {
                sx_even[i >> 1] = v;
            }
        }
        __syncthreads();

        if (row < n) {
            const int q_vecs = k >> 4;
            int v = lane;
            for (; v + 32 < q_vecs; v += 64) {
                const uint4 q0 = __ldg(qw_row + v);
                const uint4 q1 = __ldg(qw_row + v + 32);
                const float sc0 = __ldg(scales + (v >> 3));
                const float sc1 = __ldg(scales + ((v + 32) >> 3));

                const float gd0 = hy4_fast::dot16_fp8_bf16_scaled256(q0, sx_even[v], sx_odd[v]);
                acc0 = __fmaf_rn(__fmul_rn(gd0, 256.0f), sc0, acc0);

                const float gd1 = hy4_fast::dot16_fp8_bf16_scaled256(
                        q1, sx_even[v + 32], sx_odd[v + 32]);
                acc1 = __fmaf_rn(__fmul_rn(gd1, 256.0f), sc1, acc1);
            }
            if (v < q_vecs) {
                const uint4 q0 = __ldg(qw_row + v);
                const float sc0 = __ldg(scales + (v >> 3));
                const float gd0 = hy4_fast::dot16_fp8_bf16_scaled256(q0, sx_even[v], sx_odd[v]);
                acc0 = __fmaf_rn(__fmul_rn(gd0, 256.0f), sc0, acc0);
            }
        }
    } else {
        for (int base_k = 0; base_k < k; base_k += kTileElems) {
            const int tile_elems = min(kTileElems, k - base_k);
            const int tile_xvecs = tile_elems >> 3;
            const int base_xvec = base_k >> 3;
            for (int i = tid; i < tile_xvecs; i += kThreads) {
                const uint4 v = __ldg(xv + base_xvec + i);
                if (i & 1) {
                    sx_odd[i >> 1] = v;
                } else {
                    sx_even[i >> 1] = v;
                }
            }
            __syncthreads();

            if (row < n) {
                const int tile_qvecs = tile_elems >> 4;
                const uint4* qt = qw_row + (base_k >> 4);
                const float* st = scales + (base_k >> 7);
                int v = lane;
                for (; v + 32 < tile_qvecs; v += 64) {
                    const uint4 q0 = __ldg(qt + v);
                    const uint4 q1 = __ldg(qt + v + 32);
                    const float sc0 = __ldg(st + (v >> 3));
                    const float sc1 = __ldg(st + ((v + 32) >> 3));

                    const float gd0 = hy4_fast::dot16_fp8_bf16_scaled256(
                            q0, sx_even[v], sx_odd[v]);
                    acc0 = __fmaf_rn(__fmul_rn(gd0, 256.0f), sc0, acc0);

                    const float gd1 = hy4_fast::dot16_fp8_bf16_scaled256(
                            q1, sx_even[v + 32], sx_odd[v + 32]);
                    acc1 = __fmaf_rn(__fmul_rn(gd1, 256.0f), sc1, acc1);
                }
                if (v < tile_qvecs) {
                    const uint4 q0 = __ldg(qt + v);
                    const float sc0 = __ldg(st + (v >> 3));
                    const float gd0 = hy4_fast::dot16_fp8_bf16_scaled256(
                            q0, sx_even[v], sx_odd[v]);
                    acc0 = __fmaf_rn(__fmul_rn(gd0, 256.0f), sc0, acc0);
                }
            }
            __syncthreads();
        }
    }

    if (row < n) {
        const float sum = hy4_gemv::warp_reduce_sum(acc0 + acc1);
        if (lane == 0) {
            y[row] = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
        }
    }
}
