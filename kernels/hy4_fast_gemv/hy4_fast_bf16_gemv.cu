// SPDX-License-Identifier: Apache-2.0
#include "gemv_common.cuh"

namespace {

using hy4_gemv::kThreads;
using hy4_gemv::kWarps;

constexpr int kSmemVecs = 512;      // 512 * uint4 = 8 KiB = 4096 BF16s
constexpr int kTileVecsM8 = 64;     // 8 * 64 * uint4 = 8 KiB = 8 rows x 512 BF16s
constexpr int kHidden = 3072;
constexpr int kLatent = 1536;
constexpr int kExperts = 512;
constexpr int kMoeInputTotal = 3 * kLatent + kExperts;  // 5120

// Single-row BF16 GEMV core (M=1; any K % 8 == 0; N arbitrary).
// Caches x in 8 KiB static shared memory (single barrier when K <= 4096,
// tiled in 4096-element chunks when K > 4096 such as K=16384 o_proj) and
// streams 16-byte uint4 weight rows with 2x latency-hiding unroll.
__device__ __forceinline__ float bf16_gemv_m1_dot(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        int n,
        int k,
        int row,
        uint4* sx) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int k_vecs = k >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const uint4* wv_row = (row < n) ? reinterpret_cast<const uint4*>(w + size_t(row) * k) : nullptr;

    float s0 = 0.0f;
    float s1 = 0.0f;

    if (k_vecs <= kSmemVecs) {
        for (int i = tid; i < k_vecs; i += kThreads) {
            sx[i] = __ldg(xv + i);
        }
        __syncthreads();
        if (row < n) {
            int idx = lane;
            for (; idx + 32 < k_vecs; idx += 64) {
                const uint4 w0 = __ldg(wv_row + idx);
                const uint4 w1 = __ldg(wv_row + idx + 32);
                const uint4 x0 = sx[idx];
                const uint4 x1 = sx[idx + 32];
                hy4_gemv::dot8_bf16_fp32(x0, w0, s0, s1);
                hy4_gemv::dot8_bf16_fp32(x1, w1, s0, s1);
            }
            if (idx < k_vecs) {
                hy4_gemv::dot8_bf16_fp32(sx[idx], __ldg(wv_row + idx), s0, s1);
            }
        }
    } else {
        for (int base = 0; base < k_vecs; base += kSmemVecs) {
            const int tile_vecs = min(kSmemVecs, k_vecs - base);
            for (int i = tid; i < tile_vecs; i += kThreads) {
                sx[i] = __ldg(xv + base + i);
            }
            __syncthreads();
            if (row < n) {
                const uint4* wt = wv_row + base;
                int idx = lane;
                for (; idx + 32 < tile_vecs; idx += 64) {
                    const uint4 w0 = __ldg(wt + idx);
                    const uint4 w1 = __ldg(wt + idx + 32);
                    const uint4 x0 = sx[idx];
                    const uint4 x1 = sx[idx + 32];
                    hy4_gemv::dot8_bf16_fp32(x0, w0, s0, s1);
                    hy4_gemv::dot8_bf16_fp32(x1, w1, s0, s1);
                }
                if (idx < tile_vecs) {
                    hy4_gemv::dot8_bf16_fp32(sx[idx], __ldg(wt + idx), s0, s1);
                }
            }
            __syncthreads();
        }
    }

    return (row < n) ? hy4_gemv::warp_reduce_sum(s0 + s1) : 0.0f;
}

// Small-batch BF16 GEMM core (M tile up to 8; any K % 8 == 0).
// Streams each weight uint4 ONCE from HBM across all m_tile tokens while reading
// activations from 8 KiB static shared memory (zero bank conflicts).
__device__ __forceinline__ void bf16_gemm_m8_dot(
        const uint16_t* __restrict__ x_base,
        const uint4* __restrict__ wv_row,
        int m_tile,
        int k,
        bool active_warp,
        uint4 (&sx)[8][kTileVecsM8],
        float (&acc)[8]) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int sub_r = tid >> 6;   // 0 or 1
    const int sub_c = tid & 63;   // 0..63
    const int k_vecs = k >> 3;

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] = 0.0f;
    }

    if (m_tile == 1 && k_vecs <= kSmemVecs) {
        uint4* sx_flat = &sx[0][0];
        const uint4* xv = reinterpret_cast<const uint4*>(x_base);
        for (int i = tid; i < k_vecs; i += kThreads) {
            sx_flat[i] = __ldg(xv + i);
        }
        __syncthreads();
        if (active_warp) {
            float s0 = 0.0f;
            float s1 = 0.0f;
            int idx = lane;
            for (; idx + 32 < k_vecs; idx += 64) {
                const uint4 w0 = __ldg(wv_row + idx);
                const uint4 w1 = __ldg(wv_row + idx + 32);
                const uint4 x0 = sx_flat[idx];
                const uint4 x1 = sx_flat[idx + 32];
                hy4_gemv::dot8_bf16_fp32(x0, w0, s0, s1);
                hy4_gemv::dot8_bf16_fp32(x1, w1, s0, s1);
            }
            if (idx < k_vecs) {
                hy4_gemv::dot8_bf16_fp32(sx_flat[idx], __ldg(wv_row + idx), s0, s1);
            }
            acc[0] = s0 + s1;
        }
        return;
    }

    for (int base = 0; base < k_vecs; base += kTileVecsM8) {
        const int tile_vecs = min(kTileVecsM8, k_vecs - base);
        for (int r0 = 0; r0 < m_tile; r0 += 2) {
            const int r = r0 + sub_r;
            if (r < m_tile && sub_c < tile_vecs) {
                const uint4* xr = reinterpret_cast<const uint4*>(x_base + size_t(r) * k) + base;
                sx[r][sub_c] = __ldg(xr + sub_c);
            }
        }
        __syncthreads();

        if (active_warp) {
            const uint4* wt = wv_row + base;
            if (lane < tile_vecs) {
                const uint4 wv = __ldg(wt + lane);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                hy4_gemv::unpack8_bf16_fp32(wv, w0, w1, w2, w3, w4, w5, w6, w7);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < m_tile) {
                        acc[r] += hy4_gemv::dot8_predecoded_bf16(
                                w0, w1, w2, w3, w4, w5, w6, w7, sx[r][lane]);
                    }
                }
            }
            const int lane_hi = lane + 32;
            if (lane_hi < tile_vecs) {
                const uint4 wv = __ldg(wt + lane_hi);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                hy4_gemv::unpack8_bf16_fp32(wv, w0, w1, w2, w3, w4, w5, w6, w7);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < m_tile) {
                        acc[r] += hy4_gemv::dot8_predecoded_bf16(
                                w0, w1, w2, w3, w4, w5, w6, w7, sx[r][lane_hi]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
        float (&d)[4],
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 32-BF16 (4 consecutive uint4s across t=0..3) MMA step using permuted-K alignment:
//   xv0 = X[m_base + group,     k_sub + 8*t .. +7]
//   xv1 = X[m_base + group + 8, k_sub + 8*t .. +7]
//   wv  = W[warp_n + group,     k_sub + 8*t .. +7]
// Two HMMA.16816 cover K_even = {0..3, 8..11, 16..19, 24..27} and
// K_odd = {4..7, 12..15, 20..23, 28..31} with zero shuffles and 100% coalesced LDG.E.128.
__device__ __forceinline__ void mma_step_k32(
        float (&acc)[4],
        uint4 xv0,
        uint4 xv1,
        uint4 wv) {
    mma_m16n8k16_bf16(acc, xv0.x, xv1.x, xv0.y, xv1.y, wv.x, wv.y);
    mma_m16n8k16_bf16(acc, xv0.z, xv1.z, xv0.w, xv1.w, wv.z, wv.w);
}

// High-bandwidth SM80 BF16 Tensor Core GEMM core: 16 batch rows x 8 output cols per warp,
// 128-BF16 K-tile (K % 128 == 0), double-buffered XOR-swizzled 8 KiB smem (0 bank conflicts).
// Issues 4 independent LDG.E.128 weight loads (2,048 B/warp in flight) per 128-K tile.
__device__ __forceinline__ void bf16_tc_m16n8_k128_dot(
        const uint16_t* __restrict__ x_base,
        const uint16_t* __restrict__ w_row_ptr,
        int m_tile,
        int k,
        uint4 (&sx)[2][16][16],
        float (&acc)[4]) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int x_row0 = tid >> 4;  // 0..7
    const int x_row1 = x_row0 + 8;
    const int x_vec = tid & 15;   // 0..15 (16 uint4s = 128 BF16s)
    const int x_svec = x_vec ^ ((x_row0 & 1) << 2);
    const size_t x_row8_u4 = size_t(8) * size_t(k >> 3);

    const uint4* x0_ptr = (x_row0 < m_tile)
        ? (reinterpret_cast<const uint4*>(x_base + size_t(x_row0) * k) + x_vec)
        : nullptr;
    const bool valid_x1 = (x_row1 < m_tile);

    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_row_ptr) + t;

    const int swz = (group & 1) << 2;
    const int v0 = t ^ swz;
    const int v1 = v0 ^ 4;

    acc[0] = 0.0f;
    acc[1] = 0.0f;
    acc[2] = 0.0f;
    acc[3] = 0.0f;

    const int k_tiles = k >> 7;
    if (k_tiles <= 0) return;

    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    sx[0][x_row0][x_svec] = x0_ptr ? __ldg(x0_ptr) : zero;
    if (m_tile > 8) {
        sx[0][x_row1][x_svec] = valid_x1 ? __ldg(x0_ptr + x_row8_u4) : zero;
    }
    if (x0_ptr) x0_ptr += 16;
    __syncthreads();

    #pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int buf = kt & 1;
        const bool has_next = (kt + 1 < k_tiles);

        // Stage 1: prefetch x0_next + first half of W (3 LDG.E.128 in flight).
        uint4 x0_next = zero;
        if (has_next && x0_ptr) {
            x0_next = __ldg(x0_ptr);
        }
        const uint4 w0 = __ldg(w_ptr);
        const uint4 w1 = __ldg(w_ptr + 4);

        const uint4 xv0_0 = sx[buf][group][v0];
        const uint4 xv1_0 = (m_tile > 8) ? sx[buf][group + 8][v0] : zero;
        mma_step_k32(acc, xv0_0, xv1_0, w0);

        // Stage 2: issue second half of W while consuming w1 (w0 registers already freed).
        const uint4 w2 = __ldg(w_ptr + 8);
        const uint4 w3 = __ldg(w_ptr + 12);
        w_ptr += 16;

        const uint4 xv0_1 = sx[buf][group][v1];
        const uint4 xv1_1 = (m_tile > 8) ? sx[buf][group + 8][v1] : zero;
        mma_step_k32(acc, xv0_1, xv1_1, w1);

        // Commit x0_next to idle sx[buf^1] and prefetch x1_next (when m_tile > 8).
        if (has_next) {
            sx[buf ^ 1][x_row0][x_svec] = x0_next;
        }
        uint4 x1_next = zero;
        if (has_next && valid_x1) {
            x1_next = __ldg(x0_ptr + x_row8_u4);
        }
        if (has_next && x0_ptr) {
            x0_ptr += 16;
        }

        const uint4 xv0_2 = sx[buf][group][v0 + 8];
        const uint4 xv1_2 = (m_tile > 8) ? sx[buf][group + 8][v0 + 8] : zero;
        mma_step_k32(acc, xv0_2, xv1_2, w2);

        const uint4 xv0_3 = sx[buf][group][v1 + 8];
        const uint4 xv1_3 = (m_tile > 8) ? sx[buf][group + 8][v1 + 8] : zero;
        mma_step_k32(acc, xv0_3, xv1_3, w3);

        if (has_next) {
            if (m_tile > 8) {
                sx[buf ^ 1][x_row1][x_svec] = x1_next;
            }
            __syncthreads();
        }
    }
}

}  // namespace

// 1. M=1 BF16 -> BF16 GEMV (K % 8 == 0; 4 outputs/CTA, 128 threads/CTA).
// Grid: (ceil(N / 4), 1, 1)
extern "C" __global__ __launch_bounds__(kThreads, 12) void hy4_bf16_gemv_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        uint16_t* __restrict__ y,
        int n,
        int k) {
    __shared__ uint4 sx[kSmemVecs];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + warp;

    const float sum = bf16_gemv_m1_dot(x, w, n, k, row, sx);
    if (row < n && lane == 0) {
        y[row] = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
    }
}

// 2. M=1 BF16 -> FP32 GEMV (lm_head [120832, 3072], router [512, 3072]; K % 8 == 0).
// Grid: (ceil(N / 4), 1, 1)
extern "C" __global__ __launch_bounds__(kThreads, 12) void hy4_bf16_gemv_f32_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        float* __restrict__ y,
        int n,
        int k) {
    __shared__ uint4 sx[kSmemVecs];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + warp;

    const float sum = bf16_gemv_m1_dot(x, w, n, k, row, sx);
    if (row < n && lane == 0) {
        y[row] = sum;
    }
}

// 3. M=1..8 (tiled by 8) BF16 -> FP32 GEMM (1x weight HBM traffic across M tokens).
// Grid: (ceil(N / 4), ceil(M / 8), 1)
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_bf16_gemm_m8_f32_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        float* __restrict__ y,
        int m,
        int n,
        int k) {
    __shared__ uint4 sx[8][kTileVecsM8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_n = blockIdx.x * kWarps + warp;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (m_tile <= 0) return;

    const uint16_t* x_base = x + size_t(m_base) * k;
    const uint4* wv_row = (out_n < n) ? reinterpret_cast<const uint4*>(w + size_t(out_n) * k) : nullptr;

    float acc[8];
    bf16_gemm_m8_dot(x_base, wv_row, m_tile, k, out_n < n, sx, acc);

    if (out_n < n) {
        float* y_base = y + size_t(m_base) * n + out_n;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_tile) {
                const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
                if (lane == 0) {
                    y_base[size_t(r) * n] = sum;
                }
            }
        }
    }
}

// 4. Strided BF16 GEMV/GEMM with BF16 bias (replaces hy4_engram_project; M=1..8+, any K % 8 == 0).
// Grid: (ceil(N / 4), ceil(M / 8), 1)
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_bf16_gemv_bias_strided_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        const uint16_t* __restrict__ bias,
        uint16_t* __restrict__ y,
        int m,
        int n,
        int k,
        int y_stride) {
    __shared__ uint4 sx[8][kTileVecsM8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_n = blockIdx.x * kWarps + warp;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (m_tile <= 0) return;

    const uint16_t* x_base = x + size_t(m_base) * k;
    const uint4* wv_row = (out_n < n) ? reinterpret_cast<const uint4*>(w + size_t(out_n) * k) : nullptr;

    float acc[8];
    bf16_gemm_m8_dot(x_base, wv_row, m_tile, k, out_n < n, sx, acc);

    if (out_n < n) {
        const float b = (lane == 0) ? __uint_as_float(uint32_t(__ldg(bias + out_n)) << 16) : 0.0f;
        uint16_t* y_base = y + size_t(m_base) * size_t(y_stride) + out_n;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_tile) {
                const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
                if (lane == 0) {
                    y_base[size_t(r) * size_t(y_stride)] =
                            __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(sum, b)));
                }
            }
        }
    }
}

// 5. Fused single-launch MoE input projections: pre[M,1536], sg[M,1536], su[M,1536], logits[M,512].
// Grid: (1280, ceil(M / 8), 1)
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_moe_input_gemv_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w_pre,
        const uint16_t* __restrict__ w_sg,
        const uint16_t* __restrict__ w_su,
        const uint16_t* __restrict__ w_router,
        uint16_t* __restrict__ pre,
        uint16_t* __restrict__ sg,
        uint16_t* __restrict__ su,
        float* __restrict__ logits,
        int m) {
    __shared__ uint4 sx[8][kTileVecsM8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cta_col = blockIdx.x * kWarps;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (m_tile <= 0 || cta_col >= kMoeInputTotal) return;

    // All 4 warps in a CTA belong to the same projection because 1536 and 512 are multiples of 4.
    const int proj = cta_col / kLatent;  // 0: pre, 1: sg, 2: su, 3: router
    const int local_col = (cta_col - proj * kLatent) + warp;
    const uint16_t* w_mat = (proj == 0) ? w_pre
                          : (proj == 1) ? w_sg
                          : (proj == 2) ? w_su
                                        : w_router;

    const uint16_t* x_base = x + size_t(m_base) * kHidden;
    const uint4* wv_row = reinterpret_cast<const uint4*>(w_mat + size_t(local_col) * kHidden);

    float acc[8];
    bf16_gemm_m8_dot(x_base, wv_row, m_tile, kHidden, true, sx, acc);

    if (proj == 3) {
        float* out_base = logits + size_t(m_base) * kExperts + local_col;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_tile) {
                const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
                if (lane == 0) {
                    out_base[size_t(r) * kExperts] = sum;
                }
            }
        }
    } else {
        uint16_t* out_mat = (proj == 0) ? pre : (proj == 1) ? sg : su;
        uint16_t* out_base = out_mat + size_t(m_base) * kLatent + local_col;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_tile) {
                const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
                if (lane == 0) {
                    out_base[size_t(r) * kLatent] =
                            __bfloat16_as_ushort(__float2bfloat16_rn(sum));
                }
            }
        }
    }
}

// 6. Fused single-launch MoE output + BF16 add:
//    joined[r, c] = bf16(routed[r] @ w_post[c]^T) + bf16(shared[r] @ w_sdown[c]^T).
// Grid: (768, ceil(M / 8), 1)
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_moe_output_add_gemv_fast(
        const uint16_t* __restrict__ routed,
        const uint16_t* __restrict__ shared,
        const uint16_t* __restrict__ w_post,
        const uint16_t* __restrict__ w_sdown,
        uint16_t* __restrict__ joined,
        int m) {
    __shared__ uint4 sx[8][kTileVecsM8];
    __shared__ uint16_t r_bf[kWarps][8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_col = blockIdx.x * kWarps + warp;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (m_tile <= 0 || blockIdx.x * kWarps >= kHidden) return;

    float acc[8];

    // Pass 1: routed[m_tile, 1536] @ w_post[out_col, 1536]^T -> BF16 intermediate
    const uint16_t* routed_base = routed + size_t(m_base) * kLatent;
    const uint4* w_post_row = reinterpret_cast<const uint4*>(w_post + size_t(out_col) * kLatent);
    bf16_gemm_m8_dot(routed_base, w_post_row, m_tile, kLatent, true, sx, acc);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < m_tile) {
            const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
            if (lane == 0) {
                r_bf[warp][r] = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
            }
        }
    }
    __syncthreads();

    // Pass 2: shared[m_tile, 1536] @ w_sdown[out_col, 1536]^T -> exact BF16 add with Pass 1
    const uint16_t* shared_base = shared + size_t(m_base) * kLatent;
    const uint4* w_sdown_row = reinterpret_cast<const uint4*>(w_sdown + size_t(out_col) * kLatent);
    bf16_gemm_m8_dot(shared_base, w_sdown_row, m_tile, kLatent, true, sx, acc);

    uint16_t* out_base = joined + size_t(m_base) * kHidden + out_col;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < m_tile) {
            const float sum = hy4_gemv::warp_reduce_sum(acc[r]);
            if (lane == 0) {
                const __nv_bfloat16 lhs = __ushort_as_bfloat16(r_bf[warp][r]);
                const __nv_bfloat16 rhs = __float2bfloat16_rn(sum);
                out_base[size_t(r) * kHidden] = __bfloat16_as_ushort(__hadd(lhs, rhs));
            }
        }
    }
}

// 7. Tensor Core (HMMA.16816) fused single-launch MoE input projections:
//    pre[M,1536] BF16, sg[M,1536] BF16, su[M,1536] BF16, logits[M,512] FP32.
//    32 output cols/CTA (4 warps x 8 cols/warp), 16 batch rows/CTA.
// Grid: (160, ceil(M / 16), 1)
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_moe_input_tc_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w_pre,
        const uint16_t* __restrict__ w_sg,
        const uint16_t* __restrict__ w_su,
        const uint16_t* __restrict__ w_router,
        uint16_t* __restrict__ pre,
        uint16_t* __restrict__ sg,
        uint16_t* __restrict__ su,
        float* __restrict__ logits,
        int m) {
    __shared__ uint4 sx[2][16][16];  // 8 KiB double-buffered, XOR-swizzled (0 bank conflicts)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int cta_col = blockIdx.x * 32;
    const int m_base = blockIdx.y * 16;
    const int m_tile = min(16, m - m_base);
    if (m_tile <= 0 || cta_col >= kMoeInputTotal) return;

    // All 4 warps in a CTA belong to the same projection (1536 and 512 are multiples of 32).
    const int proj = cta_col / kLatent;  // 0: pre, 1: sg, 2: su, 3: router
    const int warp_col = (cta_col - proj * kLatent) + warp * 8;
    const int w_row = warp_col + group;
    const uint16_t* w_mat = (proj == 0) ? w_pre
                          : (proj == 1) ? w_sg
                          : (proj == 2) ? w_su
                                        : w_router;

    const uint16_t* x_base = x + size_t(m_base) * kHidden;
    const uint16_t* w_row_ptr = w_mat + size_t(w_row) * kHidden;

    float acc[4];
    bf16_tc_m16n8_k128_dot(x_base, w_row_ptr, m_tile, kHidden, sx, acc);

    const int out_m0 = m_base + group;
    const int out_m1 = out_m0 + 8;
    const int out_col0 = warp_col + 2 * t;

    if (proj == 3) {
        if (out_m0 < m) {
            *reinterpret_cast<float2*>(logits + size_t(out_m0) * kExperts + out_col0) =
                    make_float2(acc[0], acc[1]);
        }
        if (out_m1 < m) {
            *reinterpret_cast<float2*>(logits + size_t(out_m1) * kExperts + out_col0) =
                    make_float2(acc[2], acc[3]);
        }
    } else {
        uint16_t* out_mat = (proj == 0) ? pre : (proj == 1) ? sg : su;
        if (out_m0 < m) {
            *reinterpret_cast<uint32_t*>(out_mat + size_t(out_m0) * kLatent + out_col0) =
                    hy4_gemv::pack_bf16_pair(acc[0], acc[1]);
        }
        if (out_m1 < m) {
            *reinterpret_cast<uint32_t*>(out_mat + size_t(out_m1) * kLatent + out_col0) =
                    hy4_gemv::pack_bf16_pair(acc[2], acc[3]);
        }
    }
}

// 8. Tensor Core (HMMA.16816) fused single-launch MoE output + exact BF16 add:
//    joined[r, c] = bf16(bf16(routed[r] @ w_post[c]^T) + bf16(shared[r] @ w_sdown[c]^T)).
//    32 output cols/CTA (4 warps x 8 cols/warp), 16 batch rows/CTA.
// Grid: (96, ceil(M / 16), 1)
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_moe_output_add_tc_fast(
        const uint16_t* __restrict__ routed,
        const uint16_t* __restrict__ shared,
        const uint16_t* __restrict__ w_post,
        const uint16_t* __restrict__ w_sdown,
        uint16_t* __restrict__ joined,
        int m) {
    __shared__ uint4 sx[2][16][16];  // 8 KiB double-buffered, XOR-swizzled (0 bank conflicts)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int cta_col = blockIdx.x * 32;
    const int m_base = blockIdx.y * 16;
    const int m_tile = min(16, m - m_base);
    if (m_tile <= 0 || cta_col >= kHidden) return;

    const int warp_col = cta_col + warp * 8;
    const int w_row = warp_col + group;

    // Pass 1: routed[m_tile, 1536] @ w_post[w_row, 1536]^T -> BF16 intermediate in 2 regs.
    float acc[4];
    bf16_tc_m16n8_k128_dot(
            routed + size_t(m_base) * kLatent,
            w_post + size_t(w_row) * kLatent,
            m_tile,
            kLatent,
            sx,
            acc);
    const uint32_t r01 = hy4_gemv::pack_bf16_pair(acc[0], acc[1]);
    const uint32_t r23 = hy4_gemv::pack_bf16_pair(acc[2], acc[3]);

    // Ensure all warps finish reading Pass 1's sx before Pass 2 writes sx[0].
    __syncthreads();

    // Pass 2: shared[m_tile, 1536] @ w_sdown[w_row, 1536]^T -> exact BF16 add with Pass 1.
    bf16_tc_m16n8_k128_dot(
            shared + size_t(m_base) * kLatent,
            w_sdown + size_t(w_row) * kLatent,
            m_tile,
            kLatent,
            sx,
            acc);

    auto add_pack = [](uint32_t lhs_pair, float s0, float s1) __attribute__((always_inline)) -> uint32_t {
        const __nv_bfloat16 a0 = __ushort_as_bfloat16(uint16_t(lhs_pair & 0xffffu));
        const __nv_bfloat16 a1 = __ushort_as_bfloat16(uint16_t(lhs_pair >> 16));
        const __nv_bfloat16 b0 = __float2bfloat16_rn(s0);
        const __nv_bfloat16 b1 = __float2bfloat16_rn(s1);
        const uint16_t c0 = __bfloat16_as_ushort(__hadd(a0, b0));
        const uint16_t c1 = __bfloat16_as_ushort(__hadd(a1, b1));
        return uint32_t(c0) | (uint32_t(c1) << 16);
    };

    const int out_m0 = m_base + group;
    const int out_m1 = out_m0 + 8;
    const int out_col0 = warp_col + 2 * t;
    if (out_m0 < m) {
        *reinterpret_cast<uint32_t*>(joined + size_t(out_m0) * kHidden + out_col0) =
                add_pack(r01, acc[0], acc[1]);
    }
    if (out_m1 < m) {
        *reinterpret_cast<uint32_t*>(joined + size_t(out_m1) * kHidden + out_col0) =
                add_pack(r23, acc[2], acc[3]);
    }
}

// 9. Tensor Core (HMMA.16816) BF16 -> FP32 GEMM (lm_head [120832, 3072] and general N, K % 32 == 0).
//    64 output cols/CTA (4 warps x 16 cols/warp), 16 batch rows/CTA, 4 KiB XOR-swizzled smem.
// Grid: (ceil(N / 64), ceil(M / 16), 1)
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_bf16_gemm_m8_tc_f32_fast(
        const uint16_t* __restrict__ x,
        const uint16_t* __restrict__ w,
        float* __restrict__ y,
        int m,
        int n,
        int k) {
    __shared__ uint4 sx[2][16][8];  // 4 KiB double-buffered (64 BF16s/tile), 0 bank conflicts

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int cta_n = blockIdx.x * 64;
    const int m_base = blockIdx.y * 16;
    const int m_tile = min(16, m - m_base);
    if (cta_n >= n || m_tile <= 0) return;

    const int warp_n = cta_n + warp * 16;
    const int w_row0 = warp_n + group;
    const int w_row1 = w_row0 + 8;
    const bool valid0 = (w_row0 < n);
    const bool valid1 = (w_row1 < n);

    // 128 threads = 16 rows x 8 uint4s (64 BF16s) -> 1 LDG.E.128 per thread per K-tile.
    const int x_row = tid >> 3;  // 0..15
    const int x_vec = tid & 7;   // 0..7
    const int x_svec = x_vec ^ ((x_row & 1) << 2);
    const uint4* x_ptr = (x_row < m_tile)
        ? (reinterpret_cast<const uint4*>(x + size_t(m_base + x_row) * k) + x_vec)
        : nullptr;

    const uint4* w0_ptr = valid0
        ? (reinterpret_cast<const uint4*>(w + size_t(w_row0) * k) + t)
        : nullptr;
    const uint4* w1_ptr = valid1
        ? (reinterpret_cast<const uint4*>(w + size_t(w_row1) * k) + t)
        : nullptr;

    const int swz = (group & 1) << 2;
    const int v0 = t ^ swz;
    const int v1 = v0 ^ 4;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);

    const int k_tiles = k >> 6;  // full 64-BF16 tiles
    if (k_tiles > 0) {
        sx[0][x_row][x_svec] = x_ptr ? __ldg(x_ptr) : zero;
        if (x_ptr) x_ptr += 8;
        __syncthreads();

        for (int kt = 0; kt < k_tiles; ++kt) {
            const int buf = kt & 1;

            uint4 x_next = zero;
            if (kt + 1 < k_tiles && x_ptr) {
                x_next = __ldg(x_ptr);
                x_ptr += 8;
            }

            // Issue all 4 weight LDG.E.128 loads (2,048 B/warp in flight).
            const uint4 w0_lo = valid0 ? __ldg(w0_ptr)     : zero;
            const uint4 w1_lo = valid1 ? __ldg(w1_ptr)     : zero;
            const uint4 w0_hi = valid0 ? __ldg(w0_ptr + 4) : zero;
            const uint4 w1_hi = valid1 ? __ldg(w1_ptr + 4) : zero;
            w0_ptr += 8;
            w1_ptr += 8;

            const uint4 xv0_lo = sx[buf][group][v0];
            const uint4 xv1_lo = (m_tile > 8) ? sx[buf][group + 8][v0] : zero;
            mma_step_k32(acc0, xv0_lo, xv1_lo, w0_lo);
            mma_step_k32(acc1, xv0_lo, xv1_lo, w1_lo);

            const uint4 xv0_hi = sx[buf][group][v1];
            const uint4 xv1_hi = (m_tile > 8) ? sx[buf][group + 8][v1] : zero;
            mma_step_k32(acc0, xv0_hi, xv1_hi, w0_hi);
            mma_step_k32(acc1, xv0_hi, xv1_hi, w1_hi);

            if (kt + 1 < k_tiles) {
                sx[buf ^ 1][x_row][x_svec] = x_next;
                __syncthreads();
            }
        }
    }

    // Optional 32-BF16 tail when K % 64 == 32 (supports any K % 32 == 0).
    if ((k & 32) != 0) {
        if (k_tiles > 0) {
            __syncthreads();
        }
        if (x_vec < 4) {
            sx[0][x_row][x_svec] = x_ptr ? __ldg(x_ptr) : zero;
        }
        __syncthreads();

        const uint4 w0_lo = valid0 ? __ldg(w0_ptr) : zero;
        const uint4 w1_lo = valid1 ? __ldg(w1_ptr) : zero;
        const uint4 xv0_lo = sx[0][group][v0];
        const uint4 xv1_lo = (m_tile > 8) ? sx[0][group + 8][v0] : zero;
        mma_step_k32(acc0, xv0_lo, xv1_lo, w0_lo);
        mma_step_k32(acc1, xv0_lo, xv1_lo, w1_lo);
    }

    const int out_m0 = m_base + group;
    const int out_m1 = out_m0 + 8;
    const int col0_a = warp_n + 2 * t;
    const int col1_a = col0_a + 1;
    const int col0_b = col0_a + 8;
    const int col1_b = col0_b + 1;

    if (out_m0 < m) {
        float* y_row0 = y + size_t(out_m0) * n;
        if (col0_a < n) y_row0[col0_a] = acc0[0];
        if (col1_a < n) y_row0[col1_a] = acc0[1];
        if (col0_b < n) y_row0[col0_b] = acc1[0];
        if (col1_b < n) y_row0[col1_b] = acc1[1];
    }
    if (out_m1 < m) {
        float* y_row1 = y + size_t(out_m1) * n;
        if (col0_a < n) y_row1[col0_a] = acc0[2];
        if (col1_a < n) y_row1[col1_a] = acc0[3];
        if (col0_b < n) y_row1[col0_b] = acc1[2];
        if (col1_b < n) y_row1[col1_b] = acc1[3];
    }
}
