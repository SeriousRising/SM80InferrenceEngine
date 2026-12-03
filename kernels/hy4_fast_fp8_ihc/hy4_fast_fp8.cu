// SPDX-License-Identifier: Apache-2.0
#include "fp8_decode.cuh"

namespace {

constexpr int kWarps = 4;
constexpr int kThreads = 32 * kWarps;
constexpr int kScaleBlock = 128;

constexpr int kM1Warps = 8;
constexpr int kM1Threads = 32 * kM1Warps;
constexpr int kM1TileElems = 4096;
constexpr int kM1TileQVecs = kM1TileElems / 16;  // 256 uint4s of FP8 q

__device__ __forceinline__ int scale_cols(int k) {
    return (k + kScaleBlock - 1) / kScaleBlock;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, delta);
    }
    return v;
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

__device__ __forceinline__ void tc_half_block_mma(
        float (&blk_acc)[4],
        uint4 q0, uint4 q1,
        uint4 b0, uint4 b1) {
    uint32_t a0_0, a0_1, a1_0, a1_1, a2_0, a2_1, a3_0, a3_1;

    hy4_fast::decode_fp8x4_to_bf16x2_scaled256(q0.x, a0_0, a0_1);
    hy4_fast::decode_fp8x4_to_bf16x2_scaled256(q1.x, a1_0, a1_1);
    hy4_fast::decode_fp8x4_to_bf16x2_scaled256(q0.z, a2_0, a2_1);
    hy4_fast::decode_fp8x4_to_bf16x2_scaled256(q1.z, a3_0, a3_1);
    mma_m16n8k16_bf16(blk_acc, a0_0, a1_0, a2_0, a3_0, b0.x, b1.x);
    mma_m16n8k16_bf16(blk_acc, a0_1, a1_1, a2_1, a3_1, b0.y, b1.y);

    hy4_fast::decode_fp8x4_to_bf16x2_scaled256(q0.y, a0_0, a0_1);
    hy4_fast::decode_fp8x4_to_bf16x2_scaled256(q1.y, a1_0, a1_1);
    hy4_fast::decode_fp8x4_to_bf16x2_scaled256(q0.w, a2_0, a2_1);
    hy4_fast::decode_fp8x4_to_bf16x2_scaled256(q1.w, a3_0, a3_1);
    mma_m16n8k16_bf16(blk_acc, a0_0, a1_0, a2_0, a3_0, b0.z, b1.z);
    mma_m16n8k16_bf16(blk_acc, a0_1, a1_1, a2_1, a3_1, b0.w, b1.w);
}

}  // namespace

// Fast SM80 W8A16 FP8 GEMV (M=1; N, K multiples of 128).
// - 4 warps/CTA, 1 warp per output row -> grid = (cdiv(N, 4), 1, 1).
// - Coalesced 128-bit uint4 loads: 16 FP8 weights/lane = 512 weights/warp/iter.
// - Each lane's 16 weights sit inside a single 128-K scale group (lanes 0..7 -> g+0,
//   8..15 -> g+1, 16..23 -> g+2, 24..31 -> g+3), so scale_inv is applied once per
//   128-K group after FP32 accumulation.
// - Zero static/dynamic shared memory (maximizes L1 cache for x and occupancy).
extern "C" __global__ __launch_bounds__(kThreads) void hy4_fp8_gemv_fast(
        const uint16_t* __restrict__ x,
        const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv,
        uint16_t* __restrict__ y,
        int n,
        int k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + warp;
    if (row >= n) return;

    const uint8_t* w_row = q + size_t(row) * k;
    const float* scales = scale_inv + size_t(row / kScaleBlock) * scale_cols(k);

    float acc = 0.0f;
    const int k_full = k & ~511;
    int col = lane * 16;

    for (; col < k_full; col += 512) {
        const uint4 qv = *reinterpret_cast<const uint4*>(w_row + col);
        const uint4 x0 = *reinterpret_cast<const uint4*>(x + col);
        const uint4 x1 = *reinterpret_cast<const uint4*>(x + col + 8);
        const float scale = scales[col >> 7];
        const float gd = hy4_fast::dot16_fp8_bf16_scaled256(qv, x0, x1);
        acc = __fmaf_rn(__fmul_rn(gd, 256.0f), scale, acc);
    }

    if (col < k) {
        const uint4 qv = *reinterpret_cast<const uint4*>(w_row + col);
        const uint4 x0 = *reinterpret_cast<const uint4*>(x + col);
        const uint4 x1 = *reinterpret_cast<const uint4*>(x + col + 8);
        const float scale = scales[col >> 7];
        const float gd = hy4_fast::dot16_fp8_bf16_scaled256(qv, x0, x1);
        acc = __fmaf_rn(__fmul_rn(gd, 256.0f), scale, acc);
    }

    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, delta);
    }
    if (lane == 0) {
        y[row] = __bfloat16_as_ushort(__float2bfloat16_rn(acc));
    }
}

// Fast SM80 W8A16 FP8 small-batch GEMM (M in 1..=8 primary, tiled by 8 for larger M;
// N, K multiples of 128).
// - 4 warps/CTA, 1 warp per output column -> grid = (cdiv(N, 4), cdiv(M, 8), 1).
// - Streams each FP8 weight uint4 ONCE from HBM, decodes 8 weights at a time in
//   registers (keeping register count low and spills strictly 0), and updates all
//   m_tile <= 8 output rows simultaneously with coalesced uint4 activation loads.
extern "C" __global__ __launch_bounds__(kThreads) void hy4_fp8_gemm_m8_fast(
        const uint16_t* __restrict__ x,
        const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv,
        uint16_t* __restrict__ y,
        int m,
        int n,
        int k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out_n = blockIdx.x * kWarps + warp;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (out_n >= n || m_tile <= 0) return;

    const uint16_t* x_base = x + size_t(m_base) * k;
    const uint8_t* w_row = q + size_t(out_n) * k;
    const float* scales = scale_inv + size_t(out_n / kScaleBlock) * scale_cols(k);
    const size_t x_stride = size_t(k);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_full = k & ~511;
    int col = lane * 16;

    auto process_chunk = [&](int c) __attribute__((always_inline)) {
        const uint4 qv = *reinterpret_cast<const uint4*>(w_row + c);
        const float scale = scales[c >> 7];

        float w_lo[8];
        hy4_fast::decode_fp8x4_scaled256(qv.x, w_lo[0], w_lo[1], w_lo[2], w_lo[3]);
        hy4_fast::decode_fp8x4_scaled256(qv.y, w_lo[4], w_lo[5], w_lo[6], w_lo[7]);

        const uint16_t* xr = x_base + c;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_tile) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xr);
                const float gd = hy4_fast::dot8_predecoded_bf16(w_lo, xv);
                acc[r] = __fmaf_rn(__fmul_rn(gd, 256.0f), scale, acc[r]);
                xr += x_stride;
            }
        }

        float w_hi[8];
        hy4_fast::decode_fp8x4_scaled256(qv.z, w_hi[0], w_hi[1], w_hi[2], w_hi[3]);
        hy4_fast::decode_fp8x4_scaled256(qv.w, w_hi[4], w_hi[5], w_hi[6], w_hi[7]);

        xr = x_base + c + 8;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_tile) {
                const uint4 xv = *reinterpret_cast<const uint4*>(xr);
                const float gd = hy4_fast::dot8_predecoded_bf16(w_hi, xv);
                acc[r] = __fmaf_rn(__fmul_rn(gd, 256.0f), scale, acc[r]);
                xr += x_stride;
            }
        }
    };

    for (; col < k_full; col += 512) {
        process_chunk(col);
    }
    if (col < k) {
        process_chunk(col);
    }

    uint16_t* y_base = y + size_t(m_base) * n + out_n;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < m_tile) {
            float sum = acc[r];
            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1) {
                sum += __shfl_down_sync(0xffffffffu, sum, delta);
            }
            if (lane == 0) {
                y_base[size_t(r) * n] = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
            }
        }
    }
}

// High-bandwidth SM80 BF16 Tensor Core W8A16 FP8 GEMM for small-batch verify
// (M in 1..=8 primary, tiled by 8 for larger M; N, K multiples of 128, 128x128 block scale).
// - 4 warps/CTA (128 threads) -> 64 output columns x 8 batch rows per CTA.
// - Logical grid: (cdiv(N, 64), cdiv(M, 8), 1).
// - Computes W[16, K] @ X^T[K, 8] = Y^T[16, 8] per warp using SM80
//   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 so M<=8 fits N_mma=8
//   with zero wasted half-tile.
// - Coalesced 128-bit uint4 weight loads (64 consecutive bytes per row across
//   4 lanes = 2 full 32B sectors -> 100% HBM2e sector utilization) with exact
//   permuted-K alignment inside each 128-K scale block (addition is commutative
//   within a uniform scale block).
// - Double-buffered bank-conflict-free shared memory for X (sx[2][8][17] uint4,
//   4352 B static smem -> 8+ CTAs/SM, 1 __syncthreads() per 128-K block).
// - Exact in-register E4M3FN -> BF16x2 (scaled 2^-8) decode; single FP32
//   scale_inv * 256.0f FMA per 128-K block across all 64 CTA columns.
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_fp8_gemm_m8_tc_fast(
        const uint16_t* __restrict__ x,
        const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv,
        uint16_t* __restrict__ y,
        int m,
        int n,
        int k) {
    __shared__ uint4 sx[2][8][17];  // 2 * 8 * 17 * 16 = 4352 B (0 bank conflicts for LDS.128)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int cta_n = blockIdx.x * 64;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (cta_n >= n || m_tile <= 0) return;

    const int warp_n = cta_n + warp * 16;
    const int w_row0 = warp_n + group;
    const int w_row1 = w_row0 + 8;
    const bool valid0 = (w_row0 < n);
    const bool valid1 = (w_row1 < n);

    const uint4* w0_ptr = valid0
        ? reinterpret_cast<const uint4*>(q + size_t(w_row0) * k + t * 16)
        : nullptr;
    const uint4* w1_ptr = valid1
        ? reinterpret_cast<const uint4*>(q + size_t(w_row1) * k + t * 16)
        : nullptr;
    // All 64 rows in the CTA share one 128-row scale block (64 divides 128).
    const float* scales = scale_inv + size_t(cta_n >> 7) * scale_cols(k);

    const int x_row = tid >> 4;  // 0..7
    const int x_vec = tid & 15;  // 0..15 (8 BF16s = 16 B each -> 128 BF16s/row)
    const uint4* x_ptr = (x_row < m_tile)
        ? (reinterpret_cast<const uint4*>(x + size_t(m_base + x_row) * k) + x_vec)
        : nullptr;

    float total_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_blocks = k >> 7;

    if (k_blocks > 0) {
        sx[0][x_row][x_vec] = x_ptr ? __ldg(x_ptr) : make_uint4(0u, 0u, 0u, 0u);
        if (x_ptr) x_ptr += 16;
        __syncthreads();

        for (int k_blk = 0; k_blk < k_blocks; ++k_blk) {
            const int buf = k_blk & 1;

            // Prefetch next 128-K X tile into the alternate smem buffer while
            // Tensor Cores consume sx[buf].
            uint4 x_next = make_uint4(0u, 0u, 0u, 0u);
            if (k_blk + 1 < k_blocks && x_ptr) {
                x_next = __ldg(x_ptr);
                x_ptr += 16;
            }

            const float blk_scale = __fmul_rn(__ldg(scales + k_blk), 256.0f);

            const uint4 q0_lo = valid0 ? __ldg(w0_ptr)     : make_uint4(0u, 0u, 0u, 0u);
            const uint4 q1_lo = valid1 ? __ldg(w1_ptr)     : make_uint4(0u, 0u, 0u, 0u);
            const uint4 q0_hi = valid0 ? __ldg(w0_ptr + 4) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 q1_hi = valid1 ? __ldg(w1_ptr + 4) : make_uint4(0u, 0u, 0u, 0u);
            w0_ptr += 8;
            w1_ptr += 8;

            float blk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            const uint4 b0_lo = sx[buf][group][2 * t];
            const uint4 b1_lo = sx[buf][group][2 * t + 1];
            tc_half_block_mma(blk_acc, q0_lo, q1_lo, b0_lo, b1_lo);

            const uint4 b0_hi = sx[buf][group][8 + 2 * t];
            const uint4 b1_hi = sx[buf][group][8 + 2 * t + 1];
            tc_half_block_mma(blk_acc, q0_hi, q1_hi, b0_hi, b1_hi);

            total_acc[0] = __fmaf_rn(blk_acc[0], blk_scale, total_acc[0]);
            total_acc[1] = __fmaf_rn(blk_acc[1], blk_scale, total_acc[1]);
            total_acc[2] = __fmaf_rn(blk_acc[2], blk_scale, total_acc[2]);
            total_acc[3] = __fmaf_rn(blk_acc[3], blk_scale, total_acc[3]);

            if (k_blk + 1 < k_blocks) {
                sx[buf ^ 1][x_row][x_vec] = x_next;
                __syncthreads();
            }
        }
    }

    const int out_m0 = m_base + 2 * t;
    const int out_m1 = out_m0 + 1;
    if (valid0) {
        if (out_m0 < m) {
            y[size_t(out_m0) * n + w_row0] = __bfloat16_as_ushort(__float2bfloat16_rn(total_acc[0]));
        }
        if (out_m1 < m) {
            y[size_t(out_m1) * n + w_row0] = __bfloat16_as_ushort(__float2bfloat16_rn(total_acc[1]));
        }
    }
    if (valid1) {
        if (out_m0 < m) {
            y[size_t(out_m0) * n + w_row1] = __bfloat16_as_ushort(__float2bfloat16_rn(total_acc[2]));
        }
        if (out_m1 < m) {
            y[size_t(out_m1) * n + w_row1] = __bfloat16_as_ushort(__float2bfloat16_rn(total_acc[3]));
        }
    }
}

// High-occupancy SM80 BF16 Tensor Core W8A16 FP8 GEMM with 4-way in-CTA split-K
// (M in 1..=8 primary, tiled by 8 for larger M; N, K multiples of 128, 128x128 block scale).
// - Designed for moderate-N, large-K shapes (e.g. o_proj N=3072, K=16384) where
//   N_CTA=64 launches only 48 CTAs across 74 SMs.
// - 4 warps/CTA (128 threads) -> 16 output columns x 8 batch rows per CTA, with all
//   4 warps cooperating via 4-way in-CTA split-K (k_blk = warp, warp+4, ...).
// - Logical grid: (cdiv(N, 16), cdiv(M, 8), 1) -> 192 CTAs for N=3072 (~2.6 CTAs/SM).
// - ZERO global split-K scratch, ZERO atomics, ZERO second kernel launch, and ZERO
//   __syncthreads() inside the K-loop: each warp owns a private bank-conflict-free
//   wsmem[warp].sx[8][17] slice and synchronizes only with __syncwarp().
// - After the K-loop, warps 1..3 write their FP32 accumulators into wsmem[warp].red[32]
//   (aliased with wsmem[warp].sx -> 8,704 B total static smem -> 8 CTAs/SM), followed
//   by ONE single __syncthreads(), and warp 0 reduces + writes rounded BF16 outputs.
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_fp8_gemm_m8_tc_sk4_fast(
        const uint16_t* __restrict__ x,
        const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv,
        uint16_t* __restrict__ y,
        int m,
        int n,
        int k) {
    union WarpSmem {
        uint4 sx[8][17];   // 8 * 17 * 16 = 2,176 B/warp (0 bank conflicts for LDS.128)
        float4 red[32];    // 32 * 16     =   512 B/warp (1 float4/lane, 0 bank conflicts)
    };
    __shared__ WarpSmem wsmem[kWarps];  // 4 * 2,176 = 8,704 B static smem

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int cta_n = blockIdx.x * 16;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (cta_n >= n || m_tile <= 0) return;

    const int w_row0 = cta_n + group;
    const int w_row1 = w_row0 + 8;
    const bool valid0 = (w_row0 < n);
    const bool valid1 = (w_row1 < n);

    // All 16 output columns in the CTA share one 128-row scale block (16 divides 128).
    const float* scales = scale_inv + size_t(cta_n >> 7) * scale_cols(k);

    const uint4* w0_ptr = valid0
        ? (reinterpret_cast<const uint4*>(q + size_t(w_row0) * k) + size_t(warp) * 8 + t)
        : nullptr;
    const uint4* w1_ptr = valid1
        ? (reinterpret_cast<const uint4*>(q + size_t(w_row1) * k) + size_t(warp) * 8 + t)
        : nullptr;

    // Each warp loads its own 8x16 uint4 X tile: 4 uint4s/lane (2 rows x 16 uint4s/step).
    const int x_row_in_pair = lane >> 4;  // 0..1
    const int x_vec = lane & 15;          // 0..15
    const size_t k_u4 = size_t(k >> 3);
    const uint4* x_ptr = reinterpret_cast<const uint4*>(x + size_t(m_base + x_row_in_pair) * k)
        + size_t(warp) * 16 + x_vec;

    float total_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_blocks = k >> 7;

    for (int k_blk = warp; k_blk < k_blocks; k_blk += kWarps) {
        const float blk_scale = __fmul_rn(__ldg(scales + k_blk), 256.0f);
        const uint4 q0_lo = valid0 ? __ldg(w0_ptr)     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 q1_lo = valid1 ? __ldg(w1_ptr)     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 q0_hi = valid0 ? __ldg(w0_ptr + 4) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 q1_hi = valid1 ? __ldg(w1_ptr + 4) : make_uint4(0u, 0u, 0u, 0u);
        w0_ptr += 32;
        w1_ptr += 32;

        // Ensure all lanes in this warp finished reading previous iter's wsmem[warp].sx.
        __syncwarp();
        #pragma unroll
        for (int r_off = 0; r_off < 8; r_off += 2) {
            const int xr = r_off + x_row_in_pair;
            wsmem[warp].sx[xr][x_vec] = (xr < m_tile)
                ? __ldg(x_ptr + size_t(r_off) * k_u4)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        x_ptr += 64;
        __syncwarp();

        float blk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        const uint4 b0_lo = wsmem[warp].sx[group][2 * t];
        const uint4 b1_lo = wsmem[warp].sx[group][2 * t + 1];
        tc_half_block_mma(blk_acc, q0_lo, q1_lo, b0_lo, b1_lo);

        const uint4 b0_hi = wsmem[warp].sx[group][8 + 2 * t];
        const uint4 b1_hi = wsmem[warp].sx[group][8 + 2 * t + 1];
        tc_half_block_mma(blk_acc, q0_hi, q1_hi, b0_hi, b1_hi);

        total_acc[0] = __fmaf_rn(blk_acc[0], blk_scale, total_acc[0]);
        total_acc[1] = __fmaf_rn(blk_acc[1], blk_scale, total_acc[1]);
        total_acc[2] = __fmaf_rn(blk_acc[2], blk_scale, total_acc[2]);
        total_acc[3] = __fmaf_rn(blk_acc[3], blk_scale, total_acc[3]);
    }

    // Warp-local sync before aliasing wsmem[warp].sx -> wsmem[warp].red.
    __syncwarp();
    if (warp != 0) {
        wsmem[warp].red[lane] = make_float4(
            total_acc[0], total_acc[1], total_acc[2], total_acc[3]);
    }
    __syncthreads();

    if (warp == 0) {
        const float4 p1 = wsmem[1].red[lane];
        const float4 p2 = wsmem[2].red[lane];
        const float4 p3 = wsmem[3].red[lane];

        const float s0 = (total_acc[0] + p1.x) + (p2.x + p3.x);
        const float s1 = (total_acc[1] + p1.y) + (p2.y + p3.y);
        const float s2 = (total_acc[2] + p1.z) + (p2.z + p3.z);
        const float s3 = (total_acc[3] + p1.w) + (p2.w + p3.w);

        const int out_m0 = m_base + 2 * t;
        const int out_m1 = out_m0 + 1;
        if (valid0) {
            if (out_m0 < m) {
                y[size_t(out_m0) * n + w_row0] = __bfloat16_as_ushort(__float2bfloat16_rn(s0));
            }
            if (out_m1 < m) {
                y[size_t(out_m1) * n + w_row0] = __bfloat16_as_ushort(__float2bfloat16_rn(s1));
            }
        }
        if (valid1) {
            if (out_m0 < m) {
                y[size_t(out_m0) * n + w_row1] = __bfloat16_as_ushort(__float2bfloat16_rn(s2));
            }
            if (out_m1 < m) {
                y[size_t(out_m1) * n + w_row1] = __bfloat16_as_ushort(__float2bfloat16_rn(s3));
            }
        }
    }
}

// High-bandwidth SM80 W8A16 FP8 GEMV for M=1 decode (N, K multiples of 128; 128x128 block scale).
// - 8 warps/CTA (256 threads), 4 output rows/CTA -> logical grid = (cdiv(N, 4), 1, 1).
// - Two 4-warp row-pairs: each warp computes 2 adjacent output rows simultaneously
//   across 1/4 of K, sharing the bank-conflict-free smem X loads, BF16->FP32 unpacks,
//   and 128-K scale_inv loads across both rows (all 4 CTA rows share one 128-row scale block).
// - Doubles warps/SM on moderate-N shapes (e.g. N=1024) and keeps two independent
//   LDG.E.128 weight loads in flight per warp step to saturate CMP 170HX HBM2e.
extern "C" __global__ __launch_bounds__(kM1Threads, 6) void hy4_fp8_gemv_m1_fast(
        const uint16_t* __restrict__ x,
        const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv,
        uint16_t* __restrict__ y,
        int n,
        int k) {
    __shared__ uint4 sx_even[kM1TileQVecs];  // 4 KiB: BF16 [16*v + 0..7]
    __shared__ uint4 sx_odd[kM1TileQVecs];   // 4 KiB: BF16 [16*v + 8..15]
    __shared__ float smem_red[4][4];         // 64 B: 4 output rows x 4 k-warps

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int pair = warp >> 2;  // 0..1 (row-pair within CTA's 4 outputs)
    const int kw = warp & 3;     // 0..3 (k-slice warp within row-pair)

    const int cta_n = blockIdx.x * 4;
    if (cta_n >= n) return;

    const int row0 = cta_n + pair * 2;
    const int row1 = row0 + 1;
    const bool valid0 = (row0 < n);
    const bool valid1 = (row1 < n);

    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const uint4* qw0 = valid0 ? reinterpret_cast<const uint4*>(q + size_t(row0) * k) : nullptr;
    const uint4* qw1 = valid1 ? reinterpret_cast<const uint4*>(q + size_t(row1) * k) : qw0;
    const float* scales = scale_inv + size_t(cta_n >> 7) * scale_cols(k);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (k <= kM1TileElems) {
        const int x_vecs = k >> 3;
        for (int i = tid; i < x_vecs; i += kM1Threads) {
            const uint4 v = __ldg(xv + i);
            if (i & 1) {
                sx_odd[i >> 1] = v;
            } else {
                sx_even[i >> 1] = v;
            }
        }
        __syncthreads();

        if (valid0) {
            const int q_vecs = k >> 4;
            for (int v = kw * 32 + lane; v < q_vecs; v += 128) {
                const uint4 qa = __ldg(qw0 + v);
                const uint4 qb = __ldg(qw1 + v);
                const float sc = __fmul_rn(__ldg(scales + (v >> 3)), 256.0f);
                float ga, gb;
                hy4_fast::dot16_pair_fp8_bf16_scaled256(qa, qb, sx_even[v], sx_odd[v], ga, gb);
                acc0 = __fmaf_rn(ga, sc, acc0);
                acc1 = __fmaf_rn(gb, sc, acc1);
            }
        }
    } else {
        for (int base_k = 0; base_k < k; base_k += kM1TileElems) {
            const int tile_elems = min(kM1TileElems, k - base_k);
            const int tile_xvecs = tile_elems >> 3;
            const int base_xvec = base_k >> 3;
            for (int i = tid; i < tile_xvecs; i += kM1Threads) {
                const uint4 v = __ldg(xv + base_xvec + i);
                if (i & 1) {
                    sx_odd[i >> 1] = v;
                } else {
                    sx_even[i >> 1] = v;
                }
            }
            __syncthreads();

            if (valid0) {
                const int tile_qvecs = tile_elems >> 4;
                const uint4* qt0 = qw0 + (base_k >> 4);
                const uint4* qt1 = qw1 + (base_k >> 4);
                const float* st = scales + (base_k >> 7);
                const int v0 = kw * 32 + lane;

                if (tile_qvecs == kM1TileQVecs) {
                    // Full 4096-BF16 tile (256 uint4s): exactly 2 steps per warp (v0 and v0+128).
                    const uint4 qa0 = __ldg(qt0 + v0);
                    const uint4 qb0 = __ldg(qt1 + v0);
                    const uint4 qa1 = __ldg(qt0 + v0 + 128);
                    const uint4 qb1 = __ldg(qt1 + v0 + 128);
                    const float sc0 = __fmul_rn(__ldg(st + (v0 >> 3)), 256.0f);
                    const float sc1 = __fmul_rn(__ldg(st + ((v0 + 128) >> 3)), 256.0f);

                    float ga0, gb0, ga1, gb1;
                    hy4_fast::dot16_pair_fp8_bf16_scaled256(
                            qa0, qb0, sx_even[v0], sx_odd[v0], ga0, gb0);
                    acc0 = __fmaf_rn(ga0, sc0, acc0);
                    acc1 = __fmaf_rn(gb0, sc0, acc1);

                    hy4_fast::dot16_pair_fp8_bf16_scaled256(
                            qa1, qb1, sx_even[v0 + 128], sx_odd[v0 + 128], ga1, gb1);
                    acc0 = __fmaf_rn(ga1, sc1, acc0);
                    acc1 = __fmaf_rn(gb1, sc1, acc1);
                } else {
                    for (int v = v0; v < tile_qvecs; v += 128) {
                        const uint4 qa = __ldg(qt0 + v);
                        const uint4 qb = __ldg(qt1 + v);
                        const float sc = __fmul_rn(__ldg(st + (v >> 3)), 256.0f);
                        float ga, gb;
                        hy4_fast::dot16_pair_fp8_bf16_scaled256(
                                qa, qb, sx_even[v], sx_odd[v], ga, gb);
                        acc0 = __fmaf_rn(ga, sc, acc0);
                        acc1 = __fmaf_rn(gb, sc, acc1);
                    }
                }
            }
            if (base_k + kM1TileElems < k) {
                __syncthreads();
            }
        }
    }

    const float sum0 = warp_reduce_sum(acc0);
    const float sum1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        smem_red[pair * 2][kw] = sum0;
        smem_red[pair * 2 + 1][kw] = sum1;
    }
    __syncthreads();

    if (tid < 4 && (cta_n + tid) < n) {
        const float total = (smem_red[tid][0] + smem_red[tid][1])
                          + (smem_red[tid][2] + smem_red[tid][3]);
        y[cta_n + tid] = __bfloat16_as_ushort(__float2bfloat16_rn(total));
    }
}
