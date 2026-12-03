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

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void cp_async_ca_16_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// Exact SM80 IEEE FP8 E4M3FN x 4 -> BF16x2 x 2 (unscaled true E4M3FN value).
// Uses HFMA2.BF16_V2 (* 2^120, --ftz=false) directly on the BF16 pipe — zero HADD2.F32/F2F
// conversions and 100% bit-exact for all 256 codes (normals, all 14 subnormals, +-0, +-NaN).
__device__ __forceinline__ void decode_fp8x4_to_bf16x2_exact(
        uint32_t w, uint32_t& bf01, uint32_t& bf23) {
    const uint32_t m = w & 0x7f7f7f7fu;
    const uint32_t nan = (m + 0x01010101u) & 0x80808080u;
    const uint32_t s4 = (w >> 4) & 0x07070707u;
    uint32_t hi0;
    // hi0 = s4 | (w & 0x80808080u) -> LOP3 imm 0xf8 = A | (B & C)
    asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(hi0) : "r"(s4), "r"(w), "r"(0x80808080u));
    const uint32_t hi = hi0 + ((nan >> 4) * 15u);
    const uint32_t lo = (w << 4) & 0xf0f0f0f0u;
    const uint32_t raw01 = __byte_perm(lo, hi, 0x5140u);
    const uint32_t raw23 = __byte_perm(lo, hi, 0x7362u);
    constexpr uint32_t kScale2p120 = 0x7b807b80u;  // bfloat162(2^120, 2^120)
    const __nv_bfloat162 s01 = __hmul2(
        *reinterpret_cast<const __nv_bfloat162*>(&raw01),
        *reinterpret_cast<const __nv_bfloat162*>(&kScale2p120));
    const __nv_bfloat162 s23 = __hmul2(
        *reinterpret_cast<const __nv_bfloat162*>(&raw23),
        *reinterpret_cast<const __nv_bfloat162*>(&kScale2p120));
    bf01 = *reinterpret_cast<const uint32_t*>(&s01);
    bf23 = *reinterpret_cast<const uint32_t*>(&s23);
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

__device__ __forceinline__ void tc_v2_half_block_mma(
        float (&blk_acc)[4],
        uint4 qv,
        uint4 x0, uint4 x1) {
    uint32_t b0, b1;

    hy4_fast::decode_fp8x4_to_bf16x2_scaled256(qv.x, b0, b1);
    mma_m16n8k16_bf16(blk_acc, x0.x, 0u, x0.y, 0u, b0, b1);

    hy4_fast::decode_fp8x4_to_bf16x2_scaled256(qv.y, b0, b1);
    mma_m16n8k16_bf16(blk_acc, x0.z, 0u, x0.w, 0u, b0, b1);

    hy4_fast::decode_fp8x4_to_bf16x2_scaled256(qv.z, b0, b1);
    mma_m16n8k16_bf16(blk_acc, x1.x, 0u, x1.y, 0u, b0, b1);

    hy4_fast::decode_fp8x4_to_bf16x2_scaled256(qv.w, b0, b1);
    mma_m16n8k16_bf16(blk_acc, x1.z, 0u, x1.w, 0u, b0, b1);
}

__device__ __forceinline__ void tc_v3_half_block_mma(
        float (&blk_acc)[4],
        uint4 q0, uint4 q1,
        uint4 b0, uint4 b1) {
    uint32_t a0_0, a0_1, a1_0, a1_1, a2_0, a2_1, a3_0, a3_1;

    decode_fp8x4_to_bf16x2_exact(q0.x, a0_0, a0_1);
    decode_fp8x4_to_bf16x2_exact(q1.x, a1_0, a1_1);
    decode_fp8x4_to_bf16x2_exact(q0.z, a2_0, a2_1);
    decode_fp8x4_to_bf16x2_exact(q1.z, a3_0, a3_1);
    mma_m16n8k16_bf16(blk_acc, a0_0, a1_0, a2_0, a3_0, b0.x, b1.x);
    mma_m16n8k16_bf16(blk_acc, a0_1, a1_1, a2_1, a3_1, b0.y, b1.y);

    decode_fp8x4_to_bf16x2_exact(q0.y, a0_0, a0_1);
    decode_fp8x4_to_bf16x2_exact(q1.y, a1_0, a1_1);
    decode_fp8x4_to_bf16x2_exact(q0.w, a2_0, a2_1);
    decode_fp8x4_to_bf16x2_exact(q1.w, a3_0, a3_1);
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

            const uint4 q0_lo = valid0 ? ld_global_cs_u4(w0_ptr)     : make_uint4(0u, 0u, 0u, 0u);
            const uint4 q1_lo = valid1 ? ld_global_cs_u4(w1_ptr)     : make_uint4(0u, 0u, 0u, 0u);
            const uint4 q0_hi = valid0 ? ld_global_cs_u4(w0_ptr + 4) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 q1_hi = valid1 ? ld_global_cs_u4(w1_ptr + 4) : make_uint4(0u, 0u, 0u, 0u);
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
        const uint4 q0_lo = valid0 ? ld_global_cs_u4(w0_ptr)     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 q1_lo = valid1 ? ld_global_cs_u4(w1_ptr)     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 q0_hi = valid0 ? ld_global_cs_u4(w0_ptr + 4) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 q1_hi = valid1 ? ld_global_cs_u4(w1_ptr + 4) : make_uint4(0u, 0u, 0u, 0u);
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
// - 2-stage software-prefetched ld.global.cs.v4.u32 (evict-first streaming) keeps weight
//   loads in flight behind FP8 decode + FMA without thrashing L2 activations/KV.
extern "C" __global__ __launch_bounds__(kM1Threads, 4) void hy4_fp8_gemv_m1_fast(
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
    const int v0 = kw * 32 + lane;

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
        const int q_vecs = k >> 4;
        const bool has_v0 = valid0 && (v0 < q_vecs);
        uint4 qa_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 qb_cur = make_uint4(0u, 0u, 0u, 0u);
        float sc_cur = 0.0f;
        if (has_v0) {
            qa_cur = ld_global_cs_u4(qw0 + v0);
            qb_cur = ld_global_cs_u4(qw1 + v0);
            sc_cur = __fmul_rn(__ldg(scales + (v0 >> 3)), 256.0f);
        }
        __syncthreads();

        if (has_v0) {
            for (int v = v0; ; ) {
                const int v_next = v + 128;
                if (v_next < q_vecs) {
                    const uint4 qa_next = ld_global_cs_u4(qw0 + v_next);
                    const uint4 qb_next = ld_global_cs_u4(qw1 + v_next);
                    const float sc_next = __fmul_rn(__ldg(scales + (v_next >> 3)), 256.0f);
                    float ga, gb;
                    hy4_fast::dot16_pair_fp8_bf16_scaled256(
                            qa_cur, qb_cur, sx_even[v], sx_odd[v], ga, gb);
                    acc0 = __fmaf_rn(ga, sc_cur, acc0);
                    acc1 = __fmaf_rn(gb, sc_cur, acc1);
                    qa_cur = qa_next;
                    qb_cur = qb_next;
                    sc_cur = sc_next;
                    v = v_next;
                } else {
                    float ga, gb;
                    hy4_fast::dot16_pair_fp8_bf16_scaled256(
                            qa_cur, qb_cur, sx_even[v], sx_odd[v], ga, gb);
                    acc0 = __fmaf_rn(ga, sc_cur, acc0);
                    acc1 = __fmaf_rn(gb, sc_cur, acc1);
                    break;
                }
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
            const int tile_qvecs = tile_elems >> 4;
            const uint4* qt0 = qw0 + (base_k >> 4);
            const uint4* qt1 = qw1 + (base_k >> 4);
            const float* st = scales + (base_k >> 7);
            const bool has_v0 = valid0 && (v0 < tile_qvecs);
            uint4 qa0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 qb0 = make_uint4(0u, 0u, 0u, 0u);
            float sc0 = 0.0f;
            if (has_v0) {
                qa0 = ld_global_cs_u4(qt0 + v0);
                qb0 = ld_global_cs_u4(qt1 + v0);
                sc0 = __fmul_rn(__ldg(st + (v0 >> 3)), 256.0f);
            }
            __syncthreads();

            if (has_v0) {
                if (tile_qvecs == kM1TileQVecs) {
                    // Full 4096-BF16 tile (256 uint4s): 2-stage prefetch (v0 and v0+128).
                    const uint4 qa1 = ld_global_cs_u4(qt0 + v0 + 128);
                    const uint4 qb1 = ld_global_cs_u4(qt1 + v0 + 128);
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
                    for (int v = v0; ; ) {
                        const int v_next = v + 128;
                        if (v_next < tile_qvecs) {
                            const uint4 qa_next = ld_global_cs_u4(qt0 + v_next);
                            const uint4 qb_next = ld_global_cs_u4(qt1 + v_next);
                            const float sc_next = __fmul_rn(__ldg(st + (v_next >> 3)), 256.0f);
                            float ga, gb;
                            hy4_fast::dot16_pair_fp8_bf16_scaled256(
                                    qa0, qb0, sx_even[v], sx_odd[v], ga, gb);
                            acc0 = __fmaf_rn(ga, sc0, acc0);
                            acc1 = __fmaf_rn(gb, sc0, acc1);
                            qa0 = qa_next;
                            qb0 = qb_next;
                            sc0 = sc_next;
                            v = v_next;
                        } else {
                            float ga, gb;
                            hy4_fast::dot16_pair_fp8_bf16_scaled256(
                                    qa0, qb0, sx_even[v], sx_odd[v], ga, gb);
                            acc0 = __fmaf_rn(ga, sc0, acc0);
                            acc1 = __fmaf_rn(gb, sc0, acc1);
                            break;
                        }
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

// Bandwidth-saturated SM80 W8A16 FP8 GEMV v2 for M=1 decode (N, K multiples of 128; N=576 also
// supported since 2 divides 128 so both CTA rows always share one 128-row scale block).
// - 4 warps/CTA (128 threads), 2 output rows/CTA -> logical grid = (cdiv(N, 2), 1, 1).
// - 2 warps per output row (stride 64 uint4s = 1024 FP8 weights/step/row):
//     * 100% warp utilization on K=1024, K=1536 (q_b_proj), K=3072 (exact 3 steps/warp),
//       and K=16384 (o_proj, exact 16 steps/warp with ZERO barriers inside the K-loop!).
//     * 16 B static smem (vs 8,224 B) leaves all 192 KiB L1 available for shared x reads
//       across 10-12 resident CTAs/SM (REG <= 48, 0 spills, single-wave q_a_proj!).
//     * 2-stage software-pipelined ld.global.cs.v4.u32 (evict-first streaming) issues
//       q_next & sc_next BEFORE dot16_fp8_bf16_scaled256 of q_cur, with hoisted scale ptr.
extern "C" __global__ __launch_bounds__(kThreads, 12) void hy4_fp8_gemv_m1_v2_fast(
        const uint16_t* __restrict__ x,
        const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv,
        uint16_t* __restrict__ y,
        int n,
        int k) {
    union {
        float f[4];
        float4 v;
    } __shared__ __align__(16) smem_red;  // 16 B: [row0_w0, row0_w1, row1_w0, row1_w1]

    const int tid = threadIdx.x;
    const int warp = tid >> 5;       // 0..3
    const int lane = tid & 31;       // 0..31
    const int row_local = warp >> 1; // 0 or 1
    const int kw = warp & 1;         // 0 or 1

    const int cta_n = blockIdx.x * 2;
    if (cta_n >= n) return;

    const int row = cta_n + row_local;
    const int q_vecs = k >> 4;
    const int v0 = kw * 32 + lane;

    float acc = 0.0f;
    if (row < n && v0 < q_vecs) {
        const uint4* qw_p = reinterpret_cast<const uint4*>(q + size_t(row) * k) + v0;
        const uint4* xv_p = reinterpret_cast<const uint4*>(x) + (v0 << 1);
        const float* sc_p = scale_inv + size_t(cta_n >> 7) * scale_cols(k) + (v0 >> 3);

        uint4 q_cur = ld_global_cs_u4(qw_p);
        float sc_cur = __fmul_rn(__ldg(sc_p), 256.0f);

        int rem = q_vecs - v0;
        #pragma unroll 1
        for (; rem > 64; rem -= 64) {
            qw_p += 64;
            sc_p += 8;
            const uint4 q_next = ld_global_cs_u4(qw_p);
            const float sc_next = __fmul_rn(__ldg(sc_p), 256.0f);
            const uint4 x0 = __ldg(xv_p);
            const uint4 x1 = __ldg(xv_p + 1);
            xv_p += 128;

            const float gd = hy4_fast::dot16_fp8_bf16_scaled256(q_cur, x0, x1);
            acc = __fmaf_rn(gd, sc_cur, acc);
            q_cur = q_next;
            sc_cur = sc_next;
        }

        const uint4 x0 = __ldg(xv_p);
        const uint4 x1 = __ldg(xv_p + 1);
        const float gd = hy4_fast::dot16_fp8_bf16_scaled256(q_cur, x0, x1);
        acc = __fmaf_rn(gd, sc_cur, acc);
    }

    const float sum = warp_reduce_sum(acc);
    if (lane == 0) {
        smem_red.f[warp] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        const float4 r = smem_red.v;
        y[cta_n] = __bfloat16_as_ushort(__float2bfloat16_rn(r.x + r.y));
        if (cta_n + 1 < n) {
            y[cta_n + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(r.z + r.w));
        }
    }
}

// High-throughput SM80 W8A16 FP8 GEMV v3 for M=1 decode (N, K multiples of 128; N=576 also
// supported since 8 divides 128 so all 8 CTA rows always share one 128-row scale block).
// - 4 warps/CTA (128 threads), 2 output rows/warp = 8 output rows/CTA -> grid = (cdiv(N, 8), 1, 1).
// - Cuts CTA launch/tail overhead 4x vs v2 (8,192 -> 2,048 CTAs on N=16384, K=2048) AND cuts
//   X loads in half by loading each X pair once and reusing it across 2 weight rows/warp.
// - Alternating row0/row1 2-stage .cs (ld.global.cs.v4.u32) software pipeline keeps a 128-bit
//   streaming weight load continuously in flight behind every FP8 decode+FMA block.
// - ZERO shared memory (full 192 KiB L1 for X), ZERO barriers (BAR.SYNC=0), <= 40 regs, 0 spills.
extern "C" __global__ __launch_bounds__(kThreads, 12) void hy4_fp8_gemv_m1_v3_fast(
        const uint16_t* __restrict__ x,
        const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv,
        uint16_t* __restrict__ y,
        int n,
        int k) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31

    const int cta_n = blockIdx.x * 8;
    const int row0 = cta_n + warp * 2;
    if (row0 >= n) return;
    const int row1 = row0 + 1;
    const bool valid1 = (row1 < n);

    const int q_vecs = k >> 4;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (lane < q_vecs) {
        const uint4* qw0_p = reinterpret_cast<const uint4*>(q + size_t(row0) * k) + lane;
        const uint4* qw1_p = valid1
            ? (reinterpret_cast<const uint4*>(q + size_t(row1) * k) + lane)
            : qw0_p;
        const uint4* xv_p = reinterpret_cast<const uint4*>(x) + (lane << 1);
        const float* sc_p = scale_inv + size_t(cta_n >> 7) * scale_cols(k) + (lane >> 3);

        uint4 qa_cur = ld_global_cs_u4(qw0_p);
        float sc_cur = __fmul_rn(__ldg(sc_p), 256.0f);

        int rem = q_vecs - lane;
        #pragma unroll 1
        for (; rem > 32; rem -= 32) {
            const uint4 qb_cur = ld_global_cs_u4(qw1_p);
            qw1_p += 32;

            const uint4 x0 = __ldg(xv_p);
            const uint4 x1 = __ldg(xv_p + 1);
            xv_p += 64;

            const float ga = hy4_fast::dot16_fp8_bf16_scaled256(qa_cur, x0, x1);
            acc0 = __fmaf_rn(ga, sc_cur, acc0);

            qw0_p += 32;
            sc_p += 4;
            qa_cur = ld_global_cs_u4(qw0_p);
            const float sc_next = __fmul_rn(__ldg(sc_p), 256.0f);

            const float gb = hy4_fast::dot16_fp8_bf16_scaled256(qb_cur, x0, x1);
            acc1 = __fmaf_rn(gb, sc_cur, acc1);
            sc_cur = sc_next;
        }

        const uint4 qb_cur = ld_global_cs_u4(qw1_p);
        const uint4 x0 = __ldg(xv_p);
        const uint4 x1 = __ldg(xv_p + 1);
        const float ga = hy4_fast::dot16_fp8_bf16_scaled256(qa_cur, x0, x1);
        acc0 = __fmaf_rn(ga, sc_cur, acc0);
        const float gb = hy4_fast::dot16_fp8_bf16_scaled256(qb_cur, x0, x1);
        acc1 = __fmaf_rn(gb, sc_cur, acc1);
    }

    const float sum0 = warp_reduce_sum(acc0);
    const float sum1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        y[row0] = __bfloat16_as_ushort(__float2bfloat16_rn(sum0));
        if (valid1) {
            y[row1] = __bfloat16_as_ushort(__float2bfloat16_rn(sum1));
        }
    }
}

// Wire-speed SM80 BF16 Tensor Core W8A16 FP8 GEMM v2 for M <= 8 (tiled by 8 for larger M;
// N >= 4096, K <= 4096 primary; K multiple of 128, 128x128 block scale).
// - 4 warps/CTA (128 threads), 8 output columns/warp -> 32 N-cols x 8 M-rows/CTA.
// - Logical grid: (cdiv(N, 32), cdiv(M, 8), 1) -> 512 CTAs for N=16384, 256 CTAs for N=8192.
// - Computes X[8M, 16K] (top half of 16x16 A) @ W^T[16K, 8N] (B) = Y[8M, 8N] per warp via
//   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32:
//     * Each lane (group=lane>>2, t=lane&3) loads 16 consecutive FP8 weights (uint4) via
//       2-stage half-block software-pipelined .cs LDG.E.EF.128 (64B/row = 2 full 32B sectors).
//     * Activations X[m_base + group, k_half + 16*t .. +15] are loaded directly from L1 via
//       coalesced __ldg (LDG.E.128) — ZERO weight smem, ZERO X smem, ZERO BAR.SYNC!
//     * Decodes 4 FP8 bytes -> BF16x2 (scaled 2^-8) on the fly per HMMA, applies 128-K
//       scale_inv * 256.0f once per block, and emits coalesced 32-bit BF16x2 stores.
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_fp8_gemm_m8_tc_v2_fast(
        const uint16_t* __restrict__ x,
        const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv,
        uint16_t* __restrict__ y,
        int m,
        int n,
        int k) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int cta_n = blockIdx.x * 32;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (cta_n >= n || m_tile <= 0) return;

    const int warp_n = cta_n + warp * 8;
    const int w_row = warp_n + group;
    const bool w_valid = (w_row < n);
    const bool x_valid = (group < m_tile);

    // All 32 output columns in the CTA share one 128-row scale block (32 divides 128).
    const float* sc_p = scale_inv + size_t(cta_n >> 7) * scale_cols(k);
    const uint4* w_p = w_valid
        ? (reinterpret_cast<const uint4*>(q + size_t(w_row) * k) + t)
        : nullptr;
    const uint4* x_p = x_valid
        ? (reinterpret_cast<const uint4*>(x + size_t(m_base + group) * k) + 2 * t)
        : nullptr;

    float total_acc0 = 0.0f;
    float total_acc1 = 0.0f;
    const int k_blocks = k >> 7;

    if (k_blocks > 0) {
        uint4 q_lo = w_valid ? ld_global_cs_u4(w_p) : make_uint4(0u, 0u, 0u, 0u);
        float blk_scale = __fmul_rn(__ldg(sc_p), 256.0f);

        #pragma unroll 1
        for (int k_blk = 0; k_blk < k_blocks - 1; ++k_blk) {
            const uint4 q_hi = w_valid ? ld_global_cs_u4(w_p + 4) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x_lo0 = x_valid ? __ldg(x_p)     : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x_lo1 = x_valid ? __ldg(x_p + 1) : make_uint4(0u, 0u, 0u, 0u);

            float blk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            tc_v2_half_block_mma(blk_acc, q_lo, x_lo0, x_lo1);

            w_p += 8;
            sc_p += 1;
            q_lo = w_valid ? ld_global_cs_u4(w_p) : make_uint4(0u, 0u, 0u, 0u);
            const float sc_next = __fmul_rn(__ldg(sc_p), 256.0f);

            const uint4 x_hi0 = x_valid ? __ldg(x_p + 8) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x_hi1 = x_valid ? __ldg(x_p + 9) : make_uint4(0u, 0u, 0u, 0u);
            x_p += 16;

            tc_v2_half_block_mma(blk_acc, q_hi, x_hi0, x_hi1);

            total_acc0 = __fmaf_rn(blk_acc[0], blk_scale, total_acc0);
            total_acc1 = __fmaf_rn(blk_acc[1], blk_scale, total_acc1);
            blk_scale = sc_next;
        }

        const uint4 q_hi = w_valid ? ld_global_cs_u4(w_p + 4) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x_lo0 = x_valid ? __ldg(x_p)     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x_lo1 = x_valid ? __ldg(x_p + 1) : make_uint4(0u, 0u, 0u, 0u);

        float blk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        tc_v2_half_block_mma(blk_acc, q_lo, x_lo0, x_lo1);

        const uint4 x_hi0 = x_valid ? __ldg(x_p + 8) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x_hi1 = x_valid ? __ldg(x_p + 9) : make_uint4(0u, 0u, 0u, 0u);
        tc_v2_half_block_mma(blk_acc, q_hi, x_hi0, x_hi1);

        total_acc0 = __fmaf_rn(blk_acc[0], blk_scale, total_acc0);
        total_acc1 = __fmaf_rn(blk_acc[1], blk_scale, total_acc1);
    }

    if (x_valid) {
        const int out_n0 = warp_n + 2 * t;
        const int out_n1 = out_n0 + 1;
        uint16_t* y_row = y + size_t(m_base + group) * n;
        if (out_n1 < n && ((reinterpret_cast<uintptr_t>(y_row + out_n0) & 3u) == 0u)) {
            const uint16_t u0 = __bfloat16_as_ushort(__float2bfloat16_rn(total_acc0));
            const uint16_t u1 = __bfloat16_as_ushort(__float2bfloat16_rn(total_acc1));
            *reinterpret_cast<uint32_t*>(y_row + out_n0) = uint32_t(u0) | (uint32_t(u1) << 16);
        } else {
            if (out_n0 < n) {
                y_row[out_n0] = __bfloat16_as_ushort(__float2bfloat16_rn(total_acc0));
            }
            if (out_n1 < n) {
                y_row[out_n1] = __bfloat16_as_ushort(__float2bfloat16_rn(total_acc1));
            }
        }
    }
}

// Wire-speed SM80 BF16 Tensor Core W8A16 FP8 GEMM v2 with 4-way in-CTA split-K
// (M <= 8 primary, tiled by 8 for larger M; target o_proj N=3072, K=16384; K multiple of 128).
// - 4 warps/CTA (128 threads), 8 output columns/CTA, all 4 warps cooperating via 4-way
//   in-CTA split-K (k_blk = warp, warp+4, ...).
// - Logical grid: (cdiv(N, 8), cdiv(M, 8), 1) -> 384 CTAs for N=3072 (~5.2 CTAs/SM).
// - ZERO global atomics, ZERO weight smem, ZERO X smem, ZERO K-loop barriers!
// - 2-stage half-block software-pipelined .cs LDG.E.EF.128 weight prefetch + direct L1 __ldg X.
// - Single epilogue warp-reduce across warps 1..3 in 768 B bank-conflict-free smem (1 BAR.SYNC).
extern "C" __global__ __launch_bounds__(kThreads, 10) void hy4_fp8_gemm_m8_tc_sk_v2_fast(
        const uint16_t* __restrict__ x,
        const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv,
        uint16_t* __restrict__ y,
        int m,
        int n,
        int k) {
    __shared__ float2 smem_red[kWarps - 1][32];  // 3 * 32 * 8 = 768 B (0 bank conflicts)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3

    const int cta_n = blockIdx.x * 8;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (cta_n >= n || m_tile <= 0) return;

    const int w_row = cta_n + group;
    const bool w_valid = (w_row < n);
    const bool x_valid = (group < m_tile);

    // All 8 output columns in the CTA share one 128-row scale block (8 divides 128).
    const float* sc_p = scale_inv + size_t(cta_n >> 7) * scale_cols(k) + warp;
    const uint4* w_p = w_valid
        ? (reinterpret_cast<const uint4*>(q + size_t(w_row) * k) + size_t(warp) * 8 + t)
        : nullptr;
    const uint4* x_p = x_valid
        ? (reinterpret_cast<const uint4*>(x + size_t(m_base + group) * k) + size_t(warp) * 16 + 2 * t)
        : nullptr;

    float total_acc0 = 0.0f;
    float total_acc1 = 0.0f;
    const int k_blocks = k >> 7;

    if (warp < k_blocks) {
        uint4 q_lo = w_valid ? ld_global_cs_u4(w_p) : make_uint4(0u, 0u, 0u, 0u);
        float blk_scale = __fmul_rn(__ldg(sc_p), 256.0f);

        #pragma unroll 1
        for (int k_blk = warp; k_blk + kWarps < k_blocks; k_blk += kWarps) {
            const uint4 q_hi = w_valid ? ld_global_cs_u4(w_p + 4) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x_lo0 = x_valid ? __ldg(x_p)     : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x_lo1 = x_valid ? __ldg(x_p + 1) : make_uint4(0u, 0u, 0u, 0u);

            float blk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            tc_v2_half_block_mma(blk_acc, q_lo, x_lo0, x_lo1);

            w_p += 32;
            sc_p += kWarps;
            q_lo = w_valid ? ld_global_cs_u4(w_p) : make_uint4(0u, 0u, 0u, 0u);
            const float sc_next = __fmul_rn(__ldg(sc_p), 256.0f);

            const uint4 x_hi0 = x_valid ? __ldg(x_p + 8) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x_hi1 = x_valid ? __ldg(x_p + 9) : make_uint4(0u, 0u, 0u, 0u);
            x_p += 64;

            tc_v2_half_block_mma(blk_acc, q_hi, x_hi0, x_hi1);

            total_acc0 = __fmaf_rn(blk_acc[0], blk_scale, total_acc0);
            total_acc1 = __fmaf_rn(blk_acc[1], blk_scale, total_acc1);
            blk_scale = sc_next;
        }

        const uint4 q_hi = w_valid ? ld_global_cs_u4(w_p + 4) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x_lo0 = x_valid ? __ldg(x_p)     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x_lo1 = x_valid ? __ldg(x_p + 1) : make_uint4(0u, 0u, 0u, 0u);

        float blk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        tc_v2_half_block_mma(blk_acc, q_lo, x_lo0, x_lo1);

        const uint4 x_hi0 = x_valid ? __ldg(x_p + 8) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x_hi1 = x_valid ? __ldg(x_p + 9) : make_uint4(0u, 0u, 0u, 0u);
        tc_v2_half_block_mma(blk_acc, q_hi, x_hi0, x_hi1);

        total_acc0 = __fmaf_rn(blk_acc[0], blk_scale, total_acc0);
        total_acc1 = __fmaf_rn(blk_acc[1], blk_scale, total_acc1);
    }

    if (warp != 0) {
        smem_red[warp - 1][lane] = make_float2(total_acc0, total_acc1);
    }
    __syncthreads();

    if (warp == 0 && x_valid) {
        const float2 p1 = smem_red[0][lane];
        const float2 p2 = smem_red[1][lane];
        const float2 p3 = smem_red[2][lane];
        const float s0 = (total_acc0 + p1.x) + (p2.x + p3.x);
        const float s1 = (total_acc1 + p1.y) + (p2.y + p3.y);

        const int out_n0 = cta_n + 2 * t;
        const int out_n1 = out_n0 + 1;
        uint16_t* y_row = y + size_t(m_base + group) * n;
        if (out_n1 < n && ((reinterpret_cast<uintptr_t>(y_row + out_n0) & 3u) == 0u)) {
            const uint16_t u0 = __bfloat16_as_ushort(__float2bfloat16_rn(s0));
            const uint16_t u1 = __bfloat16_as_ushort(__float2bfloat16_rn(s1));
            *reinterpret_cast<uint32_t*>(y_row + out_n0) = uint32_t(u0) | (uint32_t(u1) << 16);
        } else {
            if (out_n0 < n) {
                y_row[out_n0] = __bfloat16_as_ushort(__float2bfloat16_rn(s0));
            }
            if (out_n1 < n) {
                y_row[out_n1] = __bfloat16_as_ushort(__float2bfloat16_rn(s1));
            }
        }
    }
}

// Wave N15-B: Wire-speed SM80 BF16 Tensor Core W8A16 FP8 GEMM v3 for M <= 8
// (tiled by 8 for larger M; target N=8192/16384, K=1024/3072; K multiple of 128, 128x128 block scale).
// - 4 warps/CTA (128 threads): 2 N-tiles (16 rows each = 32 N-cols/CTA) x 2-way in-CTA split-K.
// - Logical grid: (cdiv(N, 32), cdiv(M, 8), 1) -> 512 CTAs on N=16384 (6.92 CTAs/SM -> 99% wave),
//   256 CTAs on N=8192 (3.46 CTAs/SM -> 1 wave, 2x warps/SM vs N_CTA=64).
// - 100% HMMA.16816 utilization (A = W[16N, 16K], B = X^T[16K, 8M]; ZERO wasted half-tile,
//   ZERO IMAD.MOV zeroing, 2x fewer HMMAs and 4x less X L2 traffic vs v2).
// - Direct E4M3FN -> BF16x2 via HFMA2.BF16_V2 (* 2^120, ZERO HADD2.F32/F2F conversions).
// - 2-stage cp.async.ca.16B XOR-1 swizzled bank-conflict-free X buffer (8 KiB static smem,
//   1 BAR.SYNC per 256 K-elements) + continuous 2-stage ld.global.cs.v4.u32 weight prefetch
//   across both half-blocks and K-loop iterations.
extern "C" __global__ __launch_bounds__(kThreads, 8) void hy4_fp8_gemm_m8_tc_v3_fast(
        const uint16_t* __restrict__ x,
        const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv,
        uint16_t* __restrict__ y,
        int m,
        int n,
        int k) {
    union V3Smem {
        uint4 sx[2][2][8][16];  // 2 stages x 2 k-warps x 8 M-rows x 16 uint4s = 8,192 B (XOR-1 swizzled)
        float4 red[2][32];      // 2 N-tiles x 32 lanes = 1,024 B (epilogue 2-way K reduction)
    };
    __shared__ __align__(16) V3Smem smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;       // 0..3
    const int lane = tid & 31;       // 0..31
    const int wn = warp >> 1;        // 0..1 (16 N-rows per N-tile)
    const int kw = warp & 1;         // 0..1 (2-way in-CTA split-K)
    const int group = lane >> 2;     // 0..7
    const int t = lane & 3;          // 0..3

    const int cta_n = blockIdx.x * 32;
    const int m_base = blockIdx.y * 8;
    const int m_tile = min(8, m - m_base);
    if (cta_n >= n || m_tile <= 0) return;

    const int warp_n = cta_n + wn * 16;
    const int w_row0 = warp_n + group;
    const int w_row1 = w_row0 + 8;
    const bool valid0 = (w_row0 < n);
    const bool valid1 = (w_row1 < n);

    // All 32 output columns in the CTA share one 128-row scale block (32 divides 128).
    const float* sc_p = scale_inv + size_t(cta_n >> 7) * scale_cols(k) + kw;
    const uint4* w0_ptr = valid0
        ? (reinterpret_cast<const uint4*>(q + size_t(w_row0) * k) + size_t(kw) * 8 + t)
        : nullptr;
    const uint4* w1_ptr = valid1
        ? (reinterpret_cast<const uint4*>(q + size_t(w_row1) * k) + size_t(kw) * 8 + t)
        : nullptr;

    const int x_row = tid >> 4;  // 0..7
    const int x_vec = tid & 15;  // 0..15
    const int x_sw = x_vec ^ (x_row & 1);
    const bool x_row_ok = (x_row < m_tile);
    const uint4* x_base = reinterpret_cast<const uint4*>(x);
    const uint4* x_ptr = x_row_ok
        ? (reinterpret_cast<const uint4*>(x + size_t(m_base + x_row) * k) + x_vec)
        : x_base;

    float total_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_blocks = k >> 7;
    const int k_pairs = (k_blocks + 1) >> 1;

    if (k_blocks > 0) {
        // Prologue: async-copy first 256-K X pair (k_blk = 0, 1) into stage 0 while
        // simultaneously issuing first HBM weight prefetch for this warp.
        cp_async_ca_16_z(&smem.sx[0][0][x_row][x_sw], x_ptr, x_row_ok);
        cp_async_ca_16_z(&smem.sx[0][1][x_row][x_sw], x_ptr + 16, x_row_ok && (1 < k_blocks));
        cp_async_commit();
        if (x_row_ok) x_ptr += 32;

        const bool first_ok = (kw < k_blocks);
        uint4 q0_lo = (valid0 && first_ok) ? ld_global_cs_u4(w0_ptr) : make_uint4(0u, 0u, 0u, 0u);
        uint4 q1_lo = (valid1 && first_ok) ? ld_global_cs_u4(w1_ptr) : make_uint4(0u, 0u, 0u, 0u);
        float blk_scale = first_ok ? __ldg(sc_p) : 0.0f;

        cp_async_wait<0>();
        __syncthreads();

        const int g_par = group & 1;
        const int b_lo0_idx = (2 * t) ^ g_par;
        const int b_lo1_idx = (2 * t + 1) ^ g_par;
        const int b_hi0_idx = (8 + 2 * t) ^ g_par;
        const int b_hi1_idx = (9 + 2 * t) ^ g_par;

        #pragma unroll 1
        for (int step = 0; step < k_pairs; ++step) {
            const int cur = step & 1;
            const bool has_next_pair = (step + 1 < k_pairs);
            if (has_next_pair) {
                const int nxt = cur ^ 1;
                const int nxt_k0 = (step + 1) * 2;
                cp_async_ca_16_z(&smem.sx[nxt][0][x_row][x_sw], x_ptr, x_row_ok);
                cp_async_ca_16_z(
                    &smem.sx[nxt][1][x_row][x_sw], x_ptr + 16, x_row_ok && (nxt_k0 + 1 < k_blocks));
                cp_async_commit();
                if (x_row_ok) x_ptr += 32;
            }

            const int my_k_blk = step * 2 + kw;
            if (my_k_blk < k_blocks) {
                const uint4 q0_hi = valid0 ? ld_global_cs_u4(w0_ptr + 4) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 q1_hi = valid1 ? ld_global_cs_u4(w1_ptr + 4) : make_uint4(0u, 0u, 0u, 0u);
                w0_ptr += 16;
                w1_ptr += 16;
                sc_p += 2;

                float blk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint4 b0_lo = smem.sx[cur][kw][group][b_lo0_idx];
                const uint4 b1_lo = smem.sx[cur][kw][group][b_lo1_idx];
                tc_v3_half_block_mma(blk_acc, q0_lo, q1_lo, b0_lo, b1_lo);

                const bool next_ok = (my_k_blk + 2 < k_blocks);
                if (next_ok) {
                    q0_lo = valid0 ? ld_global_cs_u4(w0_ptr) : make_uint4(0u, 0u, 0u, 0u);
                    q1_lo = valid1 ? ld_global_cs_u4(w1_ptr) : make_uint4(0u, 0u, 0u, 0u);
                }
                const float sc_next = next_ok ? __ldg(sc_p) : 0.0f;

                const uint4 b0_hi = smem.sx[cur][kw][group][b_hi0_idx];
                const uint4 b1_hi = smem.sx[cur][kw][group][b_hi1_idx];
                tc_v3_half_block_mma(blk_acc, q0_hi, q1_hi, b0_hi, b1_hi);

                total_acc[0] = __fmaf_rn(blk_acc[0], blk_scale, total_acc[0]);
                total_acc[1] = __fmaf_rn(blk_acc[1], blk_scale, total_acc[1]);
                total_acc[2] = __fmaf_rn(blk_acc[2], blk_scale, total_acc[2]);
                total_acc[3] = __fmaf_rn(blk_acc[3], blk_scale, total_acc[3]);
                blk_scale = sc_next;
            }

            if (has_next_pair) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

    // Wait for all warps to finish reading smem.sx before aliasing to smem.red.
    __syncthreads();
    if (kw == 1) {
        smem.red[wn][lane] = make_float4(total_acc[0], total_acc[1], total_acc[2], total_acc[3]);
    }
    __syncthreads();

    if (kw == 0) {
        const float4 p1 = smem.red[wn][lane];
        const float s0 = total_acc[0] + p1.x;
        const float s1 = total_acc[1] + p1.y;
        const float s2 = total_acc[2] + p1.z;
        const float s3 = total_acc[3] + p1.w;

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

// Wave N15-B: Wire-speed SM80 BF16 Tensor Core W8A16 FP8 GEMM v3 with 8-way in-CTA split-K
// (M <= 8 primary, tiled by 8 for larger M; target o_proj N=3072, K=8192/16384; K multiple of 128).
// - 8 warps/CTA (256 threads), 16 output columns/CTA, all 8 warps cooperating via 8-way in-CTA split-K.
// - Logical grid: (cdiv(N, 16), cdiv(M, 8), 1) -> 192 CTAs = 1,536 warps (20.8 warps/SM, all 192 CTAs
//   resident in 1 wave at 3 CTAs/SM; 2x fewer X L2 reads and 2x fewer HMMAs vs sk_v2).
// - ZERO __syncthreads() inside the K-loop: each warp owns a private 2-stage cp.async.ca.16B
//   XOR-1 swizzled bank-conflict-free sx[2][8][16] slice (4 KiB/warp = 32 KiB/CTA, __syncwarp() only)
//   + continuous 2-stage ld.global.cs.v4.u32 weight prefetch + direct HFMA2.BF16_V2 FP8->BF16x2 decode.
// - Single epilogue __syncthreads() reducing warps 1..7 in aliased smem (0 extra smem, 0 global atomics).
extern "C" __global__ __launch_bounds__(kM1Threads, 4) void hy4_fp8_gemm_m8_tc_sk_v3_fast(
        const uint16_t* __restrict__ x,
        const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv,
        uint16_t* __restrict__ y,
        int m,
        int n,
        int k) {
    union WarpSmemV3 {
        uint4 sx[2][8][16];  // 2 stages x 8 M-rows x 16 uint4s = 4,096 B/warp (XOR-1 swizzled)
        float4 red[32];      // 512 B/warp (epilogue reduction)
    };
    __shared__ __align__(16) WarpSmemV3 wsmem[kM1Warps];  // 8 * 4,096 = 32,768 B static smem

    const int tid = threadIdx.x;
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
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
    const float* sc_p = scale_inv + size_t(cta_n >> 7) * scale_cols(k) + warp;
    const uint4* w0_ptr = valid0
        ? (reinterpret_cast<const uint4*>(q + size_t(w_row0) * k) + size_t(warp) * 8 + t)
        : nullptr;
    const uint4* w1_ptr = valid1
        ? (reinterpret_cast<const uint4*>(q + size_t(w_row1) * k) + size_t(warp) * 8 + t)
        : nullptr;

    const int x_row_in_pair = lane >> 4;  // 0..1
    const int x_vec = lane & 15;          // 0..15
    const int x_sw = x_vec ^ x_row_in_pair;  // (r_off + x_row_in_pair) & 1 == x_row_in_pair (r_off even)
    const size_t k_u4 = size_t(k >> 3);
    const uint4* x_base = reinterpret_cast<const uint4*>(x);
    const uint4* x_ptr = reinterpret_cast<const uint4*>(x + size_t(m_base + x_row_in_pair) * k)
        + size_t(warp) * 16 + x_vec;

    float total_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_blocks = k >> 7;

    if (warp < k_blocks) {
        auto async_load_x_tile = [&](int stage, const uint4* xp) __attribute__((always_inline)) {
            #pragma unroll
            for (int r_off = 0; r_off < 8; r_off += 2) {
                const int xr = r_off + x_row_in_pair;
                const bool pred = (xr < m_tile);
                cp_async_ca_16_z(
                    &wsmem[warp].sx[stage][xr][x_sw],
                    pred ? (xp + size_t(r_off) * k_u4) : x_base,
                    pred);
            }
            cp_async_commit();
        };

        // Prologue: async-copy warp's first 128-K X tile into stage 0 while issuing first HBM weights.
        async_load_x_tile(0, x_ptr);
        x_ptr += 128;  // stride 8 K-blocks = 128 uint4s

        uint4 q0_lo = valid0 ? ld_global_cs_u4(w0_ptr) : make_uint4(0u, 0u, 0u, 0u);
        uint4 q1_lo = valid1 ? ld_global_cs_u4(w1_ptr) : make_uint4(0u, 0u, 0u, 0u);
        float blk_scale = __ldg(sc_p);

        cp_async_wait<0>();
        __syncwarp();

        const int g_par = group & 1;
        const int b_lo0_idx = (2 * t) ^ g_par;
        const int b_lo1_idx = (2 * t + 1) ^ g_par;
        const int b_hi0_idx = (8 + 2 * t) ^ g_par;
        const int b_hi1_idx = (9 + 2 * t) ^ g_par;

        int cur = 0;
        #pragma unroll 1
        for (int k_blk = warp; k_blk < k_blocks; k_blk += kM1Warps) {
            const bool has_next = (k_blk + kM1Warps < k_blocks);
            if (has_next) {
                async_load_x_tile(cur ^ 1, x_ptr);
                x_ptr += 128;
            }

            const uint4 q0_hi = valid0 ? ld_global_cs_u4(w0_ptr + 4) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 q1_hi = valid1 ? ld_global_cs_u4(w1_ptr + 4) : make_uint4(0u, 0u, 0u, 0u);
            w0_ptr += 64;  // stride 8 K-blocks = 64 uint4s
            w1_ptr += 64;
            sc_p += kM1Warps;

            float blk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint4 b0_lo = wsmem[warp].sx[cur][group][b_lo0_idx];
            const uint4 b1_lo = wsmem[warp].sx[cur][group][b_lo1_idx];
            tc_v3_half_block_mma(blk_acc, q0_lo, q1_lo, b0_lo, b1_lo);

            if (has_next) {
                q0_lo = valid0 ? ld_global_cs_u4(w0_ptr) : make_uint4(0u, 0u, 0u, 0u);
                q1_lo = valid1 ? ld_global_cs_u4(w1_ptr) : make_uint4(0u, 0u, 0u, 0u);
            }
            const float sc_next = has_next ? __ldg(sc_p) : 0.0f;

            const uint4 b0_hi = wsmem[warp].sx[cur][group][b_hi0_idx];
            const uint4 b1_hi = wsmem[warp].sx[cur][group][b_hi1_idx];
            tc_v3_half_block_mma(blk_acc, q0_hi, q1_hi, b0_hi, b1_hi);

            total_acc[0] = __fmaf_rn(blk_acc[0], blk_scale, total_acc[0]);
            total_acc[1] = __fmaf_rn(blk_acc[1], blk_scale, total_acc[1]);
            total_acc[2] = __fmaf_rn(blk_acc[2], blk_scale, total_acc[2]);
            total_acc[3] = __fmaf_rn(blk_acc[3], blk_scale, total_acc[3]);
            blk_scale = sc_next;

            if (has_next) {
                cp_async_wait<0>();
                __syncwarp();
                cur ^= 1;
            }
        }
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
        const float4 p4 = wsmem[4].red[lane];
        const float4 p5 = wsmem[5].red[lane];
        const float4 p6 = wsmem[6].red[lane];
        const float4 p7 = wsmem[7].red[lane];

        const float s0 = ((total_acc[0] + p1.x) + (p2.x + p3.x)) + ((p4.x + p5.x) + (p6.x + p7.x));
        const float s1 = ((total_acc[1] + p1.y) + (p2.y + p3.y)) + ((p4.y + p5.y) + (p6.y + p7.y));
        const float s2 = ((total_acc[2] + p1.z) + (p2.z + p3.z)) + ((p4.z + p5.z) + (p6.z + p7.z));
        const float s3 = ((total_acc[3] + p1.w) + (p2.w + p3.w)) + ((p4.w + p5.w) + (p6.w + p7.w));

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

// Wave N15-B: Wire-speed unified SM80 W8A16 FP8 GEMV v4 for M=1 decode (N, K multiples of 128;
// N=576 also supported since 4 divides 128 so all 4 CTA rows share one 128-row scale block).
// - 4 warps/CTA (128 threads): 2 row-pairs (2 rows/warp = 4 rows/CTA) x 2-way in-CTA split-K.
// - Logical grid: (cdiv(N, 4), 1, 1):
//     * N=3072, K=16384 -> 768 CTAs <= 888 CTAs/wave at 12 CTAs/SM -> 100% SINGLE WAVE!
//     * N=16384, K=3072/2048 -> 4,096 CTAs (2x fewer CTAs than v2, 2x fewer X loads via row-pair reuse).
//     * N=576, K=3072 -> 144 CTAs (1.95 CTAs/SM, 0 wasted warps).
// - Alternating row0/row1 2-stage .cs LDG.E.EF.128 streaming prefetch keeps 128-bit weight loads
//   continuously in flight while sharing X loads and scale_inv across both rows in each warp.
// - 32 B static smem (full 192 KiB L1 for X), 1 epilogue BAR.SYNC, <= 40 regs -> 12 CTAs/SM, 0 spills.
extern "C" __global__ __launch_bounds__(kThreads, 12) void hy4_fp8_gemv_m1_v4_fast(
        const uint16_t* __restrict__ x,
        const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv,
        uint16_t* __restrict__ y,
        int n,
        int k) {
    __shared__ __align__(16) float smem_red[4][2];  // 32 B: 4 rows x 2 k-warps

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int pair = warp >> 1;  // 0..1 (row-pair within CTA's 4 outputs)
    const int kw = warp & 1;     // 0..1 (2-way in-CTA split-K)

    const int cta_n = blockIdx.x * 4;
    if (cta_n >= n) return;

    const int row0 = cta_n + pair * 2;
    const int row1 = row0 + 1;
    const bool valid0 = (row0 < n);
    const bool valid1 = (row1 < n);

    const int q_vecs = k >> 4;
    const int v0 = kw * 32 + lane;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (valid0 && v0 < q_vecs) {
        const uint4* qw0_p = reinterpret_cast<const uint4*>(q + size_t(row0) * k) + v0;
        const uint4* qw1_p = valid1
            ? (reinterpret_cast<const uint4*>(q + size_t(row1) * k) + v0)
            : qw0_p;
        const uint4* xv_p = reinterpret_cast<const uint4*>(x) + (v0 << 1);
        const float* sc_p = scale_inv + size_t(cta_n >> 7) * scale_cols(k) + (v0 >> 3);

        uint4 qa_cur = ld_global_cs_u4(qw0_p);
        float sc_cur = __fmul_rn(__ldg(sc_p), 256.0f);

        int rem = q_vecs - v0;
        #pragma unroll 1
        for (; rem > 64; rem -= 64) {
            const uint4 qb_cur = ld_global_cs_u4(qw1_p);
            qw1_p += 64;

            const uint4 x0 = __ldg(xv_p);
            const uint4 x1 = __ldg(xv_p + 1);
            xv_p += 128;

            const float ga = hy4_fast::dot16_fp8_bf16_scaled256(qa_cur, x0, x1);
            acc0 = __fmaf_rn(ga, sc_cur, acc0);

            qw0_p += 64;
            sc_p += 8;
            qa_cur = ld_global_cs_u4(qw0_p);
            const float sc_next = __fmul_rn(__ldg(sc_p), 256.0f);

            const float gb = hy4_fast::dot16_fp8_bf16_scaled256(qb_cur, x0, x1);
            acc1 = __fmaf_rn(gb, sc_cur, acc1);
            sc_cur = sc_next;
        }

        const uint4 qb_cur = ld_global_cs_u4(qw1_p);
        const uint4 x0 = __ldg(xv_p);
        const uint4 x1 = __ldg(xv_p + 1);
        const float ga = hy4_fast::dot16_fp8_bf16_scaled256(qa_cur, x0, x1);
        acc0 = __fmaf_rn(ga, sc_cur, acc0);
        const float gb = hy4_fast::dot16_fp8_bf16_scaled256(qb_cur, x0, x1);
        acc1 = __fmaf_rn(gb, sc_cur, acc1);
    }

    const float sum0 = warp_reduce_sum(acc0);
    const float sum1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        smem_red[pair * 2][kw] = sum0;
        smem_red[pair * 2 + 1][kw] = sum1;
    }
    __syncthreads();

    if (tid < 4 && (cta_n + tid) < n) {
        const float total = smem_red[tid][0] + smem_red[tid][1];
        y[cta_n + tid] = __bfloat16_as_ushort(__float2bfloat16_rn(total));
    }
}
