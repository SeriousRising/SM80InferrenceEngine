#include "e4m3.h"

namespace {

constexpr int kWarps = 4;
constexpr int kThreads = 32 * kWarps;
constexpr int kScaleBlock = 128;

__device__ __forceinline__ int scale_cols(int k) {
    return 1 + (k - 1) / kScaleBlock;
}

// A word per code keeps adjacent lookup entries in different shared banks.
template<bool Materialize>
__device__ __forceinline__ void make_table(uint32_t* table, float scale) {
    const int i = threadIdx.x;
    table[i] = hy4::scaled_bf16<Materialize>(i, scale);
    table[i + kThreads] = hy4::scaled_bf16<Materialize>(i + kThreads, scale);
}

__device__ __forceinline__ uint32_t weight_bytes(
        const uint8_t* row, int col, int k) {
    if (col >= k) return 0;
    const uint8_t* p = row + col;
    if (k - col >= 4 && (uintptr_t(p) & 3) == 0)
        return *reinterpret_cast<const uint32_t*>(p);
    uint32_t word = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        if (j < k - col) word |= uint32_t(p[j]) << (8 * j);
    return word;
}

__device__ __forceinline__ uint32_t activation_pair(
        const uint16_t* x, int row, int col, int m, int k) {
    if (row >= m || col >= k) return 0;
    const uint16_t* p = x + size_t(row) * k + col;
    if (k - col >= 2 && (uintptr_t(p) & 3) == 0)
        return *reinterpret_cast<const uint32_t*>(p);
    return uint32_t(p[0]) | (k - col >= 2 ? uint32_t(p[1]) << 16 : 0u);
}

__device__ __forceinline__ uint32_t weight_pair(
        const uint8_t* q, const uint32_t* table, int row, int col, int n, int k) {
    if (row >= n || col >= k) return 0;
    const uint8_t* p = q + size_t(row) * k + col;
    if (k - col >= 2 && (uintptr_t(p) & 1) == 0) {
        const uint16_t pair = *reinterpret_cast<const uint16_t*>(p);
        return table[pair & 255] | (table[pair >> 8] << 16);
    }
    return table[p[0]] | (k - col >= 2 ? table[p[1]] << 16 : 0u);
}

__device__ __forceinline__ float scaled_float(float code, float scale) {
    return __bfloat162float(__float2bfloat16_rn(__fmul_rn(code, scale)));
}

// Torch implements the K=1 dot as a product. Adding an initial +0 would
// discard the sign of a negative-zero result.
template<int Rows, int Cols>
__device__ void single_products(const uint16_t* x, const uint8_t* q, const float* scales,
                                uint16_t* y, int first_m, int first_n, int m, int n) {
    for (int i = threadIdx.x; i < Rows * Cols; i += kThreads) {
        const int row = first_m + i / Cols;
        const int col = first_n + i % Cols;
        if (row < m && col < n) {
            const float a = __uint_as_float(uint32_t(x[row]) << 16);
            const float w = scaled_float(__uint_as_float(hy4::fp32_bits(q[col])), scales[col / 128]);
            y[size_t(row) * n + col] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(a, w)));
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(128) void hy4_fp8_dequant_bf16(
        const uint8_t* __restrict__ q, const float* __restrict__ scale_inv,
        uint16_t* __restrict__ out, int n, int k) {
    const int first_col = blockIdx.x * kScaleBlock;
    const int first_row = blockIdx.y * 32;
    if (first_row >= n || first_col >= k) return;
    __shared__ uint32_t table[256];
    make_table<true>(table, scale_inv[size_t(first_row / kScaleBlock) * scale_cols(k) + blockIdx.x]);
    __syncthreads();
    const int col = first_col + 4 * (threadIdx.x % 32);
    if (col >= k) return;
    for (int i = threadIdx.x / 32; i < 32 && first_row + i < n; i += kWarps) {
        const size_t row = size_t(first_row + i) * k;
        const uint32_t bytes = weight_bytes(q + row, col, k);
        uint16_t* p = out + row + col;
        if (k - col >= 4 && (uintptr_t(p) & 7) == 0) {
            const uint32_t lo = table[bytes & 255] | (table[(bytes >> 8) & 255] << 16);
            const uint32_t hi = table[(bytes >> 16) & 255] | (table[bytes >> 24] << 16);
            *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (j < k - col) p[j] = table[(bytes >> (8 * j)) & 255];
        }
    }
}

// One warp per output feature for a single-token decode. Activations and
// checkpoint rows are contiguous along K. Reductions have a fixed order.
extern "C" __global__ __launch_bounds__(128) void hy4_fp8_gemv(
        const uint16_t* __restrict__ x, const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv, uint16_t* __restrict__ y, int n, int k) {
    if (k == 1) {
        single_products<1, kWarps>(x, q, scale_inv, y, 0, blockIdx.x * kWarps, 1, n);
        return;
    }
    __shared__ float decoded[256];
    const int t = threadIdx.x;
    decoded[t] = __uint_as_float(hy4::fp32_bits(t));
    decoded[t + kThreads] = __uint_as_float(hy4::fp32_bits(t + kThreads));
    __syncthreads();
    const int row = blockIdx.x * kWarps + t / 32;
    if (row >= n) return;
    const int lane = t % 32;
    const uint8_t* w = q + size_t(row) * k;
    const float* scales = scale_inv + size_t(row / kScaleBlock) * scale_cols(k);
    float sums[4] = {};
    for (int group = 0; group < scale_cols(k); ++group) {
        const int col = group * kScaleBlock + 4 * lane;
        if (col >= k) continue;
        const uint32_t codes = weight_bytes(w, col, k);
        const uint32_t a0 = activation_pair(x, 0, col, 1, k);
        const uint32_t a1 = activation_pair(x, 0, col + 2, 1, k);
        const float scale = scales[group];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < k - col) {
                const int code = (codes >> (8 * j)) & 255;
                const float weight = scaled_float(decoded[code], scale);
                const uint32_t pair = j < 2 ? a0 : a1;
                const float a = __uint_as_float(j % 2 ? pair & 0xffff0000u : pair << 16);
                sums[j] = __fmaf_rn(a, weight, sums[j]);
            }
        }
    }
    float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
#pragma unroll
    for (int delta = 16; delta > 0; delta /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, delta);
    if (lane == 0) y[row] = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
}

// Each warp computes X[16, K] @ W[8, K]^T. The CTA's 32 features
// share one F32 scale per 128 K, even at the right and bottom edges.
extern "C" __global__ __launch_bounds__(128) void hy4_fp8_gemm(
        const uint16_t* __restrict__ x, const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv, uint16_t* __restrict__ y,
        int m, int n, int k) {
    const int first_m = blockIdx.y * 16;
    const int first_n = blockIdx.x * 32;
    if (first_m >= m || first_n >= n) return;
    if (k == 1) {
        single_products<16, 32>(x, q, scale_inv, y, first_m, first_n, m, n);
        return;
    }
    const int lane = threadIdx.x % 32;
    const int m_row = first_m + lane / 4;
    const int warp_n = first_n + 8 * (threadIdx.x / 32);
    const int w_row = warp_n + lane / 4;
    const int lane_col = 2 * (lane % 4);
    const float* scales = scale_inv + size_t(first_n / kScaleBlock) * scale_cols(k);
    __shared__ uint32_t table[256];
    float d[4] = {};
    for (int group = 0; group < scale_cols(k); ++group) {
        make_table<false>(table, scales[group]);
        __syncthreads();
        const int base = group * kScaleBlock;
        for (int tile = 0; tile < kScaleBlock && tile < k - base; tile += 16) {
            const int col = base + tile + lane_col;
            const uint32_t a0 = activation_pair(x, m_row, col, m, k);
            const uint32_t a1 = activation_pair(x, m_row + 8, col, m, k);
            const uint32_t a2 = activation_pair(x, m_row, col + 8, m, k);
            const uint32_t a3 = activation_pair(x, m_row + 8, col + 8, m, k);
            const uint32_t b0 = weight_pair(q, table, w_row, col, n, k);
            const uint32_t b1 = weight_pair(q, table, w_row, col + 8, n, k);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = m_row + 8 * (i / 2);
        const int col = warp_n + lane_col + i % 2;
        if (row < m && col < n)
            y[size_t(row) * n + col] = __bfloat16_as_ushort(__float2bfloat16_rn(d[i]));
    }
}

// Reproduce the AVX512_BF16 oneDNN reduction used for the pinned last-token
// traces: 16 lanes, odd/even FMAs per pair, followed by the 8,4,1,2 fold.
// VDPBF16PS flushes its FMA inputs/results; reconstruction of W above stays IEEE.
extern "C" __global__ __launch_bounds__(128) void hy4_fp8_gemm_ordered(
        const uint16_t* __restrict__ x, const uint8_t* __restrict__ q,
        const float* __restrict__ scale_inv, uint16_t* __restrict__ y,
        int m, int n, int k) {
    const int token = blockIdx.y;
    const int first_n = blockIdx.x * (kThreads / 16);
    if (token >= m || first_n >= n) return;
    if (k == 1) {
        single_products<1, kThreads / 16>(x, q, scale_inv, y, token, first_n, m, n);
        return;
    }
    __shared__ float decoded[256];
    const int t = threadIdx.x;
    decoded[t] = __uint_as_float(hy4::fp32_bits(t));
    decoded[t + kThreads] = __uint_as_float(hy4::fp32_bits(t + kThreads));
    __syncthreads();
    const int row = first_n + t / 16;
    if (row >= n) return;
    const int lane = t % 16;
    const uint8_t* w = q + size_t(row) * k;
    const float* scales = scale_inv + size_t(row / kScaleBlock) * scale_cols(k);
    float sum = 0.f;
    for (int group = 0; group < scale_cols(k); ++group) {
        const float scale = scales[group];
#pragma unroll
        for (int offset = 0; offset < kScaleBlock; offset += 32) {
            const int col = group * kScaleBlock + offset + 2 * lane;
            if (col >= k) continue;
            const uint32_t a = activation_pair(x, token, col, m, k);
            if (k - col > 1)
                sum = hy4::reference_fma(__uint_as_float(a & 0xffff0000u),
                                         scaled_float(decoded[w[col + 1]], scale), sum);
            sum = hy4::reference_fma(__uint_as_float(a << 16), scaled_float(decoded[w[col]], scale), sum);
        }
    }
    const uint32_t mask = (t & 16) ? 0xffff0000u : 0x0000ffffu;
    sum += __shfl_down_sync(mask, sum, 8, 16);
    sum += __shfl_down_sync(mask, sum, 4, 16);
    sum += __shfl_down_sync(mask, sum, 1, 16);
    sum += __shfl_down_sync(mask, sum, 2, 16);
    if (lane == 0) y[size_t(token) * n + row] = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
}
