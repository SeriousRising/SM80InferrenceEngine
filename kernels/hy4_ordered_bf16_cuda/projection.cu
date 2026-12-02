#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr unsigned channels = 32;
constexpr unsigned pairs_per_tile = 32;
constexpr unsigned warps = 4;
constexpr unsigned threads = 32 * warps;

__device__ __forceinline__ float pair_fma(float sum, uint32_t x, uint32_t w) {
    sum = __fmaf_rn(__uint_as_float(x & 0xffff0000u),
                    __uint_as_float(w & 0xffff0000u), sum);
    return __fmaf_rn(__uint_as_float(x << 16), __uint_as_float(w << 16), sum);
}

__device__ __forceinline__ void write(void *out, uint64_t i, bool narrow, float value) {
    if (narrow) {
        static_cast<__nv_bfloat16 *>(out)[i] = __float2bfloat16_rn(value);
    } else {
        static_cast<float *>(out)[i] = value;
    }
}

// Each vector-load instruction covers four aligned weight rows. XOR the
// vector number into the bank index so both scatter and dot reads are conflict free.
__device__ __forceinline__ unsigned bank(unsigned row, unsigned pair) {
    return row ^ ((pair / 4) * 4);
}

template<unsigned Rows>
struct Tile {
    uint32_t w[warps][pairs_per_tile][channels];
    uint32_t x[warps][Rows][pairs_per_tile];
    float partial[warps][Rows][channels];
};

template<unsigned Rows>
__device__ __forceinline__ void batched(
    const uint32_t *x, const uint32_t *w, void *out, unsigned m, unsigned n,
    unsigned k, unsigned panel_k, bool narrow, Tile<Rows> &tile) {
    const unsigned first_n = blockIdx.x * channels;
    const unsigned first_m = blockIdx.y * Rows;
    const unsigned lane = threadIdx.x % 32;
    const unsigned warp = threadIdx.x / 32;
    const unsigned row = first_n + lane;
    const unsigned valid = min(Rows, m - first_m);
    const unsigned pairs = k / 2;
    const unsigned panel = panel_k / 2;
    float total[Rows] = {};

    for (unsigned group = 0; group < pairs; group += warps * panel) {
        const unsigned begin = group + warp * panel;
        const unsigned end = min(begin + panel, pairs);
        float sum[Rows] = {};
        for (unsigned base = begin; base < end; base += pairs_per_tile) {
            const unsigned count = min(pairs_per_tile, end - base);
            const unsigned pair = (lane % 8) * 4;
            #pragma unroll
            for (unsigned i = lane / 8; i < channels; i += 4) {
                uint4 v{};
                if (first_n + i < n && pair < count) {
                    const uint32_t *src = w + uint64_t(first_n + i) * pairs + base + pair;
                    v = *reinterpret_cast<const uint4 *>(src);
                }
                tile.w[warp][pair + 0][bank(i, pair + 0)] = v.x;
                tile.w[warp][pair + 1][bank(i, pair + 1)] = v.y;
                tile.w[warp][pair + 2][bank(i, pair + 2)] = v.z;
                tile.w[warp][pair + 3][bank(i, pair + 3)] = v.w;
            }
            #pragma unroll
            for (unsigned t = 0; t < Rows; ++t) {
                tile.x[warp][t][lane] = t < valid && lane < count
                    ? x[uint64_t(first_m + t) * pairs + base + lane] : 0;
            }
            __syncwarp();
            for (unsigned p = 0; p < count; p += 4) {
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const unsigned q = p + j;
                    const uint32_t weight = tile.w[warp][q][bank(lane, q)];
                    #pragma unroll
                    for (unsigned t = 0; t < Rows; ++t) {
                        sum[t] = pair_fma(sum[t], tile.x[warp][t][q], weight);
                    }
                }
            }
            __syncwarp();
        }
        #pragma unroll
        for (unsigned t = 0; t < Rows; ++t) {
            tile.partial[warp][t][lane] = sum[t];
        }
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (unsigned i = 0; i < warps; ++i) {
                if (group + i * panel < pairs) {
                    #pragma unroll
                    for (unsigned t = 0; t < Rows; ++t) {
                        total[t] = __fadd_rn(total[t], tile.partial[i][t][lane]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (warp == 0 && row < n) {
        #pragma unroll
        for (unsigned t = 0; t < Rows; ++t) {
            if (t < valid) {
                write(out, uint64_t(first_m + t) * n + row, narrow, total[t]);
            }
        }
    }
}
}

extern "C" __global__ __launch_bounds__(128) void hy4_ordered_bf16_m1_v1(
    const uint32_t *x, const uint32_t *w, void *out, unsigned n, unsigned k,
    unsigned narrow) {
    const unsigned row = blockIdx.x * (threads / 16) + threadIdx.x / 16;
    const unsigned lane = threadIdx.x % 16;
    const unsigned pairs = k / 2;
    float sum = 0.0f;
    if (row < n) {
        w += uint64_t(row) * pairs;
        for (unsigned i = lane; i < pairs; i += 16) {
            sum = pair_fma(sum, x[i], w[i]);
        }
    }
    constexpr unsigned mask = 0xffffffffu;
    sum = __fadd_rn(sum, __shfl_xor_sync(mask, sum, 8, 16));
    sum = __fadd_rn(sum, __shfl_xor_sync(mask, sum, 4, 16));
    sum = __fadd_rn(sum, __shfl_xor_sync(mask, sum, 1, 16));
    sum = __fadd_rn(sum, __shfl_xor_sync(mask, sum, 2, 16));
    if (lane == 0 && row < n) write(out, row, narrow != 0, sum);
}

#define BATCH(ROWS) \
extern "C" __global__ __launch_bounds__(128) void hy4_ordered_bf16_m##ROWS##_v1( \
    const uint32_t *x, const uint32_t *w, void *out, unsigned m, unsigned n, \
    unsigned k, unsigned panel_k, unsigned narrow) { \
    __shared__ Tile<ROWS> tile; \
    batched<ROWS>(x, w, out, m, n, k, panel_k, narrow != 0, tile); \
}

BATCH(2)
BATCH(3)
BATCH(4)

// Give the small indexer matrices enough CTAs to distribute across SMs.
extern "C" __global__ __launch_bounds__(32) void hy4_ordered_bf16_small_v1(
    const uint32_t *x, const uint32_t *w, void *out, unsigned m, unsigned n,
    unsigned k, unsigned panel_k, unsigned narrow) {
    const unsigned channel = blockIdx.x;
    const unsigned row = blockIdx.y * 4 + threadIdx.x / 8;
    const unsigned lane = threadIdx.x % 8;
    const unsigned pairs = k / 2;
    const unsigned panel = panel_k / 2;
    const uint32_t *weight = w + uint64_t(channel) * pairs;
    float total = 0.0f;
    for (unsigned group = 0; group < pairs; group += 8 * panel) {
        const unsigned begin = group + lane * panel;
        const unsigned end = min(begin + panel, pairs);
        float sum = 0.0f;
        if (row < m) {
            const uint32_t *input = x + uint64_t(row) * pairs;
            for (unsigned i = begin; i < end; ++i) {
                sum = pair_fma(sum, input[i], weight[i]);
            }
        }
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const float part = __shfl_sync(0xffffffffu, sum, i, 8);
            if (group + i * panel < pairs) total = __fadd_rn(total, part);
        }
    }
    if (lane == 0 && row < m) {
        write(out, uint64_t(row) * n + channel, narrow != 0, total);
    }
}
