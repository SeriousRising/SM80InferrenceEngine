#include <cuda_bf16.h>
#include <math_constants.h>

#include "../hy4_prefill_cuda/faithful_math.cuh"

namespace {
using bf16 = __nv_bfloat16;
namespace ordered = tiled_fidelity;

constexpr int width = 128;
constexpr int heads = 16;
constexpr int query_tile = 4;
constexpr int group_tile = 32;
constexpr int threads = query_tile * 32;
constexpr int pool = 4;
constexpr int groups_per_page = 16;

struct Scratch {
    unsigned key[width][group_tile];
    union {
        float4 query[query_tile][heads / 4][width];
        float dots[query_tile][heads][group_tile];
    };
};

__device__ __forceinline__ unsigned word(bf16 value) {
    return __bfloat16_as_ushort(value);
}

__device__ __forceinline__ float widen(unsigned value) {
    return __uint_as_float(value << 16);
}

__device__ __forceinline__ bool in_fma_range(unsigned value) {
    // Exponents [-55,55] make every product exact and normal in FP32.
    // The minimum product quantum is 2^-124, and 128 products cannot overflow.
    unsigned magnitude = value & 0x7fffu;
    unsigned exponent = magnitude >> 7;
    return !magnitude || (exponent >= 72 && exponent <= 182);
}

__device__ __forceinline__ unsigned& key_word(Scratch& s, int k, int g) {
    return s.key[k][g ^ (k & 31)];
}

#ifdef HY4_INDEX_SCORE_TRACE
#define TRACE_ABI , float* raw_dots, unsigned* tile_path
#define SAVE_DOT(h, dot) raw_dots[(size_t(q) * heads + (h)) * groups + g] = (dot)
#else
#define TRACE_ABI
#define SAVE_DOT(h, dot) ((void)0)
#endif

struct Fragment {
    float x[4];
};

__device__ __forceinline__ void exceptional_dots(
        Scratch& s, const bf16* query, int local_q, int lane) {
    // Same single-term MMA and separately rounded adds as W8, including for
    // BF16 subnormals, exponent extremes and nonfinite bit patterns.
    for (int j = 0; j < group_tile; j += 8) {
        Fragment sum{};
#pragma unroll 1
        for (int k = 0; k < width; ++k) {
            unsigned lo = 0, hi = 0, col = 0;
            if ((lane & 3) == 0) {
                int r = lane / 4;
                lo = word(query[r * width + k]);
                hi = word(query[(r + 8) * width + k]);
                col = key_word(s, k, j + r);
            }
            Fragment product;
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%7,%7}, {%6,%7}, {%8,%8,%8,%8};"
                : "=f"(product.x[0]), "=f"(product.x[1]),
                  "=f"(product.x[2]), "=f"(product.x[3])
                : "r"(lo), "r"(hi), "r"(col), "r"(0u), "f"(0.f));
#pragma unroll
            for (int i = 0; i < 4; ++i)
                sum.x[i] = __fadd_rn(sum.x[i], product.x[i]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int h = lane / 4 + 8 * (i / 2);
            int g = j + 2 * (lane % 4) + (i & 1);
            s.dots[local_q][h][g] = sum.x[i];
        }
    }
    __syncwarp();
}
}  // namespace

extern "C" __global__ __launch_bounds__(threads)
void hy4_index_scores_v1(const bf16* query, const bf16* head_weights,
        const bf16* pooled, const int* pages, const bf16* newly_pooled,
        float* scores, int past, int rows, int groups, int page_stride_groups TRACE_ABI) {
    __shared__ Scratch s;
    int local_q = threadIdx.x / 32, lane = threadIdx.x % 32;
    int q0 = blockIdx.x * query_tile, g0 = blockIdx.y * group_tile;
    int q = q0 + local_q, g = g0 + lane;
    int max_own = (past + min(rows, q0 + query_tile) - 1) / pool;
    if (g0 >= max_own) {
#ifdef HY4_INDEX_SCORE_TRACE
        if (threadIdx.x == 0) tile_path[size_t(blockIdx.x) * gridDim.y + blockIdx.y] = 0;
#endif
        if (q < rows && g < groups) scores[size_t(q) * groups + g] = -CUDART_INF_F;
        return;
    }

    bool exceptional = false;
    int old_groups = past / pool;
#pragma unroll 1
    for (int group = 0; group < group_tile; ++group) {
        int absolute = g0 + group;
        unsigned value = 0;
        if (absolute < max_own) {
            const bf16* key = absolute < old_groups
                ? pooled + (size_t(pages[absolute / groups_per_page]) * page_stride_groups
                            + absolute % groups_per_page) * width
                : newly_pooled + size_t(absolute - old_groups) * width;
            value = word(key[threadIdx.x]);
        }
        key_word(s, threadIdx.x, group) = value;
        exceptional |= !in_fma_range(value);
    }
    for (int r = 0; r < query_tile && q0 + r < rows; ++r) {
        const bf16* row = query + size_t(q0 + r) * heads * width + threadIdx.x;
#pragma unroll
        for (int h = 0; h < heads; h += 4) {
            unsigned a = word(row[(h + 0) * width]), b = word(row[(h + 1) * width]);
            unsigned c = word(row[(h + 2) * width]), d = word(row[(h + 3) * width]);
            s.query[r][h / 4][threadIdx.x] = make_float4(widen(a), widen(b), widen(c), widen(d));
            exceptional |= !(in_fma_range(a) && in_fma_range(b) &&
                             in_fma_range(c) && in_fma_range(d));
        }
    }
    exceptional = __syncthreads_or(exceptional);
#ifdef HY4_INDEX_SCORE_TRACE
    if (threadIdx.x == 0)
        tile_path[size_t(blockIdx.x) * gridDim.y + blockIdx.y] = exceptional ? 2 : 1;
#endif
    if (q >= rows) return;
    int own = (past + q) / pool;
    if (exceptional && g0 < own)
        exceptional_dots(s, query + size_t(q) * heads * width, local_q, lane);
    if (g >= groups) return;
    if (g >= own) {
        scores[size_t(q) * groups + g] = -CUDART_INF_F;
        return;
    }

    const bf16* weights = head_weights + size_t(q) * heads;
    bool peel = ordered::peel_column(q, groups, g);
    float score = 0.f, four = 0.f;
#pragma unroll 1
    for (int h = 0; h < heads; h += 4) {
        float dots[4]{};
        if (exceptional) {
#pragma unroll
            for (int i = 0; i < 4; ++i) dots[i] = s.dots[local_q][h + i][lane];
        } else {
            // Four ordered accumulators reuse each key. Query values broadcast
            // within the warp, and consecutive lanes own consecutive group IDs.
#pragma unroll 8
            for (int k = 0; k < width; ++k) {
                float key = widen(key_word(s, k, lane));
                float4 values = s.query[local_q][h / 4][k];
                dots[0] = __fmaf_rn(values.x, key, dots[0]);
                dots[1] = __fmaf_rn(values.y, key, dots[1]);
                dots[2] = __fmaf_rn(values.z, key, dots[2]);
                dots[3] = __fmaf_rn(values.w, key, dots[3]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            SAVE_DOT(h + i, dots[i]);
            float w = __fmul_rn(widen(word(weights[h + i])), 0.02209708691207961f);
            score = ordered::add_head(score, four, __fmul_rn(w, fmaxf(0.f, dots[i])), h + i, peel);
        }
    }
    scores[size_t(q) * groups + g] = score;
}
