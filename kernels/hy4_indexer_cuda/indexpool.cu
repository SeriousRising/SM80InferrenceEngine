#include "../hy4_mla_cuda/hy4.cuh"
using namespace hy4;

extern "C" __global__ void hy4_index_norm_keys(
    const bf16* projected, const bf16* norm, bf16* keys, float eps) {
    int d = threadIdx.x;
    size_t i = size_t(blockIdx.x) * index_dim + d;
    float k = fp(projected[i]);
    float inv = rsqrtf(block_sum(k * k) / index_dim + eps);
    keys[i] = rounded(fp(rounded(k * inv)) * fp(norm[d]));
}

// Input is contiguous completed groups. The caller preserves the 0..3 pending
// normalized keys and their group-start phase when a chunk stops mid-group.
extern "C" __global__ void hy4_index_pool(
    const bf16* keys, const float* w_value, const float* w_gate, const float* ape,
    const float* norm, const float* group_cos, const float* group_sin, bf16* pooled,
    float eps) {
    int g = blockIdx.x, d = threadIdx.x;
    float values[pool], gates[pool], peak = -CUDART_INF_F;
    for (int t = 0; t < pool; ++t) {
        const bf16* key = keys + (size_t(g) * pool + t) * index_dim;
        float v = 0.0f, a = 0.0f;
        for (int i = 0; i < index_dim; ++i) {
            float k = fp(key[i]);
            v = fmaf(k, w_value[d * index_dim + i], v);
            a = fmaf(k, w_gate[d * index_dim + i], a);
        }
        values[t] = v;
        gates[t] = a + ape[t * index_dim + d];
        peak = fmaxf(peak, gates[t]);
    }
    float den = 0.0f, sum = 0.0f;
    for (int t = 0; t < pool; ++t) {
        gates[t] = expf(gates[t] - peak);
        den += gates[t];
    }
    for (int t = 0; t < pool; ++t) sum += __fmul_rn(values[t], gates[t] / den);
    float inv = rsqrtf(block_sum(sum * sum) / index_dim + eps);
    __shared__ bf16 normalized[index_dim];
    normalized[d] = rounded((sum * inv) * norm[d]);
    __syncthreads();
    bf16 out = normalized[d];
    if (d >= index_dim - rope) {
        size_t phase = size_t(g) * (rope / 2) + (d - (index_dim - rope)) / 2;
        out = rotated(normalized + (d & ~1), d % 2, group_cos[phase], group_sin[phase]);
    }
    pooled[size_t(g) * index_dim + d] = out;
}

template<bool paged>
__device__ inline void score_groups(
    const bf16* query, const bf16* head_weights, const bf16* pooled,
    const int* pages, const bf16* newly_pooled, float* scores,
    int past, int n_groups, int page_stride_groups, int query_offset) {
    int q = blockIdx.y, g = blockIdx.x * (threads / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (g >= n_groups) return;
    if (g >= (past + query_offset + q) / pool) {
        if (lane == 0) scores[size_t(q) * n_groups + g] = -CUDART_INF_F;
        return;
    }
    const bf16* group_key;
    if constexpr (paged) {
        int old_groups = past / pool;
        group_key = g >= old_groups ? newly_pooled + size_t(g - old_groups) * index_dim
            : pooled + (size_t(pages[g / 16]) * page_stride_groups + g % 16) * index_dim;
    } else group_key = pooled + size_t(g) * index_dim;
    float k[index_dim / 32];
    for (int j = 0; j < index_dim / 32; ++j) k[j] = fp(group_key[j * 32 + lane]);
    float sum = 0.0f;
    for (int h = 0; h < index_heads; ++h) {
        const bf16* qh = query + (size_t(q) * index_heads + h) * index_dim;
        float dot = 0.0f;
        for (int j = 0; j < index_dim / 32; ++j) dot = fmaf(fp(qh[j * 32 + lane]), k[j], dot);
        dot = warp_sum(dot);
        if (lane == 0) {
            float weight = fp(head_weights[size_t(q) * index_heads + h]) * 0.02209708691207961f;
            sum = fmaf(fmaxf(0.0f, dot), weight, sum); // 1/sqrt(16*128), signed head weights
        }
    }
    if (lane == 0) scores[size_t(q) * n_groups + g] = sum;
}

extern "C" __global__ void hy4_index_scores(
    const bf16* query, const bf16* head_weights, const bf16* pooled, float* scores,
    int past, int n_groups) {
    score_groups<false>(query, head_weights, pooled, nullptr, nullptr, scores, past, n_groups, 0, 0);
}

extern "C" __global__ void hy4_index_scores_paged(
    const bf16* query, const bf16* head_weights, const bf16* pooled, const int* pages,
    const bf16* newly_pooled, float* scores, int past, int n_groups, int page_stride_groups, int query_offset) {
    score_groups<true>(query, head_weights, pooled, pages, newly_pooled, scores,
                       past, n_groups, page_stride_groups, query_offset);
}

__device__ inline unsigned score_order(float value) {
    // Finite scores only. Equal signed zeros use the same tie breaker.
    unsigned u = value == 0.0f ? 0u : __float_as_uint(value);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

extern "C" __global__ void hy4_index_select(
    const float* scores, int* selected, int past, int n_groups, int budget) {
    int q = blockIdx.x, d = threadIdx.x;
    int own = (past + q) / pool, top = min(budget - 1, own);
    int* out = selected + size_t(q) * budget;
    for (int i = d; i < budget; i += threads) out[i] = -1;
    __syncthreads();
    // When the visible prefix fits, masked future topk filler cannot add a causal token.
    if (top == own || top == 0) {
        for (int i = d; i < top; i += threads) out[i] = i;
        if (d == 0) out[top] = own;
        return;
    }
    const float* row = scores + size_t(q) * n_groups;
    __shared__ unsigned histogram[256], cutoff;
    __shared__ int remaining;
    if (d == 0) { cutoff = 0; remaining = top; }
    __syncthreads();
    // Find the kth largest float in four scans, independent of the group budget.
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = d; b < 256; b += threads) histogram[b] = 0;
        __syncthreads();
        for (int g = d; g < own; g += threads) {
            unsigned key = score_order(row[g]);
            if ((key & mask) == cutoff) atomicAdd(&histogram[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (d == 0) {
            int rank_left = remaining;
            for (int b = 255; b >= 0; --b) {
                if (rank_left <= int(histogram[b])) {
                    cutoff |= unsigned(b) << shift;
                    remaining = rank_left;
                    break;
                }
                rank_left -= histogram[b];
            }
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    if (d == 0) {
        int n = 0, ties = remaining;
        for (int g = 0; g < own; ++g) {
            unsigned key = score_order(row[g]);
            if (key > cutoff || (key == cutoff && ties > 0)) {
                out[n++] = g;
                if (key == cutoff) --ties;
            }
        }
        out[n] = own;
    }
}
