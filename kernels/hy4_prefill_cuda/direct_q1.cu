// Single logical query, chronological compact gather, full upstream context coordinates.
#include "faithful_math.cuh"
using namespace tiled_fidelity;

#ifdef HY4_DIRECT_TRACE
#define INDEX_TRACE , float* raw_dots
#define ATTN_TRACE , bits* scaled, bits* probability, bits* ungated, bits* sigmoid
#else
#define INDEX_TRACE
#define ATTN_TRACE
#endif

extern "C" __global__ void hy4_direct_q1_scores(
        const bits* query, const bits* head_weights, const bits* pooled, const int* pages,
        const bits* newly_pooled, float* scores, int past, int absolute_query, int output_groups,
        int page_stride_groups INDEX_TRACE) {
    int lane = threadIdx.x % 32;
    int group = blockIdx.x * 4 + threadIdx.x / 32;
    if (group >= output_groups) return;
    if (group >= absolute_query / 4) {
        if (lane == 0) scores[group] = -INFINITY;
        return;
    }
    const bits* key = group < past / 4
        ? pooled + (size_t(pages[group / 16]) * page_stride_groups + group % 16) * 128
        : newly_pooled + size_t(group - past / 4) * 128;
    float product = 0.f;
    if (lane < 16) {
        float dot = 0.f;
        const bits* q = query + lane * 128;
#pragma unroll 4
        for (int k = 0; k < 128; ++k) dot = add(dot, mul(fp(q[k]), fp(key[k])));
#ifdef HY4_DIRECT_TRACE
        raw_dots[size_t(lane) * output_groups + group] = dot;
#endif
        product = mul(mul(fp(head_weights[lane]), 0.02209708691207961f), fmaxf(dot, 0.f));
    }
    float sum = 0.f;
#pragma unroll
    for (int h = 0; h < 16; ++h) {
        float value = __shfl_sync(0xffffffffu, product, h);
        if (lane == 0) sum = add(sum, value);
    }
    if (lane == 0) scores[group] = sum;
}

namespace {
__device__ __forceinline__ int absolute_slot(const int* groups, int t, int visible, int context) {
    return groups ? groups[t / 4] * 4 + t % 4 : context - visible + t;
}
}

extern "C" __global__ void hy4_direct_q1_attention(
        const bits* query, const bits* gathered, const bits* expanded_kv, const int* groups,
        const float* sinks, const bits* gate, bits* output, int visible, int context_rows ATTN_TRACE) {
    int tid = threadIdx.x, h = blockIdx.x, heads = gridDim.x;
    __shared__ float score[2048], maxima[4], peak, mass[16], inv;
    const bits* q = query + h * 256;
    const bits* values = expanded_kv + h * 448;
    int lane = tid % 16;
    unsigned mask = (tid & 16) ? 0xffff0000u : 0xffffu;
    for (int t = tid / 16; t < visible; t += 8) {
        const bits* key = values + size_t(t) * heads * 448;
        const bits* rotary = gathered + size_t(t) * 576 + 512;
        float sum = 0.f;
#pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            int k = pair * 32 + 2 * lane;
            const bits* b = pair < 6 ? key + k : rotary + (k-192);
            sum = fmaf(fp(q[k+1]), fp(b[1]), sum);
            sum = fmaf(fp(q[k]), fp(b[0]), sum);
        }
        for (int d : {8, 4, 1, 2})
            sum = add(sum, __shfl_xor_sync(mask, sum, d, 16));
        if (lane == 0) {
            bits word = bf(mul(fp(bf(sum)), .0625f));
            score[t] = fp(word);
#ifdef HY4_DIRECT_TRACE
            scaled[size_t(h)*context_rows+absolute_slot(groups,t,visible,context_rows)] = word;
#endif
        }
    }
    __syncthreads();
    float high = sinks[h];
    for (int t = tid; t < visible; t += 128) high = fmaxf(high, score[t]);
    for (int d = 16; d; d /= 2) high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, d));
    if (tid % 32 == 0) maxima[tid/32] = high;
    __syncthreads();
    if (tid == 0) peak = fmaxf(fmaxf(maxima[0],maxima[1]),fmaxf(maxima[2],maxima[3]));
    __syncthreads();
    for (int t = tid; t < visible; t += 128) score[t] = shifted_exp(score[t], peak);
    __syncthreads();
    if (tid < 16) {
        float total = 0.f;
        for (int t = 0; t < visible; ++t)
            if ((absolute_slot(groups,t,visible,context_rows) & 15) == tid) total = add(total,score[t]);
        if ((context_rows & 15) == tid) total = add(total, shifted_exp(sinks[h], peak));
        mass[tid] = total;
    }
    __syncthreads();
    if (tid == 0) {
        if (context_rows + 1 < 16) {
            for (int i = 1; i <= context_rows; ++i) mass[0] = add(mass[0],mass[i]);
        } else {
            for (int d = 8; d; d /= 2)
                for (int i = 0; i < d; ++i) mass[i] = add(mass[i],mass[i+d]);
        }
        inv = inverse(mass[0]);
    }
    __syncthreads();
    for (int t = tid; t < visible; t += 128) {
        bits p = bf(mul(score[t],inv));
        score[t] = fp(p);
#ifdef HY4_DIRECT_TRACE
        probability[size_t(h)*context_rows+absolute_slot(groups,t,visible,context_rows)] = p;
#endif
    }
    __syncthreads();
    for (int d = tid; d < 256; d += 128) {
        float value = 0.f;
        for (int t = 0; t < visible; ++t)
            value = add(value, mul(score[t], fp(values[size_t(t)*heads*448+192+d])));
        bits pv = bf(value), sig = gate_word(gate[h*256+d]);
        output[h*256+d] = bf(mul(fp(pv),fp(sig)));
#ifdef HY4_DIRECT_TRACE
        ungated[h*256+d] = pv;
        sigmoid[h*256+d] = sig;
#endif
    }
}
