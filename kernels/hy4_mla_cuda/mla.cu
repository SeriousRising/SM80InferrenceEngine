#include "hy4.cuh"
using namespace hy4;

// All entry points take contiguous row-major device buffers and use 128 threads.
// The ABI manifest specifies their grids. The two attention paths share only slot mapping.
extern "C" __global__ void hy4_rope_frequencies(
    const int* thw, const float* inv_freq, float* cosine, float* sine) {
    const int t = blockIdx.x, f = threadIdx.x;
    if (f >= rope / 2) return;
    // Config mrope_section=[12,10,10]. Beyond the 10 interleaved H/W lanes use T.
    int axis = f < 30 ? f % 3 : 0;
    float phase = float(thw[size_t(t) * 3 + axis]) * inv_freq[f];
    sincosf(phase, &sine[size_t(t) * 32 + f], &cosine[size_t(t) * 32 + f]);
}

extern "C" __global__ void hy4_text_frequencies(
    const float* inv_freq, float* cosine, float* sine, int absolute, int step) {
    int f = threadIdx.x;
    if (f >= rope / 2) return;
    float phase = float(absolute + int(blockIdx.x) * step) * inv_freq[f];
    size_t i = size_t(blockIdx.x) * (rope / 2) + f;
    sincosf(phase, sine + i, cosine + i);
}

extern "C" __global__ void hy4_apply_rope(
    const bf16* input, const float* cosine, const float* sine, bf16* output, int dim) {
    const int t = blockIdx.x;
    size_t row = (size_t(t) * gridDim.y + blockIdx.y) * dim;
    // Each writer owns an entire pair, also for input == output.
    for (int i = threadIdx.x * 2; i < dim; i += blockDim.x * 2) {
        if (i < dim - rope) {
            output[row + i] = input[row + i];
            output[row + i + 1] = input[row + i + 1];
        } else {
            size_t f = size_t(t) * 32 + (i - (dim - rope)) / 2;
            bf16 a = rotated(input + row + i, 0, cosine[f], sine[f]);
            bf16 b = rotated(input + row + i, 1, cosine[f], sine[f]);
            output[row + i] = a;
            output[row + i + 1] = b;
        }
    }
}

extern "C" __global__ void hy4_mla_prepare_kv(
    const bf16* raw, const bf16* norm, const float* cosine, const float* sine,
    bf16* chunk, float eps) {
    const int t = blockIdx.x, d = threadIdx.x;
    raw += size_t(t) * packed;
    chunk += size_t(t) * packed;
    float ss = 0.0f;
    for (int i = d; i < rank; i += threads) ss += fp(raw[i]) * fp(raw[i]);
    float inv = rsqrtf(block_sum(ss) / rank + eps);
    for (int i = d; i < rank; i += threads)
        chunk[i] = rounded(fp(rounded(fp(raw[i]) * inv)) * fp(norm[i]));
    if (d < rope) {
        size_t f = size_t(t) * 32 + d / 2;
        chunk[rank + d] = rotated(raw + rank + (d & ~1), d % 2, cosine[f], sine[f]);
    }
}

extern "C" __global__ void hy4_mla_commit(
    const bf16* chunk, bf16* cache, int past, int length, int capacity) {
    // The grid launches just the surviving suffix of a multi-wrap chunk, one writer per slot.
    int t = max(0, length - capacity) + int(blockIdx.x);
    int slot = (past + t) % capacity;
    for (int i = threadIdx.x; i < packed; i += threads)
        cache[size_t(slot) * packed + i] = chunk[size_t(t) * packed + i];
}

// One logical query per launch. Only visible rows enter the expanded eager scratch.
// old points to layer row 0 of either physical DSA page 0 or the request's SWA ring.
extern "C" __global__ void hy4_mla_gather(
    const bf16* old, const int* pages, const bf16* chunk, const int* groups,
    bf16* gathered, int past, int query_row, int window, int page_stride_rows) {
    int i = blockIdx.x, position = past + query_row;
    int slot = groups ? groups[i / pool] * pool + i % pool
                      : max(0, position + 1 - window) + i;
    // Short dense indexed prefixes may pass no groups and window=0.
    if (!groups && !window) slot = i;
    const bf16* src;
    if (slot < 0 || slot > position) {
        for (int d = threadIdx.x; d < packed; d += threads)
            gathered[size_t(i) * packed + d] = rounded(CUDART_NAN_F);
        return;
    }
    if (slot >= past) src = chunk + size_t(slot - past) * packed;
    else if (window) src = old + size_t(slot % window) * packed;
    else src = old + (size_t(pages[slot / 64]) * page_stride_rows + slot % 64) * packed;
    for (int d = threadIdx.x; d < packed; d += threads)
        gathered[size_t(i) * packed + d] = src[d];
}

extern "C" __global__ void hy4_mla_absorb_query(
    const bf16* query, const bf16* kv_b, float* absorbed) {
    int h = blockIdx.y;
    size_t row = size_t(blockIdx.x) * gridDim.y + h;
    query += row * (nope + rope);
    kv_b += size_t(h) * expanded * rank;
    for (int l = threadIdx.x; l < rank; l += threads) {
        float dot = 0.0f;
        for (int d = 0; d < nope; ++d)
            dot = fmaf(fp(query[d]), fp(kv_b[d * rank + l]), dot);
        absorbed[row * rank + l] = dot;
    }
}

extern "C" __global__ void hy4_mla_absorbed_attention(
    const bf16* query, const float* absorbed, const bf16* cache, const bf16* chunk,
    const int* groups, const float* sinks, float* context,
    int past, int capacity, int window, int budget) {
    int q = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    size_t row = size_t(q) * gridDim.y + h;
    Visible visible(groups, budget, past, window, q);
    float ql[rank / threads], acc[rank / threads] = {};
    for (int j = 0; j < rank / threads; ++j) ql[j] = absorbed[row * rank + j * threads + d];
    float qr = d < rope ? fp(query[row * (nope + rope) + nope + d]) : 0.0f;
    // The learned logit has zero value. It contributes exactly once, even to an empty row.
    float peak = sinks[h], den = 1.0f;
    for (int i = 0; i < visible.count; ++i) {
        int slot = visible.slot(i);
        if (slot < 0) continue;
        const bf16* kv = kv_row(cache, chunk, past, capacity, slot);
        float latent[rank / threads], dot = d < rope ? qr * fp(kv[rank + d]) : 0.0f;
        for (int j = 0; j < rank / threads; ++j) {
            latent[j] = fp(kv[j * threads + d]);
            dot = fmaf(ql[j], latent[j], dot);
        }
        float score = block_sum(dot) * 0.0625f; // sqrt(192 + 64), independent of latent rank
        float next_peak = fmaxf(peak, score);
        float old_scale = expf(peak - next_peak), weight = expf(score - next_peak);
        for (int j = 0; j < rank / threads; ++j)
            acc[j] = fmaf(weight, latent[j], old_scale * acc[j]);
        den = fmaf(den, old_scale, weight);
        peak = next_peak;
    }
    for (int j = 0; j < rank / threads; ++j)
        context[row * rank + j * threads + d] = acc[j] / den;
}

__device__ inline bf16 gate_value(float v, const bf16* gate, size_t offset) {
    bf16 result = rounded(v);
    if (!gate) return result;
    bf16 sigmoid = rounded(1.0f / (1.0f + expf(-fp(gate[offset]))));
    return rounded(fp(result) * fp(sigmoid));
}

extern "C" __global__ void hy4_mla_project_value(
    const float* context, const bf16* kv_b, const bf16* gate, bf16* output) {
    int h = blockIdx.y;
    size_t row = size_t(blockIdx.x) * gridDim.y + h;
    for (int v = threadIdx.x; v < value; v += threads) {
        const bf16* weight = kv_b + (size_t(h) * expanded + nope + v) * rank;
        float dot = 0.0f;
        for (int l = 0; l < rank; ++l) dot = fmaf(context[row * rank + l], fp(weight[l]), dot);
        output[row * value + v] = gate_value(dot, gate, row * value + v);
    }
}

extern "C" __global__ void hy4_mla_expand_kv(
    const bf16* cache, const bf16* chunk, const bf16* kv_b, bf16* expanded_kv,
    int past, int capacity, int first) {
    int h = blockIdx.y;
    const bf16* kv = kv_row(cache, chunk, past, capacity, first + blockIdx.x);
    for (int d = threadIdx.x; d < expanded; d += threads) {
        const bf16* weight = kv_b + (size_t(h) * expanded + d) * rank;
        float dot = 0.0f;
        for (int l = 0; l < rank; ++l) dot = fmaf(fp(kv[l]), fp(weight[l]), dot);
        expanded_kv[(size_t(blockIdx.x) * gridDim.y + h) * expanded + d] = rounded(dot);
    }
}

extern "C" __global__ void hy4_mla_eager_attention(
    const bf16* query, const bf16* cache, const bf16* chunk, const bf16* expanded_kv,
    const int* groups, const float* sinks, const bf16* gate, bf16* output,
    int past, int capacity, int first, int window, int budget) {
    int q = blockIdx.x, h = blockIdx.y, lane = threadIdx.x % 32;
    size_t row = size_t(q) * gridDim.y + h;
    Visible visible(groups, budget, past, window, q);
    // A raw caller missing its sparse table must never index past logits[].
    if (visible.count > max_keys) {
        for (int v = threadIdx.x; v < value; v += threads) output[row * value + v] = rounded(CUDART_NAN_F);
        return;
    }
    __shared__ float logits[max_keys];
    __shared__ float peak;
    for (int i = threadIdx.x / 32; i < visible.count; i += threads / 32) {
        int slot = visible.slot(i);
        float dot = 0.0f;
        if (slot >= 0) {
            const bf16* kv = kv_row(cache, chunk, past, capacity, slot);
            const bf16* expanded_row = expanded_kv + (size_t(slot - first) * gridDim.y + h) * expanded;
            for (int d = lane; d < nope + rope; d += 32) {
                bf16 k = d < nope ? expanded_row[d] : kv[rank + d - nope];
                dot = fmaf(fp(query[row * (nope + rope) + d]), fp(k), dot);
            }
        }
        dot = warp_sum(dot);
        if (lane == 0)
            logits[i] = slot < 0 ? -CUDART_INF_F : fp(rounded(fp(rounded(dot)) * 0.0625f));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float p = sinks[h];
        for (int i = 0; i < visible.count; ++i) p = fmaxf(p, logits[i]);
        peak = p;
    }
    __syncthreads();
    float mass = threadIdx.x == 0 ? expf(sinks[h] - peak) : 0.0f;
    for (int i = threadIdx.x; i < visible.count; i += threads) {
        logits[i] = expf(logits[i] - peak);
        mass += logits[i];
    }
    float den = block_sum(mass);
    for (int i = threadIdx.x; i < visible.count; i += threads)
        logits[i] = fp(rounded(logits[i] / den));
    __syncthreads();
    for (int v = threadIdx.x; v < value; v += threads) {
        float sum = 0.0f;
        for (int i = 0; i < visible.count; ++i) {
            int slot = visible.slot(i);
            if (slot < 0) continue;
            size_t base = (size_t(slot - first) * gridDim.y + h) * expanded;
            sum = fmaf(logits[i], fp(expanded_kv[base + nope + v]), sum);
        }
        output[row * value + v] = gate_value(sum, gate, row * value + v);
    }
}
