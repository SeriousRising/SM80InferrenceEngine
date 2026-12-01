// SPDX-License-Identifier: Apache-2.0
// Opt-in resident CPU-fidelity pack. Same argument and launch ABI as ordinary Engram.
#include "ordered_math.cuh"
using namespace hy4_engram_ordered;

namespace {
template<int D>
__device__ __forceinline__ float warp_inverse(const Word* row) {
    constexpr unsigned mask = 0xffffffffu;
    float lane = square_lane<D>(row, threadIdx.x % 32);
    float group = lane;
    #pragma unroll
    for (int offset = 8; offset < 32; offset += 8) group += __shfl_down_sync(mask, lane, offset);
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += __shfl_sync(mask, group, i);
    return inverse_rms<D>(sum);
}
} // namespace

extern "C" __global__ void hy4_engram_lookup(const uint8_t* codes, const float* row_scales,
        const Word* head_weights, Word* out) {
    size_t row = size_t(blockIdx.x) * Heads + blockIdx.y;
    __shared__ Word raw[HeadDim];
    int col = threadIdx.x;
    if (col < HeadDim) raw[col] = dequant(codes[row*HeadDim + col], row_scales[row]);
    __syncthreads();
    float inv = warp_inverse<HeadDim>(raw);
    if (col < HeadDim) out[row*HeadDim + col] = affine(raw[col], inv, head_weights[blockIdx.y*HeadDim + col]);
}

extern "C" __global__ void hy4_engram_project(const Word* embeddings, const Word* weight,
        const Word* bias, Word* out, int row_stride) {
    constexpr int Tile = 64;
    if (blockIdx.y >= Hidden / Tile) return;
    const Word* x = embeddings + size_t(blockIdx.x) * Width;
    Word* row = out + size_t(blockIdx.x) * row_stride;
    int first = blockIdx.y * Tile;
    if (gridDim.x == 1) {
        // Eight groups of 16 threads, each group writes eight features per CTA.
        int lane = threadIdx.x % 16, group = threadIdx.x / 16;
        for (int i = group; i < Tile; i += 8) {
            int f = first + i;
            float sum = decode_projection_lane(x, weight + f*Width, lane);
            sum += __shfl_xor_sync(0xffffffffu, sum, 8, 16);
            sum += __shfl_xor_sync(0xffffffffu, sum, 4, 16);
            sum += __shfl_xor_sync(0xffffffffu, sum, 1, 16);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2, 16);
            if (lane == 0) row[f] = narrow(sum + widen(bias[f]));
        }
    } else if (threadIdx.x < Tile) {
        int f = first + threadIdx.x;
        float sum = prefill_projection(x, weight + f*Width);
        row[f] = narrow(sum + widen(bias[f]));
    }
}

extern "C" __global__ void hy4_engram_gates(const Word* keys, const Word* streams,
        const Word* key_weights, const Word* query_weights, Word* gates) {
    int h = blockIdx.y;
    size_t row = size_t(blockIdx.x) * Streams + h;
    const Word* k = keys + row*Hidden;
    const Word* q = streams + row*Hidden;
    float ki = warp_inverse<Hidden>(k), qi = warp_inverse<Hidden>(q);
    __shared__ Word products[Hidden];
    for (int i = threadIdx.x; i < Hidden; i += blockDim.x) {
        Word key = affine(k[i], ki, key_weights[h*Hidden + i]);
        Word query = affine(q[i], qi, query_weights[h*Hidden + i]);
        products[i] = narrow(widen(key) * widen(query));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        // The short-target control adds the rounded BF16 products in feature order.
        float sum = 0.0f;
        for (int i = 0; i < Hidden; ++i) sum += widen(products[i]);
        gates[row] = gate_from_sum(sum);
    }
}

extern "C" __global__ void hy4_engram_apply(const Word* value, const Word* pre_gamma,
        const Word* branch_scales, const Word* gates, const uint8_t* mask,
        const Word* streams, Word* out) {
    size_t t = blockIdx.x, offset = t*Streams*Hidden;
    if (!mask[t]) {
        for (int i = threadIdx.x; i < Streams*Hidden; i += blockDim.x) out[offset+i] = streams[offset+i];
        return;
    }
    const Word* v = value + t*Hidden;
    float inv = warp_inverse<Hidden>(v);
    for (int i = threadIdx.x; i < Hidden; i += blockDim.x) {
        Word s = signal(v[i], inv, pre_gamma[i]);
        #pragma unroll
        for (int h = 0; h < Streams; ++h) {
            size_t j = offset + h*Hidden + i;
            out[j] = inject(streams[j], s, gates[t*Streams+h], branch_scales[h*Hidden+i]);
        }
    }
}
